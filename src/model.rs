use burn::module::Module;
use burn::tensor::{Device, Int, Tensor};

use crate::decoder::OutputDecoder;
use crate::encoder::{
    InputEncoder, InputSegment, TokenEncoder,
};
use crate::reasoning::RecurrentReasoningCore;
use crate::workspace::LatentWorkspace;

#[derive(Debug, Clone)]
pub struct FormaLMConfig {
    pub vocab_size: usize,
    pub max_seq_len: usize,
    pub hidden_dim: usize,
    pub num_slots: usize,
    pub num_heads: usize,
    pub intermediate_dim: usize,
}

impl Default for FormaLMConfig {
    fn default() -> Self {
        Self {
            vocab_size: 256,
            max_seq_len: 512,
            hidden_dim: 128,
            num_slots: 32,
            num_heads: 4,
            intermediate_dim: 384,
        }
    }
}

#[derive(Module, Debug)]
pub struct FormaLM {
    token_encoder: TokenEncoder,
    workspace: LatentWorkspace,
    input_encoder: InputEncoder,
    reasoning_core: RecurrentReasoningCore,
    output_decoder: OutputDecoder,
}

impl FormaLM {
    pub fn new(config: &FormaLMConfig, device: &Device) -> Self {
        let d = config.hidden_dim;
        let h = config.num_heads;

        Self {
            token_encoder: TokenEncoder::new(
                config.vocab_size,
                config.max_seq_len,
                d,
                device,
            ),
            workspace: LatentWorkspace::new(
                config.num_slots,
                d,
                device,
            ),
            input_encoder: InputEncoder::new(d, h, device),
            reasoning_core: RecurrentReasoningCore::new(
                d,
                h,
                config.intermediate_dim,
                device,
            ),
            output_decoder: OutputDecoder::new(
                d,
                h,
                config.vocab_size,
                device,
            ),
        }
    }

    pub fn with_structured_recall(
        mut self,
        config: &FormaLMConfig,
        device: &Device,
    ) -> Self {
        self.token_encoder = self.token_encoder
            .with_structured_recall(config.hidden_dim, device);

        self
    }

    pub fn with_structured_chase(
        mut self,
        config: &FormaLMConfig,
        device: &Device,
    ) -> Self {
        self.token_encoder = self.token_encoder
            .with_structured_pairs(
                config.hidden_dim,
                3,
                device,
            );

        self
    }

    pub fn with_structured_input(
        mut self,
        config: &FormaLMConfig,
        device: &Device,
    ) -> Self {
        self.token_encoder = self.token_encoder
            .with_pair_projection(config.hidden_dim, device);

        self
    }

    pub fn encode_with_layout(
        &self,
        tokens: Tensor<2, Int>,
        layout: &[InputSegment],
    ) -> Tensor<3> {
        let [batch, _] = tokens.dims();

        let input = self.token_encoder
            .forward_with_layout(tokens, layout);

        let state = self.workspace.initialize(batch);

        self.input_encoder.forward(input, state)
    }

    pub fn forward_with_layout(
        &self,
        tokens: Tensor<2, Int>,
        layout: &[InputSegment],
        iterations: usize,
    ) -> Tensor<2> {
        let state = self.encode_with_layout(tokens, layout);
        let state = self.reason(state, iterations);

        self.decode(state)
    }

    pub fn encode(&self, tokens: Tensor<2, Int>) -> Tensor<3> {
        let [batch, _] = tokens.dims();

        let input = self.token_encoder.forward(tokens);
        let state = self.workspace.initialize(batch);

        self.input_encoder.forward(input, state)
    }

    pub fn reason(
        &self,
        state: Tensor<3>,
        iterations: usize,
    ) -> Tensor<3> {
        self.reasoning_core.forward(state, iterations)
    }

    pub fn decode(&self, state: Tensor<3>) -> Tensor<2> {
        self.output_decoder.forward(state)
    }

    pub fn forward(
        &self,
        tokens: Tensor<2, Int>,
        iterations: usize,
    ) -> Tensor<2> {
        let state = self.encode(tokens);
        let state = self.reason(state, iterations);

        self.decode(state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::nn::loss::CrossEntropyLossConfig;
    use burn::optim::{GradientsParams, SgdConfig};

    fn values<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
        let data = tensor.to_data();
        data.as_slice::<f32>().unwrap().to_vec()
    }

    fn check_model(device: Device) {
        let device = device.autodiff();

        let config = FormaLMConfig {
            vocab_size: 16,
            max_seq_len: 8,
            hidden_dim: 8,
            num_slots: 4,
            num_heads: 2,
            intermediate_dim: 16,
        };

        let model = FormaLM::new(&config, &device);

        let tokens = Tensor::<2, Int>::from_data(
            [
                [1, 2, 3, 4],
                [4, 3, 2, 1],
            ],
            &device,
        );

        let targets = Tensor::<1, Int>::from_data(
            [2, 3],
            &device,
        );

        // End-to-end forward pass
        let logits = model.forward(tokens.clone(), 2);

        assert_eq!(logits.dims(), [2, 16]);

        let before = values(logits.clone());
        assert!(before.iter().all(|v| v.is_finite()));

        // Save initial workspace parameters
        let workspace_before =
            values(model.workspace.initialize(1));

        // Cross entropy
        let criterion = CrossEntropyLossConfig::new()
            .with_logits(true)
            .init(&device);

        let loss = criterion.forward(logits, targets.clone());
        let loss_value: f32 = loss.clone().into_scalar();

        assert!(loss_value.is_finite());
        assert!(loss_value >= 0.0);

        // Backward
        let grads = loss.backward();
        let grads = GradientsParams::from_grads(grads, &model);

        // Update the entire model
        let mut optimizer = SgdConfig::new().init();
        let model = optimizer.step(0.001, model, grads);

        // Verify that gradients reached the initial workspace
        let workspace_after =
            values(model.workspace.initialize(1));

        assert!(
            workspace_after.iter().all(|v| v.is_finite())
        );

        assert!(
            workspace_before.iter().zip(&workspace_after)
                .any(|(a, b)| a != b)
        );

        // Verify forward pass after parameter update
        let logits = model.forward(tokens, 2);
        let after = values(logits.clone());

        assert!(after.iter().all(|v| v.is_finite()));

        assert!(
            before.iter().zip(&after)
                .any(|(a, b)| (a - b).abs() > 1e-7)
        );

        let loss = criterion.forward(logits, targets);
        let updated_loss: f32 = loss.into_scalar();

        assert!(updated_loss.is_finite());
    }

    fn check_generalized_input(device: Device) {
        use InputSegment::{Ordered, UnorderedPairs};

        let config = FormaLMConfig::default();

        let model = FormaLM::new(&config, &device)
            .with_structured_input(&config, &device);

        let recall = Tensor::<2, Int>::from_data(
            [
                [0, 16, 80, 17, 81, 2, 16],
                [0, 17, 81, 16, 80, 2, 16],
            ],
            &device,
        );

        let layout = [
            Ordered(1),
            UnorderedPairs(2),
            Ordered(2),
        ];

        let output = model.forward_with_layout(
            recall,
            &layout,
            2,
        );

        assert_eq!(output.dims(), [2, 256]);

        let logits = values(output);

        assert!(logits.iter().all(|v| v.is_finite()));

        // Reordering complete pairs must not affect the output.
        for (a, b) in logits[..256].iter().zip(&logits[256..]) {
            assert!((a - b).abs() < 1e-4);
        }

        // The same model can process another input structure.
        let chase = Tensor::<2, Int>::from_data(
            [[1, 16, 17, 17, 18, 18, 16, 2, 16, 145]],
            &device,
        );

        let layout = [
            Ordered(1),
            UnorderedPairs(3),
            Ordered(3),
        ];

        let output = model.forward_with_layout(
            chase,
            &layout,
            2,
        );

        assert_eq!(output.dims(), [1, 256]);
        assert!(values(output).iter().all(|v| v.is_finite()));
    }

    #[test]
    fn generalized_input_cpu() {
        check_generalized_input(Device::flex());
    }

    #[test]
    fn generalized_input_cuda() {
        check_generalized_input(Device::cuda(0));
    }

    #[test]
    fn model_cpu() {
        check_model(Device::flex());
    }

    #[test]
    fn model_cuda() {
        check_model(Device::cuda(0));
    }
}
