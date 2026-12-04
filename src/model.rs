use burn::module::Module;
use burn::tensor::{Bool, Device, Int, Tensor};

use crate::decoder::OutputDecoder;
use crate::encoder::{InputEncoder, InputSegment, TokenEncoder};
use crate::reasoning::RecurrentReasoningCore;
use crate::structural_encoder::{IrBatch, StructuralEncoder};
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

/// How the token encoder interprets inputs without changing the reasoning core.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum TokenInput {
    #[default]
    Flat,
    LegacyRecall,
    LegacyChase,
    Layout,
}

/// Architectural choices that affect which parameters a checkpoint contains.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ModelOptions {
    pub token_input: TokenInput,
    pub tied_output: bool,
    pub structural_encoder: bool,
}

impl FormaLMConfig {
    pub fn init(&self, options: ModelOptions, device: &Device) -> FormaLM {
        // Keep the legacy initialization order, including the head dropped by tying.
        let model = FormaLM::new(self, device);
        let model = match options.token_input {
            TokenInput::Flat => model,
            TokenInput::LegacyRecall => model.with_structured_recall(self, device),
            TokenInput::LegacyChase => model.with_structured_chase(self, device),
            TokenInput::Layout => model.with_structured_input(self, device),
        };
        let model = if options.tied_output {
            model.with_tied_output()
        } else {
            model
        };
        if options.structural_encoder {
            model.with_structural_encoder(self, device)
        } else {
            model
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum ForwardMode {
    #[default]
    Baseline,
    Recurrent,
}

impl ForwardMode {
    /// Dispatches the legacy token paths. Recurrent token input requires a layout.
    pub fn forward(
        self,
        model: &FormaLM,
        tokens: Tensor<2, Int>,
        layout: Option<&[InputSegment]>,
        iterations: usize,
    ) -> Tensor<2> {
        match (self, layout) {
            (Self::Baseline, None) => model.forward(tokens, iterations),
            (Self::Baseline, Some(layout)) => model.forward_with_layout(tokens, layout, iterations),
            (Self::Recurrent, Some(layout)) => {
                model.forward_recurrent_with_layout(tokens, layout, iterations)
            }
            (Self::Recurrent, None) => panic!("Recurrent mode requires input layout"),
        }
    }
}

#[derive(Module, Debug)]
pub struct FormaLM {
    // Burnpack tensor paths include these field names.
    token_encoder: TokenEncoder,
    workspace: LatentWorkspace,
    input_encoder: InputEncoder,
    reasoning_core: RecurrentReasoningCore,
    output_decoder: OutputDecoder,
    structural_encoder: Option<StructuralEncoder>,
}

impl FormaLM {
    pub fn new(config: &FormaLMConfig, device: &Device) -> Self {
        let d = config.hidden_dim;
        let h = config.num_heads;

        Self {
            token_encoder: TokenEncoder::new(config.vocab_size, config.max_seq_len, d, device),
            workspace: LatentWorkspace::new(config.num_slots, d, device),
            input_encoder: InputEncoder::new(d, h, device),
            reasoning_core: RecurrentReasoningCore::new(d, h, config.intermediate_dim, device),
            output_decoder: OutputDecoder::new(d, h, config.vocab_size, device),
            structural_encoder: None,
        }
    }

    pub fn with_structured_recall(mut self, config: &FormaLMConfig, device: &Device) -> Self {
        self.token_encoder = self
            .token_encoder
            .with_structured_recall(config.hidden_dim, device);

        self
    }

    pub fn with_structured_chase(mut self, config: &FormaLMConfig, device: &Device) -> Self {
        self.token_encoder = self
            .token_encoder
            .with_structured_pairs(config.hidden_dim, 3, device);

        self
    }

    pub fn with_structured_input(mut self, config: &FormaLMConfig, device: &Device) -> Self {
        self.token_encoder = self
            .token_encoder
            .with_pair_projection(config.hidden_dim, device);

        self
    }

    pub fn with_structural_encoder(mut self, config: &FormaLMConfig, device: &Device) -> Self {
        self.structural_encoder = Some(StructuralEncoder::new(
            config.hidden_dim,
            config.max_seq_len,
            device,
        ));

        self
    }

    pub fn encode_with_layout(&self, tokens: Tensor<2, Int>, layout: &[InputSegment]) -> Tensor<3> {
        let input = self.token_encoder.forward_with_layout(tokens, layout);

        self.read_input(input, None)
    }

    pub fn forward_with_layout(
        &self,
        tokens: Tensor<2, Int>,
        layout: &[InputSegment],
        iterations: usize,
    ) -> Tensor<2> {
        let state = self.encode_with_layout(tokens, layout);
        self.decode(self.reason(state, iterations))
    }

    pub fn forward_recurrent_with_layout(
        &self,
        tokens: Tensor<2, Int>,
        layout: &[InputSegment],
        iterations: usize,
    ) -> Tensor<2> {
        let input = self.token_encoder.forward_with_layout(tokens, layout);

        self.forward_encoded_recurrent(input, iterations, None)
    }

    pub fn forward_ir(
        &self,
        batch: &IrBatch,
        structural_rounds: usize,
        iterations: usize,
    ) -> Tensor<2> {
        self.forward_ir_with_mode(
            batch,
            structural_rounds,
            iterations,
            ForwardMode::Recurrent,
        )
    }

    pub fn forward_ir_with_mode(
        &self,
        batch: &IrBatch,
        structural_rounds: usize,
        iterations: usize,
        mode: ForwardMode,
    ) -> Tensor<2> {
        let encoder = self.structural_encoder
            .as_ref()
            .expect("Structural encoder is not initialized");

        let embedding = self.token_encoder.token_embedding();
        let device = embedding.weight.val().device();

        let (input, mask) = encoder.forward_with_padding(
            batch,
            embedding,
            structural_rounds,
            &device,
        );

        match mode {
            ForwardMode::Baseline => {
                let state = self.read_input(
                    input,
                    mask.as_ref(),
                );

                self.decode(self.reason(state, iterations))
            }

            ForwardMode::Recurrent => {
                self.forward_encoded_recurrent(
                    input,
                    iterations,
                    mask.as_ref(),
                )
            }
        }
    }

    pub fn encode(&self, tokens: Tensor<2, Int>) -> Tensor<3> {
        let input = self.token_encoder.forward(tokens);
        self.read_input(input, None)
    }

    pub fn reason(&self, state: Tensor<3>, iterations: usize) -> Tensor<3> {
        self.reasoning_core.forward(state, iterations)
    }

    pub fn decode(&self, state: Tensor<3>) -> Tensor<2> {
        if self.output_decoder.is_tied() {
            let embedding = self.token_encoder.token_embedding().weight.val();

            self.output_decoder.forward_tied(state, embedding)
        } else {
            self.output_decoder.forward(state)
        }
    }

    pub fn forward(&self, tokens: Tensor<2, Int>, iterations: usize) -> Tensor<2> {
        let state = self.encode(tokens);
        self.decode(self.reason(state, iterations))
    }

    pub fn with_tied_output(mut self) -> Self {
        self.output_decoder = self.output_decoder.with_tied_output();

        self
    }

    fn read_input(&self, input: Tensor<3>, padding_mask: Option<&Tensor<2, Bool>>) -> Tensor<3> {
        let [batch, _, _] = input.dims();
        let state = self.workspace.initialize(batch);
        self.input_encoder
            .forward_with_mask(input, state, padding_mask)
    }

    fn forward_encoded_recurrent(
        &self,
        input: Tensor<3>,
        iterations: usize,
        padding_mask: Option<&Tensor<2, Bool>>,
    ) -> Tensor<2> {
        // K=0 still reads the input once; for K>0 each core step follows a read.
        let mut state = self.workspace.initialize(input.dims()[0]);
        for _ in 0..iterations.saturating_sub(1) {
            state = self
                .input_encoder
                .forward_with_mask(input.clone(), state, padding_mask);
            state = self.reasoning_core.step(state);
        }
        state = self
            .input_encoder
            .forward_with_mask(input, state, padding_mask);
        self.decode(self.reason(state, iterations.min(1)))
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

        let tokens = Tensor::<2, Int>::from_data([[1, 2, 3, 4], [4, 3, 2, 1]], &device);

        let targets = Tensor::<1, Int>::from_data([2, 3], &device);

        // End-to-end forward pass
        let logits = model.forward(tokens.clone(), 2);

        assert_eq!(logits.dims(), [2, 16]);

        let before = values(logits.clone());
        assert!(before.iter().all(|v| v.is_finite()));

        // Save initial workspace parameters
        let workspace_before = values(model.workspace.initialize(1));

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
        let workspace_after = values(model.workspace.initialize(1));

        assert!(workspace_after.iter().all(|v| v.is_finite()));

        assert!(
            workspace_before
                .iter()
                .zip(&workspace_after)
                .any(|(a, b)| a != b)
        );

        // Verify forward pass after parameter update
        let logits = model.forward(tokens, 2);
        let after = values(logits.clone());

        assert!(after.iter().all(|v| v.is_finite()));

        assert!(before.iter().zip(&after).any(|(a, b)| (a - b).abs() > 1e-7));

        let loss = criterion.forward(logits, targets);
        let updated_loss: f32 = loss.into_scalar();

        assert!(updated_loss.is_finite());
    }

    fn check_generalized_input(device: Device) {
        use InputSegment::{Ordered, UnorderedPairs};

        let config = FormaLMConfig::default();

        let model = FormaLM::new(&config, &device).with_structured_input(&config, &device);

        let recall = Tensor::<2, Int>::from_data(
            [[0, 16, 80, 17, 81, 2, 16], [0, 17, 81, 16, 80, 2, 16]],
            &device,
        );

        let layout = [Ordered(1), UnorderedPairs(2), Ordered(2)];

        let output = model.forward_with_layout(recall, &layout, 2);

        assert_eq!(output.dims(), [2, 256]);

        let logits = values(output);

        assert!(logits.iter().all(|v| v.is_finite()));

        // Reordering complete pairs must not affect the output.
        for (a, b) in logits[..256].iter().zip(&logits[256..]) {
            assert!((a - b).abs() < 1e-4);
        }

        // The same model can process another input structure.
        let chase = Tensor::<2, Int>::from_data([[1, 16, 17, 17, 18, 18, 16, 2, 16, 145]], &device);

        let layout = [Ordered(1), UnorderedPairs(3), Ordered(3)];

        let output = model.forward_with_layout(chase, &layout, 2);

        assert_eq!(output.dims(), [1, 256]);
        assert!(values(output).iter().all(|v| v.is_finite()));
    }

    fn check_recurrent_input(device: Device) {
        use InputSegment::{Ordered, UnorderedPairs};

        let config = FormaLMConfig::default();

        let model = FormaLM::new(&config, &device).with_structured_input(&config, &device);

        let tokens = Tensor::<2, Int>::from_data(
            [[0, 16, 80, 17, 81, 2, 16], [0, 17, 81, 16, 80, 2, 16]],
            &device,
        );

        let layout = [Ordered(1), UnorderedPairs(2), Ordered(2)];

        // K=0,1: must match the baseline.
        for iterations in [0, 1] {
            let baseline = values(model.forward_with_layout(tokens.clone(), &layout, iterations));

            let recurrent =
                values(model.forward_recurrent_with_layout(tokens.clone(), &layout, iterations));

            for (a, b) in baseline.iter().zip(&recurrent) {
                assert!((a - b).abs() < 1e-4, "Baseline mismatch at K={iterations}",);
            }
        }

        // K=2: recurrent access must affect the output.
        let baseline = values(model.forward_with_layout(tokens.clone(), &layout, 2));

        let recurrent = model.forward_recurrent_with_layout(tokens, &layout, 2);

        assert_eq!(recurrent.dims(), [2, config.vocab_size]);

        let recurrent = values(recurrent);

        assert!(recurrent.iter().all(|v| v.is_finite()));

        assert!(
            baseline
                .iter()
                .zip(&recurrent)
                .any(|(a, b)| (a - b).abs() > 1e-5)
        );

        // Pair order invariance.
        let vocab = config.vocab_size;

        for (a, b) in recurrent[..vocab].iter().zip(&recurrent[vocab..]) {
            assert!((a - b).abs() < 1e-4);
        }
    }

    fn check_recurrent_input_gradient(device: Device) {
        use burn::tensor::Distribution;

        let device = device.autodiff();
        let config = FormaLMConfig::default();

        let model = FormaLM::new(&config, &device);

        let input = Tensor::<3>::random([1, 8, config.hidden_dim], Distribution::Default, &device)
            .require_grad();

        let actual = values(model.forward_encoded_recurrent(input.clone(), 2, None));
        // Hold the first read constant so this gradient can only come from re-reading.
        let first_read = model.read_input(input.clone().detach(), None);
        let state = model.reason(first_read, 1);
        let state = model.input_encoder.forward(input.clone(), state);
        let logits = model.decode(model.reason(state, 1));
        for (actual, expected) in actual.iter().zip(values(logits.clone())) {
            assert!((actual - expected).abs() < 1e-4);
        }
        let loss = logits.square().mean();

        let grads = loss.backward();

        let grad = input
            .grad(&grads)
            .expect("Missing recurrent input gradient");

        let grad = values(grad);

        assert!(grad.iter().all(|v| v.is_finite()));
        assert!(grad.iter().any(|v| *v != 0.0));
    }

    fn check_tied_output(device: Device) {
        use InputSegment::Ordered;

        let config = FormaLMConfig::default();

        let untied = FormaLM::new(&config, &device).with_structured_input(&config, &device);

        let tied = FormaLM::new(&config, &device)
            .with_structured_input(&config, &device)
            .with_tied_output();

        assert_eq!(
            untied.num_params() - tied.num_params(),
            config.vocab_size * config.hidden_dim,
        );

        let tokens = Tensor::<2, Int>::from_data([[3, 5, 4, 8], [3, 5, 5, 8]], &device);

        let layout = [Ordered(4)];

        let output = tied.forward_with_layout(tokens.clone(), &layout, 2);

        assert_eq!(output.dims(), [2, config.vocab_size],);

        assert!(values(output).iter().all(|v| v.is_finite()));

        let output = tied.forward_recurrent_with_layout(tokens, &layout, 2);

        assert_eq!(output.dims(), [2, config.vocab_size],);

        assert!(values(output).iter().all(|v| v.is_finite()));
    }

    fn check_tied_output_gradient(device: Device) {
        use burn::tensor::Distribution;

        let device = device.autodiff();

        let config = FormaLMConfig::default();

        let model = FormaLM::new(&config, &device).with_tied_output();

        let embedding = model.token_encoder.token_embedding();

        // 1. Input-side gradient.
        let tokens = Tensor::<2, Int>::from_data([[3, 5, 4, 8]], &device);

        let encoded = model.token_encoder.forward(tokens);

        let grads = encoded.square().mean().backward();

        let grad = embedding
            .weight
            .grad(&grads)
            .expect("Missing input embedding gradient");

        let grad = values(grad);

        assert!(grad.iter().all(|v| v.is_finite()));
        assert!(grad.iter().any(|v| *v != 0.0));

        // 2. Output-side gradient.
        // The state is independent of the input embedding.
        let state = Tensor::<3>::random(
            [1, config.num_slots, config.hidden_dim],
            Distribution::Default,
            &device,
        );

        let logits = model.decode(state);

        let grads = logits.square().mean().backward();

        let grad = embedding
            .weight
            .grad(&grads)
            .expect("Missing output embedding gradient");

        assert_eq!(grad.dims(), [config.vocab_size, config.hidden_dim],);

        let grad = values(grad);

        assert!(grad.iter().all(|v| v.is_finite()));
        assert!(grad.iter().any(|v| *v != 0.0));
    }

    fn test_ir_graph(reverse: bool) -> crate::ir::IrGraph {
        use crate::ir::{IrBuilder, Node, TokenId};

        let mut builder = IrBuilder::new();

        let (a, b) = if reverse {
            let b = builder.push(Node::Atom(TokenId(5)));

            let a = builder.push(Node::Atom(TokenId(4)));

            (a, b)
        } else {
            let a = builder.push(Node::Atom(TokenId(4)));

            let b = builder.push(Node::Atom(TokenId(5)));

            (a, b)
        };

        let operator = builder.push(Node::Atom(TokenId(6)));

        let root = builder.push(Node::Apply {
            operator,
            arguments: vec![a, b],
        });

        builder.finish(root).unwrap()
    }

    fn check_ir_model(device: Device) {
        use burn::nn::EmbeddingConfig;

        let device = device.autodiff();

        let config = FormaLMConfig {
            vocab_size: 256,
            max_seq_len: 32,
            hidden_dim: 16,
            num_slots: 4,
            num_heads: 2,
            intermediate_dim: 32,
        };

        let graphs = [test_ir_graph(false), test_ir_graph(true)];

        let batch = IrBatch::from_graphs(&graphs);

        for tied in [false, true] {
            let mut model =
                FormaLM::new(&config, &device).with_structural_encoder(&config, &device);

            if tied {
                model = model.with_tied_output();
            }

            // 1. End-to-end forward pass.
            let logits = model.forward_ir(&batch, 2, 2);

            assert_eq!(logits.dims(), [2, config.vocab_size],);

            let encoded = values(logits.clone());

            assert!(encoded.iter().all(|v| v.is_finite()));

            // 2. Arena permutation invariance.
            let vocab = config.vocab_size;

            for (a, b) in encoded[..vocab].iter().zip(&encoded[vocab..]) {
                assert!((a - b).abs() < 1e-4, "IR permutation mismatch: {a} != {b}",);
            }

            // 3. Prepare an independent embedding.
            let fixed_embedding =
                EmbeddingConfig::new(config.vocab_size, config.hidden_dim).init(&device);

            let structural_before = values(model.structural_encoder.as_ref().unwrap().forward(
                &batch,
                &fixed_embedding,
                2,
                &device,
            ));

            // 4. Cross entropy loss.
            let targets = Tensor::<1, Int>::from_data([4, 4], &device);

            let criterion = CrossEntropyLossConfig::new()
                .with_logits(true)
                .init(&device);

            let loss = criterion.forward(logits, targets);

            let loss_value: f32 = loss.clone().into_scalar();

            assert!(loss_value.is_finite());

            // 5. Backward pass.
            let grads = loss.backward();

            let grad = model
                .token_encoder
                .token_embedding()
                .weight
                .grad(&grads)
                .expect("Missing token embedding gradient");

            let grad = values(grad);

            assert!(grad.iter().all(|v| v.is_finite()));
            assert!(grad.iter().any(|v| *v != 0.0));

            // 6. Optimizer step.
            let grads = GradientsParams::from_grads(grads, &model);

            let mut optimizer = SgdConfig::new().init();

            let model = optimizer.step(0.001, model, grads);

            // 7. Verify structural parameter updates.
            let structural_after = values(model.structural_encoder.as_ref().unwrap().forward(
                &batch,
                &fixed_embedding,
                2,
                &device,
            ));

            assert!(structural_after.iter().all(|v| v.is_finite()));

            assert!(
                structural_before
                    .iter()
                    .zip(&structural_after)
                    .any(|(a, b)| (a - b).abs() > 1e-7),
                "Structural encoder was not updated",
            );
        }
    }

    fn check_variable_ir_batch(device: Device) {
        use crate::ir::{IrBuilder, Node, TokenId};

        let device = device.autodiff();

        let config = FormaLMConfig {
            vocab_size: 256,
            max_seq_len: 32,
            hidden_dim: 16,
            num_slots: 4,
            num_heads: 2,
            intermediate_dim: 32,
        };

        let model = FormaLM::new(&config, &device)
            .with_structural_encoder(&config, &device)
            .with_tied_output();

        // Graph 1: Apply with two arguments.
        let long = test_ir_graph(false);

        // Graph 2: Single atom.
        let mut builder = IrBuilder::new();

        let root = builder.push(Node::Atom(TokenId(5)));

        let short = builder.finish(root).unwrap();

        // Graph 3: Empty sequence.
        let mut builder = IrBuilder::new();

        let root = builder.push(Node::Sequence(vec![]));

        let empty = builder.finish(root).unwrap();

        let graphs = [long, short, empty];

        let mixed = IrBatch::from_graphs(&graphs);

        assert_eq!(mixed.batch_size(), 3);
        assert_eq!(mixed.nodes_per_graph(), 7);
        assert_eq!(mixed.lengths(), &[7, 2, 1]);

        let mask = mixed.padding_mask(&device).unwrap();

        assert_eq!(mask.dims(), [3, 7]);

        // Verify isolation at different reasoning depths.
        for iterations in [0, 1, 2, 4] {
            let logits = model.forward_ir(&mixed, 2, iterations);

            assert_eq!(logits.dims(), [3, config.vocab_size],);

            let batched = values(logits);

            for (index, graph) in graphs.iter().enumerate() {
                let single = IrBatch::from_graphs(std::slice::from_ref(graph));

                assert!(single.padding_mask(&device).is_none());

                let output = model.forward_ir(&single, 2, iterations);

                let output = values(output);

                let start = index * config.vocab_size;
                let end = start + config.vocab_size;

                for (a, b) in batched[start..end].iter().zip(&output) {
                    assert!(
                        (a - b).abs() < 1e-4,
                        "Batch isolation failed at K={iterations}: {a} != {b}",
                    );
                }
            }
        }

        // Verify backward pass through padding and masks.
        let logits = model.forward_ir(&mixed, 2, 2);

        let grads = logits.square().mean().backward();

        let grad = model
            .token_encoder
            .token_embedding()
            .weight
            .grad(&grads)
            .expect("Missing embedding gradient");

        let grad = values(grad);

        assert!(grad.iter().all(|v| v.is_finite()));
        assert!(grad.iter().any(|v| *v != 0.0));
    }

    #[test]
    fn variable_ir_batch_cpu() {
        check_variable_ir_batch(Device::flex());
    }

    #[test]
    fn variable_ir_batch_cuda() {
        check_variable_ir_batch(Device::cuda(0));
    }

    #[test]
    fn ir_model_cpu() {
        check_ir_model(Device::flex());
    }

    #[test]
    fn ir_model_cuda() {
        check_ir_model(Device::cuda(0));
    }

    #[test]
    fn tied_output_cpu() {
        check_tied_output(Device::flex());
    }

    #[test]
    fn tied_output_cuda() {
        check_tied_output(Device::cuda(0));
    }

    #[test]
    fn tied_output_gradient_cpu() {
        check_tied_output_gradient(Device::flex());
    }

    #[test]
    fn tied_output_gradient_cuda() {
        check_tied_output_gradient(Device::cuda(0));
    }

    #[test]
    fn recurrent_input_cpu() {
        check_recurrent_input(Device::flex());
    }

    #[test]
    fn recurrent_input_cuda() {
        check_recurrent_input(Device::cuda(0));
    }

    #[test]
    fn recurrent_input_gradient_cpu() {
        check_recurrent_input_gradient(Device::flex());
    }

    #[test]
    fn recurrent_input_gradient_cuda() {
        check_recurrent_input_gradient(Device::cuda(0));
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
