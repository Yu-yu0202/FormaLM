use burn::module::Module;
use burn::nn::{RmsNorm, RmsNormConfig};
use burn::tensor::{Device, Tensor};

use crate::attention::MultiHeadAttention;
use crate::ffn::SwiGluFfn;

#[derive(Module, Debug)]
pub struct ReasoningBlock {
    attention_norm: RmsNorm,
    attention: MultiHeadAttention,
    ffn_norm: RmsNorm,
    ffn: SwiGluFfn,
}

impl ReasoningBlock {
    pub fn new(
        hidden_dim: usize,
        num_heads: usize,
        intermediate_dim: usize,
        device: &Device,
    ) -> Self {
        let norm = RmsNormConfig::new(hidden_dim)
            .with_epsilon(1e-5);

        Self {
            attention_norm: norm.init(device),
            attention: MultiHeadAttention::new(
                hidden_dim,
                num_heads,
                device,
            ),
            ffn_norm: norm.init(device),
            ffn: SwiGluFfn::new(
                hidden_dim,
                intermediate_dim,
                device,
            ),
        }
    }

    pub fn forward(&self, state: Tensor<3>) -> Tensor<3> {
        let normalized = self.attention_norm.forward(state.clone());
        let attended = self.attention.self_attention(normalized);

        let state = state + attended;

        let normalized = self.ffn_norm.forward(state.clone());
        let transformed = self.ffn.forward(normalized);

        state + transformed
    }
}

#[derive(Module, Debug)]
pub struct RecurrentReasoningCore {
    first: ReasoningBlock,
    second: ReasoningBlock,
}

impl RecurrentReasoningCore {
    pub fn new(
        hidden_dim: usize,
        num_heads: usize,
        intermediate_dim: usize,
        device: &Device,
    ) -> Self {
        Self {
            first: ReasoningBlock::new(
                hidden_dim,
                num_heads,
                intermediate_dim,
                device,
            ),
            second: ReasoningBlock::new(
                hidden_dim,
                num_heads,
                intermediate_dim,
                device,
            ),
        }
    }

    pub fn step(&self, state: Tensor<3>) -> Tensor<3> {
        let state = self.first.forward(state);
        self.second.forward(state)
    }

    pub fn forward(
        &self,
        mut state: Tensor<3>,
        iterations: usize,
    ) -> Tensor<3> {
        for _ in 0..iterations {
            state = self.step(state);
        }

        state
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::optim::{GradientsParams, SgdConfig};
    use burn::tensor::Int;

    use crate::encoder::{InputEncoder, TokenEncoder};
    use crate::workspace::LatentWorkspace;

    fn values<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
        let data = tensor.to_data();
        data.as_slice::<f32>().unwrap().to_vec()
    }

    fn assert_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());

        for (&a, &b) in actual.iter().zip(expected) {
            assert!(
                (a - b).abs() < 1e-4 * b.abs().max(1.0),
                "Expected {b}, got {a}"
            );
        }
    }

    fn assert_valid_gradient<const D: usize>(grad: Tensor<D>) {
        let grad = values(grad);

        assert!(grad.iter().all(|v| v.is_finite()));
        assert!(grad.iter().any(|v| *v != 0.0));
    }

    fn check_reasoning_core(device: Device) {
        let device = device.autodiff();

        let workspace = LatentWorkspace::new(4, 8, &device);
        let core = RecurrentReasoningCore::new(8, 2, 16, &device);

        let state = workspace.initialize(2);

        // Zero iteration
        let zero = core.forward(state.clone(), 0);

        assert_eq!(zero.dims(), [2, 4, 8]);
        assert_eq!(values(zero), values(state.clone()));

        // Single iteration
        let once = core.step(state.clone());

        assert_eq!(once.dims(), [2, 4, 8]);

        let initial_values = values(state.clone());
        let once_values = values(once.clone());

        assert!(once_values.iter().all(|v| v.is_finite()));

        assert!(
            initial_values.iter().zip(&once_values)
                .any(|(a, b)| (a - b).abs() > 1e-5)
        );

        // Multiple iterations
        let twice = core.forward(state.clone(), 2);
        let sequential = core.step(once);

        assert_eq!(twice.dims(), [2, 4, 8]);

        let twice_values = values(twice);

        assert!(twice_values.iter().all(|v| v.is_finite()));

        assert_close(&twice_values, &values(sequential));

        assert!(
            once_values.iter().zip(&twice_values)
                .any(|(a, b)| (a - b).abs() > 1e-5)
        );

        // Encoder integration
        let token_encoder = TokenEncoder::new(16, 8, 8, &device);
        let input_encoder = InputEncoder::new(8, 2, &device);

        let tokens = Tensor::<2, Int>::from_data(
            [
                [1, 2, 3],
                [4, 5, 6],
            ],
            &device,
        );

        let input = token_encoder.forward(tokens);

        let encoded = input_encoder.forward(
            input,
            workspace.initialize(2),
        );

        let output = core.forward(encoded, 4);

        assert_eq!(output.dims(), [2, 4, 8]);
        assert!(values(output.clone()).iter().all(|v| v.is_finite()));

        // Backward through recurrent iterations
        let loss = output.square().mean();
        let grads = loss.backward();

        for block in [&core.first, &core.second] {
            assert_valid_gradient(
                block.attention_norm.gamma.grad(&grads).unwrap(),
            );

            assert_valid_gradient(
                block.ffn_norm.gamma.grad(&grads).unwrap(),
            );
        }

        // Verify that gradients reach the initial workspace.
        let before = values(workspace.initialize(1));

        let grads = GradientsParams::from_grads(grads, &workspace);

        let mut optimizer = SgdConfig::new().init();
        let workspace = optimizer.step(0.01, workspace, grads);

        let after = values(workspace.initialize(1));

        assert!(after.iter().all(|v| v.is_finite()));

        assert!(
            before.iter().zip(&after)
                .any(|(a, b)| (a - b).abs() > 1e-7)
        );
    }

    #[test]
    fn reasoning_core_cpu() {
        check_reasoning_core(Device::flex());
    }

    #[test]
    fn reasoning_core_cuda() {
        check_reasoning_core(Device::cuda(0));
    }
}
