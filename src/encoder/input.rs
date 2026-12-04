use burn::module::Module;
use burn::nn::{RmsNorm, RmsNormConfig};
use burn::tensor::{Bool, Device, Tensor};

use crate::attention::MultiHeadAttention;

/// Cross-attention from workspace slots to already encoded input features.
#[derive(Module, Debug)]
pub struct InputEncoder {
    pub(super) query_norm: RmsNorm,
    pub(super) input_norm: RmsNorm,
    attention: MultiHeadAttention,
}

impl InputEncoder {
    pub fn new(hidden_dim: usize, num_heads: usize, device: &Device) -> Self {
        Self {
            query_norm: RmsNormConfig::new(hidden_dim)
                .with_epsilon(1e-5)
                .init(device),
            input_norm: RmsNormConfig::new(hidden_dim)
                .with_epsilon(1e-5)
                .init(device),
            attention: MultiHeadAttention::new(hidden_dim, num_heads, device),
        }
    }

    pub fn forward(&self, input: Tensor<3>, state: Tensor<3>) -> Tensor<3> {
        self.forward_with_mask(input, state, None)
    }

    pub fn forward_with_mask(
        &self,
        input: Tensor<3>,
        state: Tensor<3>,
        padding_mask: Option<&Tensor<2, Bool>>,
    ) -> Tensor<3> {
        let [batch, seq_len, hidden] = input.dims();
        let [state_batch, slots, state_hidden] = state.dims();

        assert_eq!(batch, state_batch);
        assert_eq!(hidden, state_hidden);
        assert!(seq_len > 0 && slots > 0);

        let query = self.query_norm.forward(state.clone());
        let kv = self.input_norm.forward(input);
        let update = self
            .attention
            .forward_with_mask(query, kv.clone(), kv, padding_mask);

        state + update
    }
}
