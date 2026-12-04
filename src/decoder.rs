use burn::module::Module;
use burn::nn::{Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::tensor::{Device, Tensor};

use crate::attention::MultiHeadAttention;
use crate::workspace::LatentWorkspace;

#[derive(Module, Debug)]
pub struct OutputDecoder {
    readout: LatentWorkspace,
    query_norm: RmsNorm,
    state_norm: RmsNorm,
    attention: MultiHeadAttention,
    output_norm: RmsNorm,
    head: Option<Linear>,
}

impl OutputDecoder {
    pub fn new(hidden_dim: usize, num_heads: usize, vocab_size: usize, device: &Device) -> Self {
        assert!(vocab_size > 0);

        let norm = RmsNormConfig::new(hidden_dim).with_epsilon(1e-5);

        Self {
            readout: LatentWorkspace::new(1, hidden_dim, device),
            query_norm: norm.init(device),
            state_norm: norm.init(device),
            attention: MultiHeadAttention::new(hidden_dim, num_heads, device),
            output_norm: norm.init(device),
            head: Some(
                LinearConfig::new(hidden_dim, vocab_size)
                    .with_bias(false)
                    .init(device),
            ),
        }
    }

    fn readout_features(&self, state: Tensor<3>) -> Tensor<2> {
        let [batch, slots, hidden] = state.dims();

        assert!(batch > 0 && slots > 0);

        let query = self.readout.initialize(batch);
        let query = self.query_norm.forward(query);

        let kv = self.state_norm.forward(state);

        let output = self.attention.forward(query, kv.clone(), kv);

        let output = self.output_norm.forward(output);

        output.reshape([batch, hidden])
    }

    pub fn forward(&self, state: Tensor<3>) -> Tensor<2> {
        let output = self.readout_features(state);

        self.head
            .as_ref()
            .expect("Independent output head is not initialized")
            .forward(output)
    }

    pub(crate) fn forward_tied(&self, state: Tensor<3>, embedding: Tensor<2>) -> Tensor<2> {
        assert!(self.is_tied());

        let output = self.readout_features(state);

        output.matmul(embedding.transpose())
    }

    pub(crate) fn with_tied_output(mut self) -> Self {
        self.head = None;
        self
    }

    pub(crate) fn is_tied(&self) -> bool {
        self.head.is_none()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Distribution;

    fn assert_valid_gradient<const D: usize>(grad: Tensor<D>) {
        let data = grad.to_data();
        let values = data.as_slice::<f32>().unwrap();

        assert!(values.iter().all(|v| v.is_finite()));
        assert!(values.iter().any(|v| *v != 0.0));
    }

    fn check_decoder(device: Device) {
        let device = device.autodiff();
        let decoder = OutputDecoder::new(8, 2, 16, &device);

        let state = Tensor::<3>::random([2, 4, 8], Distribution::Default, &device).require_grad();

        let logits = decoder.forward(state.clone());

        assert_eq!(logits.dims(), [2, 16]);

        let data = logits.to_data();
        let values = data.as_slice::<f32>().unwrap();

        assert!(values.iter().all(|v| v.is_finite()));

        let grads = logits.square().mean().backward();

        assert_valid_gradient(decoder.head.as_ref().unwrap().weight.grad(&grads).unwrap());

        assert_valid_gradient(decoder.query_norm.gamma.grad(&grads).unwrap());

        assert_valid_gradient(state.grad(&grads).unwrap());
    }

    #[test]
    fn decoder_cpu() {
        check_decoder(Device::flex());
    }

    #[test]
    fn decoder_cuda() {
        check_decoder(Device::cuda(0));
    }
}
