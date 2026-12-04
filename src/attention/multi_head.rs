use burn::module::Module;
use burn::nn::{Linear, LinearConfig};
use burn::tensor::{Bool, Device, Tensor};

use super::scaled_dot_product_attention_masked;

#[derive(Module, Debug)]
pub struct MultiHeadAttention {
    query: Linear,
    key: Linear,
    value: Linear,
    output: Linear,
    num_heads: usize,
    head_dim: usize,
}

impl MultiHeadAttention {
    pub fn new(hidden_dim: usize, num_heads: usize, device: &Device) -> Self {
        assert!(hidden_dim > 0 && num_heads > 0);
        assert_eq!(hidden_dim % num_heads, 0);

        let projection = LinearConfig::new(hidden_dim, hidden_dim).with_bias(false);

        Self {
            query: projection.init(device),
            key: projection.init(device),
            value: projection.init(device),
            output: projection.init(device),
            num_heads,
            head_dim: hidden_dim / num_heads,
        }
    }

    fn split_heads(&self, tensor: Tensor<3>) -> Tensor<4> {
        let [batch, seq_len, _] = tensor.dims();

        tensor
            .reshape([batch, seq_len, self.num_heads, self.head_dim])
            .swap_dims(1, 2)
    }

    fn merge_heads(&self, tensor: Tensor<4>) -> Tensor<3> {
        let [batch, heads, seq_len, head_dim] = tensor.dims();

        tensor
            .swap_dims(1, 2)
            .reshape([batch, seq_len, heads * head_dim])
    }

    pub fn forward(&self, query: Tensor<3>, key: Tensor<3>, value: Tensor<3>) -> Tensor<3> {
        self.forward_with_mask(query, key, value, None)
    }

    pub fn forward_with_mask(
        &self,
        query: Tensor<3>,
        key: Tensor<3>,
        value: Tensor<3>,
        padding_mask: Option<&Tensor<2, Bool>>,
    ) -> Tensor<3> {
        let q = self.split_heads(self.query.forward(query));

        let k = self.split_heads(self.key.forward(key));

        let v = self.split_heads(self.value.forward(value));

        let attended = scaled_dot_product_attention_masked(q, k, v, padding_mask);

        self.output.forward(self.merge_heads(attended))
    }

    pub fn self_attention(&self, input: Tensor<3>) -> Tensor<3> {
        self.forward(input.clone(), input.clone(), input)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_multi_head_attention(device: Device) {
        let device = device.autodiff();
        let model = MultiHeadAttention::new(4, 2, &device);

        let q = Tensor::<2>::from_floats(
            [
                [1.0, 2.0, 3.0, 4.0],
                [2.0, 1.0, 4.0, 3.0],
                [3.0, 4.0, 1.0, 2.0],
            ],
            &device,
        )
        .reshape([1, 3, 4]);

        let kv = Tensor::<2>::from_floats([[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]], &device)
            .reshape([1, 2, 4]);

        // Self-Attention
        let output = model.self_attention(q.clone());
        assert_eq!(output.dims(), [1, 3, 4]);

        // Cross-Attention
        let output = model.forward(q, kv.clone(), kv);
        assert_eq!(output.dims(), [1, 3, 4]);

        // Backward
        let loss = output.square().mean();
        let grads = loss.backward();

        for projection in [&model.query, &model.key, &model.value, &model.output] {
            let grad = projection
                .weight
                .grad(&grads)
                .expect("Missing weight gradient");

            assert_eq!(grad.dims(), [4, 4]);

            let data = grad.to_data();
            let values = data.as_slice::<f32>().unwrap();

            assert!(values.iter().all(|v| v.is_finite()));
            assert!(values.iter().any(|v| *v != 0.0));
        }
    }

    #[test]
    fn multi_head_attention_cpu() {
        check_multi_head_attention(Device::flex());
    }

    #[test]
    fn multi_head_attention_cuda() {
        check_multi_head_attention(Device::cuda(0));
    }
}
