pub mod multi_head;

pub use multi_head::MultiHeadAttention;

use burn::tensor::{Tensor, activation::softmax};

pub fn scaled_dot_product_attention(
    query: Tensor<4>,
    key: Tensor<4>,
    value: Tensor<4>,
) -> Tensor<4> {
    let [b, h, _, d_k] = query.dims();
    let [kb, kh, n_k, kd] = key.dims();
    let [vb, vh, n_v, _] = value.dims();

    assert_eq!((b, h), (kb, kh));
    assert_eq!((b, h), (vb, vh));
    assert_eq!(d_k, kd);
    assert_eq!(n_k, n_v);
    assert!(d_k > 0 && n_k > 0);

    let scale = (d_k as f32).sqrt().recip();

    let scores = query.matmul(key.swap_dims(2, 3)) * scale;
    let weights = softmax(scores, 3);

    weights.matmul(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Device;

    fn check_attention(device: &Device) {
        let q = Tensor::<2>::from_floats(
            [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]],
            device,
        )
            .reshape([1, 1, 3, 2]);

        let k = Tensor::<2>::from_floats(
            [[1.0, 0.0], [0.0, 1.0]],
            device,
        )
            .reshape([1, 1, 2, 2]);

        let v = Tensor::<2>::from_floats(
            [[10.0, 0.0], [0.0, 20.0]],
            device,
        )
            .reshape([1, 1, 2, 2]);

        let output = scaled_dot_product_attention(q, k, v);

        assert_eq!(output.dims(), [1, 1, 3, 2]);

        let expected: [f32; 6] = [
            6.6976155, 6.604769,
            3.3023845, 13.395231,
            5.0, 10.0,
        ];

        let data = output.to_data();
        let values = data.as_slice::<f32>().unwrap();

        for (&actual, expected) in values.iter().zip(expected) {
            assert!(
                (actual - expected).abs() < 1e-4,
                "Expected {expected}, got {actual}"
            );
        }
    }

    #[test]
    fn attention_cpu() {
        check_attention(&Device::flex());
    }

    #[test]
    fn attention_cuda() {
        check_attention(&Device::cuda(0));
    }
}
