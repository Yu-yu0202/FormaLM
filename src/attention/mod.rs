pub mod multi_head;

pub use multi_head::MultiHeadAttention;

use burn::tensor::{Bool, Tensor, activation::softmax};

pub fn scaled_dot_product_attention(
    query: Tensor<4>,
    key: Tensor<4>,
    value: Tensor<4>,
) -> Tensor<4> {
    scaled_dot_product_attention_masked(query, key, value, None)
}

/// `padding_mask` has shape `[batch, key_length]`; `true` excludes a key.
/// Each batch item must have at least one unmasked key.
pub fn scaled_dot_product_attention_masked(
    query: Tensor<4>,
    key: Tensor<4>,
    value: Tensor<4>,
    padding_mask: Option<&Tensor<2, Bool>>,
) -> Tensor<4> {
    let [b, h, n_q, d_k] = query.dims();
    let [kb, kh, n_k, kd] = key.dims();
    let [vb, vh, n_v, _] = value.dims();

    assert_eq!((b, h), (kb, kh));
    assert_eq!((b, h), (vb, vh));
    assert_eq!(d_k, kd);
    assert_eq!(n_k, n_v);
    assert!(d_k > 0 && n_k > 0);

    let scale = (d_k as f32).sqrt().recip();

    let mut scores = query.matmul(key.swap_dims(2, 3)) * scale;

    if let Some(mask) = padding_mask {
        assert_eq!(mask.dims(), [b, n_k]);

        let mask = mask
            .clone()
            .reshape([b, 1, 1, n_k])
            .expand([b, h, n_q, n_k]);

        scores = scores.mask_fill(mask, f32::NEG_INFINITY);
    }

    let weights = softmax(scores, 3);

    weights.matmul(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Device;

    fn check_attention(device: &Device) {
        let q = Tensor::<2>::from_floats([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], device)
            .reshape([1, 1, 3, 2]);

        let k = Tensor::<2>::from_floats([[1.0, 0.0], [0.0, 1.0]], device).reshape([1, 1, 2, 2]);

        let v = Tensor::<2>::from_floats([[10.0, 0.0], [0.0, 20.0]], device).reshape([1, 1, 2, 2]);

        let output = scaled_dot_product_attention(q, k, v);

        assert_eq!(output.dims(), [1, 1, 3, 2]);

        let expected: [f32; 6] = [6.6976155, 6.604769, 3.3023845, 13.395231, 5.0, 10.0];

        let data = output.to_data();
        let values = data.as_slice::<f32>().unwrap();

        for (&actual, expected) in values.iter().zip(expected) {
            assert!(
                (actual - expected).abs() < 1e-4,
                "Expected {expected}, got {actual}"
            );
        }
    }

    fn check_masked_attention(device: &Device) {
        let q = Tensor::<4>::zeros([1, 1, 1, 2], device);

        let k = Tensor::<4>::zeros([1, 1, 3, 2], device);

        let v = Tensor::<2>::from_floats([[2.0, 4.0], [4.0, 8.0], [1000.0, 1000.0]], device)
            .reshape([1, 1, 3, 2]);

        let mask = Tensor::<2, Bool>::from_data([[false, false, true]], device);

        let output = scaled_dot_product_attention_masked(q, k, v, Some(&mask));

        let data = output.to_data();
        let values = data.as_slice::<f32>().unwrap();

        assert!((values[0] - 3.0).abs() < 1e-5);
        assert!((values[1] - 6.0).abs() < 1e-5);
    }

    #[test]
    fn masked_attention_cpu() {
        check_masked_attention(&Device::flex());
    }

    #[test]
    fn masked_attention_cuda() {
        check_masked_attention(&Device::cuda(0));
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
