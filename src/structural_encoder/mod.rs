mod batch;
mod encoder;

pub use batch::IrBatch;
pub use encoder::StructuralEncoder;

#[cfg(test)]
mod tests {
    use super::*;

    use burn::nn::EmbeddingConfig;
    use burn::tensor::{Device, Tensor};

    use crate::ir::{IrBuilder, IrGraph, Node, TokenId};

    fn pair_graph(ordered: bool, reverse: bool, swap_arena: bool) -> IrGraph {
        let mut builder = IrBuilder::new();

        let (a, b) = if swap_arena {
            let b = builder.push(Node::Atom(TokenId(5)));

            let a = builder.push(Node::Atom(TokenId(4)));

            (a, b)
        } else {
            let a = builder.push(Node::Atom(TokenId(4)));

            let b = builder.push(Node::Atom(TokenId(5)));

            (a, b)
        };

        let children = if reverse { vec![b, a] } else { vec![a, b] };

        let root = builder.push(if ordered {
            Node::Sequence(children)
        } else {
            Node::Set(children)
        });

        builder.finish(root).unwrap()
    }

    fn values<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
        tensor.to_data().as_slice::<f32>().unwrap().to_vec()
    }

    fn assert_close(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());

        for (a, b) in a.iter().zip(b) {
            assert!((a - b).abs() < 1e-4, "Mismatch: {a} != {b}",);
        }
    }

    fn assert_valid_gradient<const D: usize>(grad: Tensor<D>) {
        let grad = values(grad);

        assert!(grad.iter().all(|v| v.is_finite()));
        assert!(grad.iter().any(|v| v.abs() > 0.0));
    }

    fn check_structural_encoder(device: Device) {
        let device = device.autodiff();

        let hidden = 16;

        let token_embedding = EmbeddingConfig::new(256, hidden).init(&device);

        let encoder = StructuralEncoder::new(hidden, 32, &device);

        let graphs = [
            pair_graph(false, false, false),
            pair_graph(false, true, false),
            pair_graph(true, false, false),
            pair_graph(true, true, false),
            pair_graph(false, false, true),
        ];

        let batch = IrBatch::from_graphs(&graphs);

        assert_eq!(batch.batch_size(), 5);
        assert_eq!(batch.nodes_per_graph(), 5);
        assert_eq!(batch.edge_count(), 40);

        let output = encoder.forward(&batch, &token_embedding, 2, &device);

        assert_eq!(output.dims(), [5, 5, hidden]);

        let encoded = values(output.clone());

        assert!(encoded.iter().all(|v| v.is_finite()));

        let sample = |index: usize| &encoded[index * 5 * hidden..(index + 1) * 5 * hidden];

        let root = |index: usize| &sample(index)[2 * hidden..3 * hidden];

        // 1. Set permutation invariance.
        assert_close(sample(0), sample(1));

        // 2. Ordered sequence sensitivity.
        assert!(
            root(2)
                .iter()
                .zip(root(3))
                .any(|(a, b)| (a - b).abs() > 1e-5)
        );

        // 3. Arena permutation equivariance.
        //
        // Original: a, b, root, token(a), token(b)
        // Swapped:  b, a, root, token(b), token(a)

        let permutation = [1, 0, 2, 4, 3];

        for (original, swapped) in permutation.into_iter().enumerate() {
            let a = &sample(0)[original * hidden..(original + 1) * hidden];

            let b = &sample(4)[swapped * hidden..(swapped + 1) * hidden];

            assert_close(a, b);
        }

        // 4. Batch isolation.
        let single = IrBatch::from_graphs(&graphs[..1]);

        let single = encoder.forward(&single, &token_embedding, 2, &device);

        assert_close(&values(single), sample(0));

        // 5. Backward pass from root representations.
        let loss = output.slice([0..5, 2..3, 0..1]).sum();

        let grads = loss.backward();

        assert_valid_gradient(token_embedding.weight.grad(&grads).unwrap());
    }

    #[test]
    fn structural_encoder_cpu() {
        check_structural_encoder(Device::flex());
    }

    #[test]
    fn structural_encoder_cuda() {
        check_structural_encoder(Device::cuda(0));
    }
}
