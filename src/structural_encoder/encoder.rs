use burn::module::Module;
use burn::nn::{
    Embedding, EmbeddingConfig, Initializer, Linear, LinearConfig, RmsNorm, RmsNormConfig,
};
use burn::tensor::{
    Bool, Device, IndexingUpdateOp, Int, Tensor, TensorData,
    activation::{sigmoid, silu},
};

use super::batch::{IrBatch, KIND_COUNT, ROLE_COUNT};

#[derive(Module, Debug)]
pub struct StructuralEncoder {
    kind_embedding: Embedding,
    role_embedding: Embedding,
    position_embedding: Embedding,

    source_projection: Linear,
    edge_projection: Linear,
    edge_norm: RmsNorm,
    norm: RmsNorm,

    hidden_dim: usize,
    max_position: usize,
}

impl StructuralEncoder {
    pub fn new(hidden_dim: usize, max_position: usize, device: &Device) -> Self {
        assert!(hidden_dim > 0);
        assert!(max_position > 0);

        let initializer = Initializer::Normal {
            mean: 0.0,
            std: 0.02,
        };

        Self {
            kind_embedding: EmbeddingConfig::new(KIND_COUNT, hidden_dim)
                .with_initializer(initializer.clone())
                .init(device),

            role_embedding: EmbeddingConfig::new(ROLE_COUNT, hidden_dim)
                .with_initializer(initializer.clone())
                .init(device),

            position_embedding: EmbeddingConfig::new(max_position + 1, hidden_dim)
                .with_initializer(initializer)
                .init(device),

            source_projection: LinearConfig::new(hidden_dim, hidden_dim)
                .with_bias(false)
                .init(device),

            edge_projection: LinearConfig::new(hidden_dim, hidden_dim)
                .with_bias(false)
                .init(device),

            edge_norm: RmsNormConfig::new(hidden_dim)
                .with_epsilon(1e-5)
                .init(device),

            norm: RmsNormConfig::new(hidden_dim)
                .with_epsilon(1e-5)
                .init(device),

            hidden_dim,
            max_position,
        }
    }

    fn embed(&self, ids: Vec<i64>, embedding: &Embedding, device: &Device) -> Tensor<2> {
        let len = ids.len();
        let tokens = Tensor::<2, Int>::from_data(TensorData::new(ids, [1, len]), device);

        embedding.forward(tokens).reshape([len, self.hidden_dim])
    }

    pub fn forward(
        &self,
        batch: &IrBatch,
        token_embedding: &Embedding,
        rounds: usize,
        device: &Device,
    ) -> Tensor<3> {
        self.forward_with_padding(batch, token_embedding, rounds, device)
            .0
    }

    pub(crate) fn forward_with_padding(
        &self,
        batch: &IrBatch,
        token_embedding: &Embedding,
        rounds: usize,
        device: &Device,
    ) -> (Tensor<3>, Option<Tensor<2, Bool>>) {
        let state = self.encode_nodes(batch, token_embedding, rounds, device);
        let mask = batch.padding_mask(device);
        let output = self.pad_output(state, batch, mask.as_ref(), device);
        (output, mask)
    }

    fn encode_nodes(
        &self,
        batch: &IrBatch,
        token_embedding: &Embedding,
        rounds: usize,
        device: &Device,
    ) -> Tensor<2> {
        let nodes = batch.kind_ids.len();
        let hidden = self.hidden_dim;

        assert!(nodes > 0);
        assert!(batch.batch_size() > 0);

        let [vocab_size, embedding_dim] = token_embedding.weight.val().dims();

        assert_eq!(embedding_dim, hidden);

        assert!(
            batch
                .token_ids
                .iter()
                .all(|&id| id >= 0 && (id as usize) < vocab_size,),
            "Token ID exceeds vocabulary",
        );

        // 1. Initial node representations.

        let kinds = self.embed(batch.kind_ids.clone(), &self.kind_embedding, device);

        let content = self.embed(batch.token_ids.clone(), token_embedding, device);

        let content_mask = Tensor::<2>::from_data(
            TensorData::new(batch.token_mask.clone(), [nodes, 1]),
            device,
        );

        let mut state = kinds + content * content_mask;

        // Graphs without edges are also supported.
        if rounds == 0 {
            return state;
        }

        if batch.edges.is_empty() {
            for _ in 0..rounds {
                state = self.norm.forward(state);
            }

            return state;
        }

        // 2. Prepare graph connectivity.

        let sources: Vec<i64> = batch.edges.iter().map(|edge| edge.source as i64).collect();

        let targets: Vec<i64> = batch.edges.iter().map(|edge| edge.target as i64).collect();

        let roles: Vec<i64> = batch.edges.iter().map(|edge| edge.role).collect();

        assert!(
            batch
                .edges
                .iter()
                .all(|edge| edge.position <= self.max_position,),
            "Edge position exceeds configured maximum",
        );

        let positions: Vec<i64> = batch
            .edges
            .iter()
            .map(|edge| edge.position as i64)
            .collect();

        let edges = batch.edges.len();

        let sources = Tensor::<1, Int>::from_data(TensorData::new(sources, [edges]), device);

        let targets = Tensor::<1, Int>::from_data(TensorData::new(targets, [edges]), device);

        // 3. Edge-conditioned gates.

        let edge_features = self.embed(roles, &self.role_embedding, device)
            + self.embed(positions, &self.position_embedding, device);

        let edge_gate = sigmoid(
            self.edge_projection
                .forward(self.edge_norm.forward(edge_features)),
        ) * 2.0;

        // 4. Recurrent message passing.

        for _ in 0..rounds {
            let source_features = state.clone().select(0, sources.clone());

            let messages =
                silu(self.source_projection.forward(source_features)) * edge_gate.clone();

            let aggregated = Tensor::<2>::zeros([nodes, hidden], device).select_assign(
                0,
                targets.clone(),
                messages,
                IndexingUpdateOp::Add,
            );

            state = self.norm.forward(state + aggregated);
        }

        state
    }

    fn pad_output(
        &self,
        state: Tensor<2>,
        batch: &IrBatch,
        mask: Option<&Tensor<2, Bool>>,
        device: &Device,
    ) -> Tensor<3> {
        let shape = [batch.batch_size(), batch.nodes_per_graph(), self.hidden_dim];

        let Some(mask) = mask else {
            return state.reshape(shape);
        };

        let indices = batch.padding_indices();
        let len = indices.len();

        let indices = Tensor::<1, Int>::from_data(TensorData::new(indices, [len]), device);

        let output = state.select(0, indices).reshape(shape);

        let mask = mask
            .clone()
            .reshape([batch.batch_size(), batch.nodes_per_graph(), 1])
            .expand(shape);

        output.mask_fill(mask, 0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::ir::{IrBuilder, Node, TokenId};

    fn check_structural_gradients(device: Device) {
        let device = device.autodiff();

        let token_embedding = EmbeddingConfig::new(256, 16).init(&device);

        let encoder = StructuralEncoder::new(16, 32, &device);

        let mut builder = IrBuilder::new();

        let a = builder.push(Node::Atom(TokenId(4)));

        let b = builder.push(Node::Atom(TokenId(5)));

        let root = builder.push(Node::Sequence(vec![a, b]));

        let graph = builder.finish(root).unwrap();

        let batch = IrBatch::from_graphs(&[graph]);

        let output = encoder.forward(&batch, &token_embedding, 2, &device);

        let grads = output.slice([0..1, 2..3, 0..1]).sum().backward();

        for weight in [
            &encoder.kind_embedding.weight,
            &encoder.role_embedding.weight,
            &encoder.position_embedding.weight,
            &encoder.source_projection.weight,
            &encoder.edge_projection.weight,
        ] {
            let grad = weight.grad(&grads).expect("Missing structural gradient");

            let data = grad.to_data();
            let values = data.as_slice::<f32>().unwrap();

            assert!(values.iter().all(|v| v.is_finite()));
            assert!(values.iter().any(|v| *v != 0.0));
        }
    }

    #[test]
    fn structural_gradients_cpu() {
        check_structural_gradients(Device::flex());
    }

    #[test]
    fn structural_gradients_cuda() {
        check_structural_gradients(Device::cuda(0));
    }
}
