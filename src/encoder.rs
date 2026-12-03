use burn::module::Module;
use burn::nn::{
    Embedding, EmbeddingConfig, Initializer, RmsNorm, RmsNormConfig, Linear, LinearConfig,
};
use burn::tensor::{Device, Int, Tensor};

use crate::attention::MultiHeadAttention;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputSegment {
    Ordered(usize),
    UnorderedPairs(usize),
}

impl InputSegment {
    pub fn token_len(self) -> usize {
        match self {
            Self::Ordered(len) => len,
            Self::UnorderedPairs(count) => count * 2,
        }
    }

    pub fn position_len(self) -> usize {
        match self {
            Self::Ordered(len) => len,
            Self::UnorderedPairs(_) => 2,
        }
    }
}

#[derive(Module, Debug)]
pub struct TokenEncoder {
    token_embedding: Embedding,
    position_embedding: Embedding,
    max_seq_len: usize,
    pair_projection: Option<Linear>,
    pair_query_len: usize,
}
impl TokenEncoder {
    pub fn new(
        vocab_size: usize,
        max_seq_len: usize,
        hidden_dim: usize,
        device: &Device,
    ) -> Self {
        assert!(vocab_size > 0);
        assert!(max_seq_len > 0);
        assert!(hidden_dim > 0);

        let initializer = Initializer::Normal {
            mean: 0.0,
            std: 0.02,
        };

        Self {
            token_embedding: EmbeddingConfig::new(vocab_size, hidden_dim)
                .with_initializer(initializer.clone())
                .init(device),
            position_embedding: EmbeddingConfig::new(max_seq_len, hidden_dim)
                .with_initializer(initializer)
                .init(device),
            max_seq_len,
            pair_projection: None,
            pair_query_len: 2,
        }
    }

    pub fn with_pair_projection(
        mut self,
        hidden_dim: usize,
        device: &Device,
    ) -> Self {
        self.pair_projection = Some(
            LinearConfig::new(hidden_dim * 2, hidden_dim)
                .with_bias(false)
                .init(device),
        );

        self
    }

    pub fn with_structured_pairs(
        mut self,
        hidden_dim: usize,
        query_len: usize,
        device: &Device,
    ) -> Self {
        assert!(query_len > 0);

        self.pair_query_len = query_len;
        self.with_pair_projection(hidden_dim, device)
    }

    pub fn with_structured_recall(
        self,
        hidden_dim: usize,
        device: &Device,
    ) -> Self {
        self.with_structured_pairs(hidden_dim, 2, device)
    }

    pub fn forward(&self, tokens: Tensor<2, Int>) -> Tensor<3> {
        let [batch, seq_len] = tokens.dims();

        assert!(batch > 0 && seq_len > 0);
        assert!(seq_len <= self.max_seq_len);

        let device = tokens.device();

        let positions = Tensor::<1, Int>::arange(
            0..seq_len as i64,
            &device,
        )
            .reshape([1, seq_len]);

        let token_embeddings = self.token_embedding.forward(tokens);
        let position_embeddings = self.position_embedding.forward(positions);

        let input = token_embeddings + position_embeddings;

        match &self.pair_projection {
            Some(projection) => {
                Self::encode_relations(
                    input,
                    projection,
                    self.pair_query_len,
                )
            }
            None => input,
        }
    }

    pub fn forward_with_layout(
        &self,
        tokens: Tensor<2, Int>,
        layout: &[InputSegment],
    ) -> Tensor<3> {
        let [batch, seq_len] = tokens.dims();

        assert!(batch > 0 && seq_len > 0);
        assert!(seq_len <= self.max_seq_len);

        assert_eq!(
        layout.iter().map(|s| s.token_len()).sum::<usize>(),
        seq_len,
    );

        let device = tokens.device();
        let input = self.token_embedding.forward(tokens);
        let [_, _, hidden] = input.dims();

        let mut offset = 0;
        let mut position = 0;
        let mut segments = Vec::with_capacity(layout.len());

        for &segment in layout {
            let len = segment.token_len();
            let position_len = segment.position_len();

            assert!(len > 0);

            let embeddings = input.clone().slice([
                0..batch,
                offset..offset + len,
                0..hidden,
            ]);

            let positions = Tensor::<1, Int>::arange(
                position as i64..(position + position_len) as i64,
                &device,
            )
                .reshape([1, position_len]);

            let position_embeddings =
                self.position_embedding.forward(positions);

            let output = match segment {
                InputSegment::Ordered(_) => {
                    embeddings + position_embeddings
                }

                InputSegment::UnorderedPairs(count) => {
                    let projection = self.pair_projection
                        .as_ref()
                        .expect("Pair projection is not initialized");

                    let embeddings = embeddings.reshape([
                        batch, count, 2, hidden,
                    ]);

                    let positions = position_embeddings.reshape([
                        1, 1, 2, hidden,
                    ]);

                    let pairs = (embeddings + positions)
                        .reshape([batch, count, hidden * 2]);

                    projection.forward(pairs)
                }
            };

            segments.push(output);

            offset += len;
            position += position_len;
        }

        Tensor::cat(segments, 1)
    }

    fn encode_relations(
        input: Tensor<3>,
        projection: &Linear,
        query_len: usize,
    ) -> Tensor<3> {
        let [batch, seq_len, hidden] = input.dims();

        assert!(seq_len >= query_len + 3);

        let relations_end = seq_len - query_len;
        let relations_len = relations_end - 1;

        assert_eq!(relations_len % 2, 0);

        let pairs = relations_len / 2;

        let header = input.clone().slice([
            0..batch,
            0..1,
            0..hidden,
        ]);

        let relations = input.clone().slice([
            0..batch,
            1..relations_end,
            0..hidden,
        ]);

        let query = input.slice([
            0..batch,
            relations_end..seq_len,
            0..hidden,
        ]);

        let relations = relations.reshape([
            batch,
            pairs,
            hidden * 2,
        ]);

        let relations = projection.forward(relations);

        Tensor::cat(vec![header, relations, query], 1)
    }
}

#[derive(Module, Debug)]
pub struct InputEncoder {
    query_norm: RmsNorm,
    input_norm: RmsNorm,
    attention: MultiHeadAttention,
}

impl InputEncoder {
    pub fn new(
        hidden_dim: usize,
        num_heads: usize,
        device: &Device,
    ) -> Self {
        Self {
            query_norm: RmsNormConfig::new(hidden_dim)
                .with_epsilon(1e-5)
                .init(device),
            input_norm: RmsNormConfig::new(hidden_dim)
                .with_epsilon(1e-5)
                .init(device),
            attention: MultiHeadAttention::new(
                hidden_dim,
                num_heads,
                device,
            ),
        }
    }

    pub fn forward(
        &self,
        input: Tensor<3>,
        state: Tensor<3>,
    ) -> Tensor<3> {
        let [batch, seq_len, hidden] = input.dims();
        let [state_batch, slots, state_hidden] = state.dims();

        assert_eq!(batch, state_batch);
        assert_eq!(hidden, state_hidden);
        assert!(seq_len > 0 && slots > 0);

        let query = self.query_norm.forward(state.clone());
        let kv = self.input_norm.forward(input);

        let update = self.attention.forward(
            query,
            kv.clone(),
            kv,
        );

        state + update
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use burn::optim::{GradientsParams, SgdConfig};

    use crate::workspace::LatentWorkspace;

    fn values<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
        let data = tensor.to_data();
        data.as_slice::<f32>().unwrap().to_vec()
    }

    fn assert_valid_gradient<const D: usize>(grad: Tensor<D>) {
        let values = values(grad);

        assert!(values.iter().all(|v| v.is_finite()));
        assert!(values.iter().any(|v| *v != 0.0));
    }

    fn check_encoder(device: Device) {
        let device = device.autodiff();

        let token_encoder = TokenEncoder::new(16, 8, 8, &device);
        let encoder = InputEncoder::new(8, 2, &device);
        let workspace = LatentWorkspace::new(4, 8, &device);

        let tokens = Tensor::<2, Int>::from_data(
            [
                [1, 2, 3, 4],
                [3, 2, 1, 4],
            ],
            &device,
        );

        // Token embedding
        let input = token_encoder.forward(tokens);

        assert_eq!(input.dims(), [2, 4, 8]);

        // Input cross-attention
        let state = workspace.initialize(2);
        let initial = values(state.clone());

        let output = encoder.forward(input, state);

        assert_eq!(output.dims(), [2, 4, 8]);

        let encoded = values(output.clone());

        assert!(encoded.iter().all(|v| v.is_finite()));

        // The workspace must change after reading the input.
        assert!(
            encoded.iter().zip(&initial)
                .any(|(a, b)| (a - b).abs() > 1e-5)
        );

        // Different token order must affect the result.
        assert!(
            encoded[..32].iter().zip(&encoded[32..])
                .any(|(a, b)| (a - b).abs() > 1e-5)
        );

        // Verify batch isolation.
        let single = Tensor::<2, Int>::from_data(
            [[1, 2, 3, 4]],
            &device,
        );

        let single = encoder.forward(
            token_encoder.forward(single),
            workspace.initialize(1),
        );

        for (actual, expected) in values(single)
            .iter()
            .zip(&encoded[..32])
        {
            assert!((actual - expected).abs() < 1e-4);
        }

        // Different sequence lengths produce the same workspace shape.
        let short = Tensor::<2, Int>::from_data(
            [[1, 2]],
            &device,
        );

        let short = encoder.forward(
            token_encoder.forward(short),
            workspace.initialize(1),
        );

        assert_eq!(short.dims(), [1, 4, 8]);

        // End-to-end backward pass
        let loss = output.square().mean();
        let grads = loss.backward();

        assert_valid_gradient(
            token_encoder.token_embedding.weight
                .grad(&grads)
                .unwrap(),
        );

        assert_valid_gradient(
            token_encoder.position_embedding.weight
                .grad(&grads)
                .unwrap(),
        );

        assert_valid_gradient(
            encoder.query_norm.gamma.grad(&grads).unwrap(),
        );

        assert_valid_gradient(
            encoder.input_norm.gamma.grad(&grads).unwrap(),
        );

        // Verify that gradients also reach the initial workspace.
        let before = values(workspace.initialize(1));
        let grads = GradientsParams::from_grads(grads, &workspace);

        let mut optimizer = SgdConfig::new().init();
        let workspace = optimizer.step(0.1, workspace, grads);

        let after = values(workspace.initialize(1));

        assert!(after.iter().all(|v| v.is_finite()));

        assert!(
            before.iter().zip(&after)
                .any(|(a, b)| (a - b).abs() > 1e-7)
        );
    }
    
    fn check_structured_chase(device: Device) {
        let device = device.autodiff();

        let encoder = TokenEncoder::new(
            256, 32, 8, &device,
        )
            .with_structured_pairs(8, 3, &device);

        // A -> B -> C -> A
        let tokens = Tensor::<2, Int>::from_data(
            [[1, 16, 17, 17, 18, 18, 16, 2, 16, 145]],
            &device,
        );

        let output = encoder.forward(tokens);

        // Header + 3 relations + 3 query tokens
        assert_eq!(output.dims(), [1, 7, 8]);

        let grads = output.square().mean().backward();

        let grad = encoder.pair_projection
            .as_ref()
            .unwrap()
            .weight
            .grad(&grads)
            .unwrap();

        assert_eq!(grad.dims(), [16, 8]);

        let data = grad.to_data();
        let values = data.as_slice::<f32>().unwrap();

        assert!(values.iter().all(|v| v.is_finite()));
        assert!(values.iter().any(|v| *v != 0.0));
    }

    #[test]
    fn structured_chase_cpu() {
        check_structured_chase(Device::flex());
    }

    #[test]
    fn structured_chase_cuda() {
        check_structured_chase(Device::cuda(0));
    }

    #[test]
    fn encoder_cpu() {
        check_encoder(Device::flex());
    }

    #[test]
    fn encoder_cuda() {
        check_encoder(Device::cuda(0));
    }
}
