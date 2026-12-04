use std::ops::Range;

use rand::RngExt;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;

use super::logic::{FALSE, LogicSplit, TRUE, sample_expression};

pub const VOCAB_SIZE: usize = 256;

pub(super) const RECALL: i64 = 0;
pub(super) const CHASE: i64 = 1;
pub(super) const QUERY: i64 = 2;
pub(super) const HOP_OFFSET: i64 = 143;
pub(super) const MAX_HOPS: usize = 16;

pub(super) const NODE_IDS: Range<i64> = 16..80;
const VALUE_IDS: Range<i64> = 80..144;

const MAX_NODES: usize = 64;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sample {
    pub tokens: Vec<i64>,
    pub target: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyntheticTask {
    AssociativeRecall {
        pairs: usize,
    },
    PointerChasing {
        nodes: usize,
        min_hops: usize,
        max_hops: usize,
    },
    LogicExpression {
        operands: usize,
        split: LogicSplit,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Batch {
    pub tokens: Vec<i64>,
    pub targets: Vec<i64>,
    pub batch_size: usize,
    pub seq_len: usize,
}

impl Batch {
    /// Packs equally sized token rows and their targets in iteration order.
    pub fn from_rows(
        seq_len: usize,
        rows: impl ExactSizeIterator<Item = (impl AsRef<[i64]>, i64)>,
    ) -> Self {
        let batch_size = rows.len();
        assert!(batch_size > 0);
        let mut tokens = Vec::with_capacity(batch_size * seq_len);
        let mut targets = Vec::with_capacity(batch_size);
        for (row, target) in rows {
            let row = row.as_ref();
            assert_eq!(row.len(), seq_len);
            tokens.extend_from_slice(row);
            targets.push(target);
        }
        Self {
            tokens,
            targets,
            batch_size,
            seq_len,
        }
    }
}

impl SyntheticTask {
    pub fn seq_len(&self) -> usize {
        match *self {
            Self::AssociativeRecall { pairs } => 2 * pairs + 3,
            Self::PointerChasing { nodes, .. } => 2 * nodes + 4,
            Self::LogicExpression { operands, .. } => 2 * operands,
        }
    }

    pub fn sample(&self, rng: &mut StdRng) -> Sample {
        match *self {
            Self::AssociativeRecall { pairs } => associative_recall(pairs, rng),
            Self::PointerChasing {
                nodes,
                min_hops,
                max_hops,
            } => pointer_chasing(nodes, min_hops, max_hops, rng),
            Self::LogicExpression { operands, split } => logic_expression(operands, split, rng),
        }
    }

    pub fn batch(&self, batch_size: usize, rng: &mut StdRng) -> Batch {
        Batch::from_rows(
            self.seq_len(),
            (0..batch_size).map(|_| {
                let Sample { tokens, target } = self.sample(rng);
                (tokens, target)
            }),
        )
    }

    pub fn batches(&self, count: usize, batch_size: usize, rng: &mut StdRng) -> Vec<Batch> {
        (0..count).map(|_| self.batch(batch_size, rng)).collect()
    }
}

fn sample_nodes(count: usize, rng: &mut StdRng) -> Vec<i64> {
    assert!((1..=MAX_NODES).contains(&count));

    let mut nodes: Vec<_> = NODE_IDS.collect();

    nodes.shuffle(rng);
    nodes.truncate(count);

    nodes
}

fn associative_recall(pairs: usize, rng: &mut StdRng) -> Sample {
    let keys = sample_nodes(pairs, rng);

    let query_index = rng.random_range(0..pairs);
    let mut tokens = Vec::with_capacity(2 * pairs + 3);

    tokens.push(RECALL);

    let mut target = 0;

    for (index, &key) in keys.iter().enumerate() {
        let value = rng.random_range(VALUE_IDS);

        tokens.extend([key, value]);

        if index == query_index {
            target = value;
        }
    }

    tokens.extend([QUERY, keys[query_index]]);

    Sample { tokens, target }
}

fn pointer_chasing(count: usize, min_hops: usize, max_hops: usize, rng: &mut StdRng) -> Sample {
    assert!(min_hops > 0);
    assert!(min_hops <= max_hops);
    assert!(max_hops <= MAX_HOPS);
    assert!(max_hops < count);

    let nodes = sample_nodes(count, rng);

    let hops = rng.random_range(min_hops..=max_hops);
    let start_index = rng.random_range(0..count);

    let start = nodes[start_index];
    let target = nodes[(start_index + hops) % count];

    let mut edges: Vec<_> = (0..count)
        .map(|i| (nodes[i], nodes[(i + 1) % count]))
        .collect();

    // Hide the traversal order from the model.
    edges.shuffle(rng);

    let mut tokens = Vec::with_capacity(2 * count + 4);

    tokens.push(CHASE);

    for (from, to) in edges {
        tokens.extend([from, to]);
    }

    tokens.extend([QUERY, start, HOP_OFFSET + hops as i64]);

    Sample { tokens, target }
}

fn logic_expression(operands: usize, split: LogicSplit, rng: &mut StdRng) -> Sample {
    let expr = sample_expression(operands, split, rng);

    let target = if expr.evaluate() { TRUE } else { FALSE };

    Sample {
        tokens: expr.to_tokens(),
        target,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};

    use rand::SeedableRng;

    use super::*;

    #[test]
    fn recall_correctness() {
        let mut rng = StdRng::seed_from_u64(42);

        for pairs in [1, 4, 16, 64] {
            let task = SyntheticTask::AssociativeRecall { pairs };

            for _ in 0..100 {
                let sample = task.sample(&mut rng);
                let tokens = &sample.tokens;

                assert_eq!(tokens.len(), 2 * pairs + 3);
                assert_eq!(tokens[0], RECALL);

                let map: HashMap<_, _> = tokens[1..1 + 2 * pairs]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|pair| (pair[0], pair[1]))
                    .collect();

                // All keys must be unique.
                assert_eq!(map.len(), pairs);

                for (&key, &value) in &map {
                    assert!(NODE_IDS.contains(&key));
                    assert!(VALUE_IDS.contains(&value));
                }

                assert_eq!(tokens[1 + 2 * pairs], QUERY);

                let key = tokens[2 + 2 * pairs];

                assert_eq!(map[&key], sample.target);
            }
        }
    }

    #[test]
    fn pointer_chasing_correctness() {
        let mut rng = StdRng::seed_from_u64(42);

        for nodes in [4, 8, 16, 64] {
            let task = SyntheticTask::PointerChasing {
                nodes,
                min_hops: 1,
                max_hops: (nodes - 1).min(MAX_HOPS),
            };

            for _ in 0..100 {
                let sample = task.sample(&mut rng);
                let tokens = &sample.tokens;

                assert_eq!(tokens.len(), 2 * nodes + 4);
                assert_eq!(tokens[0], CHASE);

                let edges: HashMap<_, _> = tokens[1..1 + 2 * nodes]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|pair| (pair[0], pair[1]))
                    .collect();

                assert_eq!(edges.len(), nodes);

                for (&from, &to) in &edges {
                    assert!(NODE_IDS.contains(&from));
                    assert!(NODE_IDS.contains(&to));
                }

                let query = 1 + 2 * nodes;

                assert_eq!(tokens[query], QUERY);

                let start = tokens[query + 1];
                let hops = tokens[query + 2] - HOP_OFFSET;

                assert!(hops > 0);
                assert!((hops as usize) < nodes);

                // Solve the problem independently.
                let mut current = start;

                for _ in 0..hops {
                    current = edges[&current];
                }

                assert_eq!(current, sample.target);
                assert_ne!(start, sample.target);

                // Verify that the graph is one cycle.
                let mut visited = HashSet::new();
                let mut current = start;

                for _ in 0..nodes {
                    assert!(visited.insert(current));
                    current = edges[&current];
                }

                assert_eq!(current, start);
                assert_eq!(visited.len(), nodes);
            }
        }
    }

    #[test]
    fn batch_reproducibility() {
        let task = SyntheticTask::PointerChasing {
            nodes: 16,
            min_hops: 1,
            max_hops: 4,
        };

        let mut rng_a = StdRng::seed_from_u64(42);
        let mut rng_b = StdRng::seed_from_u64(42);
        let mut rng_c = StdRng::seed_from_u64(43);

        let a = task.batch(32, &mut rng_a);
        let b = task.batch(32, &mut rng_b);
        let c = task.batch(32, &mut rng_c);

        assert_eq!(a, b);
        assert_ne!(a, c);

        assert_eq!(a.seq_len, 36);
        assert_eq!(a.batch_size, 32);

        assert_eq!(a.tokens.len(), 32 * 36);
        assert_eq!(a.targets.len(), 32);

        assert!(
            a.tokens
                .iter()
                .chain(&a.targets)
                .all(|&id| { id >= 0 && id < VOCAB_SIZE as i64 })
        );
    }

    #[test]
    fn logic_batch_integration() {
        let mut rng = StdRng::seed_from_u64(42);

        for operands in [3, 4, 8, 16] {
            for split in [LogicSplit::Train, LogicSplit::HeldOut] {
                let task = SyntheticTask::LogicExpression { operands, split };

                let batch = task.batch(32, &mut rng);

                assert_eq!(batch.batch_size, 32);
                assert_eq!(batch.seq_len, 2 * operands);
                assert_eq!(batch.tokens.len(), 32 * batch.seq_len);
                assert_eq!(batch.targets.len(), 32);

                assert!(
                    batch
                        .targets
                        .iter()
                        .all(|&target| { matches!(target, TRUE | FALSE) })
                );

                assert!(
                    batch
                        .tokens
                        .iter()
                        .chain(&batch.targets)
                        .all(|&token| { (0..VOCAB_SIZE as i64).contains(&token) })
                );
            }
        }
    }
}
