use std::ops::Range;

use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::RngExt;

pub const VOCAB_SIZE: usize = 256;

const RECALL: i64 = 0;
const CHASE: i64 = 1;
const QUERY: i64 = 2;

const NODE_IDS: Range<i64> = 16..80;
const VALUE_IDS: Range<i64> = 80..144;
const HOP_OFFSET: i64 = 143;

const MAX_NODES: usize = 64;
const MAX_HOPS: usize = 16;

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
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Batch {
    pub tokens: Vec<i64>,
    pub targets: Vec<i64>,
    pub batch_size: usize,
    pub seq_len: usize,
}

impl SyntheticTask {
    pub fn seq_len(&self) -> usize {
        match *self {
            Self::AssociativeRecall { pairs } => {
                2 * pairs + 3
            }
            Self::PointerChasing { nodes, .. } => {
                2 * nodes + 4
            }
        }
    }

    pub fn sample(&self, rng: &mut StdRng) -> Sample {
        match *self {
            Self::AssociativeRecall { pairs } => {
                associative_recall(pairs, rng)
            }
            Self::PointerChasing {
                nodes,
                min_hops,
                max_hops,
            } => {
                pointer_chasing(
                    nodes,
                    min_hops,
                    max_hops,
                    rng,
                )
            }
        }
    }

    pub fn batch(
        &self,
        batch_size: usize,
        rng: &mut StdRng,
    ) -> Batch {
        assert!(batch_size > 0);

        let seq_len = self.seq_len();

        let mut tokens =
            Vec::with_capacity(batch_size * seq_len);

        let mut targets = Vec::with_capacity(batch_size);

        for _ in 0..batch_size {
            let sample = self.sample(rng);

            assert_eq!(sample.tokens.len(), seq_len);

            tokens.extend(sample.tokens);
            targets.push(sample.target);
        }

        Batch {
            tokens,
            targets,
            batch_size,
            seq_len,
        }
    }
}

fn sample_nodes(count: usize, rng: &mut StdRng) -> Vec<i64> {
    assert!((1..=MAX_NODES).contains(&count));

    let mut nodes: Vec<_> = NODE_IDS.collect();

    nodes.shuffle(rng);
    nodes.truncate(count);

    nodes
}

fn associative_recall(
    pairs: usize,
    rng: &mut StdRng,
) -> Sample {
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

fn pointer_chasing(
    count: usize,
    min_hops: usize,
    max_hops: usize,
    rng: &mut StdRng,
) -> Sample {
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

    tokens.extend([
        QUERY,
        start,
        HOP_OFFSET + hops as i64,
    ]);

    Sample { tokens, target }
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
            let task = SyntheticTask::AssociativeRecall {
                pairs,
            };

            for _ in 0..100 {
                let sample = task.sample(&mut rng);
                let tokens = &sample.tokens;

                assert_eq!(tokens.len(), 2 * pairs + 3);
                assert_eq!(tokens[0], RECALL);

                let map: HashMap<_, _> =
                    tokens[1..1 + 2 * pairs]
                        .chunks_exact(2)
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

                let edges: HashMap<_, _> =
                    tokens[1..1 + 2 * nodes]
                        .chunks_exact(2)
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
            a.tokens.iter().chain(&a.targets).all(|&id| {
                id >= 0 && id < VOCAB_SIZE as i64
            })
        );
    }
}
