use crate::ir::{IrGraph, Node, NodeId, TokenId};
use burn::tensor::{Bool, Device, Tensor, TensorData};

// Kind and role IDs index learned embedding rows in checkpoints.
pub(super) const KIND_COUNT: usize = 18;
pub(super) const ROLE_COUNT: usize = 12;

const CONTENT_KIND: i64 = 8;
const ROOT_OFFSET: i64 = 9;

const PREDICATE: i64 = 0;
const OPERATOR: i64 = 1;
const ARGUMENT: i64 = 2;
const ORDERED: i64 = 3;
const UNORDERED: i64 = 4;
const CONTENT: i64 = 5;

const REVERSE_OFFSET: i64 = 6;

#[derive(Debug, Clone, Copy)]
pub(super) struct Edge {
    pub source: usize,
    pub target: usize,
    pub role: i64,
    pub position: usize,
}

/// Packed, disjoint graphs for message passing. Padding is added only when
/// the encoder returns per-graph states to attention.
#[derive(Debug, Default)]
pub struct IrBatch {
    pub(super) kind_ids: Vec<i64>,
    pub(super) token_ids: Vec<i64>,
    pub(super) token_mask: Vec<f32>,
    pub(super) edges: Vec<Edge>,

    nodes_per_graph: usize,
    lengths: Vec<usize>,
}

impl IrBatch {
    pub fn from_graphs(graphs: &[IrGraph]) -> Self {
        assert!(!graphs.is_empty());

        let mut batch = Self::default();

        for graph in graphs {
            let offset = batch.kind_ids.len();

            batch.push_graph(graph);

            let count = batch.kind_ids.len() - offset;

            assert!(count > 0);

            batch.lengths.push(count);
            batch.nodes_per_graph = batch.nodes_per_graph.max(count);
        }

        batch
    }

    pub fn batch_size(&self) -> usize {
        self.lengths.len()
    }

    pub fn nodes_per_graph(&self) -> usize {
        self.nodes_per_graph
    }

    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    pub fn lengths(&self) -> &[usize] {
        &self.lengths
    }

    pub fn padding_mask(&self, device: &Device) -> Option<Tensor<2, Bool>> {
        if self.lengths.iter().all(|&len| len == self.nodes_per_graph) {
            return None;
        }

        let mut mask = Vec::with_capacity(self.batch_size() * self.nodes_per_graph);

        for &len in &self.lengths {
            mask.extend((0..self.nodes_per_graph).map(|index| index >= len));
        }

        Some(Tensor::from_data(
            TensorData::new(mask, [self.batch_size(), self.nodes_per_graph]),
            device,
        ))
    }

    pub(super) fn padding_indices(&self) -> Vec<i64> {
        let mut indices = Vec::with_capacity(self.batch_size() * self.nodes_per_graph);

        let mut offset = 0;

        for &len in &self.lengths {
            for index in 0..self.nodes_per_graph {
                let source = if index < len { offset + index } else { offset };

                indices.push(source as i64);
            }

            offset += len;
        }

        indices
    }

    fn push_node(&mut self, kind: i64, token: Option<TokenId>) -> usize {
        let index = self.kind_ids.len();

        self.kind_ids.push(kind);

        self.token_ids
            .push(token.map_or(0, |token| i64::from(token.0)));

        self.token_mask
            .push(if token.is_some() { 1.0 } else { 0.0 });

        index
    }

    fn link(&mut self, parent: usize, child: usize, role: i64, position: usize) {
        self.edges.push(Edge {
            source: child,
            target: parent,
            role,
            position,
        });

        self.edges.push(Edge {
            source: parent,
            target: child,
            role: role + REVERSE_OFFSET,
            position,
        });
    }

    fn push_content(&mut self, parent: usize, tokens: &[TokenId]) {
        if let [token] = tokens {
            self.token_ids[parent] = i64::from(token.0);
            self.token_mask[parent] = 1.0;
            return;
        }

        for (position, &token) in tokens.iter().enumerate() {
            let child = self.push_node(CONTENT_KIND, Some(token));

            self.link(parent, child, CONTENT, position + 1);
        }
    }

    fn link_ordered(&mut self, parent: usize, offset: usize, children: &[NodeId], role: i64) {
        for (position, child) in children.iter().enumerate() {
            self.link(parent, offset + child.index(), role, position + 1);
        }
    }

    fn push_graph(&mut self, graph: &IrGraph) {
        let offset = self.kind_ids.len();

        // Reserve all original graph nodes first.
        for (index, node) in graph.nodes().iter().enumerate() {
            let kind = match node {
                Node::Atom(_) => 0,
                Node::Symbol(_) => 1,
                Node::Reference(_) => 2,
                Node::Relation { .. } => 3,
                Node::Apply { .. } => 4,
                Node::Sequence(_) => 5,
                Node::Set(_) => 6,
                Node::Raw(_) => 7,
            };

            let kind = if index == graph.root().index() {
                kind + ROOT_OFFSET
            } else {
                kind
            };

            self.push_node(kind, None);
        }

        // Expand structural and content edges.
        for (index, node) in graph.nodes().iter().enumerate() {
            let parent = offset + index;

            match node {
                Node::Atom(token) => {
                    self.push_content(parent, &[*token]);
                }

                Node::Symbol(symbol) | Node::Reference(symbol) => {
                    let tokens = graph.symbol(*symbol).expect("Invalid symbol");

                    self.push_content(parent, tokens);
                }

                Node::Raw(tokens) => {
                    self.push_content(parent, tokens);
                }

                Node::Relation {
                    predicate,
                    arguments,
                } => {
                    self.link(parent, offset + predicate.index(), PREDICATE, 0);

                    self.link_ordered(parent, offset, arguments, ARGUMENT);
                }

                Node::Apply {
                    operator,
                    arguments,
                } => {
                    self.link(parent, offset + operator.index(), OPERATOR, 0);

                    self.link_ordered(parent, offset, arguments, ARGUMENT);
                }

                Node::Sequence(children) => {
                    self.link_ordered(parent, offset, children, ORDERED);
                }

                Node::Set(children) => {
                    for child in children {
                        self.link(parent, offset + child.index(), UNORDERED, 0);
                    }
                }
            }
        }
    }
}
