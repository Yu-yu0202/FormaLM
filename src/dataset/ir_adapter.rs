//! Parses synthetic token syntax into IR without consulting targets.

use std::{error::Error, fmt};

use super::logic::{FALSE, LOGIC, LogicOp, TRUE};

use super::synthetic::{
    CHASE, HOP_OFFSET, MAX_HOPS, NODE_IDS,
    QUERY, RECALL, VOCAB_SIZE,
};

use crate::ir::{IrBuilder, IrError, IrGraph, Node, NodeId, TokenId};

const RELATION: TokenId = TokenId(9);

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IrAdapterError {
    InvalidToken(i64),
    InvalidFormat(&'static str),
    Graph(IrError),
}

impl From<IrError> for IrAdapterError {
    fn from(error: IrError) -> Self {
        Self::Graph(error)
    }
}

impl fmt::Display for IrAdapterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidToken(token) => {
                write!(f, "Invalid token: {token}")
            }
            Self::InvalidFormat(message) => {
                write!(f, "Invalid format: {message}")
            }
            Self::Graph(error) => {
                write!(f, "{error}")
            }
        }
    }
}

impl Error for IrAdapterError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Graph(error) => Some(error),
            _ => None,
        }
    }
}

fn atom(builder: &mut IrBuilder, token: i64) -> NodeId {
    builder.push(Node::Atom(TokenId(token as u32)))
}

fn relation_context(builder: &mut IrBuilder, pairs: &[i64]) -> Result<NodeId, IrAdapterError> {
    if pairs.is_empty() || !pairs.len().is_multiple_of(2) {
        return Err(IrAdapterError::InvalidFormat(
            "Expected non-empty relation pairs",
        ));
    }

    let predicate = builder.push(Node::Atom(RELATION));

    let mut relations = Vec::with_capacity(pairs.len() / 2);

    for pair in pairs.as_chunks::<2>().0 {
        let key = builder.intern_symbol(&[TokenId(pair[0] as u32)]);
        let key = builder.push(Node::Symbol(key));
        let value = atom(builder, pair[1]);

        let relation = builder.push(Node::Relation {
            predicate,
            arguments: vec![key, value],
        });

        relations.push(relation);
    }

    Ok(builder.push(Node::Set(relations)))
}

fn parse_recall(builder: &mut IrBuilder, tokens: &[i64]) -> Result<NodeId, IrAdapterError> {
    if tokens.len() < 4 {
        return Err(IrAdapterError::InvalidFormat("Recall input is too short"));
    }

    let query = tokens.len() - 2;

    if tokens[query] != QUERY {
        return Err(IrAdapterError::InvalidFormat("Missing recall query"));
    }

    let context = relation_context(builder, &tokens[..query])?;

    let name = builder.intern_symbol(&[TokenId(tokens[query + 1] as u32)]);
    let query = builder.push(Node::Reference(name));

    Ok(builder.push(Node::Sequence(vec![context, query])))
}

fn parse_chase(builder: &mut IrBuilder, tokens: &[i64]) -> Result<NodeId, IrAdapterError> {
    if tokens.len() < 5 {
        return Err(IrAdapterError::InvalidFormat("Chase input is too short"));
    }

    let query = tokens.len() - 3;

    if tokens[query] != QUERY {
        return Err(IrAdapterError::InvalidFormat("Missing chase query"));
    }

    let hop_token = tokens[query + 2];

    if !(HOP_OFFSET + 1..=HOP_OFFSET + MAX_HOPS as i64).contains(&hop_token) {
        return Err(IrAdapterError::InvalidFormat("Invalid hop token"));
    }

    let context = relation_context(builder, &tokens[..query])?;

    let name = builder.intern_symbol(&[TokenId(tokens[query + 1] as u32)]);
    let start = builder.push(Node::Reference(name));

    let hops = atom(builder, hop_token);
    let operator = atom(builder, CHASE);

    let expression = builder.push(Node::Apply {
        operator,
        arguments: vec![start, hops],
    });

    Ok(builder.push(Node::Sequence(vec![context, expression])))
}

fn parse_logic(
    builder: &mut IrBuilder,
    tokens: &[i64],
    allow_references: bool,
) -> Result<NodeId, IrAdapterError> {
    let mut stack = Vec::new();

    for &token in tokens {
        match token {
            TRUE | FALSE => {
                stack.push(atom(builder, token));
            }

            op if op == LogicOp::And.token()
                || op == LogicOp::Or.token()
                || op == LogicOp::Xor.token() =>
                {
                    let rhs = stack.pop().ok_or(
                        IrAdapterError::InvalidFormat(
                            "Missing right operand",
                        ),
                    )?;

                    let lhs = stack.pop().ok_or(
                        IrAdapterError::InvalidFormat(
                            "Missing left operand",
                        ),
                    )?;

                    let operator = atom(builder, op);

                    let node = builder.push(Node::Apply {
                        operator,
                        arguments: vec![lhs, rhs],
                    });

                    stack.push(node);
                }

            name if allow_references
                && NODE_IDS.contains(&name) =>
                {
                    let symbol = builder.intern_symbol(
                        &[TokenId(name as u32)],
                    );

                    let reference = builder.push(
                        Node::Reference(symbol),
                    );

                    stack.push(reference);
                }

            _ => {
                return Err(
                    IrAdapterError::InvalidFormat(
                        "Unexpected logic token",
                    ),
                );
            }
        }
    }

    if stack.len() != 1 {
        return Err(IrAdapterError::InvalidFormat(
            "Invalid expression",
        ));
    }

    Ok(stack.pop().unwrap())
}

fn parse_context_logic(
    builder: &mut IrBuilder,
    tokens: &[i64],
) -> Result<NodeId, IrAdapterError> {
    let query = tokens.iter()
        .position(|&token| token == QUERY)
        .ok_or(IrAdapterError::InvalidFormat(
            "Missing context query",
        ))?;

    let context = relation_context(
        builder,
        &tokens[..query],
    )?;

    let expression = parse_logic(
        builder,
        &tokens[query + 1..],
        true,
    )?;

    Ok(builder.push(Node::Sequence(
        vec![context, expression],
    )))
}

pub fn tokens_to_ir(tokens: &[i64]) -> Result<IrGraph, IrAdapterError> {
    for &token in tokens {
        if !(0..VOCAB_SIZE as i64).contains(&token) {
            return Err(IrAdapterError::InvalidToken(token));
        }
    }

    let (&header, body) = tokens
        .split_first()
        .ok_or(IrAdapterError::InvalidFormat("Empty input"))?;

    let mut builder = IrBuilder::new();

    let root = match header {
        RECALL if body.len() >= 2
            && body[body.len() - 2] == QUERY =>
            {
                parse_recall(&mut builder, body)?
            }

        RECALL => {
            parse_context_logic(&mut builder, body)?
        }

        CHASE => {
            parse_chase(&mut builder, body)?
        }

        LOGIC if body.contains(&QUERY) => {
            parse_context_logic(&mut builder, body)?
        }

        LOGIC => {
            parse_logic(&mut builder, body, false)?
        }

        _ => {
            return Err(IrAdapterError::InvalidFormat(
                "Unknown task header",
            ));
        }
    };

    Ok(builder.finish(root)?)
}

pub fn batch_to_ir(
    tokens: &[i64],
    batch_size: usize,
    seq_len: usize,
) -> Result<Vec<IrGraph>, IrAdapterError> {
    if batch_size == 0 || seq_len == 0 || batch_size.checked_mul(seq_len) != Some(tokens.len()) {
        return Err(IrAdapterError::InvalidFormat("Invalid batch dimensions"));
    }

    tokens.chunks_exact(seq_len).map(tokens_to_ir).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::logic::LogicSplit;
    use crate::dataset::synthetic::SyntheticTask;
    use crate::structural_encoder::IrBatch;

    use rand::{SeedableRng, rngs::StdRng};

    #[test]
    fn recall_structure() {
        let graph = tokens_to_ir(&[RECALL, 16, 81, QUERY, 16]).unwrap();

        let Node::Sequence(children) = graph.node(graph.root()).unwrap() else {
            panic!("Expected sequence");
        };

        let Node::Set(relations) = graph.node(children[0]).unwrap() else {
            panic!("Expected relation set");
        };

        assert_eq!(relations.len(), 1);

        let Node::Relation {
            predicate,
            arguments,
        } = graph.node(relations[0]).unwrap()
        else {
            panic!("Expected relation");
        };

        assert_eq!(graph.node(*predicate), Some(&Node::Atom(RELATION)),);

        let Node::Symbol(key) = graph.node(arguments[0]).unwrap() else {
            panic!("Expected symbol");
        };

        assert_eq!(graph.node(arguments[1]), Some(&Node::Atom(TokenId(81))),);

        assert_eq!(graph.node(children[1]), Some(&Node::Reference(*key)),);

        assert_eq!(graph.symbol(*key), Some(&[TokenId(16)][..]),);
    }

    #[test]
    fn chase_structure() {
        let graph = tokens_to_ir(&[CHASE, 16, 17, 17, 18, 18, 16, QUERY, 16, 145]).unwrap();

        let Node::Sequence(children) = graph.node(graph.root()).unwrap() else {
            panic!("Expected sequence");
        };

        let Node::Set(relations) = graph.node(children[0]).unwrap() else {
            panic!("Expected relation set");
        };

        assert_eq!(relations.len(), 3);

        let Node::Apply {
            operator,
            arguments,
        } = graph.node(children[1]).unwrap()
        else {
            panic!("Expected apply");
        };

        assert_eq!(
            graph.node(*operator),
            Some(&Node::Atom(TokenId(CHASE as u32))),
        );

        assert!(matches!(graph.node(arguments[0]), Some(Node::Reference(_)),));

        assert_eq!(graph.node(arguments[1]), Some(&Node::Atom(TokenId(145))),);
    }

    #[test]
    fn logic_structure() {
        let graph = tokens_to_ir(&[
            LOGIC,
            TRUE,
            FALSE,
            LogicOp::And.token(),
            TRUE,
            LogicOp::Xor.token(),
        ])
        .unwrap();

        let Node::Apply {
            operator,
            arguments,
        } = graph.node(graph.root()).unwrap()
        else {
            panic!("Expected apply");
        };

        assert_eq!(
            graph.node(*operator),
            Some(&Node::Atom(TokenId(LogicOp::Xor.token() as u32),)),
        );

        assert!(matches!(graph.node(arguments[0]), Some(Node::Apply { .. }),));

        assert_eq!(
            graph.node(arguments[1]),
            Some(&Node::Atom(TokenId(TRUE as u32))),
        );
    }

    #[test]
    fn reject_invalid_inputs() {
        for tokens in [
            vec![],
            vec![256],
            vec![LOGIC, LogicOp::And.token()],
            vec![LOGIC, TRUE, FALSE],
            vec![RECALL, 16, 81],
            vec![CHASE, 16, 17, QUERY, 16, 143],
        ] {
            assert!(
                tokens_to_ir(&tokens).is_err(),
                "Accepted invalid input: {tokens:?}",
            );
        }
    }

    #[test]
    fn synthetic_batch_conversion() {
        let tasks = [
            SyntheticTask::AssociativeRecall { pairs: 4 },
            SyntheticTask::PointerChasing {
                nodes: 8,
                min_hops: 1,
                max_hops: 4,
            },
            SyntheticTask::LogicExpression {
                operands: 5,
                split: LogicSplit::Train,
            },
        ];

        let mut rng = StdRng::seed_from_u64(42);

        let mut mixed_graphs = Vec::new();

        for task in tasks {
            let batch = task.batch(32, &mut rng);

            let graphs = batch_to_ir(&batch.tokens, batch.batch_size, batch.seq_len).unwrap();

            assert_eq!(graphs.len(), 32);

            for graph in &graphs {
                assert!(graph.validate().is_ok());
            }

            let ir_batch = IrBatch::from_graphs(&graphs);

            assert_eq!(ir_batch.batch_size(), 32);

            mixed_graphs.extend(graphs);
        }

        let mixed = IrBatch::from_graphs(&mixed_graphs);

        assert_eq!(mixed.batch_size(), 96);
    }

    #[test]
    fn combined_header_invariance() {
        let mut tokens = vec![
            LOGIC,
            16, TRUE,
            17, FALSE,
            QUERY,
            16, 17, LogicOp::And.token(),
        ];

        let logic = tokens_to_ir(&tokens).unwrap();

        tokens[0] = RECALL;

        let recall = tokens_to_ir(&tokens).unwrap();

        assert_eq!(logic, recall);

        let Node::Sequence(children) =
            logic.node(logic.root()).unwrap()
        else {
            panic!("Expected sequence");
        };

        let Node::Apply { arguments, .. } =
            logic.node(children[1]).unwrap()
        else {
            panic!("Expected apply");
        };

        for argument in arguments {
            assert!(matches!(
            logic.node(*argument),
            Some(Node::Reference(_)),
        ));
        }
    }

    #[test]
    fn embedded_logic_structure() {
        let graph = tokens_to_ir(&[
            LOGIC,
            16, TRUE,
            17, FALSE,
            QUERY,
            TRUE, FALSE, LogicOp::And.token(),
        ]).unwrap();

        let Node::Sequence(children) =
            graph.node(graph.root()).unwrap()
        else {
            panic!("Expected sequence");
        };

        let Node::Apply { arguments, .. } =
            graph.node(children[1]).unwrap()
        else {
            panic!("Expected apply");
        };

        for argument in arguments {
            assert!(matches!(
            graph.node(*argument),
            Some(Node::Atom(_)),
        ));
        }
    }
}
