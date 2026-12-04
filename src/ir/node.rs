use super::id::{NodeId, SymbolId, TokenId};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Node {
    Atom(TokenId),

    Symbol(SymbolId),

    Reference(SymbolId),

    Relation {
        predicate: NodeId,
        arguments: Vec<NodeId>,
    },

    Apply {
        operator: NodeId,
        arguments: Vec<NodeId>,
    },

    Sequence(Vec<NodeId>),

    Set(Vec<NodeId>),

    Raw(Vec<TokenId>),
}

impl Node {
    pub fn children(&self) -> impl Iterator<Item = NodeId> + '_ {
        let (head, children): (Option<NodeId>, &[NodeId]) = match self {
            Self::Relation {
                predicate,
                arguments,
            } => (Some(*predicate), arguments),

            Self::Apply {
                operator,
                arguments,
            } => (Some(*operator), arguments),

            Self::Sequence(children) | Self::Set(children) => (None, children),

            _ => (None, &[]),
        };

        head.into_iter().chain(children.iter().copied())
    }
}
