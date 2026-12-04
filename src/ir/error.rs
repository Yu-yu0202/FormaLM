use std::{error::Error, fmt};

use super::id::{NodeId, SymbolId};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IrError {
    InvalidRoot(NodeId),

    InvalidChild { parent: NodeId, child: NodeId },

    InvalidSymbol { node: NodeId, symbol: SymbolId },

    UnreachableNode(NodeId),
}

impl fmt::Display for IrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRoot(root) => {
                write!(f, "Invalid root: {:?}", root)
            }

            Self::InvalidChild { parent, child } => {
                write!(f, "Invalid child {:?} of {:?}", child, parent)
            }

            Self::InvalidSymbol { node, symbol } => {
                write!(f, "Invalid symbol {:?} in {:?}", symbol, node)
            }

            Self::UnreachableNode(node) => {
                write!(f, "Unreachable node: {:?}", node)
            }
        }
    }
}

impl Error for IrError {}
