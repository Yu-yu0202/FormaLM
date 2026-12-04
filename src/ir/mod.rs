mod document;
mod error;
mod graph;
mod id;
mod node;

pub use document::{IrDocument, Surface};
pub use error::IrError;
pub use graph::{IrBuilder, IrGraph};
pub use id::{NodeId, SymbolId, TokenId};
pub use node::Node;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compositional_graph() {
        let mut builder = IrBuilder::new();

        let a = builder.intern_symbol(&[TokenId(16)]);
        let b = builder.intern_symbol(&[TokenId(17)]);

        let a_symbol = builder.push(Node::Symbol(a));
        let b_symbol = builder.push(Node::Symbol(b));

        let true_value = builder.push(Node::Atom(TokenId(5)));

        let false_value = builder.push(Node::Atom(TokenId(4)));

        let binding = builder.push(Node::Atom(TokenId(9)));

        let relation_a = builder.push(Node::Relation {
            predicate: binding,
            arguments: vec![a_symbol, true_value],
        });

        let relation_b = builder.push(Node::Relation {
            predicate: binding,
            arguments: vec![b_symbol, false_value],
        });

        let context = builder.push(Node::Set(vec![relation_a, relation_b]));

        let a_ref = builder.push(Node::Reference(a));
        let b_ref = builder.push(Node::Reference(b));

        let and = builder.push(Node::Atom(TokenId(6)));

        let expression = builder.push(Node::Apply {
            operator: and,
            arguments: vec![a_ref, b_ref],
        });

        let root = builder.push(Node::Sequence(vec![context, expression]));

        let graph = builder.finish(root).unwrap();

        assert_eq!(graph.len(), 13);
        assert_eq!(graph.symbols().len(), 2);

        assert_eq!(graph.node(a_ref), Some(&Node::Reference(a)),);

        assert_eq!(graph.symbol(a), Some(&[TokenId(16)][..]),);

        assert_eq!(
            graph.node(expression),
            Some(&Node::Apply {
                operator: and,
                arguments: vec![a_ref, b_ref],
            }),
        );

        assert!(graph.validate().is_ok());
    }

    #[test]
    fn symbol_interning() {
        let mut builder = IrBuilder::new();

        let a = builder.intern_symbol(&[TokenId(16)]);
        let b = builder.intern_symbol(&[TokenId(17)]);
        let a_again = builder.intern_symbol(&[TokenId(16)]);

        assert_eq!(a, a_again);
        assert_ne!(a, b);
    }

    #[test]
    fn reject_invalid_root() {
        let builder = IrBuilder::new();

        assert_eq!(
            builder.finish(NodeId(0)).unwrap_err(),
            IrError::InvalidRoot(NodeId(0)),
        );
    }

    #[test]
    fn reject_structural_cycle() {
        let mut builder = IrBuilder::new();

        let root = builder.push(Node::Sequence(vec![NodeId(0)]));

        assert_eq!(
            builder.finish(root).unwrap_err(),
            IrError::InvalidChild {
                parent: root,
                child: root,
            },
        );
    }

    #[test]
    fn reject_invalid_symbol() {
        let mut builder = IrBuilder::new();

        let root = builder.push(Node::Reference(SymbolId(0)));

        assert_eq!(
            builder.finish(root).unwrap_err(),
            IrError::InvalidSymbol {
                node: root,
                symbol: SymbolId(0),
            },
        );
    }

    #[test]
    fn reject_unreachable_node() {
        let mut builder = IrBuilder::new();

        let unused = builder.push(Node::Atom(TokenId(4)));

        let root = builder.push(Node::Atom(TokenId(5)));

        assert_eq!(
            builder.finish(root).unwrap_err(),
            IrError::UnreachableNode(unused),
        );
    }

    #[test]
    fn cyclic_relations() {
        let mut builder = IrBuilder::new();

        let a = builder.intern_symbol(&[TokenId(16)]);
        let b = builder.intern_symbol(&[TokenId(17)]);

        let a = builder.push(Node::Symbol(a));
        let b = builder.push(Node::Symbol(b));

        let predicate = builder.push(Node::Atom(TokenId(9)));

        let ab = builder.push(Node::Relation {
            predicate,
            arguments: vec![a, b],
        });

        let ba = builder.push(Node::Relation {
            predicate,
            arguments: vec![b, a],
        });

        let root = builder.push(Node::Set(vec![ab, ba]));

        assert!(builder.finish(root).is_ok());
    }
}
