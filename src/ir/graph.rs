use super::{
    error::IrError,
    id::{NodeId, SymbolId, TokenId},
    node::Node,
};

/// A rooted DAG stored in child-before-parent order. Every node is reachable
/// from the root; symbolic references carry a name and do not add DAG edges.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IrGraph {
    nodes: Vec<Node>,
    symbols: Vec<Vec<TokenId>>,
    root: NodeId,
}

impl IrGraph {
    pub fn root(&self) -> NodeId {
        self.root
    }

    pub fn node(&self, id: NodeId) -> Option<&Node> {
        self.nodes.get(id.index())
    }

    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    pub fn symbol(&self, id: SymbolId) -> Option<&[TokenId]> {
        self.symbols.get(id.index()).map(Vec::as_slice)
    }

    pub fn symbols(&self) -> &[Vec<TokenId>] {
        &self.symbols
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }
}

/// Builds an arena and checks its structural invariants at [`Self::finish`].
#[derive(Debug, Default)]
pub struct IrBuilder {
    nodes: Vec<Node>,
    symbols: Vec<Vec<TokenId>>,
}

impl IrBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, node: Node) -> NodeId {
        let id = NodeId(u32::try_from(self.nodes.len()).expect("IR node capacity exceeded"));

        self.nodes.push(node);

        id
    }

    pub fn intern_symbol(&mut self, tokens: &[TokenId]) -> SymbolId {
        if let Some(index) = self
            .symbols
            .iter()
            .position(|symbol| symbol.as_slice() == tokens)
        {
            return SymbolId(index as u32);
        }

        let id = SymbolId(u32::try_from(self.symbols.len()).expect("IR symbol capacity exceeded"));

        self.symbols.push(tokens.to_vec());

        id
    }

    pub fn finish(self, root: NodeId) -> Result<IrGraph, IrError> {
        let graph = IrGraph {
            nodes: self.nodes,
            symbols: self.symbols,
            root,
        };

        graph.validate()?;

        Ok(graph)
    }
}

impl IrGraph {
    pub fn validate(&self) -> Result<(), IrError> {
        if self.root.index() >= self.nodes.len() {
            return Err(IrError::InvalidRoot(self.root));
        }

        // Validate structural references and symbols.
        for (index, node) in self.nodes.iter().enumerate() {
            let id = NodeId(index as u32);

            for child in node.children() {
                if child.index() >= index {
                    return Err(IrError::InvalidChild { parent: id, child });
                }
            }

            if let Node::Symbol(symbol) | Node::Reference(symbol) = node
                && symbol.index() >= self.symbols.len()
            {
                return Err(IrError::InvalidSymbol {
                    node: id,
                    symbol: *symbol,
                });
            }
        }

        // Validate reachability from the root.
        let mut reachable = vec![false; self.nodes.len()];

        reachable[self.root.index()] = true;

        for index in (0..self.nodes.len()).rev() {
            if !reachable[index] {
                continue;
            }

            for child in self.nodes[index].children() {
                reachable[child.index()] = true;
            }
        }

        if let Some(index) = reachable.iter().position(|&visited| !visited) {
            return Err(IrError::UnreachableNode(NodeId(index as u32)));
        }

        Ok(())
    }
}
