use super::{graph::IrGraph, id::TokenId};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Surface {
    Bytes(Vec<u8>),
    Tokens(Vec<TokenId>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IrDocument {
    pub graph: IrGraph,
    pub surface: Option<Surface>,
}

impl IrDocument {
    pub fn new(graph: IrGraph) -> Self {
        Self {
            graph,
            surface: None,
        }
    }

    pub fn with_surface(mut self, surface: Surface) -> Self {
        self.surface = Some(surface);
        self
    }
}
