//! Evidence for exactly the rows being compared, independent of physical storage.
use spec_macros::spec;
use std::sync::Arc;
use tensor::TensorType;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Source {
    Input(u32),
    Option(u32),
    Channel { port: u32, ordinal: u64 },
    History { port: u32, ordinal: u64 },
}

#[derive(Clone, Debug, Eq, PartialEq)]
#[spec(
    "The trusted producer attests exact logical contents. Use canonical typed bytes or a scoped immutable identity that cannot be rebound. A live handle, address, guest digest or matching shape cannot attest equality.",
    "For a prior state include all contributing history in order, or a verified identity for that history. A numeric version has meaning only within its issuing scope."
)]
pub enum Content {
    Canonical(Arc<[u8]>),
    Immutable {
        scope: u64,
        object: u64,
        revision: u64,
    },
}

#[derive(Clone, Debug, Eq, PartialEq)]
#[spec(
    "Use original logical coordinates in declared axis order. Include distinct occurrences, effective positions, time, visibility, routes, options and masks wherever they contribute. Omit physical padding, addresses, rank packing and unrelated requests.",
    "Bind consumed values including context read outside the requested prefix. An unused input or output head does not invalidate earlier state."
)]
pub struct Contribution {
    pub source: Source,
    pub tensor: TensorType,
    pub content: Content,
    pub coordinates: Vec<u64>,
}

#[derive(Clone, Debug)]
pub enum Inputs {
    /// In canonical logical order, independent of how many submissions produced the state.
    Known(Vec<Contribution>),
    Unknown,
}

impl Inputs {
    #[spec(
        "Missing evidence on either side prevents reuse, even for two unknown histories. An empty proven dependency set is distinct from missing evidence."
    )]
    pub fn matches(&self, requested: &Self) -> bool {
        matches!((self, requested), (Self::Known(a), Self::Known(b)) if a == b)
    }
}
