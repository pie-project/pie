//! The application supplies trusted implementations. A descriptor in a file
//! can select an exact ID only within this set. Opening an index runs no extension.
use crate::Error;
use spec_macros::{sketch, spec};
use std::{
    io::{Read, Write},
    sync::Arc,
};

#[spec(
    "A layout accepts only its declared type IDs or standard terms. Check shape, block geometry and every field before deriving the decoded length.",
    "Check contents before interpreting values. No layout can override value semantics or depend on names, file positions, metadata or another tensor."
)]
pub trait LayoutHandler: Send + Sync {
    fn id(&self) -> &str;
    fn decoded_length(&self, term: &str, shape: &[u64], fields: &[u8]) -> Result<u64, Error>;
    fn validate(
        &self,
        term: &str,
        shape: &[u64],
        fields: &[u8],
        decoded: &[u8],
    ) -> Result<(), Error>;
}

#[spec(
    "Codecs transform bytes alone. A round trip preserves every decoded byte, including padding. No external dictionaries or implicit conversion are allowed.",
    "The container bounds input and output, checks exact consumption and production, and verifies decoded checksums independently."
)]
pub trait Codec: Send + Sync {
    fn id(&self) -> &str;
    fn encode(&self, decoded: &mut dyn Read, stored: &mut dyn Write) -> Result<(), Error>;
    fn decode(&self, stored: &mut dyn Read, decoded: &mut dyn Write) -> Result<(), Error>;
}

#[derive(Default)]
pub struct Extensions {
    layouts: Vec<Arc<dyn LayoutHandler>>,
    codecs: Vec<Arc<dyn Codec>>,
}

impl Extensions {
    #[spec(
        "The empty set enables only built-ins. Freeze exact versioned IDs per reader or writer. Reject malformed IDs, duplicate registrations within a category and overrides of the reserved zt. namespace."
    )]
    pub fn new(
        layouts: Vec<Arc<dyn LayoutHandler>>,
        codecs: Vec<Arc<dyn Codec>>,
    ) -> Result<Self, Error> {
        sketch!(
            "Validate each registry independently before making either available. A missing handler affects only operations requiring it."
        )
    }
}
