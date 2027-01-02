//! Durations and byte sizes in configuration.

#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]

use spec_macros::{sketch, spec};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Bytes(pub u64);
pub struct InvalidUnit(pub String);

#[spec(
    "Parse an explicit quantity once at the application boundary. Reject overflow and unknown units."
)]
pub fn bytes(input: &str) -> Result<Bytes, InvalidUnit> {
    sketch!("Distinguish binary from decimal multiples. Keep zero distinct from an absent setting.")
}

#[spec("Durations must carry units and fit the representation exactly.")]
pub fn duration(input: &str) -> Result<std::time::Duration, InvalidUnit> {
    sketch!("Normalize the supplied duration without looking up any defaults.")
}
