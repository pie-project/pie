//! State identity, layout, and compatibility rules.

#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]

use spec_macros::{sketch, spec};

mod identity;
pub use identity::*;
use std::ops::Range;
use tensor::{Layout, TensorType, parameter::Parameter};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Version {
    pub object: u64,
    pub revision: u64,
}

/// Logical state per rank. Physical compatibility is checked only after layout selection.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Requirement {
    pub schema: String,
    pub tensors: Vec<TensorType>,
    pub partition: String,
}

#[derive(Clone, Debug, Eq, PartialEq)]
#[spec(
    "Include the actual block width and code mapping in compatibility checks. For offset-binary KV one block covers one head. K and V have independent gains. For even head width N use gN_i4_f16_n. Store signed code + 8, even element in the low nibble, followed by one little-endian F16 per head."
)]
pub struct Format {
    pub schema: String,
    pub tensors: Vec<(TensorType, Layout)>,
    pub partition: String,
}

#[derive(Clone, Debug)]
#[spec(
    "Use actual typed graph inputs, positions and relevant history. A tokenizer set name or global digest cannot establish state equality. An embedding lookup or numeric token map read by the graph counts like any other parameter."
)]
pub struct Provenance {
    pub model: String,
    pub computation: u64,
    pub parameters: Vec<Parameter>,
    pub inputs: Inputs,
    pub numerical_rules: String,
}

#[spec(
    "A snapshot binds evidence to exactly its logical rows. Project a shorter stable range by deriving its full read set, including context beyond the cut. If that evidence is unavailable, use Unknown."
)]
pub struct Snapshot {
    pub version: Version,
    pub rows: Range<u64>,
    pub format: Format,
    pub provenance: Provenance,
}

#[derive(Clone, Debug)]
pub enum Access {
    Read,
    Append { max_rows: u64 },
    Replace,
    Truncate { keep: u64 },
    Remap { allowed_parents: Vec<Version> },
}

#[derive(Clone, Debug)]
pub struct Grant {
    pub prior: Version,
    pub rows: Range<u64>,
    pub access: Access,
    pub next: Option<Version>,
}

pub enum Compatibility {
    Exact,
    LosslessRedistribution,
    Incompatible,
}

#[spec(
    "Compatibility never grants access. The runtime checks permissions separately on every reuse."
)]
pub fn compare(saved: &Snapshot, required: &Snapshot) -> Compatibility {
    if saved.rows != required.rows || !saved.provenance.inputs.matches(&required.provenance.inputs)
    {
        return Compatibility::Incompatible;
    }
    sketch! { r#"
        Both snapshots describe the exact range being compared. For a shorter prefix establish its own full dependencies first, including context beyond the cut. Never truncate evidence by byte count.
        Check the requested range, model scope, computation, numerical rules and every contributing parameter version.
        Keep a dependency on a changed output head only if it contributed to this state.
        Allow a change of partition only with a lossless mapping for this schema.
    "# }
}
