//! Layouts describe decoded bytes. A descriptor never changes what a code means.
use crate::{Error, Header};
use dtype::Scalar;
use spec_macros::{sketch, spec};
use std::ops::Range;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Layout {
    Permuted(Vec<u32>),
    Csr {
        nonzeros: u64,
        index: Index,
    },
    /// Preserve all layout-specific fields as deterministic CBOR.
    Extension {
        id: String,
        fields: Vec<u8>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Index {
    U32,
    U64,
}

#[spec("One internal scalar array. It has no name, shard or independent manifest entry.")]
pub struct Array {
    pub role: crate::term::Role,
    pub leaf: Scalar,
    pub shape: Vec<u64>,
    pub decoded: Range<u64>,
}

#[spec(
    "Start each array at the next 256-byte boundary, including empty arrays. Pack continuously across rows and groups. A t3 byte holds up to five digits, least significant first. Do not align the final end."
)]
#[ensures(
    "Compute mathematical bit counts before narrowing to bytes. Reject endpoints beyond u64."
)]
pub fn array_range(previous_end: u64, count: u64, leaf: &Scalar) -> Result<Range<u64>, Error> {
    let start = previous_end
        .checked_next_multiple_of(256)
        .ok_or(Error::InvalidRange)?;
    if !crate::term::v5_leaf(*leaf) {
        return Err(Error::InvalidTerm(leaf.to_string()));
    }
    let length = match leaf {
        Scalar::T3 => u128::from(count.div_ceil(5)),
        _ => (u128::from(count) * u128::from(leaf.bits().map_err(|_| Error::InvalidIndex)?))
            .div_ceil(8),
    };
    let end = u64::try_from(u128::from(start) + length).map_err(|_| Error::InvalidRange)?;
    Ok(start..end)
}

#[spec(
    "Digit i has weight 3^i and denotes the value digit − 1. A partial final byte has zero unused digits. Reset only between arrays.",
    "Apply this rule to dense and permuted arrays in stored order and to explicit CSR values. Missing CSR entries have numeric value zero."
)]
pub fn trits(count: u64, bytes: &[u8]) -> Result<impl Iterator<Item = i8> + '_, Error> {
    if bytes.len() as u64 != count.div_ceil(5) {
        return Err(Error::InvalidPayload);
    }
    let groups = bytes
        .iter()
        .copied()
        .zip((0..count).step_by(5))
        .map(move |(b, i)| (b, (count - i).min(5) as u32));
    if groups.clone().any(|(b, n)| b >= 3_u8.pow(n)) {
        return Err(Error::InvalidPayload);
    }
    Ok(groups.flat_map(|(b, n)| (0..n).map(move |i| ((b / 3_u8.pow(i)) % 3) as i8 - 1)))
}

impl Header {
    #[spec(
        "Consume the complete v5 §2 term. Rank is 0–64. A scalar has rank zero. Dimension products fit u64 and any zero axis makes the product zero.",
        "Require lowercase leaves, canonical positive decimals, integer widths 1–64 and at most eight groups per path. Resolve both recursive factors at their parent group coordinates.",
        "Consecutive groups divide the final axis exactly. Tile height is at least two. Keep partial tiles at both edges. Row drops one axis. Tensor produces a scalar even for empty codes.",
        "A versioned type requires an explicit layout. An unknown ID is distinct from a malformed term."
    )]
    #[ensures(
        "Dense order visits codes, gains and offsets recursively. A permutation covers every axis of a leaf exactly once, outermost first."
    )]
    #[ensures(
        "CSR requires a rank-two leaf representing zero. Lay out M+1 pointers, nnz columns and nnz values. All indices and pointers must fit the declared width."
    )]
    #[ensures(
        "The last array end equals decoded length. Reject known invalid combinations. Report unsupported interpretation for unknown layouts or types."
    )]
    pub fn arrays(&self) -> Result<Vec<Array>, Error> {
        sketch!(
            "Validate the typed header against v5. Use dtype grouping rules to project factors. Derive each logical plane and its stored axis order. Use array_range for every array, even empty ones."
        )
    }

    #[spec(
        "Use trits for every standard t3 array. Validate every unused high bit, inter-array gap and boolean. Multi-byte leaves are little-endian. All padding is zero.",
        "CSR pointers start at zero, never decrease and end at nnz. Columns strictly increase within each row and lie below N. Explicit zeros are legal, missing entries mean zero."
    )]
    pub fn check_contents(&self, decoded: &[u8]) -> Result<(), Error> {
        sketch!(
            "Check exact size and every pointer before following it. Check rows independently, including empty ones."
        )
    }
}
