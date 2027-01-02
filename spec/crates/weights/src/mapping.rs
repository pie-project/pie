//! Private geometry for one delivery. No device instructions or rank decisions.
use crate::{Cost, Error, Reader};
use spec_macros::{sketch, spec};
use tensor::{
    Invalid, Plane,
    parameter::{Parameter, ParameterSlice},
};
use ztensor::{Container, Header};

#[spec(
    "Keep every read tied to the selected root, original header and immutable generation. The decoded ranges include all structural dependencies of the selected values.",
    "For a fixed reader and request the bound covers every legal path, including a cold cache, failed borrow and an asynchronous read. Refuse an unbounded mapping before writing.",
    "Use bounded runs for contiguous, strided and gathered fields. Fold repeated ranges without dropping a destination. Validate every composed view against its parent and check physical endpoints after splitting or merging.",
    "Parallelism, read-ahead and rate estimates stay local to the reader. Overlap verification with independent work only. Never consume an unverified field or free a buffer while any reader still uses it."
)]
pub(super) struct Mapping<'a> {
    pub root: &'a Container,
    pub header: &'a Header,
    pub request: &'a ParameterSlice,
    pub planes: Vec<Plane>,
    pub cost: Cost,
}

impl Reader {
    pub(super) fn mapping<'a>(&'a self, request: &'a ParameterSlice) -> Result<Mapping<'a>, Error> {
        let name = &request.parameter.name;
        let planes = project(self.parameter(name)?, request)?;
        let (root, header) = self.source(name)?;
        let cost = measure(header, request, &planes)?;
        let plan = Mapping {
            root,
            header,
            request,
            planes,
            cost,
        };

        Ok(plan)
    }
}

#[spec(
    "Require the entire bound parameter, including version, original shape and exact recursive dtype. Equal byte counts cannot establish compatibility.",
    "Select codes and every recursive gain, bias or zero point by full path in the original coordinate system. A cut across groups includes every intersecting factor without restarting the grid."
)]
fn project(bound: &Parameter, request: &ParameterSlice) -> Result<Vec<Plane>, Error> {
    if bound != &request.parameter {
        return Err(Error::Mismatch(request.parameter.name.clone()));
    }
    bound.tensor.planes(&request.slice).map_err(geometry)
}

fn geometry(error: Invalid) -> Error {
    match error {
        Invalid::Overflow => Error::Overflow,
        Invalid::Slice => Error::InvalidSlice,
        Invalid::UnsupportedPacking(id) => Error::UnsupportedLayout(id),
        _ => Error::InvalidLayout,
    }
}

#[spec(
    "Match the exact source layout and codec to the destination packing before accepting a size. Check support even when a cached result or equal byte count exists.",
    "Require each selected path exactly once. Use Layout::span for the smallest destination window, including gaps and tile padding. Check actual bit endpoints, strides, permutations and record boundaries with checked arithmetic.",
    "Plan from headers alone. Bound simultaneously live verification units, table pages, codec frames, index checks, input and output staging, scratch and concurrent reads. Include cache validation and any overlap during retry. Charge shared storage once.",
    "A proper empty slice has zero payload and needs no I/O. A full empty tensor may still have scalar factors. A representation that drops them is unsupported."
)]
fn measure(header: &Header, request: &ParameterSlice, planes: &[Plane]) -> Result<Cost, Error> {
    let destination_bytes = request
        .layout
        .span(&request.parameter.tensor, &request.slice)
        .map_err(geometry)?;
    sketch! { r#"
        Match the source arrays and roles to the projected planes, or require an exact record mapping.
        Bound any data-dependent work from the declarations. Widen reads with Header::verification_range.
        Stream large units in passes if needed. Report the maximum live temporary bytes together with destination_bytes.
    "# }
}

impl Mapping<'_> {
    #[spec(
        "Map from original coordinates through the declared file layout to the requested layout. Preserve bits, including signed zero and NaN payloads, and the exact association between each code and its factors.",
        "Dense and permuted reads respect the stored axis order and per-array padding. Packed rows can start inside a byte. Select just the requested fields and repack tails. Ternary digit positions follow the declared packing.",
        "For CSR, check the required pointer and column structure before following it. Preserve explicit values and materialize missing coordinates as logical zero. Decline any unsupported interpretation or packing.",
        "Physical transpose, strides, tiles and interleaved records must have an exact inverse on logical values. Never infer a lane permutation from tile dimensions or a record from its length. Reject a cut that would regroup factors.",
        "Match named packings by the full agreed rule. A tiled affine U4 mapping reorders both factor planes with the codes, including partial final row bands. A staged ternary record preserves its trit order and trailing gain. Count a shared or interleaved factor only once.",
        "Each destination field has one producer. Combine sub-byte fields before writing. Zero packing tails and physical padding. Keep source padding and unrelated fields out of the output."
    )]
    pub(super) fn check_mapping(&self) -> Result<crate::VerifiedPlan, Error> {
        sketch!(
            "Call weights::plan with one output for the original view. Use the same projection, integrity rules and repack cache as a multi-output request. Require agreement on destination span and scratch bounds."
        )
    }
}

#[cfg(test)]
mod tests;
