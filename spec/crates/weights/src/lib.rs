//! Compile, independently validate and execute a set of weight transformations.
//! The optional ztensor feature binds canonical files. Core contracts can use
//! files, host snapshots or already staged device buffers without a Pie runtime.

#![forbid(unsafe_code)]
#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]

mod algebra;
mod compile;
mod execute;
mod plan;
mod sources;
mod validate;

pub use algebra::{
    Contract, Definition, DestinationKind, Expr, Output, Partition, Placement, Unary,
};
pub use compile::{plan, plan_conversion};
pub use execute::{Bound, Buffer, Dispatch, Resources, execute};
pub use plan::{
    Allocation, Axis, Block, Environment, Evidence, Extent, Instance, Link, LoadProgram, Memory,
    Origin, Rule, Schedule, Slot, Step, Storage, Transfer, Transform, TransformId,
};
pub use sources::{Input, Location, Piece, Reachability, Schema, Snapshot, SourceId, Sources};
use spec_macros::spec;
pub use validate::VerifiedPlan;

#[cfg(feature = "ztensor")]
mod binding;
#[cfg(feature = "ztensor")]
mod cache;
#[cfg(feature = "ztensor")]
mod delivery;
#[cfg(feature = "ztensor")]
mod mapping;

#[cfg(feature = "ztensor")]
pub use binding::{Selection, parameter_from_header};
#[cfg(feature = "ztensor")]
pub use cache::{CacheKey, Pending, RepackCache};
#[cfg(feature = "ztensor")]
pub use delivery::{Cost, Destination};
#[cfg(feature = "ztensor")]
pub use ztensor::{Container, Resolver, Source};

#[cfg(feature = "ztensor")]
#[spec(
    "The single-slice conveniences are one-output calls to plan. Apply the same independent plan check before borrowing or delivering. Multiple outputs can share one request through Sources.",
    "One reader pins one version in its owner's namespace. Open a new reader for replacement. Concurrent reads, cache eviction and cancellation cannot retarget a live request.",
    "Only explicitly supplied roots and capabilities are visible. No directory discovery, environment settings, network policy or process-wide mounts.",
    "A change of placement preserves every logical coordinate, scalar bit pattern, factor role and group origin. No implicit casting, requantization or substitution of a different kernel.",
    "For every path, including a direct borrow, remote fetch or deferred first use, verify each required decoded range through ztensor against its original pinned header. Require full covering blocks and checked table pages, or the entire tensor if there is no table. A transfer checksum cannot replace this evidence.",
    "Validate the interpretation of the consumed values separately, including indices before dereference, packing tails, padding and factor fields. Widen the check when the layout requires it. Never infer validity of an alias from another interpretation.",
    "Coalesce adjacent or repeated reads only within one pinned source and cost bound. Preserve every requested result. Recheck after eviction unless matching evidence remains live. Fail on short reads, missing evidence, changed generation or unsupported semantics."
)]
pub struct Reader {
    snapshot: Snapshot,
    roots: Vec<Container>,
    bindings: binding::Bindings,
    cache: Option<Box<dyn RepackCache>>,
}

#[derive(Debug, PartialEq, Eq)]
#[spec(
    "Keep absence, ambiguity, incompatible requests, unavailable mappings and corrupt sources distinct. Preserve the source failure. Only Missing denotes absence. Every declared model parameter is required."
)]
pub enum Error {
    InvalidContract(String),
    InvalidPlan(String),
    Unsupported(String),
    Unavailable(String),
    SourceChanged(String),
    Integrity(String),
    InsufficientMemory,
    #[cfg(feature = "ztensor")]
    Source(ztensor::Error),
    InvalidRoot(usize),
    InvalidName(String),
    Duplicate(String),
    Missing(String),
    Ambiguous {
        name: String,
        roots: Vec<usize>,
    },
    UnknownType(String),
    Mismatch(String),
    InvalidSlice,
    InvalidLayout,
    UnsupportedLayout(String),
    Overflow,
    Destination,
}
