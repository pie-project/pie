//! Requested calls, state access, and outputs for one graph.

#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]

use spec_macros::{sketch, spec};

mod split;
pub use split::*;
use state::{Grant, Version};
use std::ops::Range;
use tensor::{TensorType, parameter::Parameter};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GraphId(pub u64);
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Step {
    pub request: u64,
    pub ordinal: u64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Attempt(pub u64);
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Update {
    pub step: Step,
    pub effect: u32,
}

#[derive(Clone, Debug)]
pub enum Value {
    Bytes(std::sync::Arc<[u8]>),
    Resident {
        handle: u64,
        producer: Option<Attempt>,
        /// Optional trusted identity of the pinned logical value. Unknown permits execution but cannot prove a cache hit.
        content: Option<state::Content>,
    },
}

#[spec(
    "Positions are caller row positions. Additional coordinates, routing indices, validity, segments and visibility are typed graph inputs. Independent axes need not have equal lengths."
)]
pub struct Input {
    pub port: u32,
    pub tensor: TensorType,
    pub value: Value,
    pub positions: Vec<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Output {
    pub port: u32,
    pub rows: Range<u64>,
}

/// The runtime reserves effects in step order. A handle never supplies its own authority.
pub struct ChannelGrant {
    pub update: Update,
    pub port: u32,
    pub handle: u64,
    pub generation: u64,
    pub action: ChannelAction,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ChannelAction {
    Peek,
    Take,
    Put,
}

#[spec("Row positions, attention visibility, writes and returned rows may all differ.")]
pub struct Call {
    pub step: Step,
    pub owner: u64,
    pub inputs: Vec<Input>,
    pub options: Vec<(u32, Value)>,
    pub state: Vec<(Update, Grant)>,
    pub channels: Vec<ChannelGrant>,
    pub outputs: Vec<Output>,
}

#[spec(
    "One immutable group of authorized calls to a single registered graph. Calls cannot supply, choose or replace weights. Retry preserves step and row identity."
)]
pub struct Batch {
    graph: GraphId,
    attempt: Attempt,
    calls: Box<[Call]>,
    selections: Vec<Selection>,
}

impl Batch {
    #[spec("A call can request effects without asking for a tensor result.")]
    #[ensures(
        "Reject duplicate steps, mismatched grants and ambiguous output ownership. Bind each state and channel effect to its own ordinal."
    )]
    pub fn new(graph: GraphId, attempt: Attempt, calls: Vec<Call>) -> Result<Self, Invalid> {
        sketch!(
            "Start with no selections. Freeze the call order. Keep caller-supplied visibility. Leave derived packing masks, permutations and peer counts out of the batch."
        )
    }

    #[spec(
        "Choose at most one piece per original step for this attempt. Retain full calls for validation. Reject stale partitions, absent steps, duplicates and out-of-range pieces. Unselected calls run whole. Check predecessors before admission."
    )]
    pub fn select(self, selections: Vec<Selection>) -> Result<Self, Invalid> {
        sketch!(
            "Bind selections once to these exact calls. Preserve step and update identities across attempts."
        )
    }
    pub fn selections(&self) -> &[Selection] {
        &self.selections
    }

    pub fn graph(&self) -> GraphId {
        self.graph
    }
    pub fn attempt(&self) -> Attempt {
        self.attempt
    }
    pub fn calls(&self) -> &[Call] {
        &self.calls
    }
}

#[derive(Debug)]
pub struct Invalid(pub String);

#[spec("Each packed span maps back to the caller's original rows.")]
pub struct RowMap {
    pub step: Step,
    pub original: Range<u64>,
    pub packed: Range<u64>,
}

pub enum Source {
    Input {
        step: Step,
        port: u32,
    },
    /// Derived solely from the registered graph.
    Parameter(Parameter),
    State(Version),
    Result {
        step: Step,
        output: Output,
    },
    Effect(Update),
    Option {
        step: Step,
        port: u32,
    },
    Channel {
        step: Step,
        port: u32,
    },
}

/// Logical row ordinals into this attempt's packed rows. Never sent to a device.
pub struct ExchangeRows {
    pub group: u32,
    pub order: u64,
    pub row_order: Vec<u64>,
}

/// Supplied data for a specialized graph input, with independent caller attribution in Mapping.
pub struct Argument {
    pub port: u32,
    pub tensor: TensorType,
    pub value: Value,
}

pub struct Mapping {
    pub exchanges: Vec<ExchangeRows>,
    pub attempt: Attempt,
    pub rows: Vec<RowMap>,
    /// Rank graph port to original caller. Several spans can feed one port.
    pub ports: Vec<(u32, Source)>,
    /// Every rank operation with an observable update maps back to its affected steps.
    pub effects: Vec<(u32, Update)>,
}

/// Advisory only. A preference cannot add a legal choice or remove one.
#[derive(Default, Clone, Copy)]
pub struct Hints {
    pub preferred_rows: Option<std::num::NonZeroU32>,
}

/// Verified bounds for one loaded graph. The runtime chooses calls within
/// them. Recording coverage and current free bytes do not define these limits.
pub struct Limits {
    pub graph: GraphId,
    pub supported_options: Vec<Vec<u32>>,
    pub input_bounds: Vec<(u32, TensorType)>,
    pub constraints: Vec<Constraint>,
    pub state_requirements: Vec<state::Requirement>,
    pub splits: Vec<Split>,
}

#[spec("A confirmed zero count differs from a count the device has yet to report.")]
pub enum Outcome<T> {
    Confirmed(T),
    NeverStarted,
    Failed,
    Uncertain,
}

pub struct Commit {
    pub version: Version,
    pub actual_rows: u64,
}

#[spec("An early result may feed authorized dependent work. It cannot publish an update.")]
pub struct Pending {
    pub step: Step,
    pub output: Output,
    pub value: Value,
}

pub struct Release(pub Vec<Version>);

/// A live report for admission. The shard must still reserve concurrent use.
pub struct Capacity {
    pub device: u64,
    pub committed_bytes: u64,
    pub limit_bytes: u64,
    pub releasable_bytes: u64,
    pub release_unit_bytes: u64,
    pub available_submissions: usize,
    pub eviction_requests: Vec<Version>,
}

impl Capacity {
    #[spec("A budget reduction leaves debt until bytes are actually released.")]
    #[ensures(|out| (*out == 0) == (self.committed_bytes <= self.limit_bytes))]
    pub fn debt_bytes(&self) -> u64 {
        self.committed_bytes.saturating_sub(self.limit_bytes)
    }
}

/// Optional diagnostics from real requests. Overlapping intervals are not additive.
/// Service is elapsed worker time from handoff through group completion, including peer waits.
/// Queueing before handoff belongs to the runtime. None means unobserved.
#[derive(Default)]
pub struct Timings {
    pub service: Option<std::time::Duration>,
    pub specialization: Option<std::time::Duration>,
    pub compilation: Option<std::time::Duration>,
    pub native_build: Option<std::time::Duration>,
    pub execution: Option<std::time::Duration>,
    pub transfer: Option<std::time::Duration>,
    pub graph_hits: u64,
    pub graph_misses: u64,
    pub program_hits: u64,
    pub program_misses: u64,
    pub native_builds: u64,
    pub replays: u64,
}

#[spec("Report failures even when independent updates in the same batch succeeded.")]
pub struct Report {
    pub timings: Option<Box<Timings>>,
    pub attempt: Attempt,
    pub outputs: Vec<(Step, Output, Outcome<Value>)>,
    /// Whole updates only. A piece may instead report private row contributions.
    pub updates: Vec<(Update, Outcome<Commit>)>,
    pub fragments: Vec<(Fragment, Outcome<Version>)>,
    pub channels: Vec<(Update, Outcome<Option<Value>>)>,
    pub failures: Vec<(Step, Refusal)>,
}

pub enum Refusal {
    Invalid(Invalid),
    /// No valid program fits this compilation ceiling. Waiting for a release cannot change it.
    WorkspaceLimit,
    NeedsCapacity {
        additional_bytes: u64,
    },
    Unsupported {
        operation: String,
        inputs: Vec<TensorType>,
        outputs: Vec<TensorType>,
        target: String,
    },
    Unavailable,
    Stale,
    Build(String),
    Failed(String),
}

#[test]
fn untimed_service_is_distinct_from_zero_duration() {
    assert!(Hints::default().preferred_rows.is_none());
    let report = Report {
        timings: None,
        attempt: Attempt(1),
        outputs: vec![],
        updates: vec![],
        fragments: vec![],
        channels: vec![],
        failures: vec![],
    };
    assert!(report.timings.is_none());
    assert!(Timings::default().service.is_none());
}
