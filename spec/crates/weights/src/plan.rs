//! A host schedule links immutable command batches to weight declarations.
use crate::{Input, Placement};
use spec_macros::spec;
use std::{ops::Range, sync::Arc};
use tensor::{Layout, TensorType, parameter::ParameterSlice};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Memory {
    pub persistent: u64,
    pub scratch: u64,
    pub host_staging: u64,
    pub alignment: u64,
}

/// Actions, trusted transforms and limits granted by one caller for this load.
/// The caller projects these from its own executor. No hardware discovery,
/// graph partitioning, driver types or device dependencies are needed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Environment {
    pub revision: String,
    pub rank: u32,
    pub alignment: u64,
    pub actions: Vec<command::Opcode>,
    pub transforms: Vec<Transform>,
    /// Largest single tile the caller permits a transform to bind.
    /// A large output may require many tiles. Zero permits no nonempty tile.
    pub max_tile_bytes: u64,
    pub scratch_limit: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[spec(
    "The trusted environment resolves a unique revisioned ID to exact operand roles, layouts, group geometry, numerical semantics, write footprint and workspace. Check every binding. A schedule cannot certify its own operation.",
    "A repack preserves every encoded field. A numerical kernel must implement an explicit expression including its intermediate precision, rounding, range checks and reduction domain."
)]
pub struct Transform {
    pub implementation: TransformId,
    pub access: Vec<command::Access>,
    /// In ABI argument order. The ABI alone cannot distinguish equal-shaped factors.
    pub roles: Vec<String>,
    pub rule: Rule,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransformId {
    pub name: String,
    pub revision: String,
}

/// This table travels with the graph. KernelId indexes transforms in this exact order.
pub struct LoadProgram {
    pub graph: Arc<command::CommandGraph>,
    pub transforms: Vec<Transform>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Rule {
    Repack,
    Conversion(String),
}

#[derive(Clone, Copy)]
pub struct Axis {
    pub count: u64,
    pub stride_bytes: u64,
}

#[spec(
    "Use base plus the sum of index times stride. Include field width and gaps in endpoint checks."
)]
pub struct Extent {
    pub base: u64,
    pub axes: Vec<Axis>,
    pub width_bytes: u64,
}

pub struct Allocation {
    pub tensor: TensorType,
    pub layout: Layout,
    pub bytes: Range<u64>,
    pub storage: Storage,
    pub parent: Option<usize>,
    /// Each partial view retains every original factor projection.
    pub views: Vec<(tensor::Slice, ParameterSlice)>,
}

pub enum Storage {
    Persistent,
    External(u64),
    Scratch,
    Staging,
}

/// Read-only binding table for comparison with the consumer before reservation.
pub struct Slot {
    pub name: String,
    pub placement: Placement,
    pub buffer: usize,
}

/// A run retains both declarations even when adjacent transfers become one DMA.
pub struct Transfer {
    pub input: usize,
    pub piece: usize,
    pub from: Extent,
    pub buffer: usize,
    pub to: Extent,
}

/// Plan-local slot to weight storage. A template substitutes the instance first.
pub struct Link {
    pub binding: command::Binding,
    pub storage: Origin,
}

pub enum Origin {
    Allocation(usize),
    Source { input: usize, piece: usize },
}

/// Evidence is checked against the final command and never executed.
pub struct Evidence {
    pub command: usize,
    pub runs: Vec<Transfer>,
    pub definition: String,
}

#[spec(
    "Only source reads, typed literals, command batches and finalization belong to the host schedule. Read into bounded staging. A staged device source can bind directly to a command.",
    "Each batch is an immutable load program. Keep original piece and field evidence for every merged copy and transform. Never translate or select another implementation after verification.",
    "Finalize exactly once per public slot after the producing work succeeds. A stream may retire storage after acknowledgement. Retain other outputs through publication, including tied storage."
)]
pub enum Step {
    Read {
        runs: Vec<Transfer>,
    },
    Constant {
        buffer: usize,
        bytes: Arc<[u8]>,
    },
    Run {
        program: Arc<LoadProgram>,
        links: Vec<Link>,
        evidence: Vec<Evidence>,
    },
    Finalize {
        slot: usize,
    },
}

/// In a template, local indices map to global declarations through each row.
/// Extents are relative to the rebound pieces and allocations.
pub struct Instance {
    pub inputs: Vec<usize>,
    pub buffers: Vec<usize>,
    pub slots: Vec<usize>,
}

pub enum Block {
    Steps(Vec<Step>),
    Template {
        body: Vec<Step>,
        rows: Vec<Instance>,
    },
}

pub struct Schedule {
    pub inputs: Vec<Input>,
    pub allocations: Vec<Allocation>,
    pub slots: Vec<Slot>,
    pub blocks: Vec<Block>,
    pub memory: Memory,
}
