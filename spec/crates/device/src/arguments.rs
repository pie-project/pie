//! A program invocation contains no caller IDs or scheduling policy.
use crate::{Bound, Dependency, Error, Resource};
use command::{Binding, Slot};
use spec_macros::spec;
use std::{pin::Pin, sync::Arc};
use tensor::{TensorType, parameter::Assembly};

use topology::{Exchange, Route};

pub struct Input {
    pub port: u32,
    pub tensor: TensorType,
    pub resource: Resource,
    pub ready_after: Vec<Dependency>,
}

/// One permitted logical range. The shard retains the corresponding owner and version.
pub struct StateGrant {
    pub port: u32,
    pub operation: u32,
    pub prior: u32,
    pub next: Option<u32>,
    pub rows: std::ops::Range<u64>,
    pub resource: Resource,
    pub ready_after: Vec<Dependency>,
}

/// The device stages messages. Publication remains with the runtime.
pub struct ChannelGrant {
    pub port: u32,
    pub operation: u32,
    pub action: program::Channel,
    pub channel: Resource,
    pub capacity: u64,
    pub ready_after: Vec<Dependency>,
}

pub struct Arguments {
    /// Upper bound on this reservation. The shared live account can still refuse it.
    pub budget_bytes: u64,
    pub channels: Vec<ChannelGrant>,
    pub inputs: Vec<Input>,
    pub state: Vec<StateGrant>,

    pub routes: Vec<(Route, Exchange, Resource)>,
    pub storage: Arc<dyn Storage>,
}

/// One opened path's load constraints. These never enter tensor specialization.
pub struct LoadLimits {
    pub alignment: u64,
    pub max_tile_bytes: u64,
    pub scratch_bytes: u64,
    pub actions: Vec<command::Opcode>,
    pub transforms: Vec<(program::Revision, Vec<command::Access>)>,
}

pub struct Demand {
    pub value: u32,
    pub slot: Slot,
    pub image: Assembly,
    pub binding: Binding,
    pub simultaneous_bytes: u64,
}

#[spec(
    "Reserve only authorized images. Include the worst cold selection, readback, live readers, integrity checks, staging and overlap. A refusal releases tentative leases before admission."
)]
pub trait Storage {
    fn reserve(
        &self,
        demands: &[Demand],
        limits: &LoadLimits,
    ) -> Result<Box<dyn Reservation>, Error>;
}

/// A resolved source range after count, index and access validation.
pub struct Read {
    pub source: Slot,
    pub bytes: std::ops::Range<u64>,
    pub destination: Bound,
}

#[spec(
    "Execute only the requested reads under this reservation. The device sequences producers and consumers. Storage may choose a copy or fetch missing ranges. No mid-flight admission or implicit execution of a second graph."
)]
pub trait Reservation {
    fn resident(&self) -> &[Bound];
    fn fetch(&self, reads: Vec<Read>) -> Pin<Box<dyn Future<Output = Result<(), Error>> + '_>>;
}
