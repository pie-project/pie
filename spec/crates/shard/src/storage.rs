//! The runtime owns retention. Storage owns the physical copies for one rank.
use batch::Refusal;
use device::{Bound, Device, Memory, Resource};
use spec_macros::{sketch, spec};
use state::{Snapshot, Version};
use validator::CheckedAttempt;

pub mod lifetime;
pub mod packing;
mod weights_io;

pub struct Copy {
    pub version: Version,
    pub resource: Resource,
    pub users: lifetime::Allocation,
}

/// The binding covers a logical image. Keep its owner alive through the last read.
pub(super) struct SourceLease {
    binding: command::Binding,
    assembly: tensor::parameter::Assembly,
    snapshot: weights::Snapshot,
    owner: std::sync::Arc<dyn weights::Sources>,
}

/// Access to exactly the versions checked for this invocation.
struct Authorized {
    store: std::sync::Arc<std::sync::Mutex<Records>>,
    device: std::sync::Weak<dyn Device>,
    projections: Vec<(tensor_ir::Value, tensor::parameter::Projection)>,
    sources: Option<std::sync::Arc<dyn weights::Sources>>,
    rank: topology::Rank,
}

struct Reserved {
    store: std::sync::Arc<std::sync::Mutex<Records>>,
    device: std::sync::Weak<dyn Device>,
    live: Vec<Bound>,
    sources: Vec<SourceLease>,
    leases: Vec<lifetime::UseId>,
}

impl device::Storage for Authorized {
    #[spec(
        "Match the requested assembly to the checked coordinates before loading. Check generation, layout, rank, factor planes, repetitions and fills. Pin sources and reserve for a cold cache including concurrent readers. Reject underfunded staging before admission."
    )]
    fn reserve(
        &self,
        demands: &[device::Demand],
        limits: &device::LoadLimits,
    ) -> Result<Box<dyn device::Reservation>, device::Error> {
        for demand in demands {
            if !self
                .projections
                .iter()
                .any(|(v, p)| v.0 == demand.value && demand.image.realizes(p))
            {
                return Err(device::Error::InvalidBinding);
            }
        }
        sketch! { r#"
            Verify destination windows and snapshot rights. Translate limits into a lossless weights::Environment.
            Group compatible resident demands by snapshot. Inspect materialize outputs and costs before reserving.
            Keep completion in shared storage and start weights_io::load once per missing image.
            Pin streamed sources without eagerly fetching the full logical table. Reserve each overlapping working set.
            Protect active readers through eviction. Roll back tentative leases on refusal and isolate partial writes.
        "# }
    }
}

impl device::Reservation for Reserved {
    fn resident(&self) -> &[Bound] {
        &self.live
    }

    #[spec(
        "Receive only resolved ranges after the device checked counts and active indices. Never infer an execution order or select a second batch.",
        "Keep every read pinned. Coalesce physical transfers only when the value, factors, snapshot, coordinates, rank and layout match. Preserve repeated destinations and valid row zero.",
        "A short read, cancellation or failed write invalidates dependents. Drain or isolate touched resources. Never request another admission during execution."
    )]
    fn fetch(
        &self,
        reads: Vec<device::Read>,
    ) -> std::pin::Pin<Box<dyn Future<Output = Result<(), device::Error>> + '_>> {
        sketch!(
            "Resolve the leased source. Use a ready copy or materialize missing ranges through weights_io::load. Finish after visibility. Retain leases through the final reader and report late errors."
        )
    }
}

/// Reservations retain the same instance-local copies and loads. Release the lock before I/O.
#[derive(Default)]
struct Records {
    copies: Vec<Copy>,
    sources: Vec<std::sync::Arc<dyn weights::Sources>>,
    pending: Vec<PendingLoad>,
}

/// The adapter retains a load across attempts and wakes the shard on completion.
struct PendingLoad {
    plan: std::sync::Arc<weights::VerifiedPlan>,
    completion: std::pin::Pin<Box<dyn std::future::Future<Output = Result<(), weights::Error>>>>,
}

#[derive(Default)]
#[spec(
    "Weight versions, retained state and temporary workspace have separate lifetimes and share one physical account."
)]
pub struct Storage {
    store: std::sync::Arc<std::sync::Mutex<Records>>,
    #[cfg(feature = "remote-state")]
    transport: Option<Box<dyn state_transfer::Transport>>,
}

#[spec(
    "A budget shortfall persists until reclaimed or revised. Reassignment inside a device is not a release."
)]
pub struct Pressure {
    pub actual: Memory,
    pub request_eviction: Vec<Version>,
}

#[spec(
    "Translate checked device demands into one weight contract. The graph has already chosen this rank's pieces. Preserve their origins, destination windows and order without partitioning again.",
    "Group compatible outputs for one load or a bounded expert bank. Only authorize lossless transforms. Reject an environment that cannot realize the layout within the current budget."
)]
fn materialize(
    slots: &[(command::Slot, tensor::parameter::Assembly)],
    sources: &dyn weights::Sources,
    environment: &weights::Environment,
) -> Result<weights::VerifiedPlan, weights::Error> {
    weights::plan(
        sources,
        &weight_contract(slots, environment.rank)?,
        environment,
    )
}

#[spec(
    "One named output per checked slot on the target rank. Retain an exact slot-to-output mapping. Read each original slice as a view, preserve its factors, then assemble the complete image before final packing."
)]
fn weight_contract(
    slots: &[(command::Slot, tensor::parameter::Assembly)],
    rank: u32,
) -> Result<weights::Contract, weights::Error> {
    sketch!(
        "Express the exact destination windows and zero fills. Refuse any unsupported assembly."
    )
}

impl Storage {
    #[cfg(feature = "remote-state")]
    pub fn with_transport(transport: Box<dyn state_transfer::Transport>) -> Self {
        Self {
            transport: Some(transport),
            ..Self::default()
        }
    }

    #[spec(
        "An address does not identify its contents. Validate versions, ranges and rights against live records."
    )]
    pub(super) fn bind(
        &mut self,
        checked: &CheckedAttempt<'_>,
        interface: &program::Interface,
        owner: Option<&std::sync::Arc<dyn weights::Sources>>,
        device: &std::sync::Arc<dyn Device>,
    ) -> Result<device::Arguments, Refusal> {
        sketch! { r#"
            Recheck each port, owner, state grant, readiness and generation. Keep callers and the result map here.
            Check channel rights and capacity per operation. Bind current channel and peer handles to the checked routes and epochs. Resolve authorized inputs.
            Preserve earlier users across remaps. Protect shared pages on write. Never infer exclusive control from an address.
            Bound this reservation by the granted budget. Supply an Authorized storage handle tied to the checked rank and projections. Bind only the images and ranges in the compiled interface. The device requests those images and reserves the declared workspace.
        "# }
    }

    #[spec(
        "Discarding the final retained copy requires runtime permission. Keep reservations promised to peers."
    )]
    pub fn reclaim(&mut self, device: &dyn Device, authorized: &[Version]) -> Pressure {
        sketch!(
            "Release idle recordings, workspace and reloadable copies. Report actual release units and retry remaining debt on completion."
        )
    }

    #[spec(
        "A failed or timed-out write isolates all dependent versions until earlier access is excluded."
    )]
    pub fn isolate(&mut self, resource: &Resource) -> Vec<Version> {
        sketch!(
            "Follow aliases and pending dependents. Prevent new readers and report every affected owner."
        )
    }

    #[spec("Moving private program state requires explicit export and import support.")]
    pub fn restore(&mut self, snapshot: &Snapshot, device: &dyn Device) -> Result<Copy, Refusal> {
        sketch!(
            "Protect ranges independently of registrations. Retain source and destination until completion or exclusion."
        )
    }
}
