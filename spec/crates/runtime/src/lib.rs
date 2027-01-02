//! Schedules requests, owns logical state, and decides what to publish or retry.

#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]

use spec_macros::{sketch, spec};

pub mod actor;
mod genmap;
mod scheduler;
pub mod state_store;

use batch::{Attempt, Batch, Call, GraphId, Limits, Refusal, Report, Step};
use state::Version;
use std::sync::Arc;

#[spec("This port exposes logical work only. The server binds it to the worker's shard group.")]
pub trait Group {
    type Ready;
    type Running;
    /// Read a local registration hint. No peer traffic, speculative attempts or reservations.
    fn hints(&self, _graph: GraphId) -> batch::Hints {
        batch::Hints::default()
    }
    fn prepare(&self, batch: Arc<Batch>) -> impl Future<Output = Result<Self::Ready, Refusal>>;
    fn submit(&self, prepared: Self::Ready) -> impl Future<Output = Self::Running>;
    fn available(running: &Self::Running) -> &[batch::Pending];
    fn complete(&self, running: Self::Running) -> impl Future<Output = Report>;
    fn cancel(&self, attempt: Attempt);
    fn budget(&self, device: u64, bytes: u64) -> batch::Capacity;
    fn release(&self, grant: batch::Release);
}

#[spec(
    "Only the application can report accepted tokens. Measurements exclude guesses about guest intent."
)]
pub struct Measurements {
    pub timings: Option<batch::Timings>,
    pub completed_rows: u64,
    pub queue_time: Option<std::time::Duration>,
    pub first_output: Option<std::time::Duration>,
    pub waiting: usize,
}

pub struct Options {
    /// Disabled unless the caller opts into passive timing of actual work.
    pub observe_timings: bool,
    pub pending_limit: usize,
    pub max_in_flight: usize,
}

#[spec(
    "The runtime owns its tasks. Handles remain closed when a worker with the same name replaces it."
)]
pub struct Runtime<G: Group> {
    group: G,
    scheduler: scheduler::Scheduler,
    options: Options,
}

#[derive(Clone)]
pub struct Handle {
    inbox: Arc<dyn Mailbox>,
    owner: u64,
}
trait Mailbox {
    fn send(&self, event: scheduler::Event) -> Result<(), Closed>;
}
pub struct Closed;
pub enum RequestError {
    Closed,
    Denied,
    Invalid(String),
    Refused(Refusal),
    Uncertain,
}
pub enum Edit {
    Fork,
    Truncate(u64),
    Select {
        parents: Vec<Version>,
        indices: batch::Value,
    },
    Discard,
}

pub struct Reply {
    pub outputs: Vec<(batch::Output, batch::Value)>,
    pub versions: Vec<Version>,
}

impl<G: Group> Runtime<G> {
    #[spec(
        "Create worker-local services. No process-wide registry, default algorithm or synthetic request."
    )]
    pub fn start(group: G, options: Options, models: Vec<Limits>) -> Self {
        sketch!(
            "Create mailboxes and exchange narrow handles first. Start supervised tasks with conservative admission. Supply Group::hints for the registered graph at selection. Only when options.observe_timings is set, observe elapsed service across group handoff and completion. Keep queueing separate. Do not require any optional breakdown."
        )
    }

    #[spec("Only the host's authenticated principal can receive a handle scoped to its rights.")]
    pub fn handle(&self, owner: u64) -> Result<Handle, Closed> {
        sketch!(
            "Bind the principal to this instance and its current mailbox. Never look up a replacement by name."
        )
    }

    #[spec(
        "Apply one external target per physical device. A smaller limit cannot revoke peer reservations."
    )]
    #[ensures(
        "Revisit pressure as work drains. Only the runtime can authorize losing a retained state."
    )]
    pub fn budget(&self, device: u64, bytes: u64) -> batch::Capacity {
        sketch!(
            "Request reclamation through the group. Adjust admission and authorize eviction of selected versions."
        )
    }

    #[spec("Report observed progress independently of any guest-provided service metrics.")]
    pub fn measurements(&self) -> Measurements {
        sketch!(
            "Report completed work even when all timing is off. Never issue work to collect a sample."
        )
    }

    #[spec(
        "Stop admission before draining. Keep completion handling alive until all unsafe access is excluded."
    )]
    pub async fn shutdown(self) {
        sketch!(
            "Cancel or finish accepted calls, settle effects, stop actors and join only this runtime's tasks."
        )
    }
}

impl Handle {
    #[spec(
        "Advertise a registered graph only after the group confirms checked limits and ownership."
    )]
    #[ensures(
        "Deny registrations beyond this guest’s compile and cache limits. Reuse grants no new access."
    )]
    pub async fn register(&self, limits: Limits) -> Result<(), RequestError> {
        sketch!(
            "Install the handle under the correct guest and model version. Apply compile and cache quotas."
        )
    }

    #[spec(
        "Authorization is checked on every request, including registered graphs and cache hits."
    )]
    #[ensures("Deliver only the requested outputs and confirmed state changes for this step.")]
    pub async fn call(&self, graph: GraphId, call: Call) -> Result<Reply, RequestError> {
        sketch!(
            "Validate the bound owner and registered limits. Send work and suspend the caller, leaving the scheduler free."
        )
    }

    #[spec("A cancelled caller can stop waiting before its outstanding writes have settled.")]
    pub fn cancel(&self, step: Step) -> Result<(), Closed> {
        sketch!("Suppress delivery and notify the group. Do not infer rollback or storage release.")
    }

    #[spec(
        "State operations have no search semantics. Remapping can use an authorized device result."
    )]
    pub async fn edit(
        &self,
        version: Version,
        operation: Edit,
    ) -> Result<Vec<Version>, RequestError> {
        sketch!(
            "Check ownership and bounds. Isolate writes to children of the same parent and publish only confirmed results."
        )
    }
}

#[cfg(feature = "web")]
#[spec("Run scheduler tasks on the supplied browser platform without blocking callbacks.")]
pub fn drive(runtime: &Handle, platform: &impl web::Platform) {
    sketch!("Register instance-local progress through the browser task interface.")
}
