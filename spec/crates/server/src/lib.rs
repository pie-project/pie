//! Connects the runtime, hosts, and shard group for services and embedded apps.

#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]

use spec_macros::{sketch, spec};

pub mod services;
use batch::{Attempt, Batch, GraphId, Refusal, Report};
use inferlet_host::Host;
use model::Model;
use shard::ShardGroup;
use std::sync::Arc;
use units::Bytes;

pub struct Port(Arc<ShardGroup>);

impl runtime::Group for Port {
    type Ready = shard::Ready;
    type Running = shard::Running;

    fn hints(&self, graph: GraphId) -> batch::Hints {
        self.0.hints(graph)
    }

    async fn prepare(&self, batch: Arc<Batch>) -> Result<Self::Ready, Refusal> {
        self.0.prepare(batch).await
    }
    async fn submit(&self, ready: Self::Ready) -> Self::Running {
        self.0.submit(ready).await
    }
    fn available(running: &Self::Running) -> &[batch::Pending] {
        &running.available
    }
    async fn complete(&self, running: Self::Running) -> Report {
        self.0.complete(running).await
    }
    fn budget(&self, device: u64, bytes: u64) -> batch::Capacity {
        self.0.budget(device, bytes)
    }
    fn release(&self, grant: batch::Release) {
        self.0.release(grant);
    }
    fn cancel(&self, attempt: Attempt) {
        self.0.cancel(attempt);
    }
}

pub struct Budget {
    pub epoch: u64,
    pub device: u64,
    pub baseline: Bytes,
    pub operator: Option<Bytes>,
}
pub struct Worker {
    registration: GraphId,
    sets: Vec<services::SetGrant>,
    model: Arc<Model>,
    runtime: runtime::Runtime<Port>,
    group: Arc<ShardGroup>,
    host: Host,
    #[cfg(feature = "policy-host")]
    policy: Option<policy_host::Host>,
}

impl Worker {
    #[spec(
        "The application owns this worker. The service wires preconfigured components without creating a workload."
    )]
    #[requires(
        "The application has resolved configuration once. The user-selected model and its weights stay fixed for the worker lifetime. Changing either requires a new worker."
    )]
    #[ensures(
        "Startup runs no workload. Drivers declare requirements or use a side-effect-free validation call."
    )]
    pub async fn start(
        group: ShardGroup,
        host: Host,
        model: Model,
        sets: Vec<services::SetGrant>,
        id: GraphId,
        options: runtime::Options,
        #[cfg(feature = "policy-host")] policy: Option<policy_host::Host>,
    ) -> Result<Self, Refusal> {
        sketch! { r#"
            Apply group.with_timings(options.observe_timings) once.
            Keep the model for guest services. Register model.graph() and model.sources() together. Bind the registration to model.identity(). Never substitute a file name, graph ID or deployment label for model identity.
            Freeze the supplied set grants. Reject duplicate names per owner and repeated local names within a set. Never infer a default set or open a codec here.
            Preserve those sources for scoped guest services. Enabling a service grants no access to arbitrary model weights.
            Start the runtime with checked limits and a local group port. Link only authorized guests.
            Validate declared driver requirements. Do not issue a synthetic request, infer a sampler or install a helper inferlet.
        "# }
    }

    #[spec(
        "Only operator or application decisions set budgets. The service resolves policy precedence outside the runtime."
    )]
    #[ensures(
        "Ignore stale decisions. Restore baseline on expiry, withdrawal or lost contact unless an explicit operator override applies."
    )]
    pub fn effective(
        &self,
        budget: &Budget,
        #[cfg(feature = "policy-host")] decision: Option<&policy_host::Decision>,
    ) -> Bytes {
        sketch!(
            "Honor the operator override. On withdrawal, expiry, stale epochs or disconnection restore the baseline. Publish one target per device."
        )
    }

    #[spec("Deliver the effective budget to the runtime without exposing policy execution to it.")]
    pub fn apply_budget(&self, device: u64, target: Bytes) -> batch::Capacity {
        self.runtime.budget(device, target.0)
    }

    #[spec("Stopping one worker leaves other workers, caches and task trees intact.")]
    pub async fn shutdown(self) {
        sketch!(
            "Stop admission, close guest entry points and drain the runtime while shard completion handlers remain alive. Join owned tasks."
        )
    }

    #[cfg(feature = "client")]
    #[spec(
        "Only the selected application driver interprets the payload or computes application-level metrics."
    )]
    pub async fn serve(&self, request: client::Request) -> Result<client::Response, client::Error> {
        sketch!(
            "Authenticate the session and route to its registered driver. Preserve uncertainty on disconnect."
        )
    }

    #[cfg(feature = "client")]
    #[spec(
        "Authenticate ownership and validate every loan before moving any resource. The host binds an unbound source to an explicitly selected codec on first use. On resume reject incompatible bindings. Allow one borrower per matcher.",
        "Keep live matcher state with the host. Return confirmed progress at most once, including after guest failure. Fence uncertain loans and prevent concurrent use, fork or reassignment until resolved."
    )]
    pub async fn serve_with_matchers(
        &self,
        request: client::Request,
        slots: &[(&str, &client::matcher::Matcher)],
    ) -> Result<client::Response, client::Error> {
        sketch!(
            "Resolve session references, install exclusive slots in the guest store and retain the lease through teardown. Client messages never carry a host pointer."
        )
    }

    #[cfg(feature = "client")]
    #[spec(
        "Authenticate and check all session names, types, generations and rights before moving resources. Decode uploaded frames lazily on first use. Fail only the damaged item and restore other loans. PCM starts in an empty return slot.",
        "Fork immutable resources by sharing backing with accounting intact. Return confirmed loans once after guest teardown and pending work. Fence uncertain resources until resolved. A media service being absent affects only users of that operation."
    )]
    pub async fn serve_with_media(
        &self,
        request: client::Request,
        slots: &[(&str, client::media::Slot<'_>)],
    ) -> Result<(client::Response, Vec<(String, client::media::Resource)>), client::Error> {
        sketch!(
            "Validate slots under the same loan rules as matchers. Pin all backing through completion. Keep codecs inside the guest host."
        )
    }

    #[cfg(feature = "cluster")]
    #[spec("Delegate only checked work. The originating runtime retains ownership of the request.")]
    pub async fn delegate(
        &self,
        peer: &cluster::Connection,
        split: &batch::Split,
        batch: &Batch,
    ) -> Result<Report, Refusal> {
        sketch!(
            "Send the authorized part with its attempt identity. Check confirmed state transfer and any remaining partial page before publication."
        )
    }
}
