//! Build and execute an immutable program on one opened context.

#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]

use spec_macros::{sketch, spec};

mod arguments;
pub use arguments::*;
pub mod launch;
use command::{Binding, CommandGraph, Operand};
pub use program::PeerContract;
use program::Program;
use std::sync::Arc;
use std::task::{Context, Poll};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeviceId(pub u64);

#[spec(
    "One account per physical device, shared across ranks. Reassignment between pools returns no bytes to the system."
)]
pub struct Memory {
    pub target_bytes: u64,
    pub resident_bytes: u64,
    pub releasable_bytes: u64,
    pub release_unit_bytes: u64,
    pub retained: Vec<(String, u64)>,
}

/// Device placement respects this accounting class. A command only declares usage.
pub enum Pool {
    Weights,
    State,
    Workspace,
}

pub struct Capacity {
    pub memory: Memory,
    pub available_submissions: usize,
    pub capabilities_changed: bool,
}

pub enum Error {
    Busy,
    NeedBytes(u64),
    Unsupported {
        operation: String,
        inputs: Vec<tensor::TensorType>,
        outputs: Vec<tensor::TensorType>,
        target: String,
    },
    UnsupportedTransform(program::Revision),
    Invalid(String),

    Build(String),
    InvalidBinding,
    CapabilityLost,
    Failed(String),
}

pub struct Buffer {
    pub id: u64,
    pub generation: u64,
    pub bytes: u64,
}
pub struct Executable {
    pub id: u64,
    pub revision: u64,
}
#[spec(
    "Bindings retain actual storage and channel generations. The device chooses pinning, mapping, staging or coherent shared access according to the required usages. Never infer host visibility from a shared address.",
    "An accessible host source remains immutable through its last reader. Readback requires completion and the platform's mapping or visibility transition before the caller can observe bytes."
)]
pub enum Resource {
    Host(Arc<[u8]>),
    Channel { handle: u64, generation: u64 },
    Buffer(Buffer),
    Private { program: Executable, handle: u64 },
}
pub struct Dependency {
    pub queue: u64,
    pub sequence: u64,
}
pub struct Bound {
    pub binding: Binding,
    pub resource: Resource,
    pub ready_after: Vec<Dependency>,
}
pub struct Output {
    pub port: u32,
    pub resource: Resource,
    pub ready_after: Vec<Dependency>,
}
/// Report graph writes by logical operation. Only the load submitter observes command operands.
pub enum Destination {
    Effect {
        operation: u32,
        port: u32,
        rows: std::ops::Range<u64>,
    },
    Transfer(Operand),
}
pub enum Write {
    Finished(Destination),
    Untouched(Destination),
    Uncertain(Destination),
}
pub struct Completion {
    pub status: Result<(), Error>,
    pub writes: Vec<Write>,
    pub outputs: Vec<Output>,
    pub stopped: bool,
}

#[spec(
    "One opened handle represents one context generation. Its target and installed contracts form a fixed pair. Scope probes, including failures, to this generation. Invalidate dependent preparations on loss and publish changed guarantees through a new handle.",
    "Publish guaranteed toolchain, driver, library and installed revision facts. Keep live handles, budgets and queue state outside the snapshot. Check offline assumptions again before executing.",
    "Treat contracts passed to open as candidates. Report only trusted, available implementations after confirming the actual code and ABI. A changed revision or lost service requires a fresh check even on identical hardware.",
    "Build without executing a request. Key reuse by relevant target facts, exact code, ABI, options, compiler and driver compatibility. Recheck actual function limits, resource use and any target-specific attributes before admission.",
    "Identify the failing program entry or binding. Never guess a tensor operation from a symbol name. Fail closed on a violated bound or incompatible code. Never send a rejection to the compiler or choose another implementation. Do not hide a lost capability as a temporary lack of space.",
    "No tuner, measurement, profile file or timing probe is required on open, idle, first use or a cache miss. Never run synthetic work to choose or admit an implementation. Only explicit optional diagnostics can time real requests.",
    "Enforce known driver exclusions, allocation and submission limits independently of performance estimates. Recheck hard resource bounds even on replay. Reject an unsafe path before any effects.",
    "A recording is an evictable optimization. Device caches never pin idle memory indefinitely."
)]
pub trait Device {
    fn target(&self) -> Arc<target::Target>;
    fn identity(&self) -> DeviceId;
    fn capacity(&self) -> Capacity;
    fn set_budget(&self, target_bytes: u64) -> Memory;
    fn reclaim(&self) -> Memory;
    fn allocate(
        &self,
        pool: Pool,
        bytes: u64,
        alignment: u64,
        usage: &[command::Usage],
    ) -> Result<Buffer, Error>;

    #[spec(
        "Build the supplied Program only. Check selected revisions and ABI, actual launch limits, aliasing, static cost bounds and peer obligations before any request effect. Return Build on native build failure, CapabilityLost on invalidated guarantees and NeedBytes on capacity pressure. No recompile request, substitution or silent fallback.",
        "Check indirect targets, generations, exclusive ownership, visibility and producer readiness. Reserve before effects. Recheck aliases and recordings across native handle changes and invalidate stale handles. A failed producer invalidates dependents.",
        "A cold cache works without capture. Track the complete invocation as one flight. A late storage failure invalidates dependent work. Drain or isolate all uses without replaying earlier effects. Compile only missing code, preserve peer progress or defer optional recording. Revalidate every replay and protect concurrent bindings. Admission cannot depend on predicted cache hits."
    )]
    fn prepare(&self, program: Arc<Program>, args: Arguments) -> Result<Box<dyn Prepared>, Error> {
        if program.interface().target.as_ref() != self.target().as_ref() {
            return Err(Error::CapabilityLost);
        }
        sketch! { r#"
            Check actual bindings against the immutable program. Build or reuse its native Executable.
            Validate dispatch with launch::Function::permits and platform checks. Refuse any unmet requirement.
            Secure storage and workspace using the declared bounds. Preserve transfer dependencies and peer progress.
            Return one reservation. No request effect can escape before submission.
        "# }
    }

    #[spec("Single-rank convenience. All required peer obligations must already be guaranteed.")]
    fn execute(
        &self,
        program: Arc<Program>,
        args: Arguments,
    ) -> Result<Submission, SubmissionError> {
        self.prepare(program, args)
            .map_err(SubmissionError::NeverStarted)?
            .submit()
    }

    #[spec(
        "Only the weight submitter uses this narrow entry. Resolve each local KernelId in the supplied transform table. Check exact authorized revisions, check graph, ABI, bindings and leases, and start once. No unresolved logical sources, arbitrary kernels, collective work or graph specialization.",
        "NeverStarted is possible only before any work starts. Retain every lease through completion or isolation, even when the observer disappears."
    )]
    fn submit_load(
        &self,
        graph: Arc<CommandGraph>,
        transforms: Vec<program::Revision>,
        bindings: Vec<Bound>,
    ) -> Result<Submission, SubmissionError> {
        sketch!(
            "Verify the load subset and exact revisions against the opened path. Check host visibility, launch limits and access to indirect backing. Preserve the verified schedule."
        )
    }
    #[spec(
        "Observe a HostRead range only after its producer succeeds and the required mapping completes. Retain storage until unmapping."
    )]
    fn read<'a>(
        &'a self,
        buffer: &'a Buffer,
        range: std::ops::Range<u64>,
        after: &'a [Dependency],
    ) -> std::pin::Pin<Box<dyn Future<Output = Result<Vec<u8>, Error>> + 'a>> {
        sketch!(
            "Check usage and bounds. Resolve visibility and return the owned bytes without blocking the event loop."
        )
    }
    fn export(&self, state: &Resource, destination: &Buffer)
    -> Result<Submission, SubmissionError>;
    fn import(&self, program: &Executable, source: &Buffer) -> Result<Submission, SubmissionError>;
}

#[spec(
    "Dropping an unused preparation releases reservations. Submission consumes it once. NeverStarted releases them. MayHaveStarted returns the original failure and a flight to drain. Retain every live binding independently of the observer until stopped or isolated."
)]
pub trait Prepared {
    /// Includes final build costs. Unknown consumption requires a proven bound.
    fn reserved_bytes(&self) -> u64;
    /// Validate peer-visible layouts and guarantees without exposing native launches.
    fn exchanges(&self) -> &[PeerContract];
    fn submit(self: Box<Self>) -> Result<Submission, SubmissionError>;
}

pub enum SubmissionError {
    NeverStarted(Error),
    MayHaveStarted {
        error: Box<Error>,
        submission: Submission,
    },
}

#[spec(
    "An early output is usable only through its dependency. Producer failure invalidates dependent work."
)]
pub struct Submission {
    pub available: Vec<Output>,
    pub progress: Box<dyn Flight>,
}

#[spec(
    "Dropping the observer or asking to cancel never establishes that the underlying work stopped. The device owns progress and leases independently of polling.",
    "Report each affected span separately. Supply dynamic counts through the declared output ports, including confirmed zero. Missing evidence leaves the affected update uncertain. If stopped is false, first isolate every possibly live resource and retain its leases until all further access is excluded."
)]
pub trait Flight {
    fn cancel(&self);
    fn poll(&mut self, cx: &mut Context<'_>) -> Poll<Completion>;
}
