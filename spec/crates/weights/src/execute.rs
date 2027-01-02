//! The library drives loading. The caller starts each verified command batch.
use crate::{Environment, Error, Sources, VerifiedPlan};
use spec_macros::{sketch, spec};
use std::{future::Future, sync::Arc};

#[spec(
    "Retain this owner's pinned sources, output windows, scratch and sink. Check actual rights, replica agreement, capacity, alignment, readiness, fixed addresses and allocation generations before use. Never overwrite a retained user.",
    "An uncommitted load owns private outputs. On cancellation or failure isolate torn windows, incomplete cache entries and sink writes until all possible users stop."
)]
pub trait Resources {
    fn sources(&self) -> &dyn Sources;
    fn environment(&self) -> &Environment;
    fn check(&self, plan: &VerifiedPlan) -> Result<(), Error>;
    /// Acknowledge a complete image. Only the caller commits the load.
    fn finish(
        &self,
        _slot: &crate::Slot,
    ) -> std::pin::Pin<Box<dyn Future<Output = Result<(), Error>> + '_>>;
}

/// Owned, per-batch bindings. Host bytes survive until the last transfer reader.
pub enum Buffer {
    Host(Arc<[u8]>),
    Resident(usize),
    Source(crate::SourceId),
}
pub struct Bound {
    pub binding: command::Binding,
    pub buffer: Buffer,
}

/// Only execution can issue a batch. It carries no driver types.
/// Resolve source handles to accessible inputs before issue. The caller
/// never has to recursively execute an unresolved logical source read.
pub struct Dispatch<R> {
    program: Arc<crate::LoadProgram>,
    bindings: Vec<Bound>,
    resources: Arc<R>,
}

impl<R> Dispatch<R> {
    pub fn into_parts(self) -> (Arc<crate::LoadProgram>, Vec<Bound>, Arc<R>) {
        (self.program, self.bindings, self.resources)
    }
}

#[spec(
    "Call issue synchronously to start one batch. An immediate error guarantees nothing started for that batch. If any work might have started return a future even on failure. It completes only after the last access stops or is safely excluded.",
    "The submitter independently retains all leases until safe even if the observer disappears. Dropping the wait never establishes completion. No late failure can publish an output.",
    "Load only a verified schedule. Use the same pinned projection and cache checks for one image or many. No post-load callback may change the values. A successful reload equals a fresh load from that snapshot."
)]
/// A candidate cannot enter execution.
///
/// ```compile_fail,E0308
/// fn unchecked<R: weights::Resources>(plan: std::sync::Arc<weights::Schedule>, resources: std::sync::Arc<R>) {
///     let _ = weights::execute(plan, resources, |_| Ok(std::future::ready(Ok(()))));
/// }
/// ```
pub async fn execute<R: Resources, Done>(
    plan: Arc<VerifiedPlan>,
    resources: Arc<R>,
    issue: impl FnMut(Dispatch<R>) -> Result<Done, Error>,
) -> Result<(), Error>
where
    Done: Future<Output = Result<(), Error>>,
{
    if resources.environment() != plan.environment() {
        return Err(Error::InvalidPlan("environment changed".into()));
    }
    let sources = resources.sources();
    if sources.snapshot() != plan.snapshot() {
        return Err(Error::SourceChanged("snapshot".into()));
    }
    for input in &plan.schedule().inputs {
        let name = &input.parameter.name;
        if sources.describe(name)? != *input {
            return Err(Error::SourceChanged(name.clone()));
        }
    }
    resources.check(&plan)?;
    run(plan, resources, issue).await
}

async fn run<R: Resources, Done: Future<Output = Result<(), Error>>>(
    plan: Arc<VerifiedPlan>,
    resources: Arc<R>,
    issue: impl FnMut(Dispatch<R>) -> Result<Done, Error>,
) -> Result<(), Error> {
    sketch! { r#"
        Walk the verified blocks and instance bindings. Fetch and verify covering ranges, indices and factors before use. Stage literals and decoded fields in reserved windows.
        Resolve Run links to owned inputs and leases. Call issue before reading ahead. Overlap independent reads with pending transfers, bounded by reserved staging.
        Await producers before dependent commands, finalization or staging reuse. Await Resources::finish for each completed slot before reclaiming a streamed image.
        On any failure stop issuing new work and settle earlier flights. A dropped future leaves the submitter responsible for all pending leases. Return success only after every output is complete.
    "# }
}
