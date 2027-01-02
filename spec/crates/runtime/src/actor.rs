use spec_macros::{sketch, spec};
use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Job(pub u64);

pub enum Turn {
    Again,
    Saved,
}

#[derive(Debug, PartialEq, Eq)]
pub enum SaveError {
    Closed,
    Failed,
}

#[spec("A handle belongs to one worker. After shutdown it stays closed, even across restart.")]
pub trait Scheduler {
    fn turn(&self, job: Job, snapshot: &str) -> impl Future<Output = Result<Turn, SaveError>>;
    fn end(&self, job: Job);
}

#[spec(
    "From the first poll, call end exactly once on success, failure or cancellation.",
    "Ending a job must not block. The shard may still be using its storage."
)]
#[requires("The job ID is fresh for this scheduler.")]
#[ensures("Only a Saved reply completes the save successfully.")]
pub async fn save(scheduler: &impl Scheduler, job: Job, snapshot: &str) -> Result<(), SaveError> {
    sketch! { r#"
        Arrange for End to be sent without waiting, even if the caller drops this future.
        Ask the scheduler for one turn. Let it serve other jobs while we wait.
        On Again, request another turn for the same job. Otherwise return the outcome.
    "# }
}

pub enum Message {
    Turn(Job),
    End(Job),
    Shutdown,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Action {
    Dispatch(Job),
    Finish(Job),
    Reject(Job),
}

#[derive(Default)]
pub struct SnapshotActor {
    open: BTreeSet<Job>,
    closed: bool,
}

impl SnapshotActor {
    #[spec("Handle one message at a time. A slow shard must never hold up the mailbox.")]
    #[requires("Each job's turns arrive in order, with no turns after End.")]
    #[ensures("Finish each admitted job once, even when End races with shutdown.")]
    #[ensures("After shutdown, reject every turn and ignore late cleanup messages.")]
    pub fn receive(&mut self, message: Message) -> Vec<Action> {
        sketch! { r#"
            On a turn, remember the job and dispatch work with its own reply path.
            On End, finish the job if still open.
            On shutdown, close admission and finish all remaining jobs.
        "# }
    }
}
