use spec_macros::{sketch, spec};
use std::collections::BTreeSet;

use batch::{Attempt, Update};
use topology::Rank;

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Work {
    pub attempt: Attempt,
    pub update: Update,
}

pub enum Report {
    Ready { local_rows: u32 },
    Done,
    Lost,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Decision {
    Submit,
    ReleaseReservations,
    Confirm,
    IsolateAndReportUncertain,
}

pub struct Exchange {
    work: Work,
    required: BTreeSet<Rank>,
    ready: BTreeSet<Rank>,
    done: BTreeSet<Rank>,
    closed: bool,
}

impl Exchange {
    #[spec("Track one update in one attempt, including peers with no local rows.")]
    #[requires("The checked rank obligations supply the complete, nonempty set of required ranks.")]
    pub fn new(work: Work, required: BTreeSet<Rank>) -> Self {
        sketch!("Freeze membership before collecting readiness reports.")
    }

    #[spec(
        "Submit once all required ranks are ready. Confirm only after all have finished.",
        "Losing a required contribution before submission releases reservations.",
        "After submission, report a missing contribution as uncertain and isolate its resources.",
        "A confirmed contribution survives later loss of contact with that rank."
    )]
    #[ensures("Return each decision once. Ignore unrelated, duplicate and late reports.")]
    pub fn report(&mut self, work: Work, rank: Rank, event: Report) -> Option<Decision> {
        sketch! { r#"
            Match the attempt, update and rank before changing anything.
            Before submission, count readiness. After submission, count completions.
            On loss of a required contribution, decide according to the current phase.
            Close this update on a terminal decision. Leave other updates alone.
        "# }
    }
}
