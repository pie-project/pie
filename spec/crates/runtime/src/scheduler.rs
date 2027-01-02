//! The scheduler selects calls. Only the compiler chooses a packed row order.
use crate::state_store::History;
use batch::{Attempt, Batch, Call, GraphId, Limits, Refusal, Report, Split, Step};
use spec_macros::{sketch, spec};
use waker::Notification;

type Reply = Box<dyn FnOnce(Result<crate::Reply, crate::RequestError>)>;

pub enum Event {
    Request {
        graph: GraphId,
        call: Box<Call>,
        reply: Reply,
    },
    Cancel(Step),
    Completed(Report),
    Capacity {
        available_bytes: u64,
        pending: usize,
    },
    Closed,
}

pub struct Scheduler {
    history: History,
    waiting: Vec<(GraphId, Call)>,
    replies: Vec<(Step, Reply)>,
    active: Vec<(Attempt, Notification)>,
}

impl Scheduler {
    #[spec(
        "No actor waits inside its mailbox for an operation whose progress requires that mailbox."
    )]
    pub fn receive(&mut self, event: Event) {
        sketch!(
            "Retain a single reply path per step across attempts. Release mutable borrows before dispatch. Handle completions even after the caller has left."
        )
    }

    #[spec(
        "Group compatible calls to one registered graph within checked split, state and resource limits."
    )]
    #[ensures("Never add a step, output, sampling decision, placeholder token or guest program.")]
    #[requires(
        "Use this graph's verified limits and current capacity. A preferred batch size cannot enlarge the limits. The runtime alone groups requests."
    )]
    pub fn select(
        &mut self,
        model: &Limits,
        hints: batch::Hints,
        attempt: Attempt,
    ) -> Result<Batch, Refusal> {
        sketch! { r#"
            Check permissions, data dependencies, options, rows and available capacity.
            No timing, benchmark or profile is required. Use policy, verified limits and live capacity. Prefer the suggested rows only among legal choices. Never wait for a sample, invent a request, grant authority or compile a candidate to compare batches.
            A workspace limit may require a different legal grouping. A temporary shortage can clear after a release. Neither grants permission to split an indivisible call.
            Distinguish an invalid call from temporary pressure. Check joint input bounds across selected calls. Use only partitions from verified rules for this registration. Retain the original calls and caller coordinates. Dispatch predecessors before dependent pieces and only retry unconfirmed work after fencing.
            Optionally adapt from ordinary successful service times. Separate queueing, cold builds, warm runs and failures. Never update compiler inputs.
        "# }
    }

    #[spec(
        "Only a checked graph split is delegable. The originating worker retains the request and publication rights."
    )]
    pub fn delegate(&mut self, step: Step, split: &Split, attempt: Attempt) -> Result<(), Refusal> {
        sketch!(
            "Check model version, precision, access and transferable state formats. Fall back locally before starting if unsafe. Fence uncertain remote effects before retry."
        )
    }
}
