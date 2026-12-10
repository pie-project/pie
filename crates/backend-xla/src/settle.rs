pub use poem_exec::settle::{Airborne, Arms};

pub struct Done {
    pub at: engine::StepDone,

    pub sink: engine::CompletionSink,
}

impl std::fmt::Debug for Done {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Done").field("at", &self.at).finish()
    }
}
