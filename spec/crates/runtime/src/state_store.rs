//! Logical history outlives an attempt. Physical copies belong to shards.
use batch::{Attempt, Report, Step, Update, Value};
use spec_macros::{sketch, spec};
use state::{Snapshot, Version};

pub struct History {
    committed: Vec<(Update, Version)>,
    published: Vec<Update>,
    consumed: Vec<(Step, u32, Value)>,
    uncertain: Vec<(Attempt, Update)>,
    staged: Vec<(batch::Fragment, Version)>,
}

pub enum Disposition {
    Publish(Version),
    Retry,
    Withhold,
    Discard,
}

impl History {
    #[spec("A retry cannot consume a second channel message or advance a random stream twice.")]
    pub fn effect(&mut self, step: Step, ordinal: u32, take: impl FnOnce() -> Value) -> Value {
        sketch!(
            "Return the recorded result or perform the authorized effect once and retain its result across attempts."
        )
    }

    #[spec(
        "Publish each confirmed update at most once. Preserve the actual written count, including zero. Stage ordered channel changes per step. A peek keeps the head. A take consumes once. A later read sees an earlier put. Check capacity and publish only confirmed changes. Fence uncertainty before retry."
    )]
    #[ensures(
        "Duplicate or obsolete reports cannot publish. An uncertain write blocks reuse until all possible writers are excluded."
    )]
    pub fn reconcile(&mut self, report: Report) -> Vec<(Update, Disposition)> {
        sketch! { r#"
            Match the original attempt, selected piece and each logical update. Assemble cropped outputs at their original coordinates once. Do not expose an incomplete logical result or refire an effect for overlapping reads. Ignore obsolete or duplicate replies.
            Stage confirmed fragments by original update, range and successor version. Require exact coverage and matching evidence across attempts before publishing once. Ignore duplicates, fence uncertainty and retire abandoned staging only after outstanding uses drain. Publish independent confirmed updates. Retry never-started work only when the cause permits it.
            Withhold uncertain versions until earlier writers cannot interfere. Resume from a known good version.
            A successful transfer alone never commits a request.
        "# }
    }

    #[spec("A compatible prefix is reusable only if the current owner still has access.")]
    pub fn reuse(&self, owner: u64, saved: &Snapshot, requested: &Snapshot) -> bool {
        sketch!(
            "Recheck sharing scope and permissions on lookup and publication. Compare trusted provenance for exactly the requested prefix, including dependencies outside it. Missing evidence means a miss. Verify any lossless transfer before reuse. Never reuse uncertain progress."
        )
    }

    #[spec(
        "The runtime owns retention. A shard needs its permission to discard a final usable copy."
    )]
    pub fn branch(
        &mut self,
        owner: u64,
        version: Version,
        operation: crate::Edit,
    ) -> Result<Vec<Version>, crate::RequestError> {
        sketch!(
            "Authorize a range and logical version. Preserve shared readers and reject unavailable rollback operations."
        )
    }
}
