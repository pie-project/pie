//! One allocation generation. The owner serializes registration and retirement,
//! supplies fresh IDs and retains the backing memory until reuse is safe.
use spec_macros::spec;
use std::collections::BTreeSet;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct UseId(pub u64);

#[spec(
    "NeverSubmitted rules out any start. Stopped excludes all further access by this use. Timeout, cancellation and loss of contact alone are Unknown."
)]
pub enum Evidence {
    NeverSubmitted,
    Stopped,
    Unknown,
}

#[spec("Cancellation ends the caller’s interest. Each outstanding use keeps the allocation live.")]
#[derive(Default)]
pub struct Allocation {
    active: BTreeSet<UseId>,
    retired: bool,
}

impl Allocation {
    #[spec("Register each use before a device or peer can touch the allocation.")]
    #[requires("Use a fresh ID, even when the same address is allocated again.")]
    #[ensures("Refuse new uses once retirement begins.")]
    #[must_use = "an unregistered use cannot touch the allocation"]
    pub fn track(&mut self, id: UseId) -> bool {
        !self.retired && self.active.insert(id)
    }

    #[spec("Retirement closes admission. Outstanding uses survive cancellation and rollback.")]
    pub fn retire(&mut self) {
        self.retired = true;
    }

    #[spec("Only proof that this use never started or can no longer access memory ends it.")]
    #[ensures("Unknown, duplicate and stale reports release nothing.")]
    pub fn observe(&mut self, id: UseId, evidence: Evidence) {
        match evidence {
            Evidence::NeverSubmitted | Evidence::Stopped => {
                self.active.remove(&id);
            }
            Evidence::Unknown => {}
        }
    }

    #[spec("Reuse is safe exactly when admission is closed and every use has ended.")]
    pub fn reusable(&self) -> bool {
        self.retired && self.active.is_empty()
    }
}
