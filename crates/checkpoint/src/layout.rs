//! What a `.zt` serving artifact says of itself: nothing beyond its
//! tensors. Its planes are laid out for no backend and name no program:
//! whether it serves a trace is the trace's planes to say, as a load binds
//! each by name and checks its shape and dtype.

/// What a serving artifact is written with: no record of any program,
/// each weight stored as its program declares it, which every backend lays
/// out at load.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Records {}

impl Records {
    /// The records of a serving artifact.
    #[must_use]
    pub fn canonical() -> Records {
        Records::default()
    }
}
