//! What an engine counts while it serves, read by the runtime's model
//! status: the fires served some way other than a captured body the load
//! prepared ([`Tally`]), and the steps fired by their stated treatment
//! ([`Tally::FiresFolds`], [`Tally::FiresBuffers`]).
//!
//! The engine keeps a [`Live`] and counts into it from wherever the event
//! happens; the runtime holds a clone from load on
//! ([`crate::Engine::live`]) and reads it without asking the engine's lane.
//!
//! Nothing else is said here. Which rungs the engine armed, what it holds
//! back of its range and what the driver holds beside its span are load
//! facts ([`crate::chunk::ChunkFacts::eager_rungs`],
//! [`crate::chunk::ChunkFacts::held_bytes`],
//! [`crate::chunk::ChunkFacts::outside_bytes`]; what is held back settles
//! with the residency the load starts with, [`crate::Engine::weight_residency`]):
//! every capture ends before the load returns, and nothing arms while the
//! engine serves.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// See the module docs. Clones share one record.
#[derive(Debug, Clone)]
pub struct Live(Arc<Record>);

#[derive(Debug)]
struct Record {
    /// Counts of [`Tally`] events since load, in its order.
    tallies: [AtomicU64; Tally::ALL.len()],
    spill_file: std::sync::OnceLock<Option<std::sync::Weak<crate::disk::SlotFile>>>,
}

/// What an engine counts while it serves, each a per-fire event: a way a
/// serving fire was served other than its load prepared, or not at all.
/// Never silent; read by the runtime's model status. A slower arm an
/// engine chooses at load is no tally: it is a load fact, stated once in
/// the load's summary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tally {
    /// A program, shape or pipeline built or loaded (from a disk cache)
    /// while serving: a fire waited on it, its shape not prepared at load.
    Compiled,
    /// A legitimate slower path taken for a fire (a guest stage the host
    /// interprets).
    Fallback,
    /// A serving fire that ran with no captured body or program where one
    /// is required: a bug under the rule that every serving fire at an
    /// armed rung replays one, kept apart so it is never mistaken for a
    /// compile. Never a fire at a rung the engine stated eager: that is
    /// [`Tally::Eager`], and no bug.
    Unrecorded,
    /// A frame or registration the engine refused.
    Refused,
    /// A fire at a rung the engine stated eager at load
    /// ([`crate::chunk::ChunkFacts::eager_rungs`]): it ran uncaptured, as
    /// stated.
    Eager,
    /// A guest program's code built at its registration after ready, the
    /// load's prewarm not having built it: a program the runtime's
    /// standard samplers do not register, built before its first fire. No
    /// fire waits on it, so it breaks no rule; read beside
    /// [`Tally::BuiltInFire`], and never gated on.
    BuiltAtRegister,
    /// The wall time [`Tally::BuiltAtRegister`]'s builds took, in
    /// milliseconds, where the backend times them: a build an OS cache
    /// serves (tens of ms) reads apart from a cold compile (seconds).
    BuiltAtRegisterMs,
    /// A pipeline, module or program built after ready on a fire's path:
    /// one a serving fire or a bind reached that the load did not build,
    /// whatever the backend (a kernel pipeline, a JIT instantiation, a
    /// guest step's pipeline). The rule is that every one a fire can reach
    /// is built before ready, so this reads 0; what gates or warns reads
    /// this one. A backend that does not yet tell a registration's builds
    /// apart counts them here too.
    BuiltInFire,
    /// What a dispatch binds (a bind group, a descriptor set) built after
    /// ready on a fire's path: one a backend that builds them per set of
    /// views made for a fire the load's bind walk did not reach. The rule
    /// is that the load builds every one a fire can bind, so this reads 0.
    BoundInFire,
    /// A call that waited for every frame in flight to land before the host
    /// touched device memory (a tier move through the host): dispatch fell
    /// to depth one for it. Counted while such a move is not yet on the
    /// queue, so a backend's remaining drains are seen.
    Drained,
    /// A submit-bound probe fired after the device idled (the smallest
    /// matmul re-timing the clock where the platform states a bound on one
    /// submission): not a model fire, and recorded at load where the
    /// backend keeps recordings, so never [`Tally::Unrecorded`].
    Probed,
    /// A program the load compiled and parked in its disk cache (the host
    /// held no more in memory), loaded on the first fire of its shape: a
    /// load from disk, never a build, so neither [`Tally::Compiled`] nor
    /// [`Tally::BuiltInFire`]; counted so the stall it costs is seen.
    LoadedInFire,
    /// A step fired whose stated shape folds ([`crate::shapes::Treatment::Folds`],
    /// the fire's [`crate::shapes::FireShape`]): the plain fused step. Counted
    /// by the runtime as the engine takes the step, on every backend alike;
    /// no fault, read beside [`Tally::FiresBuffers`].
    FiresFolds,
    /// A step fired whose stated shape buffers
    /// ([`crate::shapes::Treatment::Buffers`]): some lane carried rows in
    /// and the step ran the buffered body. What a served run read this
    /// against [`Tally::FiresFolds`] says without a trace; no fault.
    FiresBuffers,
    /// A serving fire walked (recording nothing) for the data its body's
    /// replay reads, which the load laid for none of its shape: arming
    /// after ready, so 0 on a load whose arm walk laid every fill.
    FilledInFire,
    /// A serving fire of an armed family whose fill the walk laid for none
    /// of its shape (a row count it enumerates no composition of): a
    /// lay-only pass laid it on the host, its dispatch arguments and group
    /// counts, once a length, as fire data.
    LaidAtFirstFire,
    /// A blocking host-device synchronization incurred on the serving fire
    /// path (e.g., host-bridged `resolve_step_control` or synchronous prologue
    /// readback). Must read 0 when GPU-resident `ControlPlan::Overlay` is
    /// captured in CUDA Graphs.
    HostSync,
    /// Cumulative host wall time (microseconds) spent blocked in host-device
    /// synchronization on the fire path (`reap_guests_at`, synchronous prologue,
    /// or `resolve_step_control`), so `engine_fire_us - host_sync_us` isolates
    /// pure host submit/prepare overhead from GPU completion wait.
    HostSyncUs,
    /// Weight bytes serving fires read from the model file into a ring's
    /// slots, as a pool too small to seat every weight does: 0 where every
    /// weight a fire read was seated.
    WeightsFilledBytes,
}

impl Tally {
    pub const ALL: [Tally; 19] = [
        Tally::Compiled,
        Tally::Fallback,
        Tally::Unrecorded,
        Tally::Refused,
        Tally::Eager,
        Tally::BuiltAtRegister,
        Tally::BuiltAtRegisterMs,
        Tally::BuiltInFire,
        Tally::BoundInFire,
        Tally::Drained,
        Tally::Probed,
        Tally::LoadedInFire,
        Tally::FiresFolds,
        Tally::FiresBuffers,
        Tally::FilledInFire,
        Tally::LaidAtFirstFire,
        Tally::HostSync,
        Tally::HostSyncUs,
        Tally::WeightsFilledBytes,
    ];

    /// Its name in the model status.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Tally::Compiled => "compiled",
            Tally::Fallback => "fallback",
            Tally::Unrecorded => "unrecorded",
            Tally::Refused => "refused",
            Tally::Eager => "eager",
            Tally::BuiltAtRegister => "built_at_register",
            Tally::BuiltAtRegisterMs => "built_at_register_ms",
            Tally::BuiltInFire => "built_in_fire",
            Tally::BoundInFire => "bound_in_fire",
            Tally::Drained => "drained",
            Tally::Probed => "probed",
            Tally::LoadedInFire => "loaded_in_fire",
            Tally::FiresFolds => "fires_folds",
            Tally::FiresBuffers => "fires_buffers",
            Tally::FilledInFire => "filled_in_fire",
            Tally::LaidAtFirstFire => "laid_at_first_fire",
            Tally::HostSync => "host_syncs",
            Tally::HostSyncUs => "host_sync_us",
            Tally::WeightsFilledBytes => "weights_filled_bytes",
        }
    }
}

impl Live {
    /// Nothing counted yet: what a load starts from.
    #[must_use]
    pub fn armed() -> Live {
        Live(Arc::new(Record {
            tallies: Default::default(),
            spill_file: Default::default(),
        }))
    }

    /// `n` more `tally` events.
    pub fn tally(&self, tally: Tally, n: u64) {
        self.0.tallies[tally as usize].fetch_add(n, Ordering::AcqRel);
    }

    /// One more step fired of `shape`'s treatment ([`Tally::FiresFolds`],
    /// [`Tally::FiresBuffers`]); a step that carries no stated shape (a
    /// fire built by hand) counts under neither.
    pub fn fired(&self, shape: Option<crate::shapes::FireShape>) {
        let Some(shape) = shape else { return };
        self.tally(
            match shape.treatment {
                crate::shapes::Treatment::Folds => Tally::FiresFolds,
                crate::shapes::Treatment::Buffers => Tally::FiresBuffers,
            },
            1,
        );
    }

    /// The `tally` events since load.
    #[must_use]
    pub fn tallied(&self, tally: Tally) -> u64 {
        self.0.tallies[tally as usize].load(Ordering::Acquire)
    }

    /// Snapshot of all [`Tally::ALL`] counters as `(name, value)` pairs for
    /// cross-process shard telemetry and recorded-graph assertions.
    #[must_use]
    pub fn snapshot(&self) -> Vec<(String, u64)> {
        Tally::ALL
            .iter()
            .map(|&tally| (tally.name().to_string(), self.tallied(tally)))
            .collect()
    }
    /// Lets status read the spill file without extending its lifetime.
    pub fn set_spill_file(&self, file: Option<&Arc<crate::disk::SlotFile>>) {
        let _ = self.0.spill_file.set(file.map(Arc::downgrade));
    }

    /// Physical bytes, zero for a published absence, or None when unavailable.
    #[must_use]
    pub fn spill_allocated_bytes(&self) -> Option<u64> {
        match self.0.spill_file.get()? {
            Some(file) => file.upgrade()?.allocated_bytes(),
            None => Some(0),
        }
    }
}

impl Default for Live {
    fn default() -> Self {
        Live::armed()
    }
}

#[cfg(test)]
mod tests {
    use super::{Live, Tally};

    #[test]
    fn a_tally_counts_on_every_clone() {
        let live = Live::armed();
        let read = live.clone();
        live.tally(Tally::Compiled, 2);
        live.tally(Tally::Refused, 1);
        assert_eq!(read.tallied(Tally::Compiled), 2);
        assert_eq!(read.tallied(Tally::Fallback), 0);
        assert_eq!(read.tallied(Tally::Unrecorded), 0);
        assert_eq!(read.tallied(Tally::Refused), 1);
        assert_eq!(read.tallied(Tally::Eager), 0);
        live.tally(Tally::Eager, 3);
        assert_eq!(read.tallied(Tally::Eager), 3);
        assert_eq!(
            read.tallied(Tally::Unrecorded),
            0,
            "an eager fire is no bug"
        );
        live.tally(Tally::BuiltAtRegister, 2);
        assert_eq!(read.tallied(Tally::BuiltAtRegister), 2);
        assert_eq!(
            read.tallied(Tally::BuiltInFire),
            0,
            "a registration's build is no fire's"
        );
    }
}
