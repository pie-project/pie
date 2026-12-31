use crate::store::rs::RsUnits;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StarveCause {
    NoSwapRoom,
    NoEligibleVictim,
    NoRsSlots,
    /// The victim alone holds what the pool holds, and nothing of it runs.
    SoleHolder,
    CannotFreeRoom,
}

impl StarveCause {
    fn describe(self) -> &'static str {
        match self {
            StarveCause::NoSwapRoom => {
                "no host or disk swap room to evict into (or no swap transport)"
            }
            StarveCause::NoEligibleVictim => {
                "no evictable victim — every page is held by a process OLDER \
                 than the head, which FCFS anti-thrash forbids evicting"
            }
            StarveCause::SoleHolder => {
                "this process alone holds what the pool holds and nothing of it is running \
                 to free any: its parked ask cannot be placed beside what it holds, and a \
                 restart would replay the same asks into the same wall — run fewer lanes at \
                 once or raise [engine.memory] budget_device"
            }
            StarveCause::CannotFreeRoom => {
                "There wasn't enough memory to answer. Try a shorter message or wait \
                 for other chats to finish and try again."
            }
            StarveCause::NoRsSlots => {
                "every RS folded slot is held and no admitted process is still \
                 running to return one — asking for more concurrent state slots \
                 than the pool has cannot be waited out"
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlannerError {
    Impossible {
        need: u32,
        total: u32,
    },
    /// Past what a shared pool leaves for kv and state once the weights,
    /// the activation and the reserved chunks are set aside: no eviction
    /// makes the room, so it fails up front and says how the pool divides.
    PastPool {
        need: u32,
        room: crate::store::shared::PoolRoom,
    },
    Hog {
        need: u32,
        held: u32,
        total: u32,
    },
    Starved {
        need: u32,
        free: u32,
        total: u32,
        cause: StarveCause,
        /// Short of state (`NoRsSlots`): the victim's own ask of the state
        /// shapes, and what of them stands free and in all. `need`, `free`
        /// and `total` are kv pages either way.
        state: Option<(RsUnits, RsUnits, RsUnits)>,
    },
    RsHog {
        need: RsUnits,
        held: RsUnits,
        total: RsUnits,
    },
    /// A waiter whose need could never fit the device pool, even with
    /// nothing else resident: its kv pages and the pages that free the runs
    /// of whole chunks it asks (`runs`, as `(run, pieces)`), together past
    /// the pool's `total` pages by `lacks` bytes. Refused by name at once;
    /// every need short of this waits, however long, while the planner makes
    /// room.
    PastDevice {
        need: u32,
        total: u32,
        runs: Option<(u32, u32)>,
        lacks: u64,
    },
    /// A waiter asking a run of `run` adjacent chunks longer than any
    /// arrangement of the pool lays for state: a run lies inside one
    /// segment, below the narrowest rung's activation and past the reserved
    /// chunks, and no segment holds `run` such chunks (`longest` at most).
    /// Refused by name at once; moving every holder never opens it.
    RunPastPool {
        run: u32,
        longest: u32,
    },
    /// An activation raise whose rung could never fit the pool, even with
    /// every other process moved off it: the reserved chunks, the rung's
    /// span and the `own` chunks its owner's state takes at that rung
    /// (`need` chunks) past the pool's `total` chunks. Refused by name at
    /// once; every raise short of this waits, funded, while the planner
    /// makes room.
    PastRung {
        rung: u32,
        need: u32,
        own: u32,
        total: u32,
    },
    /// Contention found every tier full with no move left to free the
    /// head's room: this process, the lowest in the policy's order, fails
    /// so the others proceed ([`super::ResidencyPlanner::fail_tiers_full`]). Each
    /// tier's free and total pages.
    TiersFull {
        /// Pages the process waiting asks, and pages this one holds on the
        /// device.
        need: u32,
        held: u32,
        device: (u32, u32),
        host: (u32, u32),
        disk: (u32, u32),
    },
    /// A fire held for room asks more than the pool has beside its own
    /// process's state: refused in a batch of its own with nobody else moving,
    /// it would be with every other process gone. In chunks: what it `wanted`,
    /// what was `available`, and the most all `others` hold.
    HeldFireAlone {
        wanted: u32,
        available: u32,
        others: u32,
    },
    /// A newcomer's first ask that fits nowhere: past what the device has
    /// free and what the tiers below could take of the evictions it would
    /// force. Refused by name at admission; admitted processes wait and
    /// move instead. Its pages, and each tier's free and total pages.
    AdmissionRefused {
        need: u32,
        device: (u32, u32),
        host: (u32, u32),
        disk: (u32, u32),
    },
    Cancelled,
}

impl PlannerError {
    /// A stable code a client reads by machine, carried at the head of the
    /// error's text (`[code] ...`) through the process's result, the
    /// worker's reply and the gateway's error body (`code`): an admission
    /// refusal a client retries, a wedge failure it does not. `None` for
    /// errors with no code of their own.
    #[must_use]
    pub fn code(&self) -> Option<&'static str> {
        match self {
            PlannerError::AdmissionRefused { .. } => Some(ADMISSION_REFUSED),
            PlannerError::TiersFull { .. } => Some(TIERS_FULL),
            PlannerError::Starved { .. } => Some(STARVED),
            PlannerError::Impossible { .. }
            | PlannerError::PastPool { .. }
            | PlannerError::Hog { .. }
            | PlannerError::RsHog { .. }
            | PlannerError::RunPastPool { .. }
            | PlannerError::PastDevice { .. }
            | PlannerError::HeldFireAlone { .. }
            | PlannerError::PastRung { .. } => Some(NEVER_FITS),
            _ => None,
        }
    }
}

impl PlannerError {
    /// `text` led by this error's code (`[code] text`) where it has one:
    /// a result or reply that wraps the error in context keeps the code
    /// first, where a client reads it by machine.
    #[must_use]
    pub fn lead(&self, text: String) -> String {
        match self.code() {
            Some(code) => lead_code(code, text),
            None => text,
        }
    }

    /// The error as text, led by its code where it has one: where the
    /// error goes on as text, not as itself, its code goes with it.
    #[must_use]
    pub fn coded(&self) -> String {
        self.lead(self.to_string())
    }
}

/// [`PlannerError::code`] of an admission refusal: retried by the client.
pub const ADMISSION_REFUSED: &str = "admission_refused";
/// [`PlannerError::code`] of a wedge failure: every tier full.
pub const TIERS_FULL: &str = "tiers_full";
/// [`PlannerError::code`] of a starved allocation.
pub const STARVED: &str = "starved";
/// [`PlannerError::code`] of a need that can never fit, whatever else
/// moves: past the device alone, a pool, a segment's longest run or the
/// activation's rung. The request's to shrink: no wait or retry lands it.
pub const NEVER_FITS: &str = "never_fits";
/// The code of a fire that would grow its sequence past the context one
/// sequence holds on the engine (`[engine] max_context`): the request's
/// to shorten.
pub const CONTEXT_EXCEEDED: &str = "context_length_exceeded";

/// `text` led by `code` (`[code] text`), once.
#[must_use]
pub fn lead_code(code: &str, text: String) -> String {
    if text.starts_with(&format!("[{code}] ")) {
        text
    } else {
        format!("[{code}] {text}")
    }
}

/// The code a refusal is led by and what it says past it, wherever `text`
/// words it over (`fire: [code] …`): the one place a code is found. The
/// request's own before a shortage's or the device's.
#[must_use]
pub fn coded(text: &str) -> Option<(&'static str, &str)> {
    let codes = [
        NEVER_FITS,
        CONTEXT_EXCEEDED,
        ::engine::REQUEST_REFUSED,
        ADMISSION_REFUSED,
        TIERS_FULL,
        STARVED,
        ::engine::DEVICE_LOST,
        ::engine::UNSERVED,
    ];
    codes.into_iter().find_map(|code| {
        let (_, said) = text.split_once(&format!("[{code}] "))?;
        Some((code, said))
    })
}

/// `text` as a guest is told it: a coded refusal from its code on, which a
/// guest may ask for at the start; any other whole.
#[must_use]
pub fn told(text: String) -> String {
    match coded(&text) {
        Some((code, said)) => format!("[{code}] {said}"),
        None => text,
    }
}

impl std::fmt::Display for PlannerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PlannerError::Impossible { need, total } => write!(
                f,
                "allocation of {need} units can never fit (pool total {total})"
            ),
            PlannerError::PastPool { need, room } => write!(
                f,
                "allocation of {need} kv pages can never fit: {}",
                room.describe(*need)
            ),
            PlannerError::Hog { need, held, total } => write!(
                f,
                "KV pool exhausted by this process alone: it holds {held} pages and asks \
                 {need} more of a {total}-page pool — no eviction of others can cover it"
            ),
            PlannerError::Starved {
                cause: cause @ StarveCause::CannotFreeRoom,
                ..
            } => write!(f, "[{STARVED}] {}", cause.describe()),
            PlannerError::Starved {
                need,
                free,
                total,
                cause,
                state,
            } => match state {
                // The pages were never what it lacked: say the state.
                Some((need, free, total)) => write!(
                    f,
                    "[{STARVED}] state pool starved: {need} asked, {free} free of {total}, {}, and no \
                     fire in flight anywhere to complete and free state",
                    cause.describe(),
                ),
                None => write!(
                    f,
                    "[{STARVED}] KV pool starved: {need} pages asked, {free} free of {total}, {}, and no \
                     fire in flight anywhere to complete and free pages",
                    cause.describe(),
                ),
            },
            PlannerError::RsHog { need, held, total } => write!(
                f,
                "recurrent pools exhausted by this process alone: it holds {held} and asks \
                 {need} more of {total}, and no move of others can cover it"
            ),
            PlannerError::RunPastPool { run, longest } => write!(
                f,
                "device memory can never lay this need: a run of {run} adjacent chunks, past the \
                 {longest} any segment of the pool holds for state — a run lies inside one \
                 segment, so no move ever opens it; raise [engine.memory] budget_device or ask \
                 for less"
            ),
            PlannerError::PastDevice {
                need,
                total,
                runs,
                lacks,
            } => {
                write!(f, "device memory can never hold this need: {need} pages")?;
                if let Some((run, pieces)) = runs {
                    write!(f, " (its kv, and {pieces} runs of {run} adjacent chunks)")?;
                }
                write!(
                    f,
                    " past the whole {total}-page device pool, even with every other process \
                     moved off it — raise [engine.memory] budget_device"
                )?;
                if *lacks > 0 {
                    write!(f, " by {} MiB at least", lacks.div_ceil(1 << 20))?;
                }
                write!(f, " or ask for less")
            }
            PlannerError::PastRung {
                rung,
                need,
                own,
                total,
            } => write!(
                f,
                "the activation rung of {rung} tokens can never fit: with the reserved \
                 chunks and the {own} chunks the process's own state takes beside it, it \
                 takes {need} chunks of a {total}-chunk pool, even with every other \
                 process moved off it"
            ),
            PlannerError::TiersFull {
                need,
                held,
                device,
                host,
                disk,
            } => write!(
                f,
                "[tiers_full] every tier is full (device {} of {} pages free, host {} of {}, disk {} of {}) \
                 and no move frees the {need} pages the process waiting asks: this one, the lowest \
                 in the policy's order, holds {held} no tier below takes, and fails so the others \
                 proceed — try again once they are done",
                device.0, device.1, host.0, host.1, disk.0, disk.1
            ),
            PlannerError::HeldFireAlone {
                wanted,
                available,
                others,
            } => write!(
                f,
                "a fire of this process can never fit beside what the process holds: it asks \
                 {wanted} chunks of the device pool, where {available} are free and all others \
                 hold {others} at most — raise [engine.memory] budget_device or ask for less"
            ),
            PlannerError::AdmissionRefused {
                need,
                device,
                host,
                disk,
            } => write!(
                f,
                "[admission_refused] refused at admission: the first ask of {need} kv pages fits nowhere \
                 (device {} of {} pages free, host {} of {}, disk {} of {}): the device \
                 cannot hold it and the tiers below cannot take the evictions it would force",
                device.0, device.1, host.0, host.1, disk.0, disk.1
            ),
            PlannerError::Cancelled => f.write_str("planner request cancelled"),
        }
    }
}

impl std::error::Error for PlannerError {}
