//! Sizing the cache pool: the kv pages and recurrent-state slots a load
//! keeps on the device. A load (a test's, a bench's) may state the pool's
//! bytes; unstated, the pool takes what the device allowance leaves once
//! the weights and working set are down. Either way the page count follows
//! from bytes, so it means the same on every engine and model.

use core::fmt;

/// Why a pool could not be sized: what was asked, what the device had, and
/// what one sequence needs, worded the same on every engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Short {
    /// A stated pool budget past the room the allowance leaves.
    Budget { budget: u64, room: u64 },
    /// A stated pool budget under one sequence at the declared context.
    Sequence { budget: u64, least: u64 },
    /// No budget stated, and the room the allowance leaves holds no sequence.
    Room { room: u64, least: u64 },
    /// The weights that lie on the device for the load's life past the room it
    /// has there; `raised`, the least `budget_device` that holds them, where
    /// one would.
    Weights {
        weights: u64,
        room: u64,
        raised: Option<u64>,
    },
}

/// Refuses `weights`, which lie on the device while the model is served, past
/// the `room` a load under `budget` has there. A larger budget holds them
/// where the device has them `free` (or says nothing of it).
pub fn weights_lie(
    weights: u64,
    room: u64,
    budget: Option<u64>,
    free: Option<u64>,
) -> Result<(), Short> {
    let lacks = weights.saturating_sub(room);
    if lacks == 0 {
        return Ok(());
    }
    let raised = budget
        .filter(|_| free.is_none_or(|free| weights <= free))
        .map(|budget| budget.saturating_add(lacks));
    Err(Short::Weights {
        weights,
        room,
        raised,
    })
}

impl fmt::Display for Short {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mib = |bytes: u64| bytes >> 20;
        match *self {
            Short::Budget { budget, room } => write!(
                f,
                "the load states {} MiB for the kv pages and state slots, and the device has \
                 {} MiB under `[engine.memory] budget_device` once the weights and working \
                 set are down; state a smaller pool or a larger budget",
                mib(budget),
                mib(room),
            ),
            Short::Sequence { budget, least } => write!(
                f,
                "the load states {} MiB for the kv pages and state slots, and one sequence \
                 at the declared context beside the state slots takes {} MiB; state a larger \
                 pool or a shorter `[engine] max_context`",
                mib(budget),
                mib(least),
            ),
            Short::Room { room, least } => write!(
                f,
                "the device has {} MiB for the kv pages and state slots under its allowance \
                 (`[engine.memory] budget_device`, or the whole device), and one sequence at \
                 the declared context beside the state slots takes {} MiB; state a shorter \
                 `[engine] max_context`, a larger budget, or serve a quantized deployment of \
                 the model",
                mib(room),
                mib(least),
            ),
            Short::Weights {
                weights,
                room,
                raised,
            } => {
                let up = |bytes: u64| bytes.div_ceil(1 << 20);
                write!(
                    f,
                    "the weights that lie on the device while the model is served take {} MiB, \
                     and this load has {} MiB there: they lack {} MiB. ",
                    up(weights),
                    mib(room),
                    up(weights.saturating_sub(room)),
                )?;
                match raised {
                    Some(budget) => write!(
                        f,
                        "State `[engine.memory] budget_device` at {} MiB for them alone, and more \
                         for one sequence and a fire beside them, or serve a smaller size of the \
                         model or a quantized one",
                        up(budget),
                    ),
                    None => write!(
                        f,
                        "No `[engine.memory] budget_device` holds them there now: serve a smaller \
                         size of the model or a quantized one, or free what else holds the device",
                    ),
                }
            }
        }
    }
}

/// The pages a pool takes: every page a stated `budget` buys, or with none
/// stated every page `room` holds. `least` is one sequence's pages, and
/// `bytes_at` the pool's bytes at a page count (its slots fixed), which only
/// ever grows with it. A stated budget is never cut to the room: past it,
/// or under one sequence, the load is refused. Pages that cost nothing (a
/// model with no kv rows) are one sequence's: more would hold nothing.
pub fn pages_for(
    budget: Option<u64>,
    room: u64,
    least: u64,
    bytes_at: impl Fn(u64) -> u64,
) -> Result<u64, Short> {
    let limit = match budget {
        Some(budget) if budget > room => return Err(Short::Budget { budget, room }),
        Some(budget) => budget,
        None => room,
    };
    let pages = if bytes_at(least.saturating_mul(2)) == bytes_at(least) {
        least
    } else {
        pages_within(PAGE_CEILING, limit, &bytes_at)
    };
    if pages >= least {
        return Ok(pages);
    }
    let least = bytes_at(least);
    Err(match budget {
        Some(budget) => Short::Sequence { budget, least },
        None => Short::Room { room, least },
    })
}

/// No pool pages past this: a page index is a 32-bit word on every engine.
const PAGE_CEILING: u64 = u32::MAX as u64;

/// The least state slots a fitted pool holds for `seated` kv sequences: two
/// per seat, one per posted frame, and never under the three one buffered
/// lane holds alone (its folded state and the two pages a window spans).
#[must_use]
pub fn least_state_slots(seated: u32) -> u32 {
    seated.saturating_mul(2).max(3)
}

/// The largest page count at or under `asked` whose watermark fits `room`,
/// or zero when not even the first page does. `declared_at` is the watermark
/// at a page count and only ever grows with it, so this is a bisection over
/// a step function, not a division: each plane rounds up to a map unit, and
/// a model has dozens of planes. It doubles up to the room before it
/// bisects, so an `asked` far past the room costs a few probes, not 32.
#[must_use]
pub fn pages_within(asked: u64, room: u64, declared_at: impl Fn(u64) -> u64) -> u64 {
    if declared_at(asked) <= room {
        return asked;
    }
    let (mut fits, mut over) = (0u64, 1u64);
    while over < asked && declared_at(over) <= room {
        (fits, over) = (over, over.saturating_mul(2).min(asked));
    }
    while over - fits > 1 {
        let probe = fits + (over - fits) / 2;
        if declared_at(probe) <= room {
            fits = probe;
        } else {
            over = probe;
        }
    }
    fits
}

/// The state slots a hybrid's pool holds when `room` does not seat one
/// sequence beside the `asked` count's slabs: the most whole seats of two
/// slots (one a posted frame, as the runtime admits lanes) whose slabs take
/// at most half of what is past `one_sequence`, the kv pages' watermark at
/// the declared context, and never under what one buffered lane holds
/// (`least_state_slots`). `slabs_at` is the slabs' watermark at a slot count.
#[must_use]
pub fn state_slots_within(
    asked: u32,
    room: u64,
    one_sequence: u64,
    slabs_at: impl Fn(u32) -> u64,
) -> u32 {
    let seats = pages_within(
        u64::from(asked / 2),
        room.saturating_sub(one_sequence) / 2,
        |seats| slabs_at(u32::try_from(seats).unwrap_or(u32::MAX).saturating_mul(2)),
    );
    least_state_slots(u32::try_from(seats).unwrap_or(u32::MAX))
}

/// The state slots a hybrid's pool keeps beside its kv pages: the asked
/// count where the pages that fit beside its slabs (`pages_at`) seat as many
/// sequences at the declared context (`one_slot` pages each), else the most
/// slots that still do, so slots and pages seat alike; and never under
/// `floor` (`state_slots_within`'s, where a context so long that seating
/// alike would leave a lane or two keeps half the room for the slabs).
#[must_use]
pub fn balanced_state_slots(
    asked: u32,
    floor: u32,
    one_slot: u64,
    pages_at: impl Fn(u32) -> u64,
) -> u32 {
    let seats = |slots: u32| pages_at(slots) / one_slot.max(1) >= u64::from(slots);
    if seats(asked) {
        return asked;
    }
    let (mut fits, mut over) = (0u32, asked);
    while over - fits > 1 {
        let probe = fits + (over - fits) / 2;
        if seats(probe) {
            fits = probe;
        } else {
            over = probe;
        }
    }
    fits.max(floor).min(asked)
}

/// The pages and state slots a pool of `room` bytes seats at or under the
/// asked counts, for an engine that declares its whole pool at load: every
/// page that fits beside the asked slots, or, when that is under one
/// sequence (`one_slot` pages), beside the slots `state_slots_within` cuts
/// to. `None` when not even one sequence seats. `bytes_at(pages, slots)` is
/// what the pool takes at those counts.
#[must_use]
pub fn pool_within(
    pages: u64,
    slots: u32,
    one_slot: u64,
    room: u64,
    bytes_at: impl Fn(u64, u32) -> u64,
) -> Option<(u64, u32)> {
    let pages_at = |slots| pages_within(pages, room, |pages| bytes_at(pages, slots));
    let fit = pages_at(slots);
    if fit / one_slot.max(1) >= u64::from(slots) {
        return Some((fit, slots));
    }
    let floor = state_slots_within(slots, room, bytes_at(one_slot, 0), |slots| {
        bytes_at(0, slots)
    })
    .min(slots);
    let slots = balanced_state_slots(slots, floor, one_slot, pages_at);
    let fit = pages_within(pages, room, |pages| bytes_at(pages, slots));
    (fit >= one_slot).then_some((fit, slots))
}

pub fn pool_for(
    budget: Option<u64>,
    slots: u32,
    one_slot: u64,
    room: u64,
    bytes_at: impl Fn(u64, u32) -> u64,
) -> Result<(u64, u32), Short> {
    let slots = match budget {
        Some(_) => slots,
        None => pool_within(PAGE_CEILING, slots, one_slot, room, &bytes_at)
            .map_or(least_state_slots(1).min(slots), |(_, slots)| slots),
    };
    pages_for(budget, room, one_slot, |pages| bytes_at(pages, slots)).map(|pages| (pages, slots))
}

#[cfg(test)]
mod tests {
    use super::{Short, pages_for, pool_for, weights_lie};

    /// MOSS-TTS 8B at 16 GiB: 19580 MiB of weights that never stream. Its room
    /// was 0, and a table of a mebibyte that may stream was all it was said to
    /// lack.
    #[test]
    fn weights_past_the_device_are_refused_with_all_they_lack() {
        const MIB: u64 = 1 << 20;
        let (weights, budget) = (19_580 * MIB, 16_384 * MIB);
        let room = budget - 370 * MIB;
        assert!(weights_lie(room, room, Some(budget), None).is_ok());
        let said = |budget, free| {
            let refused = weights_lie(weights, room, budget, free).expect_err("refused");
            refused.to_string()
        };
        for free in [None, Some(48_000 * MIB)] {
            let said = said(Some(budget), free);
            assert!(said.contains("they lack 3566 MiB"), "{said}");
            assert!(said.contains("at 19950 MiB for them alone"), "{said}");
        }
        // That budget holds them: the room grows by what it is raised.
        assert!(weights_lie(weights, room + 3566 * MIB, None, None).is_ok());
        for said in [said(None, None), said(Some(budget), Some(18_000 * MIB))] {
            assert!(
                said.contains("No `[engine.memory] budget_device`"),
                "{said}"
            );
        }
    }

    #[test]
    fn a_budget_buys_its_pages_and_none_fills_the_room() {
        const PAGE: u64 = 1 << 20;
        const FIXED: u64 = 64 << 20;
        let bytes_at = |pages: u64| FIXED + pages * PAGE;
        let room = 4096 * PAGE;
        assert_eq!(pages_for(None, room, 256, bytes_at), Ok(4096 - 64));
        assert_eq!(
            pages_for(Some(1024 * PAGE), room, 256, bytes_at),
            Ok(1024 - 64)
        );
        assert_eq!(
            pages_for(Some(room + 1), room, 256, bytes_at),
            Err(Short::Budget {
                budget: room + 1,
                room
            }),
            "a stated budget is refused past the room, never cut to it"
        );
        assert_eq!(
            pages_for(Some(128 * PAGE), room, 256, bytes_at),
            Err(Short::Sequence {
                budget: 128 * PAGE,
                least: bytes_at(256)
            })
        );
        assert_eq!(
            pages_for(None, 128 * PAGE, 256, bytes_at),
            Err(Short::Room {
                room: 128 * PAGE,
                least: bytes_at(256)
            })
        );
        assert_eq!(
            pages_for(None, room, 256, |_| FIXED),
            Ok(256),
            "pages that cost nothing are one sequence's, not every page there is"
        );
    }

    #[test]
    fn a_hybrid_gives_up_slots_before_one_sequence() {
        const PAGE: u64 = 1 << 20;
        const SLOT: u64 = 150 << 20;
        let bytes_at = |pages: u64, slots: u32| pages * PAGE + u64::from(slots) * SLOT;
        let room = 75_000 * PAGE;
        let (pages, slots) = pool_for(None, 1024, 256, room, bytes_at).unwrap();
        assert!(
            (3..1024).contains(&slots),
            "the slots are cut to the room: {slots}"
        );
        assert!(pages >= 256 && bytes_at(pages, slots) <= room);
        assert_eq!(
            pool_for(None, 16, 256, room, bytes_at).map(|(_, slots)| slots),
            Ok(16),
            "slots that fit are kept"
        );
        assert_eq!(
            pool_for(Some(room), 1024, 256, room, bytes_at),
            Err(Short::Sequence {
                budget: room,
                least: bytes_at(256, 1024)
            }),
            "a stated budget seats the asked slots or is refused"
        );
        assert_eq!(
            pool_for(None, 1024, 256, 256 * PAGE, bytes_at),
            Err(Short::Room {
                room: 256 * PAGE,
                least: bytes_at(256, 3)
            }),
            "a refusal states the least the pool takes, not the asked slots"
        );
    }
}
