//! A sequence forked inside a page: its fire copies the page the two share
//! before it writes there ([`Lane::slot_copies`]). The copy holds what every
//! fire before wrote, a step of the fork's own frame among them, and all a
//! page holds: the keys, the values, and a compressor's rows beside them. So
//! the fork answers as a sequence that shares nothing, beside a lane refused
//! alone too. The test tells one wrong, on purpose: a fork that copies nothing answers otherwise.
//!
//! Every engine's suite holds this file beside `paired.rs`.

use std::sync::mpsc::{Receiver, channel};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use engine::fire::{FrameSubmission, KvDelta, Lane, LaneRecord, Readout, RsReset, Step};
use engine::{Engine, StepDone, StepOutcome};
use poem_compiler::testing::paired::{CASES, Case, Laid, VOCAB};

use crate::paired::{BAR, Opened, PAGE, Rig, apart, mixed, open};

/// The cases whose lanes keep pages alone.
const FORKED: [&str; 3] = [
    "kv_append, plan, paged",
    "a selected attention: index_topk, index_block_mean, pool_boundary, pool_kv_append",
    "pool_state_write, pool_gather, pool_lse",
];
/// The rows before the page the two share, those the last fire before the
/// fork writes in it, and the fork's own.
const WHOLE: u32 = 2 * PAGE;
const SHARED: u32 = 6;
const OWN: u32 = 5;

/// A lane of set `set` writing rows `held..end`. A `fork` of another set
/// names that one's pages, its own from the page it writes on; the other's
/// page of those copied onto its own where `copies`.
fn lane<E>(
    case: &Case,
    opened: &Opened<E>,
    set: usize,
    (held, end): (u32, u32),
    fork: Option<(usize, bool)>,
) -> Lane {
    let own = &opened.sets[set];
    let mut tables = Vec::new();
    let mut slot_copies = Vec::new();
    for (at, (id, tokens, slots)) in own.lists.iter().enumerate() {
        let mut pages = slots[..end.div_ceil(*tokens) as usize].to_vec();
        if let Some((of, copies)) = fork {
            let theirs = &opened.sets[of].lists[at].2;
            let written = (held / tokens) as usize;
            if copies {
                slot_copies.push((*id, vec![[theirs[written], pages[written]]]));
            }
            pages[..written].copy_from_slice(&theirs[..written]);
        }
        tables.push((*id, pages));
    }
    Lane {
        slot: own.slot,
        word: case.word(&opened.trace, 0, end - held, false),
        tokens: (held..end).map(|row| mixed(row, 5) % VOCAB).collect(),
        kv: KvDelta {
            held,
            folded: held,
            write_end: end,
            ..KvDelta::default()
        },
        readout: Readout::Rows((0..(end - held).min(OWN)).collect()),
        rs_reset: if held == 0 {
            RsReset::Fresh
        } else {
            RsReset::Held
        },
        tables,
        slot_copies,
        record: LaneRecord::Unstated,
        ..Lane::default()
    }
}

/// What an engine tells of the steps it settles, and whether it tells every
/// one.
struct Told {
    heard: Receiver<(StepDone, StepOutcome)>,
    every: bool,
}

impl Told {
    fn of(engine: &mut dyn Engine) -> Told {
        let (tell, heard) = channel();
        let tell = Mutex::new(tell);
        let engine = engine.completion().expect("the engine tells its steps");
        engine.on_complete(Arc::new(move |at, outcome| {
            let _ = (tell.lock().expect("the sink's sender")).send((at, outcome));
        }));
        Told {
            heard,
            every: engine.asynchronous(),
        }
    }

    /// The lanes of a frame's last step, of `steps`, that faulted.
    fn faulted(&self, steps: usize) -> Result<Vec<u32>, String> {
        let mut faulted = Vec::new();
        loop {
            let next = match self.every {
                true => self.heard.recv_timeout(Duration::from_secs(60)).ok(),
                false => self.heard.try_recv().ok(),
            };
            let Some((at, outcome)) = next else {
                return match self.every {
                    true => Err("its last step is never told".to_string()),
                    false => Ok(faulted),
                };
            };
            let last = at.step as usize + 1 == steps;
            if last {
                faulted.extend(outcome.faulted.iter().map(|fault| fault.lane));
            } else if !outcome.faulted.is_empty() {
                return Err(format!("step {} faulted: {:?}", at.step, outcome.faulted));
            }
            if last && self.every {
                return Ok(faulted);
            }
        }
    }
}

/// Fires `steps`, the lanes of each, in one frame: the last lane's rows read
/// out. Of the last step's lanes `refused` are refused, and no other: as the
/// step settles, or before it runs, when the rest of its lanes fire again, as
/// the runtime fires them.
fn frame<E: Engine>(
    opened: &mut Opened<E>,
    told: &Told,
    steps: Vec<Vec<Lane>>,
    refused: &[u32],
) -> Result<Vec<Vec<f32>>, String> {
    let count = steps.len();
    let last = steps.last().expect("a step").clone();
    let steps = steps.into_iter().map(|lanes| Step {
        lanes,
        ..Step::default()
    });
    let steps: Vec<Step> = steps.collect();
    let frame = FrameSubmission {
        cleared: steps.iter().map(Step::rows).max().expect("a step"),
        steps,
    };
    let mut ticket = match opened.engine.submit(&frame) {
        Err(why) => return Err(format!("refused: {why}")),
        Ok(ticket) => ticket,
    };
    (opened.engine)
        .settle_frame(&mut ticket)
        .map_err(|why| format!("refused as it settles: {why}"))?;
    let ran = ticket.steps.len();
    let named: Vec<u32> = match ticket.refused.is_empty() {
        true => told.faulted(count)?,
        false => {
            told.faulted(ran)?;
            ticket.refused.iter().map(|fault| fault.lane).collect()
        }
    };
    if named != refused || (ran != count && ran + 1 != count) {
        return Err(format!(
            "lanes {named:?} refused where {refused:?} are, {ran} steps of {count} run"
        ));
    }
    if ran < count {
        let kept = (0u32..).zip(last).filter(|(at, _)| !refused.contains(at));
        let kept = kept.map(|(_, lane)| lane).collect();
        return self::frame(opened, told, vec![kept], &[]);
    }
    let readouts = &ticket.steps[count - 1].readouts;
    let values = match readouts.get(last.len() - 1) {
        Some(readout) if readouts.len() == last.len() => &readout.values,
        _ => {
            return Err(format!(
                "{} readouts of {} lanes",
                readouts.len(),
                last.len()
            ));
        }
    };
    Ok(values
        .chunks(values.len() / OWN as usize)
        .map(<[f32]>::to_vec)
        .collect())
}

/// How the fork is fired.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Forked {
    Alone,
    /// Behind a lane refused alone: it brings a token past the table.
    BesideRefused,
    /// Told wrong: it copies nothing.
    Uncopied,
}

/// A fork's rows, and those of a sequence that shares nothing, over the sets
/// from `first` on.
fn answers<E: Engine>(
    case: &Case,
    opened: &mut Opened<E>,
    told: &Told,
    first: usize,
    forked: Forked,
) -> Result<[Vec<Vec<f32>>; 2], String> {
    let (parent, child) = (first, first + 1);
    let (held, end) = (WHOLE + SHARED, WHOLE + SHARED + OWN);
    let before = lane(case, opened, parent, (0, WHOLE), None);
    frame(opened, told, vec![vec![before]], &[])?;
    let copies = forked != Forked::Uncopied;
    let mut beside = Vec::new();
    let mut refuses = Vec::new();
    if forked == Forked::BesideRefused {
        let mut refused = lane(case, opened, opened.sets.len() - 1, (0, OWN), None);
        refused.tokens[0] = VOCAB;
        beside.push(refused);
        refuses.push(0);
    }
    beside.push(lane(
        case,
        opened,
        child,
        (held, end),
        Some((parent, copies)),
    ));
    let writes = lane(case, opened, parent, (WHOLE, held), None);
    let got = frame(opened, told, vec![vec![writes], beside], &refuses)?;

    // (the parent's own rows went on from the page the two shared)
    let alone = lane(case, opened, parent, (held, end), None);
    Ok([got, frame(opened, told, vec![vec![alone]], &[])?])
}

/// Forks every case's lane, and one that copies nothing.
pub fn fork_all<R: Rig>() {
    let mut wrong = Vec::new();
    for name in FORKED {
        let case = (CASES.iter())
            .find(|case| case.name == name)
            .expect("a case");
        for way in 0..R::WAYS {
            let mut opened = match open::<R>(case, Laid::Apart, way) {
                Ok(opened) => opened,
                Err(why) => {
                    wrong.push(format!("{name} (way {way}): {why}"));
                    continue;
                }
            };
            let widths = opened.widths.clone();
            let told = Told::of(&mut opened.engine);
            let ways = [Forked::Alone, Forked::BesideRefused, Forked::Uncopied];
            for (at, forked) in ways.into_iter().enumerate() {
                let off = answers(case, &mut opened, &told, 2 * at, forked)
                    .map(|[got, alone]| apart(&widths, &got, &alone, BAR));
                eprintln!("{name} (way {way}), {forked:?}: {off:?}");
                let why = match (forked, off) {
                    (_, Err(why)) => why,
                    (Forked::Uncopied, Ok(Some(_))) => continue,
                    (Forked::Uncopied, Ok(None)) => "goes unseen".to_string(),
                    (_, Ok(None)) => continue,
                    (_, Ok(Some(off))) => off,
                };
                wrong.push(format!("{name} (way {way}), {forked:?}: {why}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
