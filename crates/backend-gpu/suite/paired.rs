//! Each op's paired fire (`poem_compiler::testing::paired`): a lane alone,
//! at the fire's first row, against the same lane fired beside another
//! class's of other weights and other rows, every row compared, and the step
//! after it, which reads what the pair wrote. The rows of the two classes
//! change while the fire's stay, so a body kept for one fire serves the next
//! with its windows elsewhere; the suite says by which paths its fires ran.
//! Every engine's suite holds this file.

use std::collections::BTreeSet;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;

use engine::Engine;
use engine::chunk::{ChunkFacts, ShapeId, SlotKind, SlotRole};
use engine::fire::{
    FrameSubmission, KvDelta, Lane, LaneRecord, Readout, RsReset, Step, StepMedia, StepVoxels,
};
use engine::load::{Budgets, Checkpoint, LoadRequest, Residency};
use poem::{Dtype, Platform, Trace};
use poem_compiler::testing::paired::{Brings, CASES, Case, Keeps, MERGE, SIDE, VOCAB};

/// How a fire ran.
#[allow(dead_code, reason = "an engine that keeps no body runs one way")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Ran {
    /// Walked over pointers cut at its windows.
    Plain,
    /// Walked as a body kept to replay is laid.
    Bodied,
    /// Replayed from a body kept before.
    Replayed,
}

/// An engine the pairs run on, one a way of running fires.
pub trait Rig {
    type Engine: Engine;
    const PLATFORM: Platform;
    /// The ways this engine runs fires, by index.
    const WAYS: usize;
    /// The paths the ways take between them, every one of which some fire of
    /// the table must have run by.
    const PATHS: &'static [Ran];
    fn open(way: usize) -> Self::Engine;
    fn device() -> engine::Allowance;
    /// Sets a loaded engine to its way, where opening it could not.
    fn loaded(_engine: &mut Self::Engine, _way: usize) {}
    /// The ops this engine has no kernel for: a case that holds one is passed
    /// over, and says so.
    const LACKS: &'static [&'static str] = &[];
    /// How the last fire ran.
    fn ran(engine: &mut Self::Engine, way: usize) -> Ran;
}

/// `(class, rows held, rows fired)` a lane; each fire of eight rows.
type Mix = &'static [(usize, u32, u32)];
const MIXES: &[Mix] = &[
    &[(0, 0, 3), (1, 0, 5)],
    &[(0, 0, 5), (1, 0, 3)],
    &[(1, 0, 2), (0, 0, 1), (1, 0, 5)],
    &[(0, 6, 4), (1, 9, 4)],
    &[(0, 9, 2), (1, 6, 6)],
    &[(0, 7, 6), (1, 7, 2)],
    &[(1, 6, 1), (0, 11, 1), (1, 9, 1)],
];
const PAGE: u32 = 16;
const CONTEXT: u32 = 64;
const LANES: u32 = 4;
/// How far a lane may stand from what it answers alone, of the largest
/// value of the part compared: the rounding of another kernel of its op.
const BAR: f32 = 0.05;

fn mixed(at: u32, seed: u32) -> u32 {
    let x = (at + 1)
        .wrapping_mul(0x9e37_79b1)
        .wrapping_add(seed.wrapping_mul(0x85eb_ca77));
    let x = (x ^ (x >> 15)).wrapping_mul(0xc2b2_ae3d);
    x ^ (x >> 13)
}

/// A value of `[-1, 1)`.
fn unit(at: u32, seed: u32) -> f32 {
    (mixed(at, seed) >> 8) as f32 / 8_388_608.0 - 1.0
}

/// `trace`'s planes, each drawn by its name: the second class's larger.
fn write(path: &Path, trace: &Trace) {
    let mut writer = ztensor::Writer::create(path).expect("the container opens");
    // The container takes its planes in the order of their names.
    let mut params: Vec<_> = trace.params.iter().collect();
    params.sort_by(|a, b| a.name.cmp(&b.name));
    for param in params {
        let seed = param
            .name
            .bytes()
            .fold(7u32, |h, b| h.wrapping_mul(0x0100_0193) ^ u32::from(b));
        let count = param.shape.iter().product::<u64>() as u32;
        let fan = param.shape.last().copied().unwrap_or(1) as f32;
        let gain = if param.name.starts_with("two") {
            3.0
        } else {
            1.5
        };
        let value = |at| unit(at, seed) * gain / fan.sqrt();
        let (leaf, bytes): (_, Vec<u8>) = if param.dtype == Dtype::F32 {
            let bytes = (0..count).flat_map(|at| value(at).to_le_bytes());
            (ztensor::Leaf::F32, bytes.collect())
        } else {
            assert_eq!(param.dtype, Dtype::Bf16, "`{}`", param.name);
            let bytes =
                (0..count).flat_map(|at| ((value(at).to_bits() >> 16) as u16).to_le_bytes());
            (ztensor::Leaf::BF16, bytes.collect())
        };
        writer
            .add(&param.name, param.shape.clone(), leaf, &bytes)
            .expect("the plane is written");
    }
    writer.finish().expect("the container closes");
}

/// A sequence's slots: its pages of each list and its record's pieces.
struct Set {
    slot: u32,
    lists: Vec<(ShapeId, u32, Vec<u32>)>,
    fixed: Vec<(ShapeId, Vec<[u32; 2]>)>,
}

/// `count` sets of `facts`' state shapes, each shape's slots from a chunk of
/// its own on.
fn sets(facts: &ChunkFacts, count: u32) -> Vec<Set> {
    let mut sets: Vec<Set> = (0..count)
        .map(|slot| Set {
            slot,
            lists: Vec::new(),
            fixed: Vec::new(),
        })
        .collect();
    let mut chunk = facts
        .reserved
        .iter()
        .map(|run| run.chunks)
        .sum::<u32>()
        .max(1);
    for shape in facts.shapes.iter().filter(|s| s.role == SlotRole::State) {
        let need = match shape.kind {
            SlotKind::Fixed { pieces } => pieces,
            SlotKind::List { tokens, .. } => CONTEXT.div_ceil(tokens),
        };
        let first = chunk * shape.slots_per_chunk;
        for (set, at) in sets.iter_mut().zip(0..) {
            let own = (0..need).map(|piece| first + at * need + piece);
            match shape.kind {
                SlotKind::Fixed { .. } => {
                    set.fixed.push((shape.id, own.map(|s| [s, s]).collect()));
                }
                SlotKind::List { tokens, .. } => set.lists.push((shape.id, tokens, own.collect())),
            }
        }
        chunk += (need * count).div_ceil(shape.slots_per_chunk);
    }
    assert!(
        chunk <= facts.segment_chunks.max(1) * facts.segments.committed.max(1),
        "the sets lie in what is committed"
    );
    sets
}

struct Fires<'a, R: Rig> {
    case: &'a Case,
    trace: &'a Trace,
    engine: R::Engine,
    way: usize,
    sets: Vec<Set>,
    ran: BTreeSet<Ran>,
}

/// One lane: its set, its class, the draw of its content, and its rows.
#[derive(Clone, Copy)]
struct Fired {
    set: usize,
    class: usize,
    draw: u32,
    held: u32,
    rows: u32,
}

impl<R: Rig> Fires<'_, R> {
    fn lane(&self, of: Fired) -> Lane {
        let Fired { held, rows, .. } = of;
        let set = &self.sets[of.set];
        let end = held + rows;
        Lane {
            slot: set.slot,
            word: self.case.word(self.trace, of.class, rows),
            tokens: (held..end).map(|at| mixed(at, of.draw) % VOCAB).collect(),
            kv: KvDelta {
                held,
                folded: held,
                write_end: end,
                ..KvDelta::default()
            },
            readout: Readout::Rows((0..rows).collect()),
            kv_less: self.case.keeps == Keeps::Nothing,
            rs_reset: if held == 0 {
                RsReset::Fresh
            } else {
                RsReset::Held
            },
            tables: (set.lists.iter())
                .map(|(id, tokens, slots)| (*id, slots[..end.div_ceil(*tokens) as usize].to_vec()))
                .collect(),
            record: if set.fixed.is_empty() {
                LaneRecord::Unstated
            } else {
                LaneRecord::Pieces(set.fixed.clone())
            },
            ..Lane::default()
        }
    }

    /// Fires `lanes` in one step: each lane's rows.
    fn fire(&mut self, lanes: &[Fired]) -> Vec<Vec<f32>> {
        let brings = self.case.brings;
        let of = |want| (0u32..).zip(lanes).filter(move |_| brings == want);
        let step = Step {
            lanes: lanes.iter().map(|&lane| self.lane(lane)).collect(),
            voxels: of(Brings::Clip)
                .map(|(lane, of)| StepVoxels {
                    lane,
                    clips: vec![[1, 2, 2 * of.rows]],
                    payload: (0..4 * of.rows).map(|at| unit(at, of.draw)).collect(),
                    input: of.class as u32,
                })
                .collect(),
            media: of(Brings::Picture)
                .map(|(lane, of)| picture(lane, of.rows, of.draw))
                .collect(),
            ..Step::default()
        };
        let name = self.case.name;
        let mut ticket = (self.engine)
            .submit(&FrameSubmission::of(step))
            .unwrap_or_else(|why| panic!("{name}: a fire of {} lane(s): {why}", lanes.len()));
        (self.engine)
            .settle_frame(&mut ticket)
            .unwrap_or_else(|why| panic!("{name}: the fire settles: {why}"));
        self.ran.insert(R::ran(&mut self.engine, self.way));
        (ticket.steps[0].readouts.iter())
            .map(|readout| readout.values.clone())
            .collect()
    }
}

/// `rows` merged patches of a picture, a token row each.
fn picture(lane: u32, rows: u32, draw: u32) -> StepMedia {
    let block = MERGE * MERGE;
    let patches = rows * block;
    let cell = |at: u32| {
        let (group, within) = (at / block, at % block);
        [0, within / MERGE, group * MERGE + within % MERGE]
    };
    StepMedia {
        lane,
        rows: vec![patches],
        runs: vec![0],
        patches: (0..patches * 3 * SIDE * SIDE)
            .map(|at| mixed(at, draw) as u8)
            .collect(),
        routes: (0..patches)
            .map(|at| if at < rows { at as i32 } else { -1 })
            .collect(),
        positions: (0..patches).flat_map(cell).map(|c| c as i32).collect(),
        grids: vec![1, MERGE as i32, (MERGE * rows) as i32],
        ..StepMedia::default()
    }
}

/// The parts of `got` that stand past [`BAR`] from `want`, rows of `widths`
/// side by side, `rows` of them.
fn apart(widths: &[u32], rows: u32, got: &[f32], want: &[f32]) -> Vec<String> {
    let width = widths.iter().sum::<u32>() as usize;
    // Two empty readouts agree, and compare nothing.
    assert_eq!(
        want.len(),
        rows as usize * width,
        "alone, a lane reads out every row it fires"
    );
    assert_eq!(got.len(), want.len(), "the rows read out");
    assert!(
        want.iter().all(|v| v.is_finite()),
        "alone, a lane is finite"
    );
    let mut out = Vec::new();
    let mut first = 0;
    for (part, &wide) in widths.iter().enumerate() {
        let of = |rows: &[f32]| -> Vec<Vec<f32>> {
            (rows.chunks(width))
                .map(|row| row[first..first + wide as usize].to_vec())
                .collect()
        };
        let (got, want) = (of(got), of(want));
        let most = (want.iter().flatten()).fold(0f32, |m, v| m.max(v.abs()));
        for (row, (got, want)) in got.iter().zip(&want).enumerate() {
            let off = (got.iter().zip(want))
                .map(|(a, b)| (a - b).abs())
                .fold(
                    0f32,
                    |m, v| if v.is_nan() { f32::INFINITY } else { m.max(v) },
                );
            if off > most * BAR {
                out.push(format!(
                    "part {part} row {row}: {off} off, the largest {most}"
                ));
            }
        }
        first += wide as usize;
    }
    out
}

/// Every pair of `case` one way: what stood apart, and the paths taken.
fn run<R: Rig>(case: &Case, way: usize, wrong: &mut Vec<String>) -> BTreeSet<Ran> {
    let (trace, widths) = case.trace(R::PLATFORM);
    let dir = std::env::temp_dir().join(format!(
        "pie-paired-{:?}-{}",
        R::PLATFORM,
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let path = dir.join("paired.zt");
    write(&path, &trace);
    let mut engine = R::open(way);
    let clips = case.brings == Brings::Clip;
    let pictures = case.brings == Brings::Picture;
    let loaded = engine
        .load(LoadRequest {
            trace: trace.clone(),
            checkpoint: Checkpoint::Path(path),
            budgets: Budgets {
                max_lanes: LANES,
                max_tokens: 16,
                buckets: vec![16],
                page_size: PAGE,
                max_context: CONTEXT,
                slots: 2 * LANES,
                max_patches: pictures.then_some(16 * MERGE * MERGE),
                max_images: pictures.then_some(LANES),
                max_voxels: clips.then_some(256),
                max_clips: clips.then_some(LANES),
                ..Budgets::default()
            },
            residency: Residency {
                device: R::device(),
                ..Residency::default()
            },
            ordinal: 0,
            frames_in_flight: 1,
            steps: Default::default(),
            contract: None,
        })
        .unwrap_or_else(|why| panic!("{}: the load: {why}", case.name));
    R::loaded(&mut engine, way);
    let mut facts = loaded.caps.chunks.clone();
    if case.keeps != Keeps::Nothing {
        let segments = facts.segments.committed.max(1);
        let pool = engine.pool().expect("the engine keeps a pool");
        pool.commit(segments).expect("the first segment commits");
        facts.segments.committed = segments;
    }
    // An engine starts at its least rung; the table's fires want its widest.
    if let [(least, _), .., (widest, _)] = facts.act_chunks[..] {
        let pool = engine.pool().expect("the engine keeps a pool");
        pool.set_rung(least, widest)
            .expect("the widest rung is backed");
    }
    let sets = match case.keeps {
        Keeps::Nothing => (0..2 * LANES)
            .map(|slot| Set {
                slot,
                lists: Vec::new(),
                fixed: Vec::new(),
            })
            .collect(),
        Keeps::Kv | Keeps::Record => sets(&facts, 2 * LANES),
    };
    let mut fires = Fires::<R> {
        case,
        trace: &trace,
        engine,
        way,
        sets,
        ran: BTreeSet::new(),
    };
    // Twice over, so what the first round kept serves the second.
    for round in 0..2u32 {
        for (at, mix) in (0u32..).zip(MIXES) {
            let beside: Vec<Fired> = (0usize..)
                .zip(*mix)
                .map(|(set, &(class, held, rows))| Fired {
                    set,
                    class,
                    draw: 1 + round * 100 + at * 10 + set as u32,
                    held,
                    rows,
                })
                .collect();
            let twin = |lane: &Fired| Fired {
                set: lane.set + LANES as usize,
                ..*lane
            };
            let keeps = case.keeps != Keeps::Nothing;
            for lane in beside.iter().filter(|lane| keeps && lane.held > 0) {
                let history = Fired {
                    held: 0,
                    rows: lane.held,
                    ..*lane
                };
                fires.fire(&[history]);
                fires.fire(&[twin(&history)]);
            }
            let mut check = |fires: &mut Fires<'_, R>, lanes: &[Fired], what: &str| {
                let alone: Vec<Vec<f32>> = (lanes.iter())
                    .map(|lane| fires.fire(&[twin(lane)]).swap_remove(0))
                    .collect();
                let together = fires.fire(lanes);
                for (lane, (got, want)) in together.iter().zip(&alone).enumerate() {
                    for found in apart(&widths, lanes[lane].rows, got, want) {
                        wrong.push(format!(
                            "{} (way {way}, round {round}, mix {at}, {what}) lane {lane}: {found}",
                            case.name
                        ));
                    }
                }
            };
            check(&mut fires, &beside, "beside");
            if keeps {
                let after: Vec<Fired> = (beside.iter())
                    .map(|lane| Fired {
                        held: lane.held + lane.rows,
                        rows: 1,
                        ..*lane
                    })
                    .collect();
                check(&mut fires, &after, "after");
            }
        }
    }
    let ran = std::mem::take(&mut fires.ran);
    drop(fires);
    let _ = std::fs::remove_dir_all(&dir);
    ran
}

/// Fires the table's cases, those whose names hold `PIE_PAIRED` where it is
/// set, and fails with every row that stood apart.
pub fn fire_all<R: Rig>() {
    let only = std::env::var("PIE_PAIRED").ok();
    let mut wrong = Vec::new();
    let mut ran = BTreeSet::new();
    for case in CASES {
        if only
            .as_ref()
            .is_some_and(|only| !case.name.contains(only.as_str()))
        {
            continue;
        }
        if let Some(op) = R::LACKS.iter().find(|op| case.holds(op, R::PLATFORM)) {
            eprintln!("{}: passed over, no `{op}` here", case.name);
            continue;
        }
        for way in 0..R::WAYS {
            // A case that panics is a line among the others, which still run.
            let fired = AssertUnwindSafe(|| run::<R>(case, way, &mut wrong));
            let took = match catch_unwind(fired) {
                Ok(took) => took,
                Err(why) => {
                    let why = (why.downcast_ref::<String>().map(String::as_str))
                        .or_else(|| why.downcast_ref::<&str>().copied())
                        .unwrap_or("a panic of no message");
                    wrong.push(format!("{} (way {way}): {why}", case.name));
                    continue;
                }
            };
            eprintln!("{} (way {way}): {took:?}", case.name);
            ran.extend(took);
        }
    }
    assert!(
        wrong.is_empty(),
        "{} rows apart or cases refused:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
    if only.is_none() {
        for path in R::PATHS {
            assert!(ran.contains(path), "no pair ran {path:?}: {ran:?}");
        }
    }
}
