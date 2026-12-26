//! Each op's paired fire (`poem_compiler::testing::paired`): a lane alone,
//! at the fire's first row, against the same lane fired beside another
//! class's of other weights and other rows, every row compared, and the step
//! after it, which reads what the pair wrote. The rows of the two classes
//! change while the fire's stay, so a body kept for one fire serves the next
//! with its windows elsewhere; the suite says by which paths its fires ran.
//! Every engine's suite holds this file.

use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;

use engine::Engine;
use engine::chunk::{ChunkFacts, ShapeId, SlotKind, SlotRole};
use engine::fire::{
    FoldLen, FrameSubmission, KvDelta, Lane, LaneRecord, Lineage, Readout, RsReset, Step,
    StepMedia, StepVoxels, WindowFold,
};
use engine::load::{Budgets, Checkpoint, LoadRequest, Residency};
use poem::{Dtype, Platform, Trace};
use poem_compiler::testing::paired::{Brings, CASES, Case, Keeps, Laid, MERGE, SIDE, VOCAB};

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
    /// How the last fire ran, by the engine's own word.
    fn ran(engine: &mut Self::Engine, way: usize) -> Ran;
    /// The ways each part of a case is fired by alone too ([`Laid::Alone`]).
    const ALONE: &'static [usize] = &[];
    /// The parts (a case's name holds it, its place) that must have been
    /// launched as a kept body holds them behind another class's rows.
    const LATE: &'static [(&'static str, usize)] = &[];
    /// Whether the engine keeps the row each record stands at, whatever a lane
    /// states: a row told unfolded is then not folded twice.
    const KEEPS_FOLDS: bool = true;
    /// Whether the last fire launched some class's rows, behind another's,
    /// as a kept body holds them.
    fn late(_engine: &mut Self::Engine) -> bool {
        false
    }
}

/// `(class, rows held, rows fired)` a lane; each fire of eight rows or three,
/// but one wide enough for the kernels of a prompt. The lanes of a fire hold
/// other counts of keys, some past one page, each its last page filled
/// differently and none to its end: a table read at another lane's row then
/// tells another end.
type Mix = &'static [(usize, u32, u32)];
const MIXES: &[Mix] = &[
    &[(0, 0, 3), (1, 0, 5)],
    &[(0, 0, 5), (1, 0, 3)],
    &[(1, 0, 2), (0, 0, 1), (1, 0, 5)],
    &[(0, 6, 4), (1, 21, 4)],
    &[(0, 37, 2), (1, 6, 6)],
    &[(0, 7, 6), (1, 19, 2)],
    &[(1, 6, 1), (0, 27, 1), (1, 41, 1)],
    &[(0, 0, 41), (1, 0, 23)],
];
pub const PAGE: u32 = 16;
const CONTEXT: u32 = 128;
/// The most rows a mix fires.
const ROWS: u32 = 64;
const LANES: u32 = 4;
/// How far a lane may stand from what it answers alone, of the largest
/// value of the part compared: the rounding of another kernel of its op.
pub const BAR: f32 = 0.05;

pub fn mixed(at: u32, seed: u32) -> u32 {
    let x = (at + 1)
        .wrapping_mul(0x9e37_79b1)
        .wrapping_add(seed.wrapping_mul(0x85eb_ca77));
    let x = (x ^ (x >> 15)).wrapping_mul(0xc2b2_ae3d);
    x ^ (x >> 13)
}

/// The rows a lane of `rows` reads out: every one, or eight from its first to
/// its last, as a load seats no more than sixteen a fire here.
fn read(rows: u32) -> Vec<u32> {
    match rows {
        0..=8 => (0..rows).collect(),
        _ => (0..8).map(|at| at * (rows - 1) / 7).collect(),
    }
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

/// A sequence's slots: its pages of each list and its record's pieces, and
/// those of the buffers it leaves rows in to fold later.
pub struct Set {
    pub slot: u32,
    pub lists: Vec<(ShapeId, u32, Vec<u32>)>,
    pub fixed: Vec<(ShapeId, Vec<[u32; 2]>)>,
    pub buffers: Vec<(ShapeId, SlotRole, u32, Vec<u32>)>,
}

/// The chunks left behind the sets' for a guest's tables and channels.
pub const GUEST: u32 = 2;

/// `count` sets of `facts`' state shapes, each shape's slots from a chunk of
/// its own on, and the first chunk past them.
fn sets(facts: &ChunkFacts, count: u32) -> (Vec<Set>, u32) {
    let mut sets: Vec<Set> = (0..count)
        .map(|slot| Set {
            slot,
            lists: Vec::new(),
            fixed: Vec::new(),
            buffers: Vec::new(),
        })
        .collect();
    let mut chunk = facts
        .reserved
        .iter()
        .map(|run| run.chunks)
        .sum::<u32>()
        .max(1);
    let state = |role| matches!(role, SlotRole::State | SlotRole::Ring);
    let buffer = |role| matches!(role, SlotRole::RsBuffer | SlotRole::WindowBuffer);
    let shapes = facts.shapes.iter();
    for shape in shapes.filter(|s| state(s.role) || buffer(s.role)) {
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
                SlotKind::List { tokens, .. } if buffer(shape.role) => {
                    let own = own.collect();
                    set.buffers.push((shape.id, shape.role, tokens, own));
                }
                SlotKind::List { tokens, .. } => set.lists.push((shape.id, tokens, own.collect())),
            }
        }
        chunk += (need * count).div_ceil(shape.slots_per_chunk);
    }
    (sets, chunk)
}

struct Fires<'a, R: Rig> {
    case: &'a Case,
    opened: &'a mut Opened<R::Engine>,
    way: usize,
    laid: Laid,
    /// How the fires of several lanes, one of several rows, ran, and how many.
    ran: BTreeMap<Ran, usize>,
    late: bool,
}

/// One lane: its set, its class, the draw of its content, and its rows.
#[derive(Clone, Copy)]
struct Fired {
    set: usize,
    class: usize,
    draw: u32,
    held: u32,
    rows: u32,
    /// Fired as its own twin, alone.
    twin: bool,
    /// Brings no picture, where the case's lanes do.
    bare: bool,
    /// Brings its clip's voxels in twice the rows, half as long: a plane
    /// strided down holds other rows of it, a fire's counts being the same.
    tall: bool,
    /// Reads out its last row alone, as a served prompt does: a body carries
    /// a row a lane, and a fire that reads more walks.
    last: bool,
}

impl Fired {
    fn reads(&self) -> Vec<u32> {
        match self.last {
            true => vec![self.rows - 1],
            false => read(self.rows),
        }
    }
}

impl<R: Rig> Fires<'_, R> {
    fn lane(&self, of: Fired) -> Lane {
        let Fired { held, rows, .. } = of;
        let set = &self.opened.sets[of.set];
        let end = held + rows;
        Lane {
            slot: set.slot,
            word: self.case.word(&self.opened.trace, of.class, rows, of.bare),
            tokens: (held..end).map(|at| mixed(at, of.draw) % VOCAB).collect(),
            kv: KvDelta {
                held,
                folded: held,
                write_end: end,
                ..KvDelta::default()
            },
            readout: Readout::Rows(of.reads()),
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
            // Every row folds into its layer's ring as it is fired.
            window: self.opened.windowed.map(|page| WindowFold {
                base: end - end % page,
                fold: FoldLen::Host(rows),
                lineage: Lineage::Set,
            }),
            ..Lane::default()
        }
    }

    /// Fires `lanes` in one step: each lane's rows, or why the engine
    /// refuses them.
    fn fire(&mut self, lanes: &[Fired]) -> Result<Vec<Vec<f32>>, String> {
        let brings = self.case.brings;
        let of = |want| (0u32..).zip(lanes).filter(move |_| brings == want);
        let step = Step {
            lanes: lanes.iter().map(|&lane| self.lane(lane)).collect(),
            voxels: of(Brings::Clip)
                .map(|(lane, of)| match of.tall && of.rows.is_multiple_of(2) {
                    true => (lane, of, [1, 4, of.rows]),
                    false => (lane, of, [1, 2, 2 * of.rows]),
                })
                .chain(of(Brings::ClipApart).map(|(lane, of)| {
                    let longer = if of.twin { 3 } else { 0 };
                    (lane, of, [1, 1, of.rows + longer])
                }))
                .map(|(lane, of, clip)| StepVoxels {
                    lane,
                    clips: vec![clip],
                    payload: (0..clip.iter().product())
                        .map(|at| unit(at, of.draw))
                        .collect(),
                    // The classes read one clip input together, or each its own.
                    input: if self.laid == Laid::Apart {
                        of.class as u32
                    } else {
                        0
                    },
                })
                .collect(),
            media: of(Brings::Picture)
                .filter(|(_, of)| !of.bare)
                .map(|(lane, of)| picture(lane, of.rows, of.draw))
                .collect(),
            ..Step::default()
        };
        let mut ticket = (self.opened.engine)
            .submit(&FrameSubmission::of(step))
            .map_err(|why| format!("refused: {why}"))?;
        if !ticket.refused.is_empty() {
            return Err(format!("refused: {:?}", ticket.refused));
        }
        (self.opened.engine)
            .settle_frame(&mut ticket)
            .map_err(|why| format!("refused as it settles: {why}"))?;
        let ran = R::ran(&mut self.opened.engine, self.way);
        if lanes.len() > 1 {
            self.late |= R::late(&mut self.opened.engine);
            if lanes.iter().any(|lane| lane.rows > 1) {
                *self.ran.entry(ran).or_default() += 1;
            }
        }
        Ok((ticket.steps[0].readouts.iter())
            .map(|readout| readout.values.clone())
            .collect())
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

/// What a case's fires compared.
struct Compared {
    /// Each part's columns, side by side in a row.
    widths: Vec<u32>,
    /// Each part's least and largest value, a lane alone.
    spread: Vec<[f32; 2]>,
    values: usize,
}

impl Compared {
    /// The parts of `got` that stand past [`BAR`] from `want`, `rows` rows.
    fn apart(&mut self, rows: u32, got: &[f32], want: &[f32]) -> Vec<String> {
        let width = self.widths.iter().sum::<u32>() as usize;
        // Two empty readouts agree, and compare nothing.
        for (who, read) in [("alone", want), ("together", got)] {
            if read.len() != rows as usize * width {
                return vec![format!(
                    "{who}, {} values read out of {rows} rows of {width}",
                    read.len()
                )];
            }
        }
        if want.iter().any(|v| !v.is_finite()) {
            return vec!["alone, a row is not finite".to_string()];
        }
        self.values += want.len();
        let mut out = Vec::new();
        let mut first = 0;
        for (part, (&wide, spread)) in self.widths.iter().zip(&mut self.spread).enumerate() {
            let cut = first..first + wide as usize;
            first = cut.end;
            let of = |rows: &[f32]| -> Vec<Vec<f32>> {
                (rows.chunks(width))
                    .map(|row| row[cut.clone()].to_vec())
                    .collect()
            };
            let (got, want) = (of(got), of(want));
            for &v in want.iter().flatten() {
                *spread = [spread[0].min(v), spread[1].max(v)];
            }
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
        }
        out
    }

    /// What of the case could have shown no fault.
    fn hollow(&self) -> Vec<String> {
        let same = |(part, [least, most]): (usize, &[f32; 2])| {
            (least >= most).then(|| format!("part {part} is {most} in every row of every lane"))
        };
        (self.spread.iter().enumerate())
            .filter_map(same)
            .chain((self.values == 0).then(|| "nothing was compared".to_string()))
            .collect()
    }
}

/// What a case's fires took.
#[derive(Default)]
struct Took {
    /// The paths of its fires of several lanes and rows.
    ran: BTreeMap<Ran, usize>,
    /// Whether a class was launched behind another as a kept body holds it.
    late: bool,
    values: usize,
}

/// A case's program loaded, and slots for two lanes of each a fire holds.
pub struct Opened<E> {
    pub engine: E,
    pub trace: Trace,
    /// The columns of each part, side by side in a row it reads out.
    pub widths: Vec<u32>,
    pub sets: Vec<Set>,
    /// The rows a page of the windowed layers holds, where the load keeps
    /// them in rings.
    pub windowed: Option<u32>,
    // (the beams' test reads these two, which not every engine's suite holds)
    #[allow(dead_code)]
    pub facts: ChunkFacts,
    /// The first of [`GUEST`] committed chunks no set's slots lie in.
    #[allow(dead_code)]
    pub guest: u32,
    dir: std::path::PathBuf,
}

impl<E> Drop for Opened<E> {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// Loads `case`, or says why the engine refuses it.
pub fn open<R: Rig>(case: &Case, laid: Laid, way: usize) -> Result<Opened<R::Engine>, String> {
    let (trace, widths) = case.trace(R::PLATFORM, laid);
    let dir = std::env::temp_dir().join(format!(
        "pie-paired-{:?}-{}",
        R::PLATFORM,
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let path = dir.join("paired.zt");
    write(&path, &trace);
    let mut engine = R::open(way);
    let clips = matches!(case.brings, Brings::Clip | Brings::ClipApart);
    let pictures = case.brings == Brings::Picture;
    let loaded = engine.load(LoadRequest {
        trace: trace.clone(),
        checkpoint: Checkpoint::Path(path),
        budgets: Budgets {
            max_lanes: LANES,
            max_tokens: ROWS,
            buckets: vec![ROWS],
            page_size: PAGE,
            max_context: CONTEXT,
            slots: 2 * LANES,
            max_patches: pictures.then_some(ROWS * MERGE * MERGE),
            max_images: pictures.then_some(LANES),
            max_voxels: clips.then_some(2048),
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
    });
    let loaded = loaded.map_err(|why| format!("the load refused: {why}"))?;
    R::loaded(&mut engine, way);
    let facts = &loaded.caps.chunks;
    // An engine starts at its least rung; the table's fires want its widest.
    if let [(least, _), .., (widest, _)] = facts.act_chunks[..] {
        let pool = engine.pool().expect("the engine keeps a pool");
        pool.set_rung(least, widest)
            .expect("the widest rung is backed");
    }
    let (sets, guest) = match case.keeps {
        Keeps::Nothing => (
            (0..2 * LANES)
                .map(|slot| Set {
                    slot,
                    lists: Vec::new(),
                    fixed: Vec::new(),
                    buffers: Vec::new(),
                })
                .collect(),
            0,
        ),
        Keeps::Kv | Keeps::Record => {
            let (sets, guest) = sets(facts, 2 * LANES);
            let segments = (guest + GUEST).div_ceil(facts.segment_chunks.max(1));
            let pool = engine.pool().expect("the engine keeps a pool");
            pool.commit(segments.max(facts.segments.committed))
                .expect("the sets' segments commit");
            (sets, guest)
        }
    };
    Ok(Opened {
        windowed: (!facts.windowed.is_empty()).then(|| facts.page_tokens()),
        facts: facts.clone(),
        guest,
        engine,
        trace,
        widths,
        sets,
        dir,
    })
}

/// Every pair of `case` one way: what stood apart, into `wrong`.
fn run<R: Rig>(case: &Case, laid: Laid, way: usize, wrong: &mut Vec<String>) -> Took {
    let mut opened = match open::<R>(case, laid, way) {
        Ok(opened) => opened,
        Err(why) => {
            wrong.push(format!("{} {laid:?} (way {way}): {why}", case.name));
            return Took::default();
        }
    };
    let widths = opened.widths.clone();
    let mut fires = Fires::<R> {
        case,
        opened: &mut opened,
        way,
        laid,
        ran: BTreeMap::new(),
        late: false,
    };
    let mut compared = Compared {
        spread: vec![[f32::INFINITY, f32::NEG_INFINITY]; widths.len()],
        widths,
        values: 0,
    };
    // Twice over, so what the first round kept serves the second.
    for round in 0..2u32 {
        for (at, mix) in (0u32..).zip(MIXES) {
            let mut beside: Vec<Fired> = (0usize..)
                .zip(*mix)
                .map(|(set, &(class, held, rows))| Fired {
                    set,
                    class,
                    draw: 1 + round * 100 + at * 10 + set as u32,
                    held,
                    rows,
                    twin: false,
                    bare: false,
                    tall: false,
                    last: (at + round) % 2 == 1,
                })
                .collect();
            // Text lanes of both classes beside their pictures: a class
            // without patches that lies between two with them parts their
            // token rows, never their patches.
            let rows: u32 = beside.iter().map(|lane| lane.rows).sum();
            if case.brings == Brings::Picture && beside.len() == 2 && rows + 4 <= ROWS {
                for class in 0..2 {
                    beside.push(Fired {
                        set: 2 + class,
                        class,
                        draw: 5 + round * 100 + at * 10 + class as u32,
                        held: 0,
                        rows: 2,
                        twin: false,
                        bare: true,
                        tall: false,
                        last: (at + round) % 2 == 1,
                    });
                }
            }
            let twin = |lane: &Fired| Fired {
                set: lane.set + LANES as usize,
                twin: true,
                ..*lane
            };
            let keeps = case.keeps != Keeps::Nothing;
            for lane in beside.iter().filter(|lane| keeps && lane.held > 0) {
                let history = Fired {
                    held: 0,
                    rows: lane.held,
                    ..*lane
                };
                for history in [history, twin(&history)] {
                    if let Err(why) = fires.fire(&[history]) {
                        wrong.push(format!(
                            "{} {laid:?} (way {way}): {} rows alone {why}",
                            case.name, history.rows
                        ));
                    }
                }
            }
            let mut check = |fires: &mut Fires<'_, R>, lanes: &[Fired], when: &str| {
                let mut say = |what: String| {
                    wrong.push(format!(
                        "{} {laid:?} (way {way}, round {round}, mix {at}, {when}) {what}",
                        case.name
                    ));
                };
                let mut alone: Vec<Vec<f32>> = Vec::new();
                for lane in lanes {
                    match fires.fire(&[twin(lane)]) {
                        Ok(mut rows) => alone.push(rows.swap_remove(0)),
                        Err(why) => return say(format!("alone {why}")),
                    }
                }
                let together = match fires.fire(lanes) {
                    Ok(together) => together,
                    Err(why) => return say(format!("together {why}")),
                };
                if together.len() != lanes.len() {
                    say(format!(
                        "{} lanes read out of {}",
                        together.len(),
                        lanes.len()
                    ));
                }
                for (lane, (got, want)) in together.iter().zip(&alone).enumerate() {
                    for found in compared.apart(lanes[lane].reads().len() as u32, got, want) {
                        say(format!("lane {lane}: {found}"));
                    }
                }
            };
            check(&mut fires, &beside, "beside");
            // Clips of other shapes and as many voxels, on both sides of what
            // was recorded of these: what lies by their sizes is the fire's.
            if case.brings == Brings::Clip {
                for (tall, when) in [([true, false], "the first taller"), ([true; 2], "taller")] {
                    let shaped: Vec<Fired> = (beside.iter())
                        .map(|lane| Fired {
                            tall: tall[lane.class],
                            ..*lane
                        })
                        .collect();
                    check(&mut fires, &shaped, when);
                }
                check(&mut fires, &beside, "beside again");
            }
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
    let late = fires.late;
    drop(fires);
    for hollow in compared.hollow() {
        wrong.push(format!("{} {laid:?} (way {way}): {hollow}", case.name));
    }
    Took {
        ran,
        late,
        values: compared.values,
    }
}

/// [`run`], a panic of it a line among the others, which still run.
fn caught<R: Rig>(case: &Case, laid: Laid, way: usize, wrong: &mut Vec<String>) -> Took {
    let fired = AssertUnwindSafe(|| run::<R>(case, laid, way, wrong));
    catch_unwind(fired).unwrap_or_else(|why| {
        let why = (why.downcast_ref::<String>().map(String::as_str))
            .or_else(|| why.downcast_ref::<&str>().copied())
            .unwrap_or("a panic of no message");
        wrong.push(format!("{} {laid:?} (way {way}): {why}", case.name));
        Took::default()
    })
}

/// Fires the table's cases, those whose names hold `PIE_PAIRED` where it is
/// set, and fails with every row that stood apart.
pub fn fire_all<R: Rig>() {
    let only = std::env::var("PIE_PAIRED").ok();
    let mut wrong = Vec::new();
    let mut ran: BTreeMap<Ran, usize> = BTreeMap::new();
    let mut never: Vec<&str> = Vec::new();
    let mut asked = 0;
    for case in CASES {
        if only
            .as_ref()
            .is_some_and(|only| !case.name.contains(only.as_str()))
        {
            continue;
        }
        asked += 1;
        if let Some(op) = R::LACKS.iter().find(|op| case.holds(op, R::PLATFORM)) {
            eprintln!("{}: passed over, no `{op}` here", case.name);
            continue;
        }
        let mut own: BTreeMap<Ran, usize> = BTreeMap::new();
        for way in 0..R::WAYS {
            let took = caught::<R>(case, Laid::Apart, way, &mut wrong);
            eprintln!(
                "{} (way {way}): {} values, {:?}{}",
                case.name,
                took.values,
                took.ran,
                if took.late { ", kept late" } else { "" }
            );
            for (path, fires) in took.ran {
                *own.entry(path).or_default() += fires;
            }
        }
        for path in R::PATHS.iter().filter(|path| !own.contains_key(path)) {
            eprintln!("{}: no fire of it ran {path:?}", case.name);
        }
        if !own.contains_key(&Ran::Replayed) {
            never.push(case.name);
        }
        for (path, fires) in own {
            *ran.entry(path).or_default() += fires;
        }
        if R::ALONE.is_empty() {
            continue;
        }
        let parts = case.trace(R::PLATFORM, Laid::Apart).1.len();
        for part in 0..parts {
            let mut late = false;
            for &way in R::ALONE {
                let took = caught::<R>(case, Laid::Alone(part), way, &mut wrong);
                eprintln!(
                    "{} part {part} alone (way {way}): {} values, {:?}{}",
                    case.name,
                    took.values,
                    took.ran,
                    if took.late {
                        ", kept late"
                    } else {
                        ", NEVER kept late"
                    }
                );
                late |= took.late;
            }
            let must = |(name, at): &(&str, usize)| *at == part && case.name.contains(name);
            if !late && R::LATE.iter().any(must) {
                wrong.push(format!(
                    "{} part {part}: no fire kept it behind another class's rows",
                    case.name
                ));
            }
        }
    }
    eprintln!("fires of several classes, by the path they ran: {ran:?}");
    if R::PATHS.contains(&Ran::Replayed) {
        eprintln!("cases no fire of which was replayed: {never:?}");
    }
    assert!(asked > 0, "no case's name holds {only:?}");
    assert!(
        wrong.is_empty(),
        "{} rows apart or cases refused:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
    if only.is_none() {
        for path in R::PATHS {
            assert!(ran.contains_key(path), "no pair ran {path:?}: {ran:?}");
        }
    }
}
