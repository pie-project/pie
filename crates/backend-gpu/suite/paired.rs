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
use poem_compiler::testing::paired::{
    Brings, CASES, Case, Keeps, LANES as BESIDE, Laid, MERGE, OVER, SIDE, VOCAB, drawn, unfinite,
};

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

/// An op a fire launched over some of its classes alone.
#[allow(dead_code, reason = "an engine may not say what it launched")]
#[derive(Debug, Clone, Copy)]
pub struct Launched {
    pub op: &'static str,
    /// Its rows lie behind another class's, else at the fire's first.
    pub late: bool,
    /// By a kept body, whose kernel finds its rows; else walked over pointers
    /// cut at them.
    pub kept: bool,
}

/// Parts of the cases a name begins, by their places, and why they are let
/// off what every other part is held to.
pub type LetOff = &'static [(&'static str, &'static [usize], &'static str)];

/// An engine the pairs run on, one a way of running fires.
pub trait Rig {
    type Engine: Engine;
    const PLATFORM: Platform;
    /// The ways this engine runs fires, by index.
    const WAYS: usize;
    /// The paths the ways take between them, every one of which some fire of
    /// the table must have run by.
    const PATHS: &'static [Ran];
    /// The engine, its load to lay fires of [`ROWS`] rows whatever its rule
    /// for the widest picks: of a case that reads no weight, one row.
    fn open(way: usize) -> Self::Engine;
    fn device() -> engine::Allowance;
    /// Sets a loaded engine to its way, where opening it could not.
    fn loaded(_engine: &mut Self::Engine, _way: usize) {}
    /// How the last fire ran, by the engine's own word.
    fn ran(engine: &mut Self::Engine, way: usize) -> Ran;
    /// The ops this engine has no kernel for: a case of one is refused by the
    /// op's name, not run. The entry goes as the kernel lands.
    const LACKS: &'static [&'static str] = &[];
    /// The ways each part of a case is fired by alone too ([`Laid::Alone`]).
    /// Between them, every op of the part must have been launched over a
    /// class's rows at the fire's first and behind another class's, by each
    /// of [`Rig::PATHS`], and behind another's by a kept body.
    const ALONE: &'static [usize] = &[];
    /// The parts no body is kept of.
    const PLAIN: LetOff = &[];
    /// The parts a kept body walks. One it launches by a kernel that finds
    /// its rows is no longer let off.
    const WALKED: LetOff = &[];
    /// The ops the last fire launched over some of its classes alone.
    fn launched(_engine: &mut Self::Engine) -> Vec<Launched> {
        Vec::new()
    }
}

/// Where `case`'s part `part` is in `of`, if it is.
fn let_off(of: LetOff, case: &str, part: usize) -> Option<&'static str> {
    (of.iter())
        .find(|(name, parts, _)| case.starts_with(name) && parts.contains(&part))
        .map(|(_, _, why)| *why)
}

/// Where an op was launched over one class's rows.
#[derive(Debug, Default, Clone, Copy)]
struct Lay {
    first: bool,
    late: bool,
    /// Behind another class's, by a kept body.
    kept: bool,
}

/// By path and op, over the fires of several lanes.
type Lays = BTreeMap<(Ran, &'static str), Lay>;

/// What the fires of one part alone left unshown.
fn unshown<R: Rig>(case: &Case, part: usize, lays: &Lays) -> Vec<String> {
    let mut out = Vec::new();
    // The first class's rows lie at the fire's first, the second's behind them.
    let [first, late] = case.own(R::PLATFORM, part);
    let plain = let_off(R::PLAIN, case.name, part);
    // (a replay launches and walks what the walk its body was laid by did)
    let paths = || R::PATHS.iter().filter(|&&path| path != Ran::Bodied);
    for &path in paths() {
        if plain.is_some() && path != Ran::Plain {
            continue;
        }
        let at = |op: &'static str| lays.get(&(path, op)).copied().unwrap_or_default();
        for &op in &first {
            if !at(op).first {
                out.push(format!("{op} never ran {path:?} at the fire's first row"));
            }
        }
        for &op in &late {
            if !at(op).late {
                out.push(format!(
                    "{op} never ran {path:?} behind another class's rows"
                ));
            }
        }
    }
    if first.is_empty() || late.is_empty() {
        out.push("a class computes nothing of it by itself".to_string());
    }
    // A body holds what of the part its kernels find.
    let kept = |path: Ran| {
        let by_a_body = |&op: &&'static str| lays.get(&(path, op)).is_some_and(|lay| lay.kept);
        late.iter().any(by_a_body)
    };
    for &path in paths().filter(|&&path| path != Ran::Plain) {
        match (kept(path), let_off(R::WALKED, case.name, part).or(plain)) {
            (false, None) => out.push(format!(
                "{path:?}, a body walks it behind another class's rows, and it is not let off"
            )),
            (true, Some(why)) => out.push(format!(
                "{path:?}, a body launches it behind another class's rows: it is let off as \"{why}\""
            )),
            _ => {}
        }
    }
    out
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
    // A step and a prompt of each class: of classes that attend, a load lays
    // the body all four are in, and a fire short of one walks. (The prompts'
    // rows are the load's own: an attention planned on the host replays at
    // the rows its body was laid for alone.)
    &[(0, 27, 1), (1, 6, 1), (0, 6, 31), (1, 21, 31)],
];
pub const PAGE: u32 = 16;
const CONTEXT: u32 = 128;
/// The most rows a mix fires.
pub const ROWS: u32 = 64;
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

/// The most rows a lane reads out.
const READS: u32 = 8;

/// The rows a lane of `rows` reads out: every one, or eight from its first to
/// its last, as a load seats no more than sixteen a fire here.
fn read(rows: u32) -> Vec<u32> {
    match rows {
        0..=READS => (0..rows).collect(),
        _ => (0..READS).map(|at| at * (rows - 1) / (READS - 1)).collect(),
    }
}

/// The first row of `got` that stands apart from `want`, by `bar` of the
/// largest value of its part.
pub fn apart(widths: &[u32], got: &[Vec<f32>], want: &[Vec<f32>], bar: f32) -> Option<String> {
    let mut first = 0;
    for (part, &width) in widths.iter().enumerate() {
        let of = first..first + width as usize;
        first = of.end;
        let most = (want.iter().flat_map(|row| &row[of.clone()])).fold(0f32, |m, v| m.max(v.abs()));
        for (row, (got, want)) in got.iter().zip(want).enumerate() {
            let off = (got[of.clone()].iter().zip(&want[of.clone()]))
                .map(|(a, b)| (a - b).abs())
                .fold(
                    0f32,
                    |m, v| if v.is_nan() { f32::INFINITY } else { m.max(v) },
                );
            if off > most * bar {
                return Some(format!(
                    "part {part} row {row}: {off} off, the largest {most}"
                ));
            }
        }
    }
    None
}

/// A value of `[-1, 1)`.
fn unit(at: u32, seed: u32) -> f32 {
    (mixed(at, seed) >> 8) as f32 / 8_388_608.0 - 1.0
}

/// What [`write`] stores of `param`: drawn by its name, the second class's
/// larger.
pub fn values(param: &poem_ir::Param) -> Vec<f32> {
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
    let (scale, shift) = drawn(&param.name);
    let value = |at| {
        unfinite(&param.name, at / fan as u32)
            .unwrap_or(unit(at, seed) * gain * scale / fan.sqrt() + shift)
    };
    match param.dtype {
        Dtype::F32 => (0..count).map(value).collect(),
        Dtype::Bf16 => (0..count)
            .map(|at| f32::from_bits(value(at).to_bits() & 0xffff_0000))
            .collect(),
        other => panic!("`{}` is stored {other:?}", param.name),
    }
}

/// `values`, each a bf16, as they are stored.
pub fn bf16(values: &[f32]) -> Vec<u8> {
    (values.iter())
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

/// `trace`'s planes, as `drawn` draws each.
fn write(path: &Path, trace: &Trace, drawn: &dyn Fn(&poem_ir::Param) -> Vec<f32>) {
    let mut writer = ztensor::Writer::create(path).expect("the container opens");
    // The container takes its planes in the order of their names.
    let mut params: Vec<_> = trace.params.iter().collect();
    params.sort_by(|a, b| a.name.cmp(&b.name));
    for param in params {
        let values = drawn(param);
        let (leaf, bytes): (_, Vec<u8>) = if param.dtype == Dtype::F32 {
            let bytes = values.iter().flat_map(|v| v.to_le_bytes());
            (ztensor::Leaf::F32, bytes.collect())
        } else {
            (ztensor::Leaf::BF16, bf16(&values))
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

/// `count` sets of `facts`' state shapes, each shape's slots from a chunk of
/// its own on, and the first chunk past them; refused where they reach the
/// chunks a fire's activation takes, which every fire writes over.
fn sets(facts: &ChunkFacts, count: u32) -> Result<(Vec<Set>, u32), String> {
    let mut sets: Vec<Set> = (0..count)
        .map(|slot| Set {
            slot,
            lists: Vec::new(),
            fixed: Vec::new(),
            buffers: Vec::new(),
        })
        .collect();
    // Past what the load holds itself: its reserved chunks, and those it
    // seated its weights in.
    let held = facts.reserved.iter().map(|run| run.chunks).sum::<u32>();
    let mut chunk = (facts.weights.iter())
        .filter_map(|shape| Some((shape.seated? + shape.count).div_ceil(shape.slots_per_chunk)))
        .fold(held.max(1), u32::max);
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
    let act = facts.act_chunks.last().map_or(0, |&(_, chunks)| chunks);
    if chunk + act > facts.total_chunks {
        return Err(format!(
            "{count} sets take {chunk} chunks and a fire {act}, of a pool of {}",
            facts.total_chunks
        ));
    }
    Ok((sets, chunk))
}

struct Fires<'a, R: Rig> {
    case: &'a Case,
    opened: &'a mut Opened<R::Engine>,
    way: usize,
    laid: Laid,
    /// How the fires of several lanes, one of several rows, ran, and how many.
    ran: BTreeMap<Ran, usize>,
    lays: Lays,
}

/// One lane: its set, its class, the draw of its content, and its rows.
#[derive(Clone, Copy, Default)]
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
    /// Its tokens are of the vocabulary's lower half (`Some(false)`) or its
    /// upper ([`unfinite`]), not of all.
    upper: Option<bool>,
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
            tokens: (held..end)
                .map(|at| match (mixed(at, of.draw), of.upper) {
                    (drawn, None) => drawn % VOCAB,
                    (drawn, Some(upper)) => drawn % (VOCAB / 2) + u32::from(upper) * VOCAB / 2,
                })
                .collect(),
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
            .submit(&FrameSubmission::of(step.rows(), step))
            .map_err(|why| format!("refused: {why}"))?;
        if !ticket.refused.is_empty() {
            return Err(format!("refused: {:?}", ticket.refused));
        }
        (self.opened.engine)
            .settle_frame(&mut ticket)
            .map_err(|why| format!("refused as it settles: {why}"))?;
        let ran = R::ran(&mut self.opened.engine, self.way);
        if lanes.len() > 1 {
            for at in R::launched(&mut self.opened.engine) {
                let lay = self.lays.entry((ran, at.op)).or_default();
                lay.first |= !at.late;
                lay.late |= at.late;
                lay.kept |= at.late && at.kept;
            }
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
    lays: Lays,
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
    /// The first chunk past the sets', which the load is not asked to commit.
    #[allow(dead_code)]
    pub past: u32,
    dir: std::path::PathBuf,
}

impl<E> Drop for Opened<E> {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// Loads `case`, or says why the engine refuses it.
pub fn open<R: Rig>(case: &Case, laid: Laid, way: usize) -> Result<Opened<R::Engine>, String> {
    let of = case.trace(R::PLATFORM, laid);
    load::<R>(of, (case.brings, case.keeps), Default::default(), way)
}

/// Loads `trace`, whose lanes bring and keep what is said, serving `adapters`,
/// or says why the engine refuses it.
pub fn load<R: Rig>(
    of: (Trace, Vec<u32>),
    lanes: (Brings, Keeps),
    adapters: engine::Adapters,
    way: usize,
) -> Result<Opened<R::Engine>, String> {
    load_drawn::<R>(of, lanes, adapters, way, &values)
}

/// [`load`], its planes as `drawn` draws each.
fn load_drawn<R: Rig>(
    (trace, widths): (Trace, Vec<u32>),
    (brings, keeps): (Brings, Keeps),
    adapters: engine::Adapters,
    way: usize,
    drawn: &dyn Fn(&poem_ir::Param) -> Vec<f32>,
) -> Result<Opened<R::Engine>, String> {
    // (its own: the tests of one process open their cases side by side)
    static OPENED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let dir = std::env::temp_dir().join(format!(
        "pie-paired-{:?}-{}-{}",
        R::PLATFORM,
        std::process::id(),
        OPENED.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let path = dir.join("paired.zt");
    write(&path, &trace, drawn);
    let mut engine = R::open(way);
    let clips = matches!(brings, Brings::Clip | Brings::ClipApart);
    let pictures = brings == Brings::Picture;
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
            // (told it may stream them, an engine arms its bodies and takes
            // its whole pool only as the runtime names its first residency)
            weights_held: true,
            adapters,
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
    let (sets, past) = match keeps {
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
            let (sets, past) = sets(facts, 2 * LANES)?;
            let segments = past.div_ceil(facts.segment_chunks.max(1));
            let pool = engine.pool().expect("the engine keeps a pool");
            pool.commit(segments.max(facts.segments.committed))
                .expect("the sets' segments commit");
            (sets, past)
        }
    };
    Ok(Opened {
        windowed: (!facts.windowed.is_empty()).then(|| facts.page_tokens()),
        facts: facts.clone(),
        past,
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
        lays: Lays::new(),
    };
    let mut compared = Compared {
        spread: vec![[f32::INFINITY, f32::NEG_INFINITY]; widths.len()],
        widths,
        values: 0,
    };
    // What the first round kept serves the third, both reading a lane's last
    // row alone; every row is compared in the round between.
    for round in 0..3u32 {
        for (at, mix) in (0u32..).zip(MIXES) {
            // A class that runs over the rows it reads out reads out each, and
            // brings no more than a lane reads out.
            let out = |class| case.reads_out && class == 1;
            let mut beside: Vec<Fired> = (0usize..)
                .zip(*mix)
                .map(|(set, &(class, held, rows))| Fired {
                    set,
                    class,
                    draw: 1 + round * 100 + at * 10 + set as u32,
                    held,
                    rows: if out(class) { rows.min(READS) } else { rows },
                    twin: false,
                    bare: false,
                    tall: false,
                    last: if case.reads_out {
                        !out(class)
                    } else {
                        round != 1
                    },
                    upper: None,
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
                        last: round != 1,
                        upper: None,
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
                let step = if out(lane.class) { READS } else { lane.held };
                let history = (0..lane.held).step_by(step as usize).map(|held| Fired {
                    held,
                    rows: step.min(lane.held - held),
                    ..*lane
                });
                for history in history.flat_map(|history| [history, twin(&history)]) {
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
    let lays = std::mem::take(&mut fires.lays);
    drop(fires);
    for hollow in compared.hollow() {
        wrong.push(format!("{} {laid:?} (way {way}): {hollow}", case.name));
    }
    Took {
        ran,
        lays,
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
    // The ops launched behind another class's rows, and whether by a body.
    let mut found: BTreeMap<&str, bool> = BTreeMap::new();
    for case in CASES {
        if only
            .as_ref()
            .is_some_and(|only| !case.name.contains(only.as_str()))
        {
            continue;
        }
        asked += 1;
        if let Some(op) = R::LACKS.iter().find(|op| case.holds(op, R::PLATFORM)) {
            let mut refused = Vec::new();
            caught::<R>(case, Laid::Apart, 0, &mut refused);
            let named = format!("this backend has no `{op}`");
            if refused.iter().any(|why| why.contains(&named)) {
                eprintln!("{}: not run, {named}", case.name);
            } else {
                wrong.push(format!(
                    "{}: `{op}` is no longer refused, and still among what this engine lacks \
                     (`Rig::LACKS`): {refused:?}",
                    case.name
                ));
            }
            continue;
        }
        let mut own: BTreeMap<Ran, usize> = BTreeMap::new();
        for way in 0..R::WAYS {
            let took = caught::<R>(case, Laid::Apart, way, &mut wrong);
            eprintln!(
                "{} (way {way}): {} values, {:?}",
                case.name, took.values, took.ran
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
        // An attention as a chat's program holds it: a load keeps bodies for
        // its prompts and steps by name, where the classes of a switch share
        // one, and every chat's fires replay them. (A lane that brings a clip
        // is no chat's: an engine may state such a fire walked, a layer a
        // submission.)
        let plans = ["attn.plan", "attn.mla_plan"];
        if plans.iter().any(|op| case.holds(op, R::PLATFORM)) {
            let mut replayed = false;
            for way in 0..R::WAYS {
                let took = caught::<R>(case, Laid::Served, way, &mut wrong);
                eprintln!(
                    "{} as served (way {way}): {} values, {:?}",
                    case.name, took.values, took.ran
                );
                replayed |= took.ran.contains_key(&Ran::Replayed);
            }
            let chat = case.brings == Brings::Tokens;
            if chat && !replayed && R::PATHS.contains(&Ran::Replayed) {
                wrong.push(format!("{} as served: no fire was replayed", case.name));
            }
        }
        for (path, fires) in own {
            *ran.entry(path).or_default() += fires;
        }
        if R::ALONE.is_empty() {
            continue;
        }
        let parts = case.trace(R::PLATFORM, Laid::Apart).1.len();
        for part in 0..parts {
            let mut lays = Lays::new();
            for &way in R::ALONE {
                let took = caught::<R>(case, Laid::Alone(part), way, &mut wrong);
                eprintln!(
                    "{} part {part} alone (way {way}): {} values, {:?}",
                    case.name, took.values, took.ran
                );
                for (at, lay) in took.lays {
                    let all = lays.entry(at).or_default();
                    all.first |= lay.first;
                    all.late |= lay.late;
                    all.kept |= lay.kept;
                }
            }
            for ((_, op), lay) in lays.iter().filter(|(_, lay)| lay.late) {
                *found.entry(*op).or_default() |= lay.kept;
            }
            for what in unshown::<R>(case, part, &lays) {
                wrong.push(format!("{} part {part}: {what}", case.name));
            }
        }
    }
    let walked: Vec<_> = (found.iter())
        .filter(|(_, kept)| !**kept)
        .map(|(op, _)| *op)
        .collect();
    if !found.is_empty() {
        eprintln!("ops no kept body launched behind another class's rows: {walked:?}");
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

/// Fires [`OVER`]: a result laid over an input that dies at its op is, bit
/// for bit, the one laid apart from an input read after it.
pub fn over_all<R: Rig>() {
    for way in 0..R::WAYS {
        let mut opened = open::<R>(&OVER, Laid::Served, way).unwrap_or_else(|why| panic!("{why}"));
        let widths = opened.widths.clone();
        let mut fires = Fires::<R> {
            case: &OVER,
            opened: &mut opened,
            way,
            laid: Laid::Served,
            ran: BTreeMap::new(),
            lays: Lays::new(),
        };
        for rows in [1, 7, 8, ROWS, 1] {
            let lane = Fired {
                rows,
                ..Fired::default()
            };
            let got = fires.fire(&[lane]).unwrap_or_else(|why| panic!("{why}"));
            for (at, row) in got[0]
                .chunks(widths.iter().sum::<u32>() as usize)
                .enumerate()
            {
                let mut from = 0;
                for (pair, widths) in widths.chunks(2).enumerate() {
                    let (over, apart) = (from, from + widths[0] as usize);
                    from = apart + widths[1] as usize;
                    for col in 0..widths[0] as usize {
                        let (over, apart) = (row[over + col], row[apart + col]);
                        assert!(
                            over.to_bits() == apart.to_bits(),
                            "way {way}, {rows} rows, pair {pair}, row {at}, column {col}: {over} \
                             over its input, {apart} apart from it"
                        );
                    }
                }
            }
        }
    }
}

/// `trace` as a program of `dtype=f32` records it: its rows, weights and
/// records f32, and its keys and values at `kv`.
#[allow(dead_code)]
fn in_f32(mut trace: Trace, kv: Dtype) -> Trace {
    let up = |dtype: &mut Dtype, to: Dtype| {
        if *dtype == Dtype::Bf16 {
            *dtype = to;
        }
    };
    for decl in &mut trace.values {
        if let poem_ir::Ty::Tensor { dtype, .. } = &mut decl.ty {
            up(dtype, Dtype::F32);
        }
    }
    for param in &mut trace.params {
        up(&mut param.dtype, Dtype::F32);
    }
    for row in &mut trace.caches {
        match row {
            poem_ir::CacheRow::State { dtype, .. } => up(dtype, Dtype::F32),
            poem_ir::CacheRow::Kv { dtype, .. } => up(dtype, kv),
        }
    }
    trace
}

/// Each part of the table's cases answers held in f32 what it answers held
/// in bf16, but for the parts that hold an op of `later`, which has no f32
/// kernel yet.
///
/// Both read the same numbers: a plane bf16 holds, held in f32, stores what
/// bf16 does, and a token's row of the table the cases' rows are made of is
/// one in a column of its own, so a row made of it is a stored column, which
/// neither rounds. Rounded apart, two near numbers would be picked in another
/// order, and a pick is an index.
#[allow(dead_code)]
pub fn wide_all<R: Rig>(later: &[&str]) {
    // A lane a fire: a prompt, a longer one, then a step and a run after it.
    const FIRES: [(u32, u32); 4] = [(0, 3), (0, 16), (3, 1), (4, 5)];
    let only = std::env::var("PIE_PAIRED").ok();
    let mut wrong = Vec::new();
    let mut compared = 0;
    for case in CASES {
        if (only.as_ref()).is_some_and(|only| !case.name.contains(only.as_str())) {
            continue;
        }
        for part in 0..case.trace(R::PLATFORM, Laid::Apart).1.len() {
            let laid = Laid::Alone(part);
            let (narrow, widths) = case.trace(R::PLATFORM, laid);
            let named = |node: &poem_ir::Node| poem_ir::Operands::name(&node.op);
            if narrow.nodes.iter().any(|node| later.contains(&named(node))) {
                continue;
            }
            let whole: Vec<&str> = (narrow.params.iter())
                .filter(|param| param.dtype != Dtype::Bf16)
                .map(|param| param.name.as_str())
                .collect();
            let drawn = |param: &poem_ir::Param| -> Vec<f32> {
                let width = param.shape.last().map_or(1, |&width| width as usize);
                match param.name.rsplit('.').next() {
                    Some("x") => (0..param.shape.iter().product::<u64>() as usize)
                        .map(|at| f32::from(u8::from(at / width % width == at % width)))
                        .collect(),
                    _ if whole.contains(&param.name.as_str()) => values(param),
                    _ => (values(param).iter())
                        .map(|v| f32::from_bits(v.to_bits() & 0xffff_0000))
                        .collect(),
                }
            };
            let answers = |trace: Trace| -> Result<Vec<(u32, Vec<f32>)>, String> {
                let of = (trace, widths.clone());
                let brings = (case.brings, case.keeps);
                let mut opened = load_drawn::<R>(of, brings, Default::default(), 0, &drawn)?;
                let mut fires = Fires::<R> {
                    case,
                    opened: &mut opened,
                    way: 0,
                    laid,
                    ran: BTreeMap::new(),
                    lays: Lays::new(),
                };
                let mut read = Vec::new();
                for (held, rows) in FIRES {
                    // (the second prompt is a lane of its own)
                    let set = usize::from(rows == 16);
                    let lane = Fired {
                        set,
                        draw: 1 + set as u32,
                        held: if case.keeps == Keeps::Nothing {
                            0
                        } else {
                            held
                        },
                        rows,
                        ..Fired::default()
                    };
                    let rows = lane.reads().len() as u32;
                    read.push((rows, fires.fire(&[lane])?.swap_remove(0)));
                }
                Ok(read)
            };
            let caught = |trace: Trace| {
                catch_unwind(AssertUnwindSafe(|| answers(trace)))
                    .unwrap_or_else(|_| Err("it panicked".to_string()))
            };
            let want = match caught(narrow.clone()) {
                Ok(want) => want,
                Err(why) => {
                    wrong.push(format!("{} part {part} in bf16: {why}", case.name));
                    continue;
                }
            };
            let kvs: &[Dtype] = match case.keeps {
                Keeps::Kv => &[Dtype::F32, Dtype::Bf16],
                _ => &[Dtype::F32],
            };
            for &kv in kvs {
                let said = format!("{} part {part} in f32, its kv {kv:?}", case.name);
                let got = match caught(in_f32(narrow.clone(), kv)) {
                    Ok(got) => got,
                    Err(why) => {
                        wrong.push(format!("{said}: {why}"));
                        continue;
                    }
                };
                let mut against = Compared {
                    widths: widths.clone(),
                    spread: vec![[f32::INFINITY, f32::NEG_INFINITY]; widths.len()],
                    values: 0,
                };
                for (((_, got), (read, want)), (held, rows)) in got.iter().zip(&want).zip(FIRES) {
                    for found in against.apart(*read, got, want) {
                        wrong.push(format!("{said}, {rows} rows past {held}: {found}"));
                    }
                }
                wrong.extend(against.hollow().iter().map(|why| format!("{said}: {why}")));
                eprintln!("{said}: {} values", against.values);
                compared += against.values;
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} wrong:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
    assert!(compared > 0, "nothing was compared");
}

/// Fires [`BESIDE`]: a lane's answer is, bit for bit, the one it gives beside
/// any other, whatever that one's keys or values hold. The lanes meet inside a
/// tile of 16 rows and of 32, the one compared behind the other, ahead of it
/// and between two.
pub fn beside_all<R: Rig>() {
    let mut wrong = Vec::new();
    for way in 0..R::WAYS {
        let mut opened =
            open::<R>(&BESIDE, Laid::Served, way).unwrap_or_else(|why| panic!("{why}"));
        let widths = opened.widths.clone();
        let mut fires = Fires::<R> {
            case: &BESIDE,
            opened: &mut opened,
            way,
            laid: Laid::Served,
            ran: BTreeMap::new(),
            lays: Lays::new(),
        };
        // Whether the lanes beside answer by what they hold: a WGSL
        // implementation may assume its floats finite, so not at every length.
        let mut shown = false;
        // (the lanes' rows, and which is compared)
        for (rows, own) in [
            (&[21, 23][..], 1),
            (&[23, 21], 0),
            (&[5, 6, 7], 1),
            (&[1, 1, 1], 1),
        ] {
            let mut fire = |upper: bool| {
                let lanes: Vec<Fired> = (rows.iter().enumerate())
                    .map(|(set, &rows)| Fired {
                        set,
                        rows,
                        draw: 1 + set as u32,
                        upper: Some(upper && set != own),
                        ..Fired::default()
                    })
                    .collect();
                fires.fire(&lanes).unwrap_or_else(|why| panic!("{why}"))
            };
            // (the first may walk what the two compared replay)
            fire(false);
            let (clean, beside) = (fire(false), fire(true));
            let finite = |lane: &[f32]| lane.iter().all(|v| v.is_finite());
            assert!(clean.iter().all(|lane| finite(lane)), "way {way}, {rows:?}");
            let mut others = beside.iter().enumerate().filter(|&(at, _)| at != own);
            shown |= others.all(|(_, lane)| !finite(lane));
            let width = widths.iter().sum::<u32>() as usize;
            for (row, (got, want)) in (beside[own].chunks(width))
                .zip(clean[own].chunks(width))
                .enumerate()
            {
                let mut from = 0;
                for (part, &wide) in widths.iter().enumerate() {
                    let cut = from..from + wide as usize;
                    from = cut.end;
                    let off = (cut.clone()).find(|&col| got[col].to_bits() != want[col].to_bits());
                    if let Some(col) = off {
                        wrong.push(format!(
                            "way {way}, lanes of {rows:?} rows, part {part}, row {row}, column \
                             {}: {} beside these lanes, {} beside others",
                            col - cut.start,
                            got[col],
                            want[col]
                        ));
                    }
                }
            }
        }
        assert!(shown, "way {way}: every lane beside is finite");
    }
    assert!(
        wrong.is_empty(),
        "{} rows of a lane follow what stands beside it:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}
