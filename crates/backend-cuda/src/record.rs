use std::collections::{HashMap, HashSet};

use poem_compiler::CompiledModel;
use poem_exec::fire::{
    FireDescriptor, MaskSpan, Phases, Regions, Units, WindowTable, walk_phases, walk_regions,
};
use poem_ir::Trace;

use crate::device::graph::{Graph, GraphExec};
use crate::error::Result;
use crate::run::{Ceilings, Run};
use crate::window::{Admit, At, Cursor, Lanes};

pub const WARM_FIRES: u32 = 2;

pub struct Fire<'a> {
    pub eager_twin: bool,
    /// A synthetic fire of arming whose rows no one reads (no golden arm
    /// beside it): the fire that captures its body need not walk it first.
    pub arming: bool,
    /// An arming fire past its kind's widest bucket: the fires before it
    /// made what a warm fire would (modules, tunes, the streams' slabs at
    /// their widest), so it captures on its first fire, warming only where
    /// that capture is refused.
    pub cold: bool,
    pub trace: &'a Trace,
    pub compiled: &'a CompiledModel,
    pub descriptor: &'a FireDescriptor,
    pub stream: *mut core::ffi::c_void,
    pub lanes: Option<Lanes<'a>>,
    pub conditionals: Option<crate::window::Conditionals<'a>>,
    pub ceilings: Ceilings<'a>,
    /// The body's key as the fire was prepared (`serve::prepare`): the
    /// one derivation of a fire's key.
    pub key: &'a BodyKey,
}
#[derive(Default)]
pub struct Bodies {
    map: BodyMap,
    recorder: Recorder,
}

#[derive(Default)]
pub struct BodyMap {
    bodies: HashMap<BodyKey, Body>,
    body_order: Vec<BodyKey>,
    body_warm: HashMap<BodyKey, u32>,
    /// Keys whose cold capture was refused: they warm before capturing.
    cold_refused: HashSet<BodyKey>,
    bodies_refused: HashSet<BodyKey>,
    sealed: bool,
    /// Never sealed ([`crate::Knobs::records_served`]).
    open: bool,
}

#[derive(Default)]
pub struct Recorder {
    airborne: crate::settle::Airborne,
    at_seq: u64,
    bstats: BodyTally,
    last_capture: LastCapture,
    sealed_seen: HashSet<BodyKey>,
    /// The key of the body the last fire replayed.
    replayed: Option<BodyKey>,
    /// Compositions arming stated eager by name (the bodies' allowance
    /// spent before them): their fires walk eagerly by statement.
    stated: HashSet<BodyKey>,
    /// What each body weighed when this load first captured it. A re-arm of
    /// the same lattice (`Shell::rearm_bodies`, the measuring refit) is
    /// allowed exactly what the arming before it took, and re-captures the
    /// same graphs: weighed again, a peer process sharing the card would
    /// move the figure (its own captures land beside them), and a re-arm
    /// held to the old total would give back its widest buckets. A bucket
    /// re-armed for a new kernel choice (`Bodies::forget_bodies_at`) is
    /// weighed afresh.
    weighed: HashMap<BodyKey, usize>,
}

/// Whether a sealed-map decline is worth a log line: the first fire of each
/// shape says which shape walks eagerly, and every doubling of the count
/// says how many have — a load that declines every decode step for minutes
/// leaves a handful of lines, not one per thousand fires.
fn reports_decline<K: Eq + std::hash::Hash + Clone>(
    seen: &mut HashSet<K>,
    key: &K,
    declines: u64,
) -> bool {
    if seen.len() > MAX_BODIES * 4 {
        seen.clear();
    }
    let first = !seen.contains(key);
    if first {
        seen.insert(key.clone());
    }
    first || declines.is_power_of_two()
}

impl Bodies {
    #[must_use]
    pub fn new() -> Bodies {
        Bodies::default()
    }

    pub fn watch(&mut self, airborne: crate::settle::Airborne) {
        self.recorder.watch(airborne);
    }

    pub fn at_step(&mut self, seq: u64) {
        self.recorder.at_step(seq);
    }

    pub fn eager_walk(&mut self, buffered: bool) {
        self.recorder.eager_walk(buffered);
    }

    pub fn eager_copy_world(&mut self) {
        self.recorder.eager_copy_world();
    }

    pub fn eager_stated(&mut self) {
        self.recorder.eager_stated();
    }

    /// A serving fire of a load that records bodies walked with none:
    /// counted, and warned of at the first and every power of two after,
    /// so an unrecorded serving path cannot hide.
    pub fn eager_unbodied(&mut self, why: &str) {
        let tally = &mut self.recorder.bstats;
        tally.eager_unbodied += 1;
        let count = tally.eager_unbodied;
        if count.is_power_of_two() {
            tracing::warn!(
                "a serving fire ran with no recorded body ({why}); \
                 {count} such fire(s) so far (BodyTally::eager_unbodied). Every serving \
                 composition of a load that records bodies should replay one"
            );
        }
    }
}

impl Recorder {
    pub fn watch(&mut self, airborne: crate::settle::Airborne) {
        self.airborne = airborne;
    }

    pub fn at_step(&mut self, seq: u64) {
        self.at_seq = seq;
    }

    pub fn eager_walk(&mut self, buffered: bool) {
        if buffered {
            self.bstats.eager_buffered += 1;
        }
    }

    pub fn eager_copy_world(&mut self) {
        self.bstats.eager_copy_world += 1;
    }

    pub fn eager_stated(&mut self) {
        self.bstats.stated_eager += 1;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stretch {
    pub unit: u32,
    pub from: u32,
    pub upto: u32,
    pub island: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Uncut {
    Eager { regions: u32 },
    Fork { region: u32 },
    Bracket { region: u32 },
    Plan { region: u32 },
}

impl core::fmt::Display for Uncut {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Uncut::Eager { regions } => write!(
                f,
                "all {regions} of its regions are islands once they have grown to \
                 their legal boundaries, so there is no stretch left for a graph to \
                 hold"
            ),
            Uncut::Fork { region } => write!(
                f,
                "a segment boundary at region {region} fell inside a fork group the \
                 widening should have closed"
            ),
            Uncut::Bracket { region } => write!(
                f,
                "a segment boundary at region {region} fell between two arms of one \
                 conditional group"
            ),
            Uncut::Plan { region } => write!(
                f,
                "region {region} disagrees with an earlier region of its own planned \
                 mask about whether a graph can hold it"
            ),
        }
    }
}

/// How this thread's last fire was laid: what a test holds its fires to.
#[cfg(feature = "test-pins")]
pub mod laid {
    use std::cell::RefCell;

    use poem_compiler::CompiledModel;
    use poem_ir::{Operands, PerAxis, Trace};

    use super::Admit;
    use crate::window::Windows;

    /// An op launched over some of the fire's classes alone.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct Launched {
        pub op: &'static str,
        /// Its rows lie past the fire's first, another class's before them.
        pub late: bool,
        /// A kept body holds it, and the kernel finds its rows; else it is
        /// walked over pointers cut at them.
        pub kept: bool,
    }

    #[derive(Default)]
    struct Last {
        bodied: bool,
        own: Vec<Launched>,
    }

    thread_local! {
        static LAST: RefCell<Last> = RefCell::default();
    }

    /// `None`: walked over its own rows. Else as a kept body is laid, and
    /// whether it holds some region's rows from past the fire's first.
    #[must_use]
    pub fn last() -> Option<bool> {
        LAST.with_borrow(|last| (last.bodied).then(|| last.own.iter().any(|at| at.late && at.kept)))
    }

    /// The ops of the regions that held some of its rows, not all.
    #[must_use]
    pub fn own() -> Vec<Launched> {
        LAST.with_borrow(|last| last.own.clone())
    }

    pub(crate) fn note(
        bodied: bool,
        admits: &[Admit],
        windows: &Windows,
        totals: PerAxis<u32>,
        trace: &Trace,
        compiled: &CompiledModel,
    ) {
        let mut own = Vec::new();
        for (at, region) in (0u32..).zip(compiled.template()) {
            let kept = bodied && admits.get(at as usize) == Some(&Admit::Captured);
            for run in 0..windows.runs(at) {
                let span = windows.at(at, run).span();
                let late = span.row_offset > 0 || span.lane_offset > 0;
                if span.rows == 0 || !late && span.rows >= totals[windows.axis_of(at)] {
                    continue;
                }
                own.extend(region.nodes.clone().map(|node| Launched {
                    op: trace.nodes[node as usize].op.name(),
                    late,
                    kept,
                }));
            }
        }
        LAST.set(Last { bodied, own });
    }
}

#[must_use]
pub fn widen(compiled: &CompiledModel, admits: &[Admit]) -> Vec<Admit> {
    let template = compiled.template();
    let mut table: Vec<Admit> = (0..template.len())
        .map(|at| admits.get(at).copied().unwrap_or(Admit::Island))
        .collect();
    if !table.contains(&Admit::Island) {
        return table;
    }
    let welded = welds(compiled);
    loop {
        let mut grew = false;
        for weld in &welded {
            if !weld
                .iter()
                .any(|at| table.get(*at as usize) == Some(&Admit::Island))
            {
                continue;
            }
            for at in weld {
                if let Some(held) = table.get_mut(*at as usize)
                    && *held == Admit::Captured
                {
                    *held = Admit::Island;
                    grew = true;
                }
            }
        }
        if !grew {
            break;
        }
    }
    table
}

/// Whether a fire of `bucket` rows runs its side streams: one wider than
/// `compiler.dag_streams_until`, one holding voxel or patch rows (`media`:
/// the side streams' arena is carved with neither ladder, `temporal::plan`), or one
/// with an island inside a fork group, runs in order on the main stream, so
/// a graph holds all but its islands.
fn forks_by(
    compiled: &CompiledModel,
    bucket: u32,
    media: bool,
    island: impl Fn(usize) -> bool,
) -> bool {
    let until = compiled.streams.forked_until;
    if media || until != 0 && bucket > until {
        return false;
    }
    let n = compiled.template().len();
    if !(0..n).any(&island) {
        return true;
    }
    let open = fork_groups(compiled);
    !(0..n).any(|at| island(at) && (open[at] || open.get(at + 1) == Some(&true)))
}

/// The schedules a size-only walk of a fire of `key` walks, in
/// order (`true`: across the side streams). A fire forks by [`forks`], on
/// its islands as well as its bucket, and a fire of the bucket may hold
/// other islands than the walk's composition: one lane where the walk lays
/// several forks where the walk ran in order, and one with an island in a
/// fork group runs in order where the walk forked. Where some fire of the
/// bucket forks onto a side stream, the walk walks both schedules, so each
/// stream's slabs are asked for at the rows a fire takes them at.
#[must_use]
pub fn walked_schedules(compiled: &CompiledModel, key: &BodyKey) -> &'static [bool] {
    let sided = compiled.template().iter().any(|region| region.stream != 0);
    if sided && forks_by(compiled, key.bucket, key.media, |_| false) {
        &[false, true]
    } else {
        &[false]
    }
}

/// [`forks_by`] for a fire of `key`: its bucket, whether it holds voxel
/// or patch rows, its islands' bits.
#[must_use]
pub fn forks(compiled: &CompiledModel, key: &BodyKey) -> bool {
    forks_by(compiled, key.bucket, key.media, |at| {
        key.islands
            .get(at / 8)
            .is_some_and(|bits| bits >> (at % 8) & 1 == 1)
    })
}

fn fork_open(compiled: &CompiledModel, bucket: u32, media: bool, table: &[Admit]) -> Vec<bool> {
    if !forks_by(compiled, bucket, media, |at| {
        table.get(at) == Some(&Admit::Island)
    }) {
        return vec![false; compiled.template().len()];
    }
    fork_groups(compiled)
}

fn fork_groups(compiled: &CompiledModel) -> Vec<bool> {
    let template = compiled.template();
    let n = template.len();
    let mut open = vec![false; n];
    for (src, region) in template.iter().enumerate() {
        for event in region.open.into_iter().chain(region.close) {
            if let Some(last) = (src + 1..n).rfind(|&dst| template[dst].wait.contains(&event)) {
                for slot in &mut open[src + 1..=last] {
                    *slot = true;
                }
            }
        }
        // A side region that waits on nothing follows the one before it by
        // its stream's order alone, and joins a capture by that order: in a
        // capture begun between the two it would launch outside the graph.
        if region.stream != 0
            && let Some(next) = (src + 1..n).find(|&dst| template[dst].stream == region.stream)
            && (region.close.is_none() || template[next].wait.is_empty())
        {
            for slot in &mut open[src + 1..=next] {
                *slot = true;
            }
        }
    }
    open
}

fn welds(compiled: &CompiledModel) -> Vec<Vec<u32>> {
    let template = compiled.template();
    let mut welds: Vec<Vec<u32>> = Vec::new();

    for (index, region) in template.iter().enumerate() {
        if let poem_compiler::Lowering::Switch { arm: 0, arms, .. } = region.lowering {
            let from = index as u32;
            let upto = from
                .saturating_add(u32::from(arms))
                .min(template.len() as u32);
            welds.push((from..upto).collect());
        }
    }

    let mut planned: Vec<(&poem_ir::ClassSet, u32)> = Vec::new();
    for (at, region) in template
        .iter()
        .enumerate()
        .filter(|(_, region)| region.phase == poem_compiler::Phase::Prepare)
    {
        let unit = compiled.unit_of(at);
        if !planned
            .iter()
            .any(|(mask, held)| **mask == region.mask && *held == unit)
        {
            planned.push((&region.mask, unit));
        }
    }
    for (mask, unit) in planned {
        let family: Vec<u32> = template
            .iter()
            .enumerate()
            .filter(|(at, region)| region.mask == *mask && compiled.unit_of(*at) == unit)
            .map(|(at, _)| at as u32)
            .collect();
        if family.len() > 1 {
            welds.push(family);
        }
    }
    welds
}

pub fn cuts(
    compiled: &CompiledModel,
    admits: &[Admit],
    bucket: u32,
    media: bool,
) -> core::result::Result<Vec<Stretch>, Uncut> {
    let template = compiled.template();
    let table = widen(compiled, admits);
    if table.contains(&Admit::Island) {
        let mut seen: Vec<((&poem_ir::ClassSet, u32), Admit)> = Vec::new();
        for (index, region) in template.iter().enumerate() {
            let unit = compiled.unit_of(index);
            let planned = template.iter().enumerate().any(|(other_at, other)| {
                other.phase == poem_compiler::Phase::Prepare
                    && other.mask == region.mask
                    && compiled.unit_of(other_at) == unit
            });
            if !planned {
                continue;
            }
            let admit = table.get(index).copied().unwrap_or(Admit::Island);
            match seen
                .iter()
                .find(|((mask, held_unit), _)| **mask == region.mask && *held_unit == unit)
            {
                Some((_, held)) if *held != admit => {
                    return Err(Uncut::Plan {
                        region: index as u32,
                    });
                }
                Some(_) => {}
                None => seen.push(((&region.mask, unit), admit)),
            }
        }
    }

    let open_fork = fork_open(compiled, bucket, media, &table);
    let mut cuts: Vec<Stretch> = Vec::new();
    for (index, region) in template.iter().enumerate() {
        let at = index as u32;
        let unit = compiled.unit_of(index);
        let island = table.get(index).copied().unwrap_or(Admit::Island) == Admit::Island;
        let extends = cuts
            .last()
            .is_some_and(|open| open.unit == unit && open.island == island);
        if extends {
            if let Some(open) = cuts.last_mut() {
                open.upto = at + 1;
            }
        } else {
            if !cuts.is_empty() {
                if open_fork.get(index).copied().unwrap_or(false) {
                    return Err(Uncut::Fork { region: at });
                }
                if matches!(
                    region.lowering,
                    poem_compiler::Lowering::Switch { arm, .. } if arm != 0
                ) {
                    return Err(Uncut::Bracket { region: at });
                }
            }
            cuts.push(Stretch {
                unit,
                from: at,
                upto: at + 1,
                island,
            });
        }
    }
    if !cuts.iter().any(|cut| !cut.island) {
        return Err(Uncut::Eager {
            regions: template.len() as u32,
        });
    }
    Ok(cuts)
}

/// Bodies a load keeps, whatever their bytes: the count bounds host bookkeeping and
/// graph handles, which bytes do not measure.
pub const MAX_BODIES: usize = 1024;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Tiers {
    pub plain: poem_ir::ClassSet,
    /// The widest bucket a class past the plain tiers has a body of its own
    /// at, alone in its fire.
    pub alone: u32,
    /// The widest bucket any body is recorded at: a fire past it is eager by
    /// statement.
    pub widest: u32,
}

impl Tiers {
    /// [`Tiers::alone`] of a speech model. What an eager fire loses is its
    /// launches' time on the host: much of a pass of a few rows, thousands to a
    /// sentence, and nothing one of a thousand rows shows.
    pub const ALONE: u32 = 512;
    /// [`Tiers::widest`] of what draws by a step no body holds: the rows a few
    /// lanes decode by, or a short prompt.
    pub const DRAWN: u32 = 64;

    /// The tiers of `trace`, `plain` its plain classes and `grouped` those one
    /// attention group joins (`exports::grouped_classes`).
    ///
    /// No class has a body alone where the program draws at a size it states or
    /// no lane holds state between its fires: its passes are few and a
    /// picture's rows wide, and such bodies made its load five times as long for
    /// no faster a step. Where its step joins classes and so is eager by
    /// statement, the wide bodies would serve its prompt's one pass and its
    /// decoder's: none is recorded past [`Tiers::DRAWN`].
    #[must_use]
    pub fn of(
        trace: &poem_ir::Trace,
        plain: poem_ir::ClassSet,
        grouped: &poem_ir::ClassSet,
    ) -> Tiers {
        let facts = &trace.facts;
        let draws = facts.default_fire.is_some();
        Tiers {
            plain,
            alone: if draws || facts.prompt_state || trace.caches.is_empty() {
                0
            } else {
                Self::ALONE
            },
            widest: if draws && !grouped.is_empty() {
                Self::DRAWN
            } else {
                u32::MAX
            },
        }
    }

    /// Whether a body at `bucket` of the classes `present` is keyed by them:
    /// where the plain tiers hold them all, or one is alone up to
    /// [`Tiers::alone`]. Any other is keyed by its bucket alone.
    #[must_use]
    pub fn name(&self, bucket: u32, present: &[usize]) -> bool {
        present.len() == 1 && bucket <= self.alone
            || present.iter().all(|&class| self.plain.contains(class))
    }
}

/// How a fire's lanes treat their recurrent rows, which picks the kernels a
/// body launches: a fire whose lanes fold all they land, one whose lanes
/// buffer rows past their state but replay none, and one where a lane
/// replays buffered rows ahead of its own (every recurrence then runs over
/// the extended rows). Where a lane's rows land and which it replays are
/// data the body reads (`inputs::RsHandles`), not part of the key. A
/// buffering fire where a decoding lane carries more than one chunk of rows
/// splits each carried read over the device's spare blocks
/// (`crate::kernels_cuda::ssm::Carry::split`), a grid only such a fire launches.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum RsBody {
    #[default]
    Folds,
    Buffers,
    Splits,
    /// Extended replay whose total rows (`replayed + own`) fit within
    /// `ssm_gdn_scan_until`: lays its scratch over that short ceiling so
    /// extended conv1d/gates/GDN launch small grids and take the serial scan
    /// instead of chunked FLA over `2 * max_tokens`.
    ReplaysShort,
    Replays,
}

impl RsBody {
    /// Whether a lane of the fire buffers rows.
    #[must_use]
    pub fn buffers(self) -> bool {
        self != RsBody::Folds
    }

    /// Whether a non-decoding lane replays buffered rows through the extended
    /// scratch run.
    #[must_use]
    pub fn is_extended(self) -> bool {
        matches!(self, Self::ReplaysShort | Self::Replays)
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct BodyKey {
    pub bucket: u32,
    pub classes: Ladder,
    pub patch: Option<AxisKey>,
    /// The regions the fire's windows keep out of a graph, one bit each
    /// (empty: none). A sliding or evicted window admits differently from
    /// a whole one at the same bucket and classes, and a body is only
    /// replayable for the admissibility it was recorded under.
    pub islands: Box<[u8]>,
    /// How the fire's lanes treat their recurrent rows. (A lane's attention
    /// mask, a group's too, is no part of the key: it is data each fire
    /// stages and one body reads.)
    pub rs: RsBody,
    /// Whether the fire holds voxel or patch rows: such a fire never forks
    /// onto the side streams ([`forks`]), so its body is recorded in order.
    pub media: bool,
}

impl BodyKey {
    #[must_use]
    pub fn of(
        classes: &WindowTable,
        bucket: u32,
        decoding: &poem_ir::ClassSet,
        lane_ceiling: u32,
        tiers: &Tiers,
        patch: Option<(&WindowTable, u32)>,
    ) -> BodyKey {
        BodyKey {
            bucket,
            classes: Ladder::of(classes, bucket, decoding, lane_ceiling, tiers),
            patch: patch.map(|(classes, bucket)| AxisKey::of(classes, bucket)),
            islands: Box::default(),
            rs: RsBody::Folds,
            media: false,
        }
    }

    /// The key a fire of `composition` records and replays under: its
    /// token axis's classes and bucket (and its patch axis's, where the
    /// load is towered) under the lane ceiling, its lanes' treatment of
    /// their recurrent rows, whether it holds voxel or patch rows. Prepare
    /// derives it once (`serve::prepare`) and hands it down; the body map
    /// and arming read that one.
    #[must_use]
    pub fn for_fire(
        composition: &poem_exec::fire::Composition,
        decoding: &poem_ir::ClassSet,
        lane_ceiling: u32,
        tiers: &Tiers,
        towered: bool,
        rs: RsBody,
    ) -> BodyKey {
        let tokens = composition.axis(poem_ir::RowAxis::Tokens);
        let patches = composition.axis(poem_ir::RowAxis::Patches);
        BodyKey::of(
            &tokens.classes,
            tokens.bucket,
            decoding,
            lane_ceiling,
            tiers,
            towered.then_some((&patches.classes, patches.bucket)),
        )
        .with_rs(rs)
        .with_media(composition.voxel_rows() > 0 || composition.patch_rows() > 0)
    }

    /// The same key, for a fire that holds voxel or patch rows or holds
    /// neither.
    #[must_use]
    pub fn with_media(mut self, media: bool) -> BodyKey {
        self.media = media;
        self
    }

    /// The same key, for a fire whose lanes treat their recurrent rows so.
    #[must_use]
    pub fn with_rs(mut self, rs: RsBody) -> BodyKey {
        self.rs = rs;
        self
    }

    /// The same key, carrying which regions `admits` keeps out of a graph.
    #[must_use]
    pub fn with_islands(mut self, admits: &[Admit]) -> BodyKey {
        let mut bits = vec![0u8; admits.len().div_ceil(8)];
        for (at, admit) in admits.iter().enumerate() {
            if *admit == Admit::Island {
                bits[at / 8] |= 1 << (at % 8);
            }
        }
        while bits.last() == Some(&0) {
            bits.pop();
        }
        self.islands = bits.into();
        self
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct AxisKey {
    pub bucket: u32,
    pub classes: Ladder,
}

impl AxisKey {
    #[must_use]
    pub fn of(classes: &WindowTable, bucket: u32) -> AxisKey {
        AxisKey {
            bucket,
            classes: Ladder::flat(classes, bucket),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct Ladder(Box<[(u32, u32)]>);

impl Ladder {
    /// The classes a body is keyed by: a fire's own, where [`Tiers::name`]
    /// names them, else none.
    #[must_use]
    pub fn of(
        classes: &WindowTable,
        bucket: u32,
        decoding: &poem_ir::ClassSet,
        lane_ceiling: u32,
        tiers: &Tiers,
    ) -> Ladder {
        let mut listed: Vec<usize> = classes
            .present_in_order()
            .map(|class| class as usize)
            .collect();
        if !tiers.name(bucket, &listed) {
            listed.clear();
        }
        Ladder(
            listed
                .into_iter()
                .map(|class| {
                    (
                        class as u32,
                        Ladder::rung(class, bucket, decoding, lane_ceiling),
                    )
                })
                .collect(),
        )
    }

    #[must_use]
    pub fn rung(class: usize, bucket: u32, decoding: &poem_ir::ClassSet, lane_ceiling: u32) -> u32 {
        if decoding.contains(class) {
            lane_ceiling.min(bucket)
        } else {
            bucket
        }
    }

    #[must_use]
    pub fn flat(classes: &WindowTable, rung: u32) -> Ladder {
        Ladder(
            classes
                .present_in_order()
                .map(|class| (class, rung))
                .collect(),
        )
    }

    #[must_use]
    pub fn single(class: usize, rung: u32) -> Ladder {
        Ladder(vec![(class as u32, rung)].into_boxed_slice())
    }

    #[must_use]
    pub fn rungs(&self) -> &[(u32, u32)] {
        &self.0
    }
}

impl core::fmt::Display for BodyKey {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "b{}[", self.bucket)?;
        let mut first = true;
        for (class, rung) in self.classes.rungs() {
            if !first {
                f.write_str(" ")?;
            }
            first = false;
            write!(f, "c{class}:{rung}")?;
        }
        f.write_str("]")?;
        if let Some(patch) = &self.patch {
            write!(f, "+{patch}")?;
        }
        if !self.islands.is_empty() {
            f.write_str("~i")?;
            for byte in self.islands.iter().rev() {
                write!(f, "{byte:02x}")?;
            }
        }
        if self.media {
            f.write_str("~m")?;
        }
        match self.rs {
            RsBody::Folds => {}
            RsBody::Buffers => f.write_str("~rs")?,
            RsBody::Splits => f.write_str("~rss")?,
            RsBody::ReplaysShort => f.write_str("~rsxs")?,
            RsBody::Replays => f.write_str("~rsx")?,
        }
        Ok(())
    }
}

impl core::fmt::Display for AxisKey {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "p{}[", self.bucket)?;
        let mut first = true;
        for (class, rung) in self.classes.rungs() {
            if !first {
                f.write_str(" ")?;
            }
            first = false;
            write!(f, "c{class}:{rung}")?;
        }
        f.write_str("]")
    }
}

#[derive(Clone, Copy)]
pub struct Carve<'a> {
    pub per_axis: poem_ir::PerAxis<Option<AxisCarve<'a>>>,
}

#[derive(Clone, Copy)]
pub struct AxisCarve<'a> {
    pub classes: &'a WindowTable,
    pub ladder: &'a Ladder,
    pub lane_ceiling: Option<u32>,
}

impl<'a> Carve<'a> {
    #[must_use]
    pub fn on(&self, axis: poem_ir::RowAxis) -> Option<AxisCarve<'a>> {
        self.per_axis[axis]
    }
}

impl AxisCarve<'_> {
    #[must_use]
    pub fn ceiling(&self, span: MaskSpan) -> Option<(u32, u32)> {
        self.prefix(span, u32::MAX)
    }

    #[must_use]
    pub fn lanes(&self, span: MaskSpan) -> Option<(u32, u32)> {
        let cap = self.lane_ceiling?;
        let (_, own) = self.prefix(span, cap)?;
        Some((span.lane_offset, own.min(cap)))
    }

    fn prefix(&self, span: MaskSpan, cap: u32) -> Option<(u32, u32)> {
        let end = span.row_offset + span.rows;
        let (mut before, mut own) = (0u32, 0u32);
        for (class, rung) in self.ladder.rungs() {
            let rung = (*rung).min(cap);
            let window = self.classes.class(*class as usize);
            let last = window.row_offset + window.rows;
            if last <= span.row_offset {
                before += rung;
            } else if window.row_offset >= end {
            } else if window.row_offset >= span.row_offset && last <= end {
                own += rung;
            } else {
                return None;
            }
        }
        Some((before, own))
    }
}

pub static REPLAY_UPTO: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(usize::MAX);
pub static REPLAY_FROM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub static PTR_TAG: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

pub fn ptr_traced(key: &BodyKey) -> bool {
    match crate::serve::diag::on().ptr_trace.as_deref() {
        Some(want) => key.to_string().contains(want),
        None => false,
    }
}

enum Step {
    Exec { exec: GraphExec, cut: Stretch },
    Island(Stretch),
}

struct Body {
    script: Box<[Step]>,
    /// The step whose stretch lays the GPU-resident `ControlPlan::Overlay`
    /// broadcast first (`Run::lay_overlay`): recorded in its graph, or laid
    /// ahead of it where it walks. None where no GPU overlay channel is active.
    overlay_step: Option<usize>,
    /// The step whose stretch lays the fire's fold gate first
    /// (`Run::lay_gate`): recorded in its graph, or laid ahead of it where
    /// it walks. None where the body gates no fold.
    gate_step: Option<usize>,
    grids: Box<[Grid]>,
    shape: u64,
    launched_at: u64,
    pinned: bool,
    bytes: Option<usize>,
}

/// What a body's launches over one run of a region were recorded for, and
/// what a fire asks of them. A body may be replayed under another mix of
/// classes than it was recorded over, where they still answer for it
/// ([`Grid::holds`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Grid {
    region: u32,
    rows: u32,
    lanes: u32,
    /// The run is the fire's every row: laid from the fire's first, to its
    /// bucket.
    whole: bool,
}

impl Grid {
    /// Whether launches recorded for these rows launch `want`'s: no more
    /// rows or lanes (they stop at the fire's own), laid over the fire alike.
    /// Not asked: whether the rows were a decode's, one a lane. An op that
    /// picks its kernels by that runs in regions of one kind of class alone
    /// (`poem_compiler::regime`), or by its plan, which the schedule's shape
    /// tells; the rest launch the same over either.
    fn holds(&self, want: &Grid) -> bool {
        self.region == want.region
            && want.rows <= self.rows
            && want.lanes <= self.lanes
            && (want.rows == 0 || want.whole == self.whole)
    }
}

fn launch_grids(at: &Fire<'_>, run: &Run<'_>) -> Box<[Grid]> {
    let mut grids = Vec::new();
    for region in 0..at.compiled.template().len() as u32 {
        if at.island(region) {
            continue;
        }
        for at_run in 0..run.windows().runs(region) {
            grids.push(launch_grid(at, run, region, at_run));
        }
    }
    grids.into_boxed_slice()
}

fn launch_grid(at: &Fire<'_>, run: &Run<'_>, region: u32, at_run: u32) -> Grid {
    let windows = run.windows();
    let window = windows.at(region, at_run);
    let span = window.span();
    let axis = windows.axis_of(region);
    let grid = |rows, lanes| Grid {
        region,
        rows,
        lanes,
        whole: window.is_whole(at.ceilings.pads[axis].rows),
    };
    let carved = at.ceilings.carve.and_then(|carve| carve.on(axis)).is_some();
    if !carved || at.ceilings.pads[axis].bucket == 0 {
        return grid(span.rows, span.lanes);
    }
    let standing = run.standing_as(region, at_run, true);
    let rows = standing.rows(span).unwrap_or(span.rows);
    let lanes = standing.lanes(windows, span).unwrap_or(span.lanes);
    grid(rows.max(span.rows), lanes.max(span.lanes))
}

fn grew_past(held: &[Grid], at: &Fire<'_>, run: &Run<'_>) -> bool {
    let mut seen = 0usize;
    for region in 0..at.compiled.template().len() as u32 {
        if at.island(region) {
            continue;
        }
        for at_run in 0..run.windows().runs(region) {
            let want = launch_grid(at, run, region, at_run);
            if !held.get(seen).is_some_and(|held| held.holds(&want)) {
                return true;
            }
            seen += 1;
        }
    }
    seen != held.len()
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BodyTally {
    pub hits: u64,
    pub misses: u64,
    pub reshapes: u64,
    pub captures: u64,
    pub declines: u64,
    pub refusals: u64,
    pub evictions: u64,
    pub armed_at_load: u64,
    pub sealed_declines: u64,
    pub sealed_short: u64,
    pub eager_buffered: u64,
    pub eager_copy_world: u64,
    /// Serving fires walked with no body under a load that records them:
    /// their composition was never armed (and not captured as it served)
    /// or is one a body cannot carry. Each is warned of at a power of two.
    pub eager_unbodied: u64,
    /// Fires of compositions the load stated eager by name at arming (the
    /// bodies' allowance spent before them): eager by statement, not a
    /// body that should have been there (`sealed_declines`).
    pub stated_eager: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LastCapture {
    pub nodes: usize,
    pub edges: usize,
    pub islands: usize,
}

/// What a body holds of the card a launch it records, by an A40's: over 101
/// bodies of Qwen3 0.6B 17 KB, over 87 of VoxCPM2 13 KB, the kind that takes
/// the most 23 KB (each held in steps of 2 MiB).
const LAUNCH_BYTES: u64 = 24 << 10;

/// What bodies of `launches` launches in all weigh, before any is captured.
pub(crate) const fn weighed_at(launches: u64) -> u64 {
    launches.saturating_mul(LAUNCH_BYTES)
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BodyCensus {
    pub bodies: usize,
    pub segmented: usize,
    pub bytes: usize,
    pub unweighed: usize,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BodyStats {
    pub tally: BodyTally,
    pub last_capture: LastCapture,
    pub census: BodyCensus,
}

impl core::fmt::Display for BodyStats {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let tally = &self.tally;
        let last = &self.last_capture;
        let census = &self.census;
        write!(
            f,
            "[body-stats] hits={} misses={} reshapes={} captures={} \
             declines={} refusals={} evictions={} armed_at_load={} \
             sealed_declines={} stated_eager={} sealed_short={} eager_buffered={} \
             eager_copy_world={} | last-capture: nodes={} edges={} islands={} \
             | resident: bodies={} segmented={} bytes={}",
            tally.hits,
            tally.misses,
            tally.reshapes,
            tally.captures,
            tally.declines,
            tally.refusals,
            tally.evictions,
            tally.armed_at_load,
            tally.sealed_declines,
            tally.stated_eager,
            tally.sealed_short,
            tally.eager_buffered,
            tally.eager_copy_world,
            last.nodes,
            last.edges,
            last.islands,
            census.bodies,
            census.segmented,
            census.bytes,
        )
    }
}

impl Bodies {
    /// The counts alone, with no census taken: what a fire reads on either
    /// side of itself to say how it was served.
    #[must_use]
    pub fn tally(&self) -> BodyTally {
        self.recorder.bstats
    }

    /// The key of the body the last fire replayed (`None` till one has).
    #[must_use]
    pub fn replayed(&self) -> Option<&BodyKey> {
        self.recorder.replayed.as_ref()
    }

    #[must_use]
    pub fn body_stats(&self) -> BodyStats {
        BodyStats {
            tally: self.recorder.bstats,
            last_capture: self.recorder.last_capture,
            census: self.map.census(),
        }
    }

    /// Sorted, deduplicated token buckets currently holding at least one armed body.
    #[must_use]
    pub fn armed_buckets(&self) -> Vec<u32> {
        let mut buckets: Vec<u32> = self.map.bodies.keys().map(|k| k.bucket).collect();
        buckets.sort_unstable();
        buckets.dedup();
        buckets
    }

    pub fn body_refuse(&mut self, key: BodyKey) {
        if self.map.refuse(key) {
            self.recorder.bstats.refusals += 1;
        }
    }

    pub fn body_armed(&mut self, key: &BodyKey) -> bool {
        let armed = self.map.pin(key);
        if armed {
            self.recorder.bstats.armed_at_load += 1;
        }
        armed
    }

    pub fn body_script(&self, key: &BodyKey) -> Vec<(bool, u32, u32)> {
        self.map
            .bodies
            .get(key)
            .map(|body| {
                body.script
                    .iter()
                    .map(|step| match step {
                        Step::Exec { cut, .. } => (false, cut.from, cut.upto),
                        Step::Island(cut) => (true, cut.from, cut.upto),
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    pub fn seal_bodies(&mut self) {
        if !self.map.open {
            self.map.seal();
        }
    }

    /// Goes on recording past arming, a key no body is held for at its first
    /// fire ([`crate::Knobs::records_served`]).
    #[cfg(feature = "test-pins")]
    pub fn keep_open(&mut self) {
        self.map.open = true;
    }

    /// States the composition `key` names eager by name: the allowance left
    /// arming no room for its body, and its fires walk eagerly by this
    /// statement (`BodyTally::stated_eager`). A key a body is resident for
    /// is not stated: its fires replay that body.
    pub fn state_eager(&mut self, key: &BodyKey) {
        if !self.map.holds(key) {
            self.recorder.stated.insert(key.clone());
        }
    }

    /// The compositions stated eager at arming, by name, in a stable order.
    #[must_use]
    pub fn stated_eager(&self) -> Vec<String> {
        let mut keys: Vec<String> = self
            .recorder
            .stated
            .iter()
            .map(ToString::to_string)
            .collect();
        keys.sort();
        keys
    }

    /// Whether the load's arming sealed the bodies: from then on a fire is
    /// a serving one.
    #[must_use]
    pub fn bodies_sealed(&self) -> bool {
        self.map.sealed()
    }

    /// Drops every recorded body and what was refused, unsealed: what the
    /// bodies captured (a kernel chosen for where a weight lay) no longer
    /// holds, and the lattice is armed again.
    pub fn forget_bodies(&mut self) {
        self.map = BodyMap::default();
        self.recorder.sealed_seen.clear();
        self.recorder.stated.clear();
    }

    /// Drops the recorded bodies of bucket `bucket` (every kind) and what
    /// was refused there, unsealed so they arm again; the other buckets'
    /// stay armed. What a load's product choice re-arms where it timed a
    /// choice over that bucket's rows (`Shell::routes_by_body`).
    pub fn forget_bodies_at(&mut self, bucket: u32) {
        self.map.forget_bucket(bucket);
        self.recorder.sealed_seen.retain(|key| key.bucket != bucket);
        // Re-armed for another kernel choice: its graphs are new, weighed anew.
        self.recorder.weighed.retain(|key, _| key.bucket != bucket);
    }

    /// Parks all recorded bodies and capture-refusal metadata for `buckets`
    /// out of the live cache so a transactional step-boundary reload can
    /// restore the exact pre-reload CUDA Graphs if re-arming fails.
    pub fn park_buckets(&mut self, buckets: &[u32]) -> BucketBackup {
        let mut sealed_seen = Vec::new();
        self.recorder.sealed_seen.retain(|key| {
            if buckets.contains(&key.bucket) {
                sealed_seen.push(key.clone());
                false
            } else {
                true
            }
        });
        self.map.park_buckets(buckets, sealed_seen)
    }

    /// Restores previously parked CUDA Graph bodies after a failed reload,
    /// discarding any partially re-armed entries for those buckets.
    pub fn restore_buckets(&mut self, backup: BucketBackup) {
        for &bucket in &backup.buckets {
            self.recorder.sealed_seen.retain(|key| key.bucket != bucket);
        }
        for key in backup.sealed_seen {
            self.recorder.sealed_seen.insert(key);
        }
        self.map.restore_buckets(
            &backup.buckets,
            backup.bodies,
            backup.body_order,
            backup.body_warm,
            backup.cold_refused,
            backup.bodies_refused,
            backup.sealed,
        );
    }

    /// Drops the one recorded body `key`: arming gives back the capture
    /// that took the bodies past their allowance (`Shell::arm_target`).
    pub fn forget_body(&mut self, key: &BodyKey) {
        self.map.forget(key);
    }

    #[must_use]
    pub fn body_refused(&self, key: &BodyKey) -> bool {
        self.map.refused(key)
    }

    #[must_use]
    pub fn holds_body(&self, key: &BodyKey) -> bool {
        self.map.holds(key)
    }

    pub fn fire_body(&mut self, at: &Fire<'_>, run: &mut Run<'_>, place: &At) -> Result<()> {
        let mut prepare = at.serial(place);
        walk_phases(
            at.trace,
            at.compiled,
            at.descriptor,
            run,
            &mut prepare,
            Phases::Prepare,
        )?;
        crate::serve::btrace::mark("walk");
        prepare.settle()?;
        crate::serve::btrace::mark("settle");
        let shape = run.schedule_shape();
        let key = at.key.clone();
        crate::serve::btrace::mark("key");
        let at_seq = self.recorder.at_seq;
        let (short, moved, empty) = match self.map.bodies.get(&key) {
            Some(body) => {
                let short = grew_past(&body.grids, at, run);
                (short, !short && body.shape != shape, body.script.is_empty())
            }
            None => (false, false, false),
        };
        if moved {
            self.recorder.bstats.reshapes += 1;
        }
        if short && self.map.sealed() {
            self.recorder.bstats.sealed_short += 1;
        }
        let replays = !short && !moved && !empty;
        if crate::serve::diag::on().golden_probe {
            let held = self.map.bodies.get(&key).map(|body| body.shape);
            eprintln!(
                "[body-probe] {key} eager_twin={} replays={replays} short={short} moved={moved} empty={empty} shape={shape:#x} held={held:x?}",
                at.eager_twin
            );
        }
        if replays && let Some(body) = self.map.bodies.get_mut(&key) {
            debug_assert!(
                {
                    let asked = cuts(
                        at.compiled,
                        at.ceilings.admits,
                        at.descriptor.bucket,
                        at.key.media,
                    );
                    let asked = asked.as_deref().unwrap_or(&[]);
                    let mut at_cut = asked.iter();
                    body.script
                        .iter()
                        .filter_map(|step| match step {
                            Step::Island(cut) => Some(*cut),
                            Step::Exec { .. } => None,
                        })
                        .all(|mine| at_cut.any(|theirs| *theirs == mine))
                },
                "the resident body for {key} re-issues a stretch this fire does not ask \
                 for. `Windows::admits` is a function of the key, so two fires of one \
                 key cut the template in the same places; if they did not, the \
                 admissibility table has grown an input the key does not carry",
            );
            debug_assert!(
                !body.script.is_empty(),
                "the resident body for {key} holds no steps, so replaying it launches \
                 nothing and reports the fire served — the caller would read whatever \
                 the readout rectangle held from the last fire that ran",
            );
            crate::serve::btrace::mark("body_lookup");
            let upto = REPLAY_UPTO.load(std::sync::atomic::Ordering::Relaxed);
            let from = REPLAY_FROM.load(std::sync::atomic::Ordering::Relaxed);
            let mut nth = 0usize;
            for (index, step) in body.script.iter().enumerate() {
                // The GPU overlay broadcast and fold gate a walked step would have recorded,
                // laid ahead of it.
                let overlays = body.overlay_step == Some(index);
                let gates = body.gate_step == Some(index);
                match step {
                    Step::Exec { exec, cut } => {
                        // A synthetic arming fire whose body is already captured with
                        // cross-rank GPU collectives (`CudaIpc` / `Nccl`) must not replay
                        // the captured graph solo before peer ranks finish arming.
                        if at.arming && !matches!(run.gpu_comm(), crate::run::GpuCommMode::Disabled)
                        {
                            nth += 1;
                            continue;
                        }
                        let launch = !at.eager_twin && nth >= from && nth < upto;
                        nth += 1;
                        if launch {
                            crate::serve::btrace::mark("pre_launch");
                            exec.patch_live(at.descriptor.rows, 0)?;
                            exec.launch(at.stream)?;
                            crate::serve::btrace::mark("launch");
                        } else {
                            if overlays {
                                lay_overlay(run)?;
                            }
                            if gates {
                                lay_gate(run)?;
                            }
                            walk_capture_cut(at, run, place, Streams::Serial, *cut)?;
                        }
                    }
                    Step::Island(cut) => {
                        if overlays {
                            lay_overlay(run)?;
                        }
                        if gates {
                            lay_gate(run)?;
                        }
                        walk_capture_cut(at, run, place, Streams::Serial, *cut)?;
                    }
                }
            }
            body.launched_at = at_seq;
            self.map.touch(&key);
            self.recorder.bstats.hits += 1;
            self.recorder.replayed = Some(key);
            return Ok(());
        }

        // The warm fires walk the streams the capture will: a side stream's
        // regions take their own slabs (`scratch_stream` scopes by stream),
        // which a capture cannot grow. Nothing is capturing, so no region
        // opens a conditional node. An arming fire about to be captured
        // skips its walk: nothing reads a synthetic fire's rows, and the warm
        // fire before it made what the walk would (modules, tunes, slabs).
        // A key whose cold capture was refused warms on its next fire: that
        // fire walks before it captures, its first having walked nothing.
        let refused = self.map.cold_refused.contains(&key);
        let cold = at.arming && at.cold && !refused;
        let captures = at.arming
            && !self.map.sealed()
            && run.capturable()
            && (cold || (!refused && self.map.warmed(&key) + 1 >= WARM_FIRES));
        if !captures {
            lay_overlay(run)?;
            lay_gate(run)?;
            walk_capture(at, run, place, Streams::Warm)?;
        }

        if self.sealed_decline(&key, at.arming) {
            // Stated at arming: eager by statement.
            if self.recorder.stated.contains(&key) {
                self.recorder.bstats.stated_eager += 1;
                return Ok(());
            }
            self.recorder.bstats.sealed_declines += 1;
            let declines = self.recorder.bstats.sealed_declines;
            if reports_decline(&mut self.recorder.sealed_seen, &key, declines) {
                let why = if !self.map.bodies.contains_key(&key) {
                    "no body is resident for it"
                } else if short {
                    "its grids grew past the resident body"
                } else if moved {
                    "its schedule shape moved from the resident body's"
                } else {
                    "the resident body is empty"
                };
                tracing::warn!(
                    "the sealed map holds no body for {key} ({why}) — \
                     this shape walks eagerly for the life of the load \
                     (BodyTally::sealed_declines counts each such fire; {declines} so far) {}",
                    self.body_stats()
                );
            }
            return Ok(());
        }
        self.recorder.bstats.misses += 1;

        let warmed = self.map.warm(&key);
        if warmed < WARM_FIRES && !cold && !self.map.open {
            return Ok(());
        }
        if !run.capturable() {
            if warmed == WARM_FIRES {
                tracing::info!(
                    "body {key} declines to capture ({}), so this \
                     composition walks eagerly for good, each serving fire counted \
                     unrecorded.",
                    run.uncapturable_why().join("; ")
                );
            }
            self.recorder.bstats.declines += 1;
            return Ok(());
        }

        let Ok(script) = cuts(
            at.compiled,
            at.ceilings.admits,
            at.descriptor.bucket,
            at.key.media,
        ) else {
            return Ok(());
        };
        // An arming expert-parallel group captures and instantiates its
        // bodies with nothing in flight (`EpRank::fence`): an instantiation
        // takes the context, and a peer's collective spinning on the same
        // device would wait on the launch that holds back.
        let fence = |run: &Run<'_>| run.ep_rank().map_or(Ok(()), |ep| ep.fence(at.stream));
        fence(run)?;
        // The capture walks the fire again: what the warm walk laid in the
        // rs scratch (each window's extended layout) is laid again inside it.
        run.rs_rewind();
        let mut steps: Vec<Step> = Vec::with_capacity(script.len());
        let mut nodes = 0;
        let mut edges = 0;
        let mut islands = 0usize;
        let mut bytes: Option<usize> = Some(0);
        // The fold gate is laid by the first stretch that runs a kernel,
        // recorded in its graph ahead of the stretch's own (or ahead of the
        // island, where that stretch walks): see `first_launching`.
        let overlay_cut = run
            .has_gpu_overlay()
            .then(|| first_launching(at.compiled, at.descriptor, &script))
            .flatten();
        let gate_cut = run
            .gates()
            .then(|| first_launching(at.compiled, at.descriptor, &script))
            .flatten();
        let mut overlay_step: Option<usize> = None;
        let mut gate_step: Option<usize> = None;
        for (index, cut) in script.into_iter().enumerate() {
            let overlays = overlay_cut == Some(index);
            let gates = gate_cut == Some(index);
            if cut.island {
                islands += 1;
                if overlays {
                    overlay_step = Some(steps.len());
                }
                if gates {
                    gate_step = Some(steps.len());
                }
                steps.push(Step::Island(cut));
                continue;
            }
            let graph = {
                if ptr_traced(&key) {
                    PTR_TAG.store(1, std::sync::atomic::Ordering::Relaxed);
                }
                let captured = Graph::capture(at.stream, || {
                    if overlays {
                        lay_overlay(run)?;
                    }
                    if gates {
                        lay_gate(run)?;
                    }
                    walk_capture_cut(at, run, place, Streams::Forked, cut)
                });
                PTR_TAG.store(0, std::sync::atomic::Ordering::Relaxed);
                // A cold capture refused (something it walks wants making
                // first): the key warms on its next fire and captures after.
                match captured {
                    Err(why) if cold && warmed < WARM_FIRES => {
                        if crate::serve::diag::on().arm_trace {
                            eprintln!("[arm-trace] cold capture refused for {key}: {why}");
                        }
                        self.map.cold_refused.insert(key);
                        return Ok(());
                    }
                    captured => captured?,
                }
            };
            if let Some(dir) = crate::serve::diag::on().graph_dot.as_deref()
                && ptr_traced(&key)
            {
                let nth = steps
                    .iter()
                    .filter(|step| matches!(step, Step::Exec { .. }))
                    .count();
                let path = format!("{}/exec{nth}.dot", dir.display());
                let wrote = graph.debug_dot(&path);
                eprintln!(
                    "[graph-dot] {key} exec {nth} regions {}..{} -> {path} ({})",
                    cut.from,
                    cut.upto,
                    if wrote { "written" } else { "REFUSED" }
                );
            }
            if graph.nodes() == Some(0) {
                // Nothing recorded and nothing the fire runs: no step, as a
                // stretch of plan builds alone. One that records nothing but
                // runs a region walks as an island.
                if !launches(at.compiled, at.descriptor, &cut) {
                    continue;
                }
                islands += 1;
                if overlays {
                    overlay_step = Some(steps.len());
                }
                if gates {
                    gate_step = Some(steps.len());
                }
                steps.push(Step::Island(cut));
                continue;
            }
            // What the instantiation holds on the device is what this
            // process's bytes there grew by, landed, whatever its other
            // processes put down meanwhile (a peer rank capturing its own
            // bodies at the same moment): weighed as it is made, whatever the
            // graph (one with conditional nodes holds one instantiation at a
            // time, so no copies of it can be weighed apart).
            let before = crate::device::own::used_now();
            let graph_edges = graph.edges().unwrap_or(0);
            let exec = graph.instantiate(at.stream)?;
            crate::device::ctx::sync(at.stream)?;
            let took = exec.nodes();
            bytes = match (bytes, before, crate::device::own::used_now()) {
                (Some(held), Some(before), Some(after)) => {
                    Some(held + usize::try_from(after.saturating_sub(before)).unwrap_or(0))
                }
                _ => None,
            };
            nodes += took;
            edges += graph_edges;
            if overlays {
                overlay_step = Some(steps.len());
            }
            if gates {
                gate_step = Some(steps.len());
            }
            steps.push(Step::Exec { exec, cut });
        }
        // Every rank instantiated before any launches what it captured.
        fence(run)?;
        self.recorder.last_capture = LastCapture {
            nodes,
            edges,
            islands,
        };
        if steps.is_empty() {
            self.body_refuse(key);
            return Ok(());
        }
        let grids = launch_grids(at, run);
        if let Some(wanted) = crate::serve::diag::on().grid_trace.as_deref()
            && key.to_string().contains(wanted)
        {
            let windows = run.windows();
            let mut seen = 0usize;
            for region in 0..at.compiled.template().len() as u32 {
                if at.island(region) {
                    continue;
                }
                let template = &at.compiled.template()[region as usize];
                for at_run in 0..windows.runs(region) {
                    let span = windows.at(region, at_run).span();
                    let (rows, lanes) = grids.get(seen).map_or((0, 0), |g| (g.rows, g.lanes));
                    seen += 1;
                    eprintln!(
                        "[grid-trace] {key} r{region} run{at_run} nodes={:?} phase={:?} stream={} \
                         live=({}, {}) grid=({rows}, {lanes})",
                        template.nodes, template.phase, template.stream, span.rows, span.lanes
                    );
                }
            }
        }
        // The warm walk above served this fire; a capture launches nothing.
        // The body is not launched again here: a fire that folds rows into
        // a recurrent state (or appends to anything in place) would fold
        // them twice.
        // A body this load weighed before keeps that weight.
        let bytes = bytes.map(|took| *self.recorder.weighed.entry(key.clone()).or_insert(took));
        self.insert_body(
            key,
            Body {
                script: steps.into_boxed_slice(),
                overlay_step,
                gate_step,
                grids,
                shape,
                bytes,
                launched_at: crate::settle::Airborne::NEVER,
                pinned: false,
            },
        );
        Ok(())
    }

    /// Whether a fire no body replayed is recorded none: past the seal, or
    /// where a map kept open holds a body for its key already, which an
    /// arming fire or an earlier one recorded and others of the key fit.
    fn sealed_decline(&self, key: &BodyKey, arming: bool) -> bool {
        self.map.sealed() || self.map.open && !arming && self.map.holds(key)
    }

    fn insert_body(&mut self, key: BodyKey, body: Body) -> bool {
        let seating = self.map.insert(key, body, &self.recorder.airborne);
        self.recorder.bstats.evictions += seating.evictions;
        self.recorder.bstats.captures += u64::from(seating.seated);
        seating.seated
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Seating {
    seated: bool,
    evictions: u64,
}

/// Parked CUDA Graph bodies and capture metadata for transactional
/// step-boundary reload rollback (`Bodies::park_buckets` / `restore_buckets`).
pub struct BucketBackup {
    buckets: Vec<u32>,
    bodies: Vec<(BodyKey, Body)>,
    body_order: Vec<BodyKey>,
    body_warm: Vec<(BodyKey, u32)>,
    cold_refused: Vec<BodyKey>,
    bodies_refused: Vec<BodyKey>,
    sealed_seen: Vec<BodyKey>,
    sealed: bool,
}

impl BodyMap {
    fn park_buckets(&mut self, buckets: &[u32], sealed_seen: Vec<BodyKey>) -> BucketBackup {
        let sealed = self.sealed;
        let mut bodies = Vec::new();
        let keys: Vec<BodyKey> = self
            .bodies
            .keys()
            .filter(|k| buckets.contains(&k.bucket))
            .cloned()
            .collect();
        for k in keys {
            if let Some(body) = self.bodies.remove(&k) {
                bodies.push((k, body));
            }
        }
        let mut body_order = Vec::new();
        self.body_order.retain(|k| {
            if buckets.contains(&k.bucket) {
                body_order.push(k.clone());
                false
            } else {
                true
            }
        });
        let mut body_warm = Vec::new();
        let warm_keys: Vec<BodyKey> = self
            .body_warm
            .keys()
            .filter(|k| buckets.contains(&k.bucket))
            .cloned()
            .collect();
        for k in warm_keys {
            if let Some(w) = self.body_warm.remove(&k) {
                body_warm.push((k, w));
            }
        }
        let mut cold_refused = Vec::new();
        self.cold_refused.retain(|k| {
            if buckets.contains(&k.bucket) {
                cold_refused.push(k.clone());
                false
            } else {
                true
            }
        });
        let mut bodies_refused = Vec::new();
        self.bodies_refused.retain(|k| {
            if buckets.contains(&k.bucket) {
                bodies_refused.push(k.clone());
                false
            } else {
                true
            }
        });
        if !buckets.is_empty() {
            self.sealed = false;
        }
        BucketBackup {
            buckets: buckets.to_vec(),
            bodies,
            body_order,
            body_warm,
            cold_refused,
            bodies_refused,
            sealed_seen,
            sealed,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn restore_buckets(
        &mut self,
        buckets: &[u32],
        bodies: Vec<(BodyKey, Body)>,
        body_order: Vec<BodyKey>,
        body_warm: Vec<(BodyKey, u32)>,
        cold_refused: Vec<BodyKey>,
        bodies_refused: Vec<BodyKey>,
        sealed: bool,
    ) {
        for &bucket in buckets {
            self.forget_bucket(bucket);
        }
        for (k, b) in bodies {
            self.bodies.insert(k, b);
        }
        self.body_order.extend(body_order);
        for (k, w) in body_warm {
            self.body_warm.insert(k, w);
        }
        for k in cold_refused {
            self.cold_refused.insert(k);
        }
        for k in bodies_refused {
            self.bodies_refused.insert(k);
        }
        self.sealed = sealed;
    }

    fn forget_bucket(&mut self, bucket: u32) {
        self.bodies.retain(|key, _| key.bucket != bucket);
        self.body_order.retain(|key| key.bucket != bucket);
        self.body_warm.retain(|key, _| key.bucket != bucket);
        self.cold_refused.retain(|key| key.bucket != bucket);
        self.bodies_refused.retain(|key| key.bucket != bucket);
        self.sealed = false;
    }

    fn forget(&mut self, key: &BodyKey) {
        self.bodies.remove(key);
        self.body_order.retain(|held| held != key);
        self.body_warm.remove(key);
    }

    fn holds(&self, key: &BodyKey) -> bool {
        self.bodies.contains_key(key)
    }

    fn refused(&self, key: &BodyKey) -> bool {
        self.bodies_refused.contains(key)
    }

    fn refuse(&mut self, key: BodyKey) -> bool {
        self.bodies_refused.insert(key)
    }

    fn sealed(&self) -> bool {
        self.sealed
    }

    fn seal(&mut self) {
        self.sealed = true;
    }

    fn pin(&mut self, key: &BodyKey) -> bool {
        let Some(body) = self.bodies.get_mut(key) else {
            return false;
        };
        debug_assert!(
            !body.script.is_empty(),
            "the arming pass is about to count {key} armed and its body holds no steps; \
             a load that armed it would report every fire of that composition served \
             while launching nothing",
        );
        body.pinned = true;
        true
    }

    fn touch(&mut self, key: &BodyKey) {
        if self.body_order.last() == Some(key) {
            return;
        }
        if let Some(at) = self.body_order.iter().position(|held| held == key) {
            let key = self.body_order.remove(at);
            self.body_order.push(key);
        }
    }

    /// The fires `key` has warmed so far.
    fn warmed(&self, key: &BodyKey) -> u32 {
        self.body_warm.get(key).copied().unwrap_or(0)
    }

    fn warm(&mut self, key: &BodyKey) -> u32 {
        if self.body_warm.len() > MAX_BODIES * 4 {
            let held = &self.bodies;
            self.body_warm.retain(|key, _| held.contains_key(key));
        }
        let seen = self.body_warm.entry(key.clone()).or_insert(0);
        *seen += 1;
        *seen
    }

    fn census(&self) -> BodyCensus {
        BodyCensus {
            bodies: self.bodies.len(),
            segmented: self
                .bodies
                .values()
                .filter(|body| {
                    body.script
                        .iter()
                        .any(|step| matches!(step, Step::Island(_)))
                })
                .count(),
            bytes: self.bodies.values().filter_map(|body| body.bytes).sum(),
            unweighed: self
                .bodies
                .values()
                .filter(|body| body.bytes.is_none())
                .count(),
        }
    }

    fn insert(&mut self, key: BodyKey, body: Body, airborne: &crate::settle::Airborne) -> Seating {
        let mut seating = Seating::default();
        if body.script.is_empty() {
            return seating;
        }
        if let Some((launched_at, pinned)) = self
            .bodies
            .get(&key)
            .map(|held| (held.launched_at, held.pinned))
        {
            if !airborne.settled_past(launched_at) {
                seating.evictions += 1;
                return seating;
            }
            let body = Body { pinned, ..body };
            self.bodies.insert(key.clone(), body);
            self.touch(&key);
            seating.seated = true;
            return seating;
        }
        while self.body_order.len() >= MAX_BODIES {
            let Some(at) = self.body_order.iter().position(|key| {
                self.bodies
                    .get(key)
                    .is_none_or(|body| !body.pinned && airborne.settled_past(body.launched_at))
            }) else {
                seating.evictions += 1;
                return seating;
            };
            let evicted = self.body_order.remove(at);
            self.bodies.remove(&evicted);
            self.body_warm.remove(&evicted);
            seating.evictions += 1;
        }
        seating.seated = true;
        self.body_order.push(key.clone());
        self.bodies.insert(key, body);
        seating
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Streams {
    Serial,
    /// The capture's side streams, eagerly: no conditional node is opened.
    Warm,
    Forked,
}

impl<'a> Fire<'a> {
    fn island(&self, region: u32) -> bool {
        self.ceilings.admits.get(region as usize) != Some(&Admit::Captured)
    }

    fn serial(&self, place: &'a At) -> Cursor<'a> {
        if let Some(lanes) = self.lanes {
            lanes.at.set(0);
        }
        if let Some(cond) = self.conditionals {
            cond.at.set(0);
        }
        Cursor::new(place)
    }
}

/// The fire's GPU-resident `ControlPlan::Overlay` token broadcast
/// (`Run::lay_overlay`), captured as the very first nodes of the first stretch.
fn lay_overlay(run: &Run<'_>) -> Result<()> {
    run.lay_overlay()
        .map_err(|error| crate::error::Fault::from(crate::error::kernel(error)))
}

/// Whether stretch `cut` launches a kernel for `descriptor`'s fire: an
/// island (walked, it lays what it is handed), or a stretch with a
/// capture-phase region of nodes whose mask a class of the fire holds. A
/// stretch of plan builds alone, or of regions no class of the fire runs (a
/// unit the fire's lanes do not reach), records nothing.
fn launches(
    compiled: &CompiledModel,
    descriptor: &poem_exec::fire::FireDescriptor,
    cut: &Stretch,
) -> bool {
    launches_by(cut, live_region(compiled, descriptor))
}

/// Whether region `at` is one the fire runs: a capture-phase region of nodes
/// whose mask a class of the fire holds, the walk's own test (`walk`'s
/// `spans_into`).
fn live_region<'a>(
    compiled: &'a CompiledModel,
    descriptor: &'a poem_exec::fire::FireDescriptor,
) -> impl FnMut(u32) -> bool + 'a {
    let mut spans = Vec::new();
    move |at| {
        let Some(region) = compiled.template().get(at as usize) else {
            return false;
        };
        if region.phase == poem_compiler::Phase::Prepare || region.nodes.is_empty() {
            return false;
        }
        descriptor
            .table(compiled.axis_of(at as usize))
            .spans_into(&region.mask, &mut spans);
        !spans.is_empty()
    }
}

fn launches_by(cut: &Stretch, live: impl FnMut(u32) -> bool) -> bool {
    cut.island || (cut.from..cut.upto).any(live)
}

/// The stretch the fold gate and the overlay broadcast are laid by: the
/// first that launches a kernel (`launches`). One before it that launches
/// nothing would record the gate as a graph of its own, one more launch a
/// step ahead of no reader. The gate still precedes every reader, since no
/// stretch before the one chosen runs one.
fn first_launching(
    compiled: &CompiledModel,
    descriptor: &poem_exec::fire::FireDescriptor,
    script: &[Stretch],
) -> Option<usize> {
    first_launching_by(script, live_region(compiled, descriptor))
}

fn first_launching_by(script: &[Stretch], mut live: impl FnMut(u32) -> bool) -> Option<usize> {
    script.iter().position(|cut| launches_by(cut, &mut live))
}

/// The fire's fold gate (`Run::lay_gate`), on its stream: inside a capture,
/// recorded as the first node of the stretch that lays it.
fn lay_gate(run: &Run<'_>) -> Result<()> {
    run.lay_gate()
        .map_err(|error| crate::error::Fault::from(crate::error::kernel(error)))
}

fn walk_capture(at: &Fire<'_>, run: &mut Run<'_>, place: &At, streams: Streams) -> Result<()> {
    walk_capture_units(at, run, place, streams, Units::All, Regions::All)
}

fn walk_capture_cut(
    at: &Fire<'_>,
    run: &mut Run<'_>,
    place: &At,
    streams: Streams,
    cut: Stretch,
) -> Result<()> {
    walk_capture_units(
        at,
        run,
        place,
        streams,
        Units::One(cut.unit),
        Regions::Span {
            from: cut.from,
            upto: cut.upto,
        },
    )
}

fn walk_capture_units(
    at: &Fire<'_>,
    run: &mut Run<'_>,
    place: &At,
    streams: Streams,
    units: Units,
    regions: Regions,
) -> Result<()> {
    // Each pass launches its own quantizations: a capture that reused the
    // warm pass's rows would replay their codes, not the fire's.
    #[cfg(feature = "rocm")]
    run.forget_fp8_rows();
    let serial_capture = crate::serve::diag::on().capture_serial;
    let mut cursor = match (streams, at.lanes) {
        (Streams::Forked | Streams::Warm, Some(lanes)) if !serial_capture => {
            Cursor::across(place, lanes)
        }
        _ => at.serial(place),
    };
    if streams == Streams::Forked {
        cursor = cursor.writing();
        if let Some(cond) = at.conditionals {
            cursor = cursor.conditionals(cond);
        }
    }
    let walked = walk_regions(
        at.trace,
        at.compiled,
        at.descriptor,
        run,
        &mut cursor,
        Phases::Capture,
        units,
        regions,
    );
    let settled = cursor.settle();
    walked?;
    settled?;
    Ok(())
}

impl core::fmt::Debug for Bodies {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Bodies")
            .field("bodies", &self.map.bodies.len())
            .field("sealed", &self.map.sealed)
            .field("stats", &self.body_stats())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use poem_exec::fire::ClassWindow;

    const LANES: u32 = 4;

    fn prefill_only() -> poem_ir::ClassSet {
        poem_ir::ClassSet::default()
    }

    fn plain_tiers() -> Tiers {
        Tiers {
            plain: poem_ir::ClassSet::of(0..8usize),
            alone: 0,
            widest: u32::MAX,
        }
    }

    fn table(classes: &[(u32, u32)]) -> WindowTable {
        let mut at = (0, 0);
        WindowTable::new(
            classes
                .iter()
                .map(|(rows, lanes)| {
                    let window = ClassWindow {
                        row_offset: at.0,
                        rows: *rows,
                        lane_offset: at.1,
                        lanes: *lanes,
                    };
                    at = (at.0 + rows, at.1 + lanes);
                    window
                })
                .collect(),
        )
    }

    #[test]
    fn record_every_case() {
        a_rung_is_the_keys_own_ceiling_and_arming_computes_the_same_one();
        what_a_load_has_spent_is_what_its_resident_bodies_weigh();
        the_map_never_inserts_a_body_whose_script_is_empty();
        a_sealed_decline_is_reported_once_a_shape_and_then_at_each_doubling();
    }

    fn a_sealed_decline_is_reported_once_a_shape_and_then_at_each_doubling() {
        let mut seen = HashSet::new();
        let reported: Vec<u64> = (1..=40_000u64)
            .filter(|declines| {
                let key = if *declines == 1 {
                    "b256[c0:256]"
                } else {
                    "b1[c1:1]"
                };
                reports_decline(&mut seen, &key, *declines)
            })
            .collect();
        assert_eq!(
            reported,
            vec![
                1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768
            ],
            "the first fire of each shape and each doubling of the count, no line per thousand"
        );
        assert!(
            reports_decline(&mut seen, &"b8[c1:8]", 40_001),
            "a shape not seen before is reported whatever the count"
        );
    }

    fn a_rung_is_the_keys_own_ceiling_and_arming_computes_the_same_one() {
        let decoding = poem_ir::ClassSet::of([0usize]);
        let fired = BodyKey::of(&table(&[(3, 3)]), 8, &decoding, LANES, &plain_tiers(), None);
        assert_eq!(
            fired.to_string(),
            "b8[c0:4]",
            "the lane ceiling binds below the bucket, and three rows say nothing",
        );
        assert_eq!(
            BodyKey::of(&table(&[(3, 3)]), 2, &decoding, LANES, &plain_tiers(), None).to_string(),
            "b2[c0:2]",
            "and the bucket binds below the lane ceiling",
        );
        assert_eq!(
            BodyKey::of(
                &table(&[(3, 3)]),
                8,
                &prefill_only(),
                LANES,
                &plain_tiers(),
                None
            )
            .to_string(),
            "b8[c0:8]",
            "a class the decode arm does not name takes the bucket whole",
        );

        let armed = BodyKey {
            bucket: 8,
            classes: Ladder::single(0, Ladder::rung(0, 8, &decoding, LANES)),
            patch: None,
            islands: Box::default(),
            rs: RsBody::Folds,
            media: false,
        };
        assert_eq!(armed, fired, "the armed key must be the fired key");
    }

    /// A speech model's switched classes, VoxCPM2's though it publishes a latent
    /// space, have bodies alone and at every bucket. What draws a picture or a
    /// clip has none alone, one whose denoiser keeps rows too, and only narrow
    /// ones where its step joins its caption's lanes to its picture's.
    #[test]
    fn what_draws_a_picture_keeps_few_bodies() {
        for (name, alone, widest) in [
            ("voxcpm2", Tiers::ALONE, u32::MAX),
            ("moss_tts_local(size=realtime)", Tiers::ALONE, u32::MAX),
            ("qwen3(size=0p6b)", Tiers::ALONE, u32::MAX),
            ("qwen_image(size=2p1)", 0, Tiers::DRAWN),
            ("qwen_image(edit=true,size=2p1)", 0, Tiers::DRAWN),
            ("z_image(size=turbo)", 0, Tiers::DRAWN),
        ] {
            let trace = poem_compiler::catalog::deployment(&format!("{name}-bf16-kv-bf16"))
                .unwrap_or_else(|| panic!("{name}"))
                .trace(poem_ir::Platform::Cuda);
            let budgets = poem_compiler::Budgets::of(poem_compiler::Budget::new(4, 256));
            let ladder = poem_compiler::VoxelLadder::of(&trace, Some(4096), None, LANES);
            let budgets = match ladder {
                Some(ladder) => budgets.with_voxels(ladder),
                None => budgets,
            };
            let profile = poem_compiler::DeviceProfile::default();
            let compiled = poem_compiler::compile_axes(&trace, &budgets, &profile)
                .unwrap_or_else(|why| panic!("{name}: {why}"));
            let grouped = crate::exports::grouped_classes(&trace, &compiled);
            let tiers = Tiers::of(&trace, poem_ir::ClassSet::default(), &grouped);
            assert_eq!((tiers.alone, tiers.widest), (alone, widest), "{name}");
        }
    }

    /// A fire holding voxel rows runs in order on the main stream, however
    /// few its tokens, and the side streams' arena is carved with no voxel
    /// ladder: a fire of the widest clip finds its rows in the arena in order.
    #[test]
    fn a_fire_of_few_tokens_and_the_widest_clip_never_takes_the_forked_arena() {
        let source = poem_compiler::testing::sized_source("hunyuan_video.poem")
            .expect("the miniature's sizes");
        let trace = poem_compiler::catalog::open_spelled(&source, "hunyuan_video(size=mini)")
            .unwrap_or_else(|why| panic!("{}", why.0))
            .trace(
                "hunyuan_video_mini",
                poem::Platform::Cuda,
                &poem::star::Knobs::default(),
            )
            .unwrap_or_else(|why| panic!("{why:#}"));
        let profile = poem_compiler::DeviceProfile {
            dag_streams: true,
            dag_streams_until: 64,
            ..poem_compiler::DeviceProfile::default()
        };
        let plan = |clip: u32| {
            let ladder = poem_compiler::VoxelLadder::of(&trace, Some(clip), None, LANES)
                .expect("the program reads voxels");
            let budgets = poem_compiler::Budgets::of(poem_compiler::Budget::new(LANES, 2048))
                .with_voxels(ladder);
            poem_compiler::compile_axes(&trace, &budgets, &profile).expect("the plan bakes")
        };
        let (narrow, widest) = (plan(4096), plan(1 << 20));
        let forked = |plan: &CompiledModel| {
            plan.arena_forked
                .as_ref()
                .expect("the plan carves for the side streams")
                .bytes
        };
        assert_eq!(
            forked(&narrow),
            forked(&widest),
            "the side streams' arena lays no voxel row, whatever clip the load seats"
        );
        assert!(widest.arena.bytes > narrow.arena.bytes);

        let text = BodyKey {
            bucket: 8,
            ..BodyKey::default()
        };
        assert!(
            forks(&widest, &text),
            "a fire of 8 tokens and no voxel forks"
        );
        let template = widest.template();
        for (from, region) in template.iter().enumerate().filter(|(_, r)| r.stream != 0) {
            let next = (from + 1..template.len()).find(|&at| template[at].stream == region.stream);
            let Some(next) = next.filter(|&at| template[at].wait.is_empty()) else {
                continue;
            };
            for island in from + 1..next {
                let mut admits = vec![Admit::Captured; template.len()];
                admits[island] = Admit::Island;
                assert!(
                    !forks(&widest, &text.clone().with_islands(&admits)),
                    "an island at region {island} parts side regions {from} and {next}, which \
                     only their stream orders: the fire runs in order"
                );
            }
        }
        let clip = text.clone().with_media(true);
        assert!(
            !forks(&widest, &clip),
            "a fire of 8 tokens and the widest clip runs in order"
        );
        assert_eq!(
            walked_schedules(&widest, &clip),
            &[false],
            "its walk lays the main stream alone"
        );
        assert_ne!(
            clip.to_string(),
            text.to_string(),
            "its body is keyed apart"
        );
    }

    /// A fire holding voxel or patch rows runs in order, so its body is cut
    /// as one that runs in order: no fork group bars a cut of it, at a bucket
    /// where a fire of text alone forks and takes no cut inside one.
    #[test]
    fn a_fire_of_pictures_is_cut_as_one_in_order() {
        let source = poem_compiler::testing::sized_source("hunyuan_video.poem")
            .expect("the miniature's sizes");
        let trace = poem_compiler::catalog::open_spelled(&source, "hunyuan_video(size=mini)")
            .unwrap_or_else(|why| panic!("{}", why.0))
            .trace(
                "hunyuan_video_mini",
                poem::Platform::Cuda,
                &poem::star::Knobs::default(),
            )
            .unwrap_or_else(|why| panic!("{why:#}"));
        let profile = poem_compiler::DeviceProfile {
            dag_streams: true,
            dag_streams_until: 64,
            ..poem_compiler::DeviceProfile::default()
        };
        let ladder = poem_compiler::VoxelLadder::of(&trace, Some(4096), None, LANES)
            .expect("the program reads voxels");
        let budgets =
            poem_compiler::Budgets::of(poem_compiler::Budget::new(LANES, 2048)).with_voxels(ladder);
        let sided =
            poem_compiler::compile_axes(&trace, &budgets, &profile).expect("the plan bakes");
        let table = vec![Admit::Captured; sided.template().len()];
        assert!(
            fork_open(&sided, 64, false, &table).contains(&true),
            "a fire of text alone forks at 64 rows: its fork groups hold no cut"
        );
        assert!(
            !fork_open(&sided, 64, true, &table).contains(&true),
            "a fire of pictures runs in order: no fork group bars a cut of it"
        );
        assert_eq!(
            cuts(&sided, &table, 64, true),
            cuts(&sided, &table, 64 + 1, false),
            "a fire of pictures is cut as a fire past the side streams' rows"
        );
    }

    fn rung(bucket: u32) -> BodyKey {
        BodyKey {
            bucket,
            classes: Ladder::single(0, bucket),
            patch: None,
            islands: Box::default(),
            rs: RsBody::Folds,
            media: false,
        }
    }

    /// Qwen3.5's body: a first stretch whose regions no class of a decode
    /// fire runs (and plan builds alone) records nothing, so the gate is laid
    /// by the next, as the first node of the graph that holds its readers,
    /// not as a graph of its own; the stretch before it is no step at all.
    #[test]
    fn the_gate_rides_the_first_stretch_that_launches() {
        let stretch = |from, upto, island| Stretch {
            unit: 0,
            from,
            upto,
            island,
        };
        // Regions 0..2 run nothing for the fire; 2.. do.
        let live = |at: u32| at >= 2;
        let script = [stretch(0, 2, false), stretch(2, 5, false)];
        assert_eq!(first_launching_by(&script, live), Some(1));
        assert!(
            !launches_by(&script[0], live),
            "the empty stretch is no step"
        );
        assert!(launches_by(&script[1], live));
        // A stretch that runs a region keeps the gate, as before.
        let script = [stretch(0, 3, false), stretch(3, 5, false)];
        assert_eq!(first_launching_by(&script, live), Some(0));
        // An island lays what it is handed whatever its regions run.
        let script = [stretch(0, 1, true), stretch(1, 5, false)];
        assert_eq!(first_launching_by(&script, live), Some(0));
        // A fire that runs nothing lays no gate.
        assert_eq!(first_launching_by(&[stretch(0, 2, false)], live), None);
    }

    #[test]
    fn a_key_carries_which_regions_are_islands() {
        let whole = rung(8);
        let same = rung(8).with_islands(&[Admit::Captured, Admit::Captured]);
        assert_eq!(whole, same, "no island is the plain key");
        assert_eq!(same.to_string(), "b8[c0:8]");
        let cut = rung(8).with_islands(&[Admit::Captured, Admit::Island, Admit::Captured]);
        assert_ne!(whole, cut, "a windowed fire is not the whole-window body");
        assert_eq!(cut.to_string(), "b8[c0:8]~i02");
        let mut ten = vec![Admit::Captured; 9];
        ten.push(Admit::Island);
        assert_eq!(rung(8).with_islands(&ten).to_string(), "b8[c0:8]~i0200");
    }

    fn weighing(bytes: usize) -> Body {
        Body {
            script: vec![Step::Island(Stretch {
                unit: 0,
                from: 0,
                upto: 1,
                island: true,
            })]
            .into_boxed_slice(),
            overlay_step: None,
            gate_step: None,
            grids: Vec::new().into_boxed_slice(),
            shape: 0,
            launched_at: crate::settle::Airborne::NEVER,
            pinned: false,
            bytes: Some(bytes),
        }
    }

    fn what_a_load_has_spent_is_what_its_resident_bodies_weigh() {
        let mut graphs = Bodies::new();
        assert_eq!(
            graphs.body_stats().census.bytes,
            0,
            "an empty map has spent nothing"
        );
        for (bucket, bytes) in [(8u32, 3_000usize), (16, 5_000), (32, 7_000)] {
            assert!(graphs.insert_body(rung(bucket), weighing(bytes)));
        }
        assert_eq!(
            graphs.body_stats().census.bytes,
            15_000,
            "the census is the sum over the residents: {}",
            graphs.body_stats(),
        );
        assert!(graphs.insert_body(rung(16), weighing(6_000)));
        assert_eq!(
            graphs.body_stats().census.bytes,
            16_000,
            "a replacement charged twice: {}",
            graphs.body_stats(),
        );
        assert!(graphs.insert_body(rung(64), weighing(0)));
        assert_eq!(
            graphs.body_stats().census.bytes,
            16_000,
            "an unweighable body moved the budget: {}",
            graphs.body_stats(),
        );
        assert_eq!(
            graphs.body_stats().census.bodies,
            4,
            "and it still took a seat"
        );
    }

    fn the_map_never_inserts_a_body_whose_script_is_empty() {
        let mut graphs = Bodies::new();
        let classes = table(&[(8, 1)]);
        let key = BodyKey::of(&classes, 8, &prefill_only(), LANES, &plain_tiers(), None);
        let empty = Body {
            script: Box::new([]),
            overlay_step: None,
            gate_step: None,
            grids: Box::new([]),
            shape: 0,
            launched_at: crate::settle::Airborne::NEVER,
            pinned: false,
            bytes: Some(0),
        };

        assert!(
            !graphs.insert_body(key.clone(), empty),
            "the map seated a body with no steps: a fire of {key} would launch nothing \
             and be reported served",
        );
        assert!(
            !graphs.holds_body(&key),
            "an empty body was refused a seat and the map holds it anyway",
        );
        assert!(
            !graphs.body_armed(&key),
            "the arming pass would count {key} armed, and the boot line's `armed a of b` \
             is the sentence an operator stops looking at",
        );
        assert_eq!(
            graphs.body_stats().tally.captures,
            0,
            "an empty body is not a capture: nothing was recorded",
        );
    }
}
