pub(super) mod targets;
use self::targets::*;
mod golden;
mod synthetic;
mod timing;
use engine::fire::{Mask, Masking, RsReset, RsVerb};

use crate::error::{Fault, Result};
use crate::record;

use super::{Lane, MROPE_COORDS, Media, PATCH_ROUTE_DROP, Seated, Shell};

struct Ballot {
    /// Whether other ranks vote with this one.
    grouped: bool,
    slip: Option<crate::device::Buffer>,
}

impl Ballot {
    fn open(device: &crate::device::Context) -> Ballot {
        let grouped = device.ctx().comm("arming ballot").is_ok();
        Ballot {
            grouped,
            slip: grouped
                .then(|| crate::device::Buffer::zeroed(4).ok())
                .flatten(),
        }
    }

    fn any(&mut self, device: &crate::device::Context, mine: bool) -> bool {
        let Some(slip) = self.slip.as_mut() else {
            return mine;
        };
        let vote: f32 = if mine { 1.0 } else { 0.0 };
        let sum = (|| -> Result<f32> {
            slip.write(0, &vote.to_le_bytes())?;
            let mut wire = crate::kernels_cuda::Tensor::new(slip.ptr(), 1, 1, poem_ir::Dtype::F32);
            crate::kernels_cuda::collective::all_reduce(device.ctx(), &mut wire)
                .map_err(crate::error::kernel)?;
            device.synchronize()?;
            let mut back = [0u8; 4];
            slip.read(0, &mut back)?;
            Ok(f32::from_le_bytes(back))
        })();
        match sum {
            Ok(total) => total >= 0.5,
            Err(_) => {
                self.slip = None;
                mine
            }
        }
    }
}

#[derive(Clone)]
struct Synthetic {
    word: u64,
    tokens: Vec<u32>,
    mask: Option<Masking>,
    adapter: Option<u32>,
    readout: Option<Vec<u32>>,
    slot: u32,
    pages: Vec<u32>,
    window: Vec<u32>,
    held: Option<u32>,
    media: Option<SyntheticMedia>,
    voxels: Option<SyntheticVoxels>,
}

/// Multi-row verify readout indices for a synthetic arming lane: drafting
/// classes (e.g. MTP speculative verification `c8`) run `attn.paged` over
/// `Dim::Readouts` with multiple readout rows per lane (`readout_indptr =
/// [0, k+1]`), switching `attends_a_row_a_lane()` / `plan_as_decode` from
/// decode (`true`) to prefill (`false`). Synthesizing `0..want` during sizing
/// and arming ensures both `pie_fa2_prefill_paged` is compiled at load and
/// the captured body's `schedule_shape()` matches live verification.
pub(super) fn synthetic_verify_readout(
    is_drafting_only: bool,
    rows: u32,
    readouts_per_lane: u32,
) -> Option<Vec<u32>> {
    if !is_drafting_only || rows <= 1 {
        return None;
    }
    let want = rows.min(readouts_per_lane.max(1));
    (want > 1).then(|| (0..want).collect())
}

/// A synthetic lane's clips, where its class reads any, and a zero payload at
/// the width of each voxel input it reads, so a composition over such a class
/// fires (and records) before ready like any other. What the clips fill is
/// never read back.
#[derive(Clone)]
struct SyntheticVoxels {
    clips: Vec<[u32; 3]>,
    /// Each voxel input the lane's class reads, and its rows; an empty one of
    /// input 0 where it reads none, to state the clips.
    payloads: Vec<(u32, Vec<u8>)>,
}

#[derive(Clone)]
struct SyntheticMedia {
    rows: Vec<u32>,
    patches: Vec<u8>,
    routes: Vec<i32>,
    positions: Vec<i32>,
    grids: Vec<i32>,
}

/// A synthetic lane's class and row count.
type LaneRows = (usize, u32);
/// What a body is armed for beyond its composition: how its lanes treat
/// their recurrent rows (a lane's attention mask, a group's too, is data
/// one body reads: no treatment), and the stated step shape it records (its
/// index in `Shell::steps`, the set's order: what the allowance keeps by).
#[derive(Debug, Clone, Copy)]
struct Treatment {
    rs: record::RsBody,
    shape: usize,
}

/// Where the allowance ranks a composition (`Shell::rule_rank`), the least
/// kept first.
type Rank = (
    usize,
    u32,
    bool,
    bool,
    core::cmp::Reverse<Option<u64>>,
    core::cmp::Reverse<usize>,
    u8,
);

/// A composition captured during arming and held: its rank by the user's
/// rule, its key, where it came from, and what it weighed.
struct Held {
    rank: Rank,
    key: record::BodyKey,
    bucket: u32,
    target: BodySynth,
    treatment: Treatment,
    weight: u64,
    at: usize,
}

/// A lattice being armed: the targets left, and what arming has counted.
pub(super) struct Arming {
    targets: std::collections::VecDeque<(u32, BodySynth, Treatment)>,
    /// Every target the walk began with, for what it recorded of each
    /// stated step (`Shell::walked`).
    planned: Vec<(u32, BodySynth, Treatment)>,
    unfireable: Vec<String>,
    verify: bool,
    group: bool,
    /// No peer fires these compositions with this rank: what it gives back
    /// or selects by its own room is its own business. A rank with peers
    /// (expert or tensor parallel) votes on what stops every rank's captures,
    /// and never skips a composition its peers fire.
    alone: bool,
    records: bool,
    dropped: std::collections::BTreeSet<u32>,
    weighed: [(usize, usize); Kind::COUNT],
    armed: usize,
    wanted: usize,
    tally: [(usize, usize); Kind::COUNT],
    refused: Option<String>,
    never: usize,
    warmed_only: usize,
    never_from: u32,
    belted: bool,
    starved: Option<u64>,
    /// What the first capture refused for room was priced at, and the room it
    /// had past all that is kept.
    priced: Option<(u64, u64)>,
    /// Each composition captured and still held, by the user's rule's rank
    /// (`Shell::rule_rank`): the worst is given back first when the bodies
    /// pass their allowance.
    held: Vec<Held>,
    /// The compositions given back for the allowance: stated eager after
    /// arming, by name.
    given_back: Vec<(u32, BodySynth, Treatment)>,
    peer_stopped: bool,
    unit_margin: u64,
    /// The bodies' allowance is a record's measurement
    /// ([`super::measured`]): the lattice arms as recorded, unpriced, and
    /// no headroom estimate stops it ([`unpriced`]).
    from_record: bool,
    /// The allowance caps arming. Not at load on a record's figure: the
    /// pool is not backed yet, so the figure is the fit's reservation, and
    /// the finish fit accounts what the bodies took; only a device failure
    /// stops arming there.
    capped: bool,
    /// The most bodies arming holds: [`record::MAX_BODIES`], or a test's
    /// pin.
    belt: usize,
    /// What the device's free memory fell by across each composition's
    /// capturing fire, less what the pool backed in that window, summed:
    /// what the captures took, and nothing the pool, serving, the runtime
    /// or a first launch's process-wide loads took around them. None where
    /// free memory cannot be read.
    took: Option<u64>,
    /// The buckets of the profile's lattice, before arming coarsened any
    /// away.
    profiled: usize,
    ballot: Ballot,
    /// The widest bucket fired of each set of classes, by its treatment
    /// ([`Self::walked_wider`]).
    fired: std::collections::HashMap<(Vec<usize>, record::RsBody), u32>,
    /// When arming began.
    began: std::time::Instant,
}

impl Arming {
    /// Whether this arming has fired a composition of `target`'s classes, at
    /// `treatment`, at `bucket` or wider: what a capture would find unmade,
    /// that fire made. The lattice's own top is no such promise: a prompt
    /// class fires no wider than its seats' contexts ([`Shell::spread`]), and
    /// a load short of room leaves the top out
    /// ([`Shell::select_within_headroom`]).
    fn walked_wider(&self, bucket: u32, target: &BodySynth, treatment: Treatment) -> bool {
        (self.fired.get(&(classes_of(target), treatment.rs)))
            .is_some_and(|&widest| widest >= bucket)
    }
}

/// The classes `target` fires, each once, in order.
fn classes_of(target: &BodySynth) -> Vec<usize> {
    let (lanes, _) = target.lanes();
    let mut classes: Vec<usize> = lanes.iter().map(|&(class, _)| class).collect();
    classes.sort_unstable();
    classes.dedup();
    classes
}

/// A synthetic lane's image and patch counts.
type LaneMedia = (u32, u32);

#[derive(Debug, Clone)]
enum BodySynth {
    Decode {
        lanes: u32,
        class: usize,
    },
    Prefill {
        class: usize,
        rows: Vec<u32>,
    },
    Mixed {
        decode: usize,
        class: usize,
        rows: Vec<u32>,
    },
    Tower {
        class: usize,
        rows: u32,
        images: u32,
        patches: u32,
    },
    Wide {
        lanes: Vec<LaneRows>,
    },
    /// An expert-parallel rank's step with no lanes of its own: only the
    /// dispatches, the experts over what its peers send, and the combines.
    Idle,
}

impl BodySynth {
    fn kind(&self) -> Kind {
        match self {
            BodySynth::Decode { .. } => Kind::Decode,
            BodySynth::Prefill { .. } => Kind::Prefill,
            BodySynth::Mixed { .. } => Kind::Mixed,
            BodySynth::Tower { .. } => Kind::Tower,
            BodySynth::Wide { .. } => Kind::Wide,
            BodySynth::Idle => Kind::Idle,
        }
    }

    fn lanes(&self) -> (Vec<LaneRows>, Vec<LaneMedia>) {
        match self {
            BodySynth::Decode { lanes, class } => {
                (vec![(*class, 1u32); *lanes as usize], Vec::new())
            }
            BodySynth::Prefill { class, rows } => (
                rows.iter().map(|rows| (*class, *rows)).collect(),
                Vec::new(),
            ),
            BodySynth::Mixed {
                decode,
                class,
                rows,
            } => (
                core::iter::once((*decode, 1u32))
                    .chain(rows.iter().map(|rows| (*class, *rows)))
                    .collect(),
                Vec::new(),
            ),
            BodySynth::Wide { lanes } => (lanes.clone(), Vec::new()),
            BodySynth::Idle => (Vec::new(), Vec::new()),
            BodySynth::Tower {
                class,
                rows,
                images,
                patches,
            } => (vec![(*class, *rows)], vec![(*images, *patches)]),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Decode,
    Prefill,
    Mixed,
    Tower,
    Wide,
    Idle,
}

impl Kind {
    pub const COUNT: usize = 6;

    pub const ALL: [Kind; Kind::COUNT] = [
        Kind::Decode,
        Kind::Prefill,
        Kind::Mixed,
        Kind::Tower,
        Kind::Wide,
        Kind::Idle,
    ];

    pub fn at(self) -> usize {
        self as usize
    }
}

impl core::fmt::Display for Kind {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Kind::Decode => "decode",
            Kind::Prefill => "prefill",
            Kind::Mixed => "mixed",
            Kind::Tower => "tower",
            Kind::Wide => "wide",
            Kind::Idle => "idle",
        })
    }
}

/// Restricts a partial re-arm to one bucket, or to the single decode timing
/// target at that bucket during `routes_by_body` candidate comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ArmFilter {
    Bucket(u32),
    TimingTarget(u32),
}

impl Shell {
    /// Forgets the recorded bodies and arms the lattice again within the
    /// same load, allowed what its last arming took: the pool is backed by
    /// now and those bodies' memory is what the forgetting frees, whatever
    /// the record said. Capped by that figure.
    pub(super) fn rearm_bodies(&mut self) -> Result<()> {
        self.cache.forget_bodies();
        self.bodies_mem = self
            .bodies_mem
            .max(usize::try_from(self.bodies_took).unwrap_or(usize::MAX));
        // A measured allowance, as a record's is: the estimates a load that
        // knows nothing prices by are not consulted (on a flat range backed
        // whole they read no spare at all).
        self.rearming = true;
        let armed = self.arm_bodies();
        self.rearming = false;
        armed
    }

    /// Bucket `bucket`'s bodies forgotten and armed again, the other
    /// buckets' kept: a re-arm allowed what the load's own arming took.
    pub(super) fn rearm_bucket(&mut self, bucket: u32) -> Result<()> {
        self.cache.forget_bodies_at(bucket);
        self.arm_only = Some(ArmFilter::Bucket(bucket));
        self.rearming = true;
        let armed = self.arm_bodies();
        self.rearming = false;
        self.arm_only = None;
        armed
    }

    /// Re-arms only the single decode timing target at `bucket` during
    /// `routes_by_body` candidate comparison so discarded candidates never
    /// re-arm every `Tower`/`Prefill`/`Mixed`/`Wide`/`~rsx` body at `bucket`.
    /// `routes_by_body` re-arms every timed bucket whole once under the
    /// winning routes, and `routes_measured` then runs
    /// [`Shell::resolve_stated_arms_only`].
    pub(super) fn rearm_timing_bucket(&mut self, bucket: u32) -> Result<()> {
        self.cache.forget_bodies_at(bucket);
        self.arm_only = Some(ArmFilter::TimingTarget(bucket));
        self.rearming = true;
        let armed = self.arm_bodies();
        self.rearming = false;
        self.arm_only = None;
        armed
    }

    pub(super) fn arm_bodies(&mut self) -> Result<()> {
        // A beam group's folds launch ahead of a fire's body, eagerly, and
        // no arming fire carries one: their kernels are made here. The
        // extended recurrent row channel kernels (`rs_ext_csr`/`gather`/`land`)
        // preload here too so arming warm walks can skip copying synthetic
        // rows while every other kernel still resolves ahead of capture.
        if self.buffers.is_some() {
            crate::kernels_cuda::runtime::channel::load_rs_ext_kernels()
                .map_err(|error| Fault::from(crate::error::kernel(error)))?;
            for fold in crate::dispatch::ssm::group_folds(&self.trace) {
                fold.load()
                    .map_err(|error| Fault::from(crate::error::kernel(error)))?;
            }
        }
        self.arm_lattice(false)
    }

    /// Arms the lattice, an expert-parallel rank with its collectives
    /// fenced (`EpRank::fence`): every rank fires the same synthetic steps,
    /// and whatever they first use (a module, a tune, a pinned slot, a
    /// graph) is made with no collective of the group spinning on the
    /// device, so none of it waits on a peer that waits on it. What the
    /// steps warm is warm for the fires that serve after, unfenced.
    fn arm_lattice(&mut self, verify: bool) -> Result<()> {
        if let Some(ep) = self.ep.as_ref() {
            ep.fenced(true);
        }
        let armed = self.arm_lattice_fenced(verify);
        if let Some(ep) = self.ep.as_ref() {
            ep.fenced(false);
            // Sealed however arming went (nothing to arm, nothing armed):
            // past arming the group's ranks fire different steps at once,
            // and a capture's instantiation takes the context beside a
            // peer's spinning collective. What is not armed walks eagerly.
            if !verify {
                self.cache.seal_bodies();
            }
        }
        armed
    }

    /// The scratch slabs this load's fires take: each composition of the
    /// lattice fired once, size-only (`crate::sizing`), in arming's order.
    /// Nothing launches, copies or commits; the slabs are laid at what the
    /// walk asked before any fire runs, and none is allocated later.
    /// Where the routed experts' tables could be located, each composition
    /// is walked both ways: the pool is fitted after the walk, and a fit
    /// that does not hold the weights whole leaves its fires reading them
    /// streamed, as is a load's that seats none before it arms until the
    /// runtime holds them.
    pub(super) fn size_arming(&mut self) -> Result<Option<crate::sizing::Footprint>> {
        let both = self.pools.walk_finds_held();
        // The walk names the dynamic entries arming will ask for, compiled
        // after it one module a source (`LoadedPacks::flush_deferred`); an
        // entry the compiler declines there (a ROCm scratch spill) leaves
        // the walk to size its fallback, so it walks again.
        self.packs.begin_deferring();
        let walked = self.size_arming_walk(both);
        if self.packs.flush_deferred() && walked.is_ok() {
            return self.size_arming_walk(both);
        }
        walked
    }

    fn size_arming_walk(&mut self, both: bool) -> Result<Option<crate::sizing::Footprint>> {
        let lattice = self.lattice_targets();
        if self.voxels.is_some()
            && let Some(lattice) = &lattice
        {
            // A voxel load's slabs are laid at the rows of the fires walked
            // here: what a fire past the widest asks, no walk sized.
            tracing::info!(
                "size-only walk: {} fire(s), the widest {} rows, of a lattice whose top is {:?}; \
                 {} key(s) no synthetic fire reaches{}",
                lattice.targets.len(),
                lattice
                    .targets
                    .iter()
                    .map(|&(bucket, ..)| bucket)
                    .max()
                    .unwrap_or(0),
                lattice.top,
                lattice.unfireable.len(),
                lattice
                    .unfireable
                    .first()
                    .map_or_else(String::new, |first| format!(", e.g. {first}")),
            );
        }
        let targets = lattice.map_or_else(Vec::new, |lattice| lattice.targets);
        if targets.is_empty() && self.voxels.is_none() {
            return Ok(None);
        }
        crate::sizing::begin();
        #[cfg(not(feature = "rocm"))]
        crate::sizing::fire_rows(targets.iter().map(|&(bucket, ..)| bucket));
        let mut walked = Ok(());
        for streamed in [false, true] {
            if streamed && !both {
                break;
            }
            self.pools.walk_streamed(streamed);
            walked = self.walk_targets(&targets);
            self.pools.walk_streamed(false);
            if walked.is_err() {
                break;
            }
        }
        if walked.is_ok() {
            walked = self.size_voxels().and_then(|()| self.size_copies());
        }
        let footprint = crate::sizing::end();
        walked.map(|()| Some(footprint))
    }

    /// Each of `targets` fired once, size-only, and the stated arms
    /// resolved: [`Shell::size_arming_walk`]'s pass over the compositions.
    fn walk_targets(&mut self, targets: &[(u32, BodySynth, Treatment)]) -> Result<()> {
        let began = std::time::Instant::now();
        let mut walked = Ok(());
        // Where the load seats adapters, each composition is walked once
        // more with every lane it can adapt adapted: the lattice names the
        // plain classes, and a lane with an adapter runs kernels they do
        // not (the correction's waist, a slab a lane), which a fire must
        // find laid like any other.
        let adapts = self.adapters().slots().seats() > 0;
        'targets: for (bucket, target, treatment) in targets {
            self.arm_rs = treatment.rs;
            let (lanes, media) = target.lanes();
            let adapted: Vec<LaneRows> = lanes
                .iter()
                .map(|&(class, rows)| (self.adapted_twin(class).unwrap_or(class), rows))
                .collect();
            let walks = if adapts && adapted != lanes {
                vec![lanes, adapted]
            } else {
                vec![lanes]
            };
            // (a body holds the composition plain or adapted, never both)
            let mut launches = 0;
            for lanes in walks {
                let launched = crate::kernels_cuda::sizing::launches();
                let owned = self.synthetic_lanes_with(&lanes, &media);
                if matches!(target, BodySynth::Idle) {
                    self.at_bucket(*bucket);
                }
                // Landed as arming lands each fire: its staging slots come
                // back.
                if let Err(why) = self
                    .fire_synthetic(&owned)
                    .and_then(|()| self.device.synchronize())
                {
                    walked = Err(Fault::Unbound {
                        what: format!("the size-only walk of bucket {bucket}, {target}: {why}"),
                    });
                    break 'targets;
                }
                launches = launches.max(crate::kernels_cuda::sizing::launches() - launched);
            }
            let entry = self
                .walked_launches
                .entry((*bucket, target.to_string()))
                .or_insert(0);
            *entry = (*entry).max(launches);
        }
        // The voxel walk is a plain fire: no recurrent treatment.
        self.arm_rs = record::RsBody::Folds;
        let lattice = began.elapsed();
        if walked.is_ok() {
            walked = self.resolve_stated_arms();
        }
        tracing::info!(
            "size-only walk: {} composition(s) of the lattice in {:.1} s, the stated arms \
             resolved in {:.1} s",
            targets.len(),
            lattice.as_secs_f64(),
            began.elapsed().saturating_sub(lattice).as_secs_f64(),
        );
        walked
    }

    /// Runs [`Shell::resolve_stated_arms`] alone inside a `crate::sizing`
    /// pass (zero GPU launches), flushing any deferred Tier-1 entries and
    /// pre-warming newly discovered lazy kernels. Called after
    /// `routes_by_body` updates the active routes so every non-bucket /
    /// mixed / readout arm selected by the final routes resolves before ready.
    pub(in super::super) fn resolve_stated_arms_only(&mut self) -> Result<()> {
        self.packs.begin_deferring();
        crate::sizing::begin();
        let mut walked = self.resolve_stated_arms();
        let mut fp = crate::sizing::end();
        if self.packs.flush_deferred() && walked.is_ok() {
            crate::sizing::begin();
            walked = self.resolve_stated_arms();
            fp = crate::sizing::end();
        }
        walked?;
        #[cfg(not(feature = "rocm"))]
        if !fp.kernels.is_empty() || !fp.calls.is_empty() {
            crate::kernels_cuda::sizing::validate_footprint(&fp)?;
            crate::kernels_cuda::sizing::reserve_local(&fp, true)?;
        }
        #[cfg(feature = "rocm")]
        let _ = fp;
        Ok(())
    }

    /// How long a prompt fire of `rows` rows of `class` takes on the device:
    /// its second, the first making what it finds made.
    pub(in crate::serve) fn time_prompt(
        &mut self,
        class: usize,
        rows: u32,
    ) -> Result<std::time::Duration> {
        let lane = self.synthetic_lanes_with(&[(class, rows)], &[]);
        self.fire_synthetic(&lane)?;
        self.device.synchronize()?;
        let started = std::time::Instant::now();
        self.fire_synthetic(&lane)?;
        self.device.synchronize()?;
        Ok(started.elapsed())
    }

    /// Deterministically resolves every instantiation reachable across the
    /// load's stated `(lanes, rung)` space and built-in fallback arms under
    /// `crate::sizing` (no GPU launches, no hardcoded kernel lists).
    ///
    /// Why a single pass here instead of relying on `lattice_targets` alone:
    /// 1. `lattice_targets` walks only bucket-aligned decode lane counts and
    ///    single-decode-lane mixed steps, missing non-bucket small-batch row
    ///    counts (`m = 3, 5, 6, 7` in eager fires or multi-lane mixed windows)
    ///    and short-prefill tiles (`cta_tile_q = 16`).
    /// 2. Tier-1 `.poem` packs intercept normal sizing walks, leaving built-in
    ///    fallback arms (`attn`, `merge`, `skinny`/`linear`, `elemwise`, `ssm`,
    ///    `moe`) unwalked until a serving/capture decline or runtime grid-size
    ///    flip (`enable_cuda_graph` true vs false) reaches them.
    fn resolve_stated_arms(&mut self) -> Result<()> {
        let ceiling = self.lane_ceiling();
        if ceiling == 0 {
            return Ok(());
        }
        let seats = self.held.len() as u32;
        let max_lanes = self.fire_lanes().min(seats).min(ceiling);
        if max_lanes == 0 {
            return Ok(());
        }
        let context = if self.page_tables == 0 {
            self.budget.max_tokens
        } else {
            self.pools.paging().context()
        };
        let top_bucket = self
            .budget
            .buckets
            .last()
            .copied()
            .unwrap_or(self.budget.max_tokens);
        let max_rows = self.budget.max_tokens.min(context).min(top_bucket);
        if max_rows == 0 {
            return Ok(());
        }

        let classes = self.compiled.classes.classes.len();
        let textual = |class: usize| !self.media.contains(class);
        let plain_class = |class: usize| {
            textual(class)
                && self.tiers.plain.contains(class)
                && self.landing[class].iter().any(poem_ir::Request::plain)
        };
        let decoders: Vec<usize> = self
            .decoding
            .iter()
            .filter(|&class| plain_class(class))
            .collect();
        let prefillers: Vec<usize> = (0..classes)
            .filter(|&class| !self.decoding.contains(class) && plain_class(class))
            .collect();
        let drafters: Vec<usize> = (0..classes)
            .filter(|&class| {
                textual(class)
                    && self.tiers.plain.contains(class)
                    && !self.landing[class].iter().any(poem_ir::Request::plain)
                    && self.landing[class]
                        .iter()
                        .any(engine::load::armed::drafts_only)
            })
            .collect();
        // Every other class a request lands (a reading a switch names, a
        // speech model's depth or codec; one that hears a clip): its ops run
        // on its own rows, at any count of them. One that sees a picture
        // fires with one, as the tower's targets do.
        let others: Vec<usize> = (0..classes)
            .filter(|class| {
                textual(*class)
                    && !self.landing[*class].is_empty()
                    && ![&decoders, &prefillers, &drafters]
                        .iter()
                        .any(|of| of.contains(class))
            })
            .collect();
        if [&decoders, &prefillers, &drafters, &others]
            .iter()
            .all(|of| of.is_empty())
        {
            return Ok(());
        }

        let dry_walk = |shell: &mut Self,
                        lanes: &[LaneRows],
                        eager: bool,
                        bypass_packs: bool|
         -> Result<()> {
            shell.size_force_eager = eager;
            shell.size_bypass_packs = bypass_packs;
            let owned = shell.synthetic_lanes_with(lanes, &[]);
            let res = shell
                .fire_synthetic(&owned)
                .and_then(|()| shell.device.synchronize());
            shell.size_force_eager = false;
            shell.size_bypass_packs = false;
            match res {
                Ok(()) => Ok(()),
                Err(why) if bypass_packs => {
                    // Some traces contain `.poem`-only ops with no built-in
                    // fallback (e.g. `attn.dense` on CUDA): skip cleanly
                    // rather than failing the load.
                    tracing::debug!(
                        "built-in arm resolution dry-walk skipped ({lanes:?}, eager={eager}): {why}"
                    );
                    Ok(())
                }
                Err(why) => Err(Fault::Unbound {
                    what: format!(
                        "the stated-arm size-only walk ({lanes:?}, eager={eager}): {why}"
                    ),
                }),
            }
        };

        let decode_top = self
            .bucket_for(ceiling)
            .unwrap_or(ceiling)
            .min(max_lanes)
            .min(max_rows);
        let params = ResolveParams::from_tuning(
            &self.device.ctx().tuning(),
            max_lanes,
            max_rows,
            decode_top,
            &self.budget.buckets,
        );
        let plan = stated_resolve_specs(&params);
        let decode_small_cap = plan.decode_small_cap;
        let mixed_decode_cap = plan.mixed_decode_cap;

        // Walk both primary (`.poem` enabled) and built-in fallback
        // (`size_bypass_packs = true`) arms for every exact-row decode count,
        // prefill count, and mixed per-side split derived by
        // `stated_resolve_specs`. In a mixed fire, non-whole single-class
        // regions cut to their unpadded `window.rows` even in bodied fires,
        // and readout projections run on `fresh + continuing` rows, so walking
        // every per-side small row count resolves every side-specific kernel
        // (e.g. `skinny_bf16<m>`, `skinnyt_bf16<m>`, `rows_skeleton<m>`,
        // `hipblasLt::Plan`, paged decode/attn, merge, ssm) deterministically
        // at load with zero hardcoded lists.
        let walk_pass = |shell: &mut Self, rs: record::RsBody, full: bool| -> Result<()> {
            shell.arm_rs = rs;
            // 1. Pure decode: unpadded eager primary + capturable & eager built-ins.
            if full {
                for &class in &decoders {
                    for &lanes in &plan.primary_decode_lanes {
                        let spec = vec![(class, 1u32); lanes as usize];
                        dry_walk(shell, &spec, true, false)?;
                    }
                    for &lanes in &plan.builtin_decode_lanes {
                        let spec = vec![(class, 1u32); lanes as usize];
                        dry_walk(shell, &spec, false, true)?;
                        dry_walk(shell, &spec, true, true)?;
                    }
                }
            } else {
                let mut short_decode: Vec<u32> = [1u32, 2.min(decode_small_cap)]
                    .into_iter()
                    .filter(|&l| l >= 1 && l <= decode_small_cap)
                    .collect();
                short_decode.sort_unstable();
                short_decode.dedup();
                for &class in &decoders {
                    for &lanes in &short_decode {
                        let spec = vec![(class, 1u32); lanes as usize];
                        dry_walk(shell, &spec, true, false)?;
                        dry_walk(shell, &spec, false, true)?;
                        dry_walk(shell, &spec, true, true)?;
                    }
                }
            }
            // 1b. The classes no pairing below names, a row a lane where they
            //     decode, else a lane. (One no such fire holds, its clips past
            //     the seat's, is one no request makes either.)
            if full {
                for &class in &others {
                    for &rows in &plan.primary_decode_lanes {
                        let spec = match shell.decoding.contains(class) {
                            true => vec![(class, 1u32); rows as usize],
                            false => vec![(class, rows)],
                        };
                        for bypass in [false, true] {
                            if let Err(why) = dry_walk(shell, &spec, true, bypass) {
                                tracing::debug!("class {class} at {rows} row(s): {why}");
                            }
                        }
                    }
                }
            }
            // 1c. Each of them alone at the widest bucket, and at the widest
            //     the side streams run. The lattice keeps one composition a
            //     bucket for every switched class, all of them at once, so
            //     none is walked there at more than its share of the rows;
            //     alone it takes the whole bucket, on its region's own stream.
            if full {
                let until = shell.compiled.streams.forked_until;
                let sided = |bucket: &u32| until == 0 || *bucket <= until;
                let buckets = shell.budget.buckets.iter().copied();
                let widest = [
                    buckets.clone().filter(sided).max(),
                    buckets.max(),
                    Some(max_rows),
                ];
                let widest: std::collections::BTreeSet<u32> = widest
                    .into_iter()
                    .flatten()
                    .filter(|&b| b <= max_rows)
                    .collect();
                for &class in &others {
                    for &rows in &widest {
                        let spec = match shell.decoding.contains(class) {
                            true => vec![(class, 1u32); rows.min(max_lanes) as usize],
                            false => vec![(class, rows)],
                        };
                        if let Err(why) = dry_walk(shell, &spec, false, false) {
                            tracing::debug!("class {class} alone at {rows} row(s): {why}");
                        }
                    }
                }
            }
            // 2. Pure prefill: small exact-m rows + bucket rungs.
            if full {
                for &class in &prefillers {
                    for &rows in &plan.prefill_lens {
                        dry_walk(shell, &[(class, rows)], true, false)?;
                        dry_walk(shell, &[(class, rows)], false, true)?;
                        dry_walk(shell, &[(class, rows)], true, true)?;
                    }
                }
            } else {
                let mut short_prefill: Vec<u32> = [1u32, 64.min(max_rows), max_rows]
                    .into_iter()
                    .filter(|&r| r >= 1 && r <= max_rows)
                    .collect();
                short_prefill.sort_unstable();
                short_prefill.dedup();
                for &class in &prefillers {
                    for &rows in &short_prefill {
                        dry_walk(shell, &[(class, rows)], false, true)?;
                        dry_walk(shell, &[(class, rows)], true, true)?;
                    }
                }
            }
            // 2b. Drafting verify classes (e.g. MTP `fact.drafts`): walk
            //     multi-row verify windows with verify readouts so both primary
            //     (`pie_fa2_prefill_paged<cta_tile_q=16>`) and built-in fallback
            //     arms are compiled at load ahead of `serving_from_here()`.
            if !drafters.is_empty() {
                let draft_max = shell.budget.readouts_per_lane.clamp(2, 16).min(max_rows);
                let mut draft_lens: Vec<u32> = if full {
                    (2..=draft_max).collect()
                } else {
                    vec![2.min(draft_max), draft_max]
                };
                for &b in &shell.budget.buckets {
                    if b >= 2 && b <= draft_max {
                        draft_lens.push(b);
                    }
                }
                draft_lens.sort_unstable();
                draft_lens.dedup();
                for &class in &drafters {
                    for &rows in &draft_lens {
                        dry_walk(shell, &[(class, rows)], false, false)?;
                        dry_walk(shell, &[(class, rows)], true, false)?;
                        dry_walk(shell, &[(class, rows)], false, true)?;
                        dry_walk(shell, &[(class, rows)], true, true)?;
                    }
                }
            }
            // 3. Mixed fires: sweep EVERY decode-side row count (1..=mixed_decode_cap)
            //    and EVERY prefill-side row count (1..=mixed_prefill_cap) across
            //    each stated `(decode, prefill)` class pair, in both primary and
            //    built-in modes and both capturable & eager modes.
            if max_lanes >= 2 && max_rows >= 2 {
                let d_list: Vec<u32> = if full {
                    plan.mixed_decode_sweep.iter().map(|&(d, _)| d).collect()
                } else {
                    let mut v = vec![1u32];
                    let four = 4u32.min(mixed_decode_cap);
                    if four > 1 {
                        v.push(four);
                    }
                    v
                };
                for &decode in &decoders {
                    for &prefill in &prefillers {
                        // 3a. Decode-side sweep: d_lanes decode lanes beside prefill rung.
                        if full {
                            for (d_lanes, p_targets) in &plan.mixed_decode_sweep {
                                for &p_rows in p_targets {
                                    let mut spec = vec![(decode, 1u32); *d_lanes as usize];
                                    spec.push((prefill, p_rows));
                                    dry_walk(shell, &spec, false, false)?;
                                    dry_walk(shell, &spec, true, false)?;
                                    dry_walk(shell, &spec, false, true)?;
                                    dry_walk(shell, &spec, true, true)?;
                                }
                            }
                        } else {
                            for &d_lanes in &d_list {
                                let room = max_rows - d_lanes;
                                let p_med = 64u32.min(room).max(1);
                                let mut spec = vec![(decode, 1u32); d_lanes as usize];
                                spec.push((prefill, p_med));
                                dry_walk(shell, &spec, false, false)?;
                                dry_walk(shell, &spec, true, false)?;
                                dry_walk(shell, &spec, false, true)?;
                                dry_walk(shell, &spec, true, true)?;
                            }
                        }
                        if full {
                            // 3b. Multi-lane prefill partners (`fresh >= 2`, e.g. 2, 3, or 4
                            //     prefill lanes beside representative decode lane counts)
                            //     at medium and top-bucket prefill lengths.
                            for (p_lanes, d_want, each_lens) in &plan.mixed_multi_prefill {
                                for &p_each in each_lens {
                                    let mut multi = vec![(decode, 1u32); *d_want as usize];
                                    for _ in 0..*p_lanes {
                                        multi.push((prefill, p_each));
                                    }
                                    dry_walk(shell, &multi, false, false)?;
                                    dry_walk(shell, &multi, true, false)?;
                                    dry_walk(shell, &multi, false, true)?;
                                    dry_walk(shell, &multi, true, true)?;
                                }
                            }
                            // 3c. Prefill-side sweep: 1 decode lane beside p_rows prefill.
                            for &p_rows in &plan.mixed_prefill_sweep {
                                let spec = vec![(decode, 1u32), (prefill, p_rows)];
                                dry_walk(shell, &spec, false, false)?;
                                dry_walk(shell, &spec, true, false)?;
                                dry_walk(shell, &spec, false, true)?;
                                dry_walk(shell, &spec, true, true)?;
                            }
                        }
                    }
                }
            }
            Ok(())
        };

        walk_pass(self, record::RsBody::Folds, true)?;
        if let Some(buffers) = self.buffers.as_ref() {
            let splits = buffers.split_room() != 0;
            walk_pass(self, record::RsBody::Buffers, false)?;
            if splits {
                walk_pass(self, record::RsBody::Splits, false)?;
            }
            if !prefillers.is_empty() || !drafters.is_empty() {
                walk_pass(self, record::RsBody::ReplaysShort, false)?;
                walk_pass(self, record::RsBody::Replays, false)?;
            }
        }

        self.arm_rs = record::RsBody::Folds;
        self.size_force_eager = false;
        self.size_bypass_packs = false;
        Ok(())
    }

    /// The size-only walk of a voxel fire at the ladder's top: the lattice
    /// names token compositions alone, and a fire over voxels runs kernels
    /// none of them does (a conv decoder's group norm). Each class is walked
    /// at the most voxel rows whose widest value the seat holds, in the
    /// seat's every clip, a row wide: the most rows and the most clips a
    /// fire states, at the boxes that pad most.
    fn size_voxels(&mut self) -> Result<()> {
        if self.voxels.is_none() {
            return Ok(());
        }
        for class in 0..self.landing.len() {
            if self.landing[class].is_empty() {
                continue;
            }
            // Each class feeds every voxel input it reads, each at its own
            // width and element.
            let inputs = self.voxel_inputs_of(class);
            let Some((patches, clips)) = self.seat_patches(class) else {
                continue;
            };
            let Some((boxes, rows)) = self.clips_of(class, patches, clips) else {
                // The most the seat lays too small for a conv reflecting its
                // pads to mirror: no fire of the class is one it serves.
                if let Some(why) = self
                    .unmirrored(class, patches, clips)
                    .filter(|_| !inputs.is_empty())
                {
                    return Err(Fault::Unbound {
                        what: format!(
                            "class {class}: the largest clips its seat lays, {patches} \
                             patch(es) in at most {clips} clip(s): {why}"
                        ),
                    });
                }
                continue;
            };
            let payloads: Vec<Vec<u8>> = (inputs.iter())
                .map(|input| vec![0u8; (u64::from(rows) * input.row_bytes()) as usize])
                .collect();
            let owned = self.synthetic_lanes_with(&[(class, 1)], &[]);
            let seated = Self::seated(&owned);
            let mut shot: Vec<crate::voxels::Clips<'_>> = (inputs.iter())
                .zip(&payloads)
                .map(|(input, payload)| crate::voxels::Clips {
                    lane: 0,
                    clips: &boxes,
                    payload,
                    input: input.id,
                })
                .collect();
            // One that makes its voxel rows of its tokens feeds none, and
            // states the clips they lie in all the same. (Its walk refused
            // leaves its fires to say why: the load went unwalked for it.)
            if shot.is_empty() {
                shot.push(crate::voxels::Clips {
                    lane: 0,
                    clips: &boxes,
                    payload: &[],
                    input: 0,
                });
            }
            self.arming = true;
            let fired = self
                .fire_voxels(&seated, &shot)
                .and_then(|_| self.device.synchronize());
            self.arming = false;
            let refused = |why| Fault::Unbound {
                what: format!(
                    "the size-only walk of a voxel fire, class {class} over {} clip(s) of \
                     {rows} row(s): {why}",
                    boxes.len()
                ),
            };
            match fired.map_err(refused) {
                Err(why) if inputs.is_empty() => tracing::warn!("{why}"),
                walked => walked?,
            }
        }
        Ok(())
    }

    /// The room of each region a fire may copy its runs together for
    /// ([`crate::dispatch::copy::slabs`]).
    fn size_copies(&self) -> Result<()> {
        let tokens = poem_compiler::arena::FireRows::ceilings(&self.budgets).tokens;
        let ctx = self.device.ctx();
        let laid = crate::dispatch::copy::slabs(&self.trace, &self.compiled, tokens)
            .into_iter()
            .try_for_each(|(region, bytes)| {
                ctx.arm_region(region);
                let slab = crate::dispatch::copy::SLAB;
                ctx.scratch(slab, slab, usize::try_from(bytes).unwrap_or(usize::MAX))
                    .map(|_| ())
            });
        ctx.disarm_region();
        laid.map_err(Fault::from)
    }

    /// What arming the lattice starts from, in arming's order; `None`
    /// where this shell arms nothing.
    fn arm_begin(&mut self, verify: bool) -> Option<Arming> {
        // An expert-parallel rank fires the lattice whether or not it
        // records bodies: past arming its group serves every composition it
        // does not replay eagerly and unfenced, beside peers spinning in
        // their collectives, so what those walks first use (a module, a
        // tune, a pinned slot) must already have been made here, fenced.
        let group = self.ep.is_some();
        let records = self.records_bodies();
        if !records && !group {
            return None;
        }
        if !records && !verify {
            self.cache.seal_bodies();
        }

        if self.lane_ceiling() == 0 {
            return None;
        }
        if super::diag::on().arm_trace {
            for (class, requests) in self.landing.iter().enumerate() {
                eprintln!("[arm-trace] class c{class}: {requests:?}");
            }
        }
        let LatticeTargets {
            mut targets,
            unfireable,
            ..
        } = self.arming_targets()?;
        match self.arm_only {
            Some(ArmFilter::Bucket(bucket)) => {
                targets.retain(|(at, ..)| *at == bucket);
            }
            Some(ArmFilter::TimingTarget(bucket)) => {
                let picked = timing::timing_target(
                    targets
                        .iter()
                        .enumerate()
                        .map(|(idx, (at, target, _))| (*at, target, idx)),
                    bucket,
                )
                .map(|(_, idx)| idx);
                if let Some(idx) = picked {
                    let chosen = targets.swap_remove(idx);
                    targets.clear();
                    targets.push(chosen);
                } else {
                    targets.retain(|(at, ..)| *at == bucket);
                }
            }
            None => {}
        }
        let ballot = Ballot::open(&self.device);
        // By rows, every kind's fewest first (`lattice_targets`): the
        // allowance running out leaves the largest rungs, stated eager.
        Some(Arming {
            planned: targets.clone(),
            targets: targets.into(),
            unfireable,
            verify,
            group,
            alone: !group && !ballot.grouped,
            records,
            dropped: std::collections::BTreeSet::new(),
            weighed: [(0usize, 0usize); Kind::COUNT],
            armed: 0,
            wanted: 0,
            tally: [(0usize, 0usize); Kind::COUNT],
            refused: None,
            never: 0,
            warmed_only: 0,
            never_from: 0,
            belted: false,
            starved: None,
            priced: None,
            held: Vec::new(),
            given_back: Vec::new(),
            peer_stopped: false,
            unit_margin: self.pools.arming_margin_bytes(),
            from_record: unpriced(self.bodies_from_record, self.arming_at_load, self.rearming),
            capped: !(self.bodies_from_record && self.arming_at_load),
            belt: self.bodies_belt(),
            took: Some(0),
            fired: std::collections::HashMap::new(),
            began: std::time::Instant::now(),
            profiled: self.budget.buckets.len(),
            ballot,
        })
    }

    /// Selects before anything captures: a composition's fire backs the
    /// activation span to its rung's carve (its synthetic lanes' pages lie in
    /// the state pool's chunks, backed whole before arming), so priced by
    /// that growth from the load's own rungs, the compositions whose growth
    /// the pool's spare holds are the ones captured, in base order, and the
    /// rest are stated eager untouched. The rung grows with the bucket the
    /// user's rule ranks by, so what is selected is its best-ranked prefix,
    /// and one left out is never warmed, so it never backs a span the
    /// better-ranked ones then find no room beside. Where the spare holds
    /// every carve (or the allowance is a measurement), all are selected and
    /// base order is unchanged; the bodies themselves are weighed as they
    /// capture ([`Shell::arm_target`]).
    fn select_within_headroom(&mut self, st: &mut Arming) {
        if st.verify || !st.alone || st.from_record {
            return;
        }
        let mut spare = self
            .pools
            .spare_bytes_for_bodies(self.bodies_mem as u64)
            .unwrap_or(u64::MAX);
        let committed = self.arena.bytes();
        let forked = self.compiled.arena_forked.as_ref();
        let targets: Vec<(u32, BodySynth, Treatment)> = st.targets.drain(..).collect();
        let growth = |target: &BodySynth| {
            let (lanes, _) = target.lanes();
            let tokens: u64 = lanes.iter().map(|(_, rows)| u64::from(*rows)).sum();
            self.arena
                .carve_of(forked, tokens, lanes.len() as u64)
                .saturating_sub(committed)
        };
        // By the user's rule, best first: each priced by what it backs past
        // the compositions already selected.
        let mut order: Vec<usize> = (0..targets.len()).collect();
        order.sort_by_key(|&at| self.rule_rank(targets[at].0, &targets[at].1, targets[at].2));
        let mut selected = vec![false; targets.len()];
        let mut backed = 0u64;
        for at in order {
            let carve = growth(&targets[at].1);
            let grows = carve.saturating_sub(backed);
            if grows <= spare {
                selected[at] = true;
                spare -= grows;
                backed = backed.max(carve);
            }
        }
        let total = targets.len();
        let mut kept = 0usize;
        for (at, target) in targets.into_iter().enumerate() {
            if selected[at] {
                kept += 1;
                st.targets.push_back(target);
            } else {
                st.given_back.push(target);
            }
        }
        if kept < total {
            tracing::info!(
                "arming selects {kept} of {total} compositions by the user's rule: \
                 the rest would back more of the activation span than the pool's spare holds"
            );
        }
    }

    /// The group's ranks arm one list of compositions, or the load is refused
    /// by name: ranks that fire different lists wait on each other's
    /// collectives.
    fn agree_targets(&self, st: &Arming) -> Result<()> {
        let Some(quiet) = self.device.quiet() else {
            return Ok(());
        };
        let mut text = String::new();
        for (bucket, target, treatment) in &st.targets {
            use std::fmt::Write as _;
            let _ = write!(text, "{bucket} {target} {treatment:?};");
        }
        let mut hash = 0x811c_9dc5u32;
        for byte in text.bytes() {
            hash = (hash ^ u32::from(byte)).wrapping_mul(0x0100_0193);
        }
        let least = quiet.least(hash)?;
        let most = !quiet.least(!hash)?;
        if least != most {
            return Err(Fault::program(
                "arming",
                format!(
                    "this rank arms {} compositions (list {hash:08x}) and a peer rank of its \
                     group another list: ranks that fire different steps wait on each other",
                    st.targets.len()
                ),
            ));
        }
        Ok(())
    }

    fn arm_lattice_fenced(&mut self, verify: bool) -> Result<()> {
        let Some(mut st) = self.arm_begin(verify) else {
            return Ok(());
        };
        self.select_within_headroom(&mut st);
        self.agree_targets(&st)?;
        let (began, steps, mut said) = (std::time::Instant::now(), st.targets.len(), false);
        while let Some((bucket, target, treatment)) = st.targets.pop_front() {
            if !said && began.elapsed().as_secs() >= 5 {
                said = true;
                tracing::info!(
                    target: engine::starting::TARGET,
                    "recording the model's steps on the device, as every start does: {} of {steps} \
                     after 5 s",
                    steps - st.targets.len() - 1
                );
            }
            // A decode body of a one-row lane a row is what times a product
            // at its rows (`timing::timing_target`): the banks its capture
            // picks are the ones it can time.
            let timing = matches!(target, BodySynth::Decode { lanes, .. } if lanes == bucket);
            let routes = timing
                .then(|| self.device.ctx().routes().cloned())
                .flatten();
            if let Some(routes) = &routes {
                routes.meet();
            }
            let armed = self.arm_target(&mut st, bucket, target, treatment);
            if let Some(routes) = routes {
                let met = routes.met();
                self.timing_held.entry(bucket).or_default().extend(met);
            }
            armed?;
        }
        // The compositions given back for the allowance, stated eager by
        // name: each key learned where its fire is prepared, nothing fired.
        if !st.given_back.is_empty() {
            self.cache.seal_bodies();
            for (bucket, target, treatment) in std::mem::take(&mut st.given_back) {
                if st.never == 0 {
                    st.never_from = bucket;
                }
                st.never += 1;
                self.arm_rs = treatment.rs;
                if matches!(target, BodySynth::Idle) {
                    self.at_bucket(bucket);
                }
                let (lanes, media) = target.lanes();
                let owned = self.synthetic_lanes_with(&lanes, &media);
                if let Err(why) = self.state_synthetic(&owned) {
                    st.refused = Some(format!("bucket {bucket}, {target}: {why}"));
                }
            }
        }
        self.arm_end(st)
    }

    /// Where the user's rule ranks a composition for the bodies' allowance,
    /// the least kept first: by the stated step it records, in the set's
    /// order (by rung across every kind, the smallest first, so what goes
    /// eager is always the tail of the set); within one, by rows; within one
    /// row count a composition of plain lanes before one of adapted lanes; of
    /// either, one that gathers switched classes last (it launches what each
    /// of them alone does, and they mostly fire alone); of the rest, the one
    /// that launches more kernels first (more launches, more an eager fire of
    /// it costs), as the size-only walk counted them (`walked_launches`), else
    /// by its classes; then by kind.
    fn rule_rank(&self, bucket: u32, target: &BodySynth, treatment: Treatment) -> Rank {
        let classes = classes_of(target);
        let kind = match target.kind() {
            Kind::Decode => 0u8,
            Kind::Mixed => 1,
            Kind::Prefill => 2,
            Kind::Wide => 3,
            Kind::Tower => 4,
            Kind::Idle => 5,
        };
        let adapted = (classes.iter())
            .filter_map(|&class| self.landing.get(class)?.first())
            .any(poem_ir::Request::has_adapter);
        let gathers = target.kind() == Kind::Wide
            && classes
                .iter()
                .any(|&class| !self.tiers.plain.contains(class));
        (
            treatment.shape,
            bucket,
            adapted,
            gathers,
            core::cmp::Reverse(
                self.walked_launches
                    .get(&(bucket, target.to_string()))
                    .copied(),
            ),
            core::cmp::Reverse(classes.len()),
            kind,
        )
    }

    /// What the device shows free, and what of it no body may take: the
    /// driver's floor and what the widest fire's rows still take beside
    /// weights held whole.
    fn shown_and_kept(&self) -> Result<(u64, u64)> {
        let kept = crate::device::elastic::safety_floor_bytes()
            .saturating_add(self.pools.fire_unbacked_bytes()?);
        Ok((crate::device::free_bytes().unwrap_or(u64::MAX), kept))
    }

    /// What the capture of `target` at `bucket` is priced at ([`next_body`]):
    /// by its own launches as the size-only walk counted them, or by the most
    /// of any where it counted none.
    fn next_price(&self, st: &Arming, bucket: u32, target: &BodySynth) -> u64 {
        let launches = (self.walked_launches)
            .get(&(bucket, target.to_string()))
            .or_else(|| self.walked_launches.values().max())
            .copied()
            .unwrap_or(0);
        let stated = record::weighed_at(launches);
        next_body(st.held.iter().map(|held| held.weight), stated)
    }

    /// Whether the card has room to capture `target` at `bucket`, at
    /// [`next_body`]'s price. A body lies outside the pool, in what the device shows free,
    /// past the driver's floor (what it allocates after arming, a guest
    /// program's modules, comes out of it) and what the widest fire's rows
    /// still take beside weights held whole; and within the load's ceiling,
    /// past what the pool was fitted to and a map unit more: what a walk loads
    /// before its capture is priced by nothing. An allowance from a record is a
    /// measurement, and is not priced.
    fn seats_capture(&self, st: &mut Arming, bucket: u32, target: &BodySynth) -> Result<bool> {
        let (shown, kept) = self.shown_and_kept()?;
        let price = self.next_price(st, bucket, target);
        let spare = self.pools.spare_past_pool()?;
        let unit = self.pools.map_unit_bytes();
        let seats = st.from_record
            || seats_body(shown, kept, price) && seats_body(spare, unit, price.max(1));
        if !seats && st.priced.is_none() {
            let left = (shown.saturating_sub(kept)).min(spare.saturating_sub(unit));
            st.priced = Some((price, left));
        }
        Ok(seats)
    }

    /// The least room arming is left ([`crate::store::Pools::floor_bodies`]):
    /// the smallest body of each kind the lattice names, of plain lanes and
    /// of adapted ones apart, and of each class it fires alone, priced by the
    /// launches the size-only walk counted of it.
    pub(super) fn bodies_floor(&self) -> u64 {
        let Some(LatticeTargets { targets, .. }) = self.arming_targets() else {
            return 0;
        };
        let mut least =
            std::collections::HashMap::<(usize, bool, Option<usize>), (u32, u64)>::new();
        for (bucket, target, treatment) in &targets {
            let launches = (self
                .walked_launches
                .get(&(*bucket, target.to_string()))
                .copied())
            .unwrap_or(self.trace.nodes.len() as u64);
            let rank = self.rule_rank(*bucket, target, *treatment);
            let alone = match classes_of(target)[..] {
                [class] => Some(class),
                _ => None,
            };
            let at = least
                .entry((target.kind() as usize, rank.2, alone))
                .or_insert((*bucket, launches));
            *at = (*at).min((*bucket, launches));
        }
        record::weighed_at(least.values().map(|&(_, launches)| launches).sum())
    }

    /// The most room arming's bodies take ([`crate::store::Pools::price_bodies`]):
    /// every composition the lattice names, the heaviest where they are more
    /// than arming holds, by the launches the size-only walk counted, and what
    /// [`Shell::seats_capture`] leaves beside the last.
    pub(super) fn bodies_most(&self) -> u64 {
        let targets = (self.arming_targets()).map_or_else(Vec::new, |lattice| lattice.targets);
        let widest = self.walked_launches.values().copied().max();
        let mut launches: Vec<u64> = (targets.iter())
            .map(|(bucket, target, _)| {
                (self
                    .walked_launches
                    .get(&(*bucket, target.to_string()))
                    .copied())
                .or(widest)
                .unwrap_or(self.trace.nodes.len() as u64)
            })
            .collect();
        launches.sort_unstable_by(|a, b| b.cmp(a));
        launches.truncate(self.bodies_belt());
        record::weighed_at(launches.iter().sum())
            .max(self.bodies_floor())
            .saturating_add(2 * self.pools.map_unit_bytes())
    }

    /// The most bodies arming holds ([`Arming::belt`]).
    fn bodies_belt(&self) -> usize {
        #[cfg(feature = "test-pins")]
        if let Some(belt) = self.bodies_belt {
            return belt;
        }
        record::MAX_BODIES
    }

    fn arm_target(
        &mut self,
        st: &mut Arming,
        bucket: u32,
        target: BodySynth,
        treatment: Treatment,
    ) -> Result<()> {
        let weighed_before = self.cache.body_stats().census;
        if st.dropped.contains(&bucket) {
            return Ok(());
        }
        // Classes one attention group joins walk eagerly by statement, and an
        // arming fire no body carries launches nothing: prepared at each
        // bucket, one of a picture's widest took seconds to make nothing. The
        // size-only walk has laid its slabs and made its kernels.
        let present = classes_of(&target).into_iter().map(|class| class as u32);
        if st.alone && super::prepare::is_stated_eager_group(present, &self.grouped) {
            return Ok(());
        }
        self.arm_rs = treatment.rs;
        // Behind a wider fire of its classes a target captures cold: that
        // fire made what its own warm fire would. One with none behind it
        // walks first: a capture cannot be abandoned, only ended with what it
        // holds, and one with no wider fire of its classes before it died
        // there in the driver (Wan2 1.3B under 20 GiB: why is not known).
        self.arm_cold = target.kind() != Kind::Decode
            && !st.verify
            && st.walked_wider(bucket, &target, treatment);
        // A single rank whose allowance is spent gives back the held capture
        // the user's rule ranks worst while that ranks below this one; where
        // none does, this composition is the one left eager (stated after
        // the loop) and arming goes on: a composition later in capture order
        // may rank above what is held.
        if !st.verify && st.alone {
            let rank = self.rule_rank(bucket, &target, treatment);
            loop {
                // The room a capture has is the allowance net of what is
                // held: a body given back frees its bytes for the next one.
                // The pool's spare under its ceiling does not rise when one
                // is given back (the driver keeps what it backed), so judged
                // by it every better-ranked capture gave back every worse one
                // and still found none, and even a one-lane decode walked
                // eager at a tight budget.
                let spent = self.cache.body_stats();
                // Where the card has no room for a body this one is left
                // eager and none is given back for it: the driver reuses
                // little of what a body frees, so the next capture would
                // come out of the floor all the same.
                if !self.seats_capture(st, bucket, &target)? {
                    st.given_back.push((bucket, target, treatment));
                    return Ok(());
                }
                let short = st.capped && allowance_spent(spent.census.bytes, self.bodies_mem);
                if !short || spent.census.bodies >= st.belt {
                    break;
                }
                let worst = st
                    .held
                    .iter()
                    .enumerate()
                    .filter(|(_, held)| held.rank > rank)
                    .max_by(|(_, a), (_, b)| a.rank.cmp(&b.rank))
                    .map(|(index, _)| index);
                let Some(worst) = worst else {
                    st.given_back.push((bucket, target, treatment));
                    return Ok(());
                };
                let given = st.held.remove(worst);
                self.cache.forget_body(&given.key);
                st.took = st.took.map(|took| took.saturating_sub(given.weight));
                st.armed -= 1;
                st.tally[given.at].0 -= 1;
                st.weighed[given.at].0 =
                    st.weighed[given.at].0.saturating_sub(given.weight as usize);
                st.weighed[given.at].1 = st.weighed[given.at].1.saturating_sub(1);
                st.given_back
                    .push((given.bucket, given.target, given.treatment));
            }
        }
        let spent = self.cache.body_stats();
        let room = (self.bodies_mem as u64).saturating_sub(spent.census.bytes as u64);
        let spare = self.pools.spare_bytes_for_bodies(room).unwrap_or(u64::MAX);
        let price = self.next_price(st, bucket, &target);
        // A map unit's margin never past a quarter of the allowance: an
        // allowance the fit held under the margin would otherwise stop
        // arming before its first body.
        let margin = price.max(st.unit_margin.min(self.bodies_mem as u64 / 4));
        // Estimated where nothing is known; a record's allowance is a
        // measurement, and the headroom estimate is not consulted.
        let headroom = !st.from_record && spare < margin;
        // A single rank gave back what it could above: only the bodies'
        // count stops it here. An expert-parallel group stops every rank's
        // captures where one runs out (the allowance or the headroom).
        let single = st.alone;
        let mine = !st.verify
            && (spent.census.bodies >= st.belt
                || (!single
                    && ((st.capped && allowance_spent(spent.census.bytes, self.bodies_mem))
                        || headroom)));
        let stop = match self.ep.as_ref() {
            // The group's ranks fire one sequence of steps: the allowance
            // one rank runs out of stops every rank's captures.
            Some(ep) => !st.verify && ep.wire().quiet.any(mine)?,
            None => !st.verify && st.ballot.any(&self.device, mine),
        };
        if stop {
            if st.never == 0 {
                st.never_from = bucket;
                st.belted = spent.census.bodies >= st.belt;
                if headroom && !st.belted && spent.census.bytes < self.bodies_mem {
                    st.starved = Some(spare);
                }
                st.peer_stopped = !mine;
            }
            st.never += 1;
            if !st.group {
                // Its key is stated eager by name at load, learned where its
                // fire is prepared and fired no further, and its fires walk
                // eagerly by that statement (`BodyTally::stated_eager`), not
                // as a body missing (`sealed_declines`).
                self.cache.seal_bodies();
                let (lanes, media) = target.lanes();
                let owned = self.synthetic_lanes_with(&lanes, &media);
                if let Err(why) = self.state_synthetic(&owned) {
                    st.refused = Some(format!("bucket {bucket}, {target}: {why}"));
                }
                return Ok(());
            }
            // An expert-parallel rank fires it anyway, sealed so nothing
            // captures: its served eager walks find what they use made.
            self.cache.seal_bodies();
            st.warmed_only += 1;
        }
        let began = std::time::Instant::now();
        let at = target.kind().at();
        let (lanes, media) = target.lanes();
        if !stop {
            st.wanted += 1;
            st.tally[at].1 += 1;
        }
        let owned = self.synthetic_lanes_with(&lanes, &media);
        self.armed_body = None;
        // What the composition's capture took: the free bytes the device lost
        // across the fire that captured it (the last one run), less what the
        // pool backed then. The warm fires before it are walks: a kernel's
        // first launch there loads what the process keeps for every load
        // after (code objects, a library's kernels, the runtime's queues),
        // which no load's bodies hold, so a load's figure counts none of it
        // and does not depend on which load of the process ran first.
        let (mut used_before, mut backed_before) = (None, 0);
        let idle = matches!(target, BodySynth::Idle);
        for fire in 0..record::WARM_FIRES {
            if idle {
                self.at_bucket(bucket);
            }
            // The walk before it loaded what the composition uses, out of
            // the room this one was found: the capture asks again.
            if fire > 0
                && !stop
                && !st.verify
                && st.alone
                && !self.seats_capture(st, bucket, &target)?
            {
                st.wanted -= 1;
                st.tally[at].1 -= 1;
                st.given_back.push((bucket, target, treatment));
                return Ok(());
            }
            // The card's bytes in use less what its other processes hold: a
            // peer rank sharing the card arms its own captures meanwhile.
            used_before = crate::device::own::used_now();
            backed_before = self.pools.backed_bytes();
            let fired = self.fire_synthetic(&owned);
            let landed = self.device.synchronize();
            if let Err(why) = fired.and(landed) {
                if super::diag::on().arm_trace {
                    eprintln!("[arm-trace] refused bucket {bucket}, {target}: {why}");
                }
                st.refused = Some(format!("bucket {bucket}, {target}: {why}"));
                break;
            }
            let widest = (st.fired)
                .entry((classes_of(&target), treatment.rs))
                .or_insert(bucket);
            *widest = (*widest).max(bucket);
            // Armed on its first fire (a cold capture): a second would
            // only replay it.
            if self
                .armed_body
                .as_ref()
                .is_some_and(|key| self.cache.holds_body(key))
            {
                break;
            }
        }
        self.arm_cold = false;
        // What the pool backed across the capture's fire (a mapped range
        // backs the activation's holds and segments as the fires first touch
        // them) is the pool's, not the capture's; a flat range, allocated,
        // backs none.
        let pool_grew = self.pools.backed_bytes().saturating_sub(backed_before);
        st.took = st
            .took
            .zip(used_before)
            .zip(crate::device::own::used_now())
            .map(|((took, before), after)| {
                took + after.saturating_sub(before).saturating_sub(pool_grew)
            });
        let key = self.armed_body.take();
        let warmed_ms = began.elapsed().as_secs_f64() * 1000.0;
        let mut golden_ms = (0f64, 0f64);
        if st.verify
            && !idle
            && let Some(key) = key.as_ref()
            && self.cache.holds_body(key)
        {
            let clock = std::time::Instant::now();
            self.golden(key, &owned)?;
            golden_ms.0 = clock.elapsed().as_secs_f64() * 1000.0;
            let clock = std::time::Instant::now();
            self.golden_real(key, &owned)?;
            golden_ms.1 = clock.elapsed().as_secs_f64() * 1000.0;
        }
        if key.as_ref().is_some_and(|key| self.cache.body_armed(key)) {
            let now = self.cache.body_stats().census;
            // The stop above weighs what the bodies took before this
            // capture, not what it took: the capture that crossed the
            // allowance is given back, and its composition is the first
            // stated eager (pushed back for the stop to state), so the
            // bodies end within what the fit measured for them.
            let weight = now.bytes.saturating_sub(weighed_before.bytes) as u64;
            st.armed += 1;
            st.tally[at].0 += 1;
            if let Some(key) = key.as_ref() {
                st.held.push(Held {
                    rank: self.rule_rank(bucket, &target, treatment),
                    key: key.clone(),
                    bucket,
                    target: target.clone(),
                    treatment,
                    weight,
                    at,
                });
            }
            // Past the allowance (a capped single-rank arming): the capture
            // the user's rule ranks last among those held (this one or an
            // earlier) is given back, its weight off what the bodies took,
            // until they fit; each is stated eager after the loop.
            if st.capped && st.alone && !st.verify {
                while allowance_spent(self.cache.body_stats().census.bytes, self.bodies_mem) {
                    let Some(worst) = st
                        .held
                        .iter()
                        .enumerate()
                        .max_by(|(_, a), (_, b)| a.rank.cmp(&b.rank))
                        .map(|(index, _)| index)
                    else {
                        break;
                    };
                    let given = st.held.remove(worst);
                    self.cache.forget_body(&given.key);
                    st.took = st.took.map(|took| took.saturating_sub(given.weight));
                    st.armed -= 1;
                    st.tally[given.at].0 -= 1;
                    st.weighed[given.at].0 =
                        st.weighed[given.at].0.saturating_sub(given.weight as usize);
                    st.weighed[given.at].1 = st.weighed[given.at].1.saturating_sub(1);
                    st.given_back
                        .push((given.bucket, given.target, given.treatment));
                }
                if !st.held.iter().any(|held| Some(&held.key) == key.as_ref()) {
                    return Ok(());
                }
            }
            // A body heavier than it was priced at, past what the card has
            // beside the driver's floor, is given back too. The driver may
            // keep what it freed: the captures after it find no room and are
            // stated eager.
            let (shown, kept) = self.shown_and_kept()?;
            if st.alone
                && !st.verify
                && !st.from_record
                && !seats_body(shown, kept, 0)
                && let Some(given) = st.held.pop_if(|held| Some(&held.key) == key.as_ref())
            {
                self.cache.forget_body(&given.key);
                st.took = st.took.map(|took| took.saturating_sub(given.weight));
                st.armed -= 1;
                st.tally[given.at].0 -= 1;
                tracing::warn!(
                    "{} at bucket {} took {} MiB and left the card {} MiB free, under the {} MiB \
                     kept for the driver and the widest fire: it is given back, and runs eagerly",
                    given.target,
                    given.bucket,
                    given.weight >> 20,
                    shown >> 20,
                    kept >> 20,
                );
                st.given_back
                    .push((given.bucket, given.target, given.treatment));
                return Ok(());
            }
            if now.bodies > weighed_before.bodies {
                st.weighed[at].0 += now.bytes.saturating_sub(weighed_before.bytes);
                st.weighed[at].1 += now.bodies - weighed_before.bodies;
            }
            if let Some(wanted) = super::diag::on().arm_bench.as_deref()
                && let Some(key) = key.as_ref()
                && key.to_string().contains(wanted)
            {
                let mut shapes: Vec<(&str, Vec<(usize, u32)>)> = vec![("lattice", lanes.clone())];
                let classes: Vec<usize> =
                    lanes
                        .iter()
                        .map(|(class, _)| *class)
                        .fold(Vec::new(), |mut seen, class| {
                            if !seen.contains(&class) {
                                seen.push(class);
                            }
                            seen
                        });
                let decoders: Vec<usize> = classes
                    .iter()
                    .copied()
                    .filter(|class| self.decoding.contains(*class))
                    .collect();
                if matches!(target, BodySynth::Wide { .. }) && decoders.len() > 1 {
                    let seats = (bucket as usize).min(lanes.len()).max(2);
                    for &class in &decoders[1..] {
                        shapes.push(("alone", vec![(class, 1u32); seats]));
                        let mut pair = vec![(decoders[0], 1u32); seats / 2];
                        pair.extend(vec![(class, 1u32); seats - seats / 2]);
                        shapes.push(("pair", pair));
                    }
                } else if classes.len() > 1 && lanes.iter().all(|(_, rows)| *rows == 1) {
                    let mut skewed = vec![(classes[0], 1u32); lanes.len() + 1 - classes.len()];
                    skewed.extend(classes[1..].iter().map(|class| (*class, 1u32)));
                    shapes.push(("skewed", skewed));
                }
                for (what, shape) in shapes {
                    let owned = self.synthetic_lanes(&shape);
                    let mut timed = Ok(());
                    let mut rows_back = 0usize;
                    for _ in 0..10 {
                        timed = timed
                            .and(
                                self.fire_synthetic_as(&owned, crate::serve::Golden::Off)
                                    .map(|out| rows_back = out.len()),
                            )
                            .and(self.device.synchronize());
                    }
                    let before = self.cache.body_stats().tally;
                    let began = std::time::Instant::now();
                    const FIRES: u32 = 50;
                    for _ in 0..FIRES {
                        timed = timed
                            .and(self.fire_synthetic(&owned))
                            .and(self.device.synchronize());
                    }
                    let us = began.elapsed().as_secs_f64() * 1e6 / f64::from(FIRES);
                    let after = self.cache.body_stats().tally;
                    let replayed = after.hits - before.hits;
                    let lanes_of = |class: usize| shape.iter().filter(|(c, _)| *c == class).count();
                    let layout: Vec<String> = shape
                        .iter()
                        .map(|(class, _)| *class)
                        .fold(Vec::new(), |mut seen, class| {
                            if !seen.contains(&class) {
                                seen.push(class);
                            }
                            seen
                        })
                        .iter()
                        .map(|c| format!("c{c}x{}", lanes_of(*c)))
                        .collect();
                    match timed {
                        Ok(()) => eprintln!(
                            "[arm-bench] {key} {what} [{}] {us:.0} us/fire, replayed {replayed}/{FIRES}, rows back {rows_back}, misses +{} declines +{} eager +{}",
                            layout.join(" "),
                            after.misses - before.misses,
                            after.sealed_declines - before.sealed_declines,
                            (after.eager_buffered + after.eager_copy_world)
                                - (before.eager_buffered + before.eager_copy_world)
                        ),
                        Err(why) => eprintln!("[arm-bench] {key} {what} refused: {why}"),
                    }
                }
            }
            if super::diag::on().arm_trace
                && let Some(key) = key.as_ref()
            {
                let last = self.cache.body_stats().last_capture;
                let islands: Vec<String> = self
                    .cache
                    .body_script(key)
                    .into_iter()
                    .filter(|(island, _, _)| *island)
                    .map(|(_, from, upto)| {
                        let ops: Vec<&str> = (from..upto)
                            .map(|at| {
                                self.compiled
                                    .template()
                                    .get(at as usize)
                                    .and_then(|region| {
                                        self.trace.nodes.get(region.nodes.start as usize)
                                    })
                                    .map_or("?", |node| poem_ir::Operands::name(&node.op))
                            })
                            .collect();
                        format!("{from}..{upto}:{}", ops.join("+"))
                    })
                    .collect();
                eprintln!(
                    "[arm-trace] armed {key} took {} KiB, free {} MiB, nodes={} edges={} islands={} ms={:.0} (warm+capture {warmed_ms:.0}, golden {:.0}, real {:.0}){}",
                    now.bytes.saturating_sub(weighed_before.bytes) >> 10,
                    crate::device::free_bytes().unwrap_or(0) >> 20,
                    last.nodes,
                    last.edges,
                    last.islands,
                    began.elapsed().as_secs_f64() * 1000.0,
                    golden_ms.0,
                    golden_ms.1,
                    if islands.is_empty() {
                        String::new()
                    } else {
                        format!(" [{}]", islands.join(" "))
                    }
                );
            }
        }
        Ok(())
    }

    fn arm_end(&mut self, mut st: Arming) -> Result<()> {
        self.arm_rs = record::RsBody::Folds;
        // What the walk recorded of each stated step, by treatment and
        // bucket: every composition it walked there held.
        if !st.verify && self.arm_only.is_none() {
            let held: std::collections::HashSet<(u32, String, record::RsBody)> = st
                .held
                .iter()
                .map(|held| (held.bucket, held.target.to_string(), held.treatment.rs))
                .collect();
            self.walked.clear();
            for (bucket, target, treatment) in &st.planned {
                let shape = &self.steps.shapes[treatment.shape];
                let recorded = held.contains(&(*bucket, target.to_string(), treatment.rs));
                let at = self.walked.entry((shape.treatment, *bucket)).or_default();
                *at = (at.0 + usize::from(recorded), at.1 + 1);
            }
        }
        let stats = self.cache.body_stats();
        // An expert-parallel rank never captures past arming, whatever armed:
        // its peers fire other steps beside its, and an instantiation (a
        // capture's) takes the context while their collectives spin.
        let seal = if st.armed == 0 && self.ep.is_some() {
            Seal::Empty
        } else if st.armed == 0 {
            Seal::Open
        } else if st.never == 0 && st.refused.is_none() {
            Seal::Complete
        } else {
            Seal::Partial { never: st.never }
        };
        let pool_line = format!(
            "while they armed: pool declared {} MiB, high water {} MiB, committed {} MiB, spare under \
             the ceiling {} MiB",
            self.pools.declared_bytes() >> 20,
            self.pools.high_water_bytes() >> 20,
            self.pools.committed_bytes() >> 20,
            self.pools.spare_bytes().map_or(0, |bytes| bytes >> 20),
        );
        let report = Armed {
            pool_line,
            wanted: st.wanted,
            armed: st.armed,
            kinds: st.tally,
            warmed_only: st.warmed_only,
            segmented: stats.census.segmented,
            bytes: stats.census.bytes,
            unweighed: stats.census.unweighed,
            bodies_mem: self.bodies_mem,
            bodies: stats.census.bodies,
            last_refusal: st.refused.clone(),
            unfireable: std::mem::take(&mut st.unfireable),
            never: st.never,
            never_from: st.never_from,
            belted: st.belted,
            starved: st.starved,
            priced: st.priced,
            peer_stopped: st.peer_stopped,
            declines: stats.tally.declines,
            refusals: stats.tally.refusals,
            seal,
        };
        tracing::info!(
            "{report}; armed in {:.1} s",
            st.began.elapsed().as_secs_f64()
        );
        // Every composition arming stopped before (the report above says
        // why), by name: they walk eagerly for the life of the load by this
        // statement, their fires tallied as such (`BodyTally::stated_eager`).
        let stated_now = self.cache.stated_eager();
        if !stated_now.is_empty() && self.arm_only.is_none() {
            tracing::info!(
                "{} composition key(s) walk eagerly by statement, arming stopped \
                 before them from bucket {}: {}",
                stated_now.len(),
                st.never_from,
                stated_now.join(", ")
            );
        }
        // The lattice the bodies armed over against the profile's: fewer
        // buckets is the allowance binding, each fire padded further.
        tracing::info!(
            "lattice armed over {} of the profile's {} buckets",
            self.budget.buckets.len(),
            st.profiled
        );
        // The record: written where every rung armed, at what the bodies
        // took and what their captures took; dropped, and said, where a record's
        // allowance armed short of whole.
        let took = stats.census.bytes as u64;
        let captured = st.took.unwrap_or(took);
        if !st.verify {
            // What this arming took, the allowance a re-arm within the same
            // load starts from ([`Shell::rearm_bodies`]) and a measuring
            // load's refit holds: a load with no record to keep (no cache
            // directory) measures all the same.
            self.bodies_took = captured.max(took);
        }
        // A re-arm of one bucket (a product's kernel choice) is no
        // arming of the deployment's: it concludes no record.
        let stated = self.cache.stated_eager();
        if let Some(record) = self.bodies_record.as_deref()
            && !st.verify
            && self.arm_only.is_none()
        {
            let measured = super::measured::Measured {
                bytes: took,
                bodies: stats.census.bodies as u64,
                captured,
            };
            if super::diag::on().arm_trace {
                eprintln!(
                    "[arm-trace] arming's captures took {} MiB; {} bodies weigh {} MiB",
                    captured >> 20,
                    measured.bodies,
                    took >> 20,
                );
            }
            let total = crate::store::device_memory().map_or(u64::MAX, |(_, total)| total);
            match super::measured::conclude(
                record,
                total,
                self.bodies_from_record,
                // Whole only where nothing walks eagerly by statement.
                matches!(seal, Seal::Complete) && stated.is_empty(),
                measured,
                st.armed,
                st.wanted + st.never,
            ) {
                Ok(Some(line)) => eprintln!("{line}"),
                Ok(None) => {}
                Err(why) => tracing::warn!(
                    "the bodies' record at {} is not kept: {why}",
                    record.display()
                ),
            }
        }
        // A load that stopped arming for want of room serves the rungs past
        // the stop (the largest: arming runs by rows) eagerly, each stated
        // by name above, its fires counted apart (`BodyTally::stated_eager`),
        // even where that is every rung. One whose recordings failed while
        // room remained armed none for a fault, not for room: refused. A load
        // that stages host-resident experts reads each fire's routes back,
        // so it records none by design (`Run::capturable`; stated at load).
        let attempted = st.wanted + st.never;
        if st.records
            && self.expert_staged.is_none()
            && !st.verify
            && !st.group
            && attempted > 0
            && st.armed == 0
            && st.never == 0
            && st.refused.is_some()
        {
            return Err(Fault::Residency(format!(
                "this deployment's graph bodies would not record: {} of {attempted} \
                 compositions armed{}, with room left. {} On a \
                 device another process shares, state `[engine.memory] budget_device` as this \
                 engine's part of it, so the fit leaves the other process its room. \
                 ({report})",
                st.armed,
                match st.starved {
                    Some(spare) => format!(
                        ", arming stopped with {} MiB spare under the ceiling",
                        spare >> 20
                    ),
                    None => String::new(),
                },
                crate::store::shorter(
                    self.voxels.is_some(),
                    self.trace.facts.picture_rows.is_some(),
                ),
            )));
        }
        if super::diag::on().arm_trace {
            let free = crate::device::free_bytes().unwrap_or(0);
            eprintln!(
                "[arm-trace] device memory: free {} MiB; arena committed {} MiB, inputs reserve {} MiB, buffered activations {} MiB, readout rows {} MiB, rs scratch {} MiB, pool committed {} MiB",
                free >> 20,
                self.arena.bytes() >> 20,
                self.inputs.bytes() >> 20,
                self.buffer_bytes() >> 20,
                self.readout_rows.bytes() >> 20,
                self.buffers
                    .as_ref()
                    .map_or(0, |buffers| buffers.scratch_bytes())
                    >> 20,
                self.pools.committed_bytes() >> 20,
            );
        }
        if !st.verify && !matches!(seal, Seal::Open) {
            self.cache.seal_bodies();
        }
        self.armed = Some(report);
        Ok(())
    }

    fn spread(rows: u32, lanes: u32, context: u32) -> Option<Vec<u32>> {
        let lanes = lanes.min(rows);
        if lanes == 0 || u64::from(context) * u64::from(lanes) < u64::from(rows) {
            return None;
        }
        let base = rows / lanes;
        let over = rows % lanes;
        Some((0..lanes).map(|at| base + u32::from(at < over)).collect())
    }
}

#[derive(Debug, Clone)]
pub struct Armed {
    pub pool_line: String,
    pub wanted: usize,
    pub armed: usize,
    pub kinds: [(usize, usize); Kind::COUNT],
    /// Compositions an expert-parallel rank fired past its allowance (or
    /// recording none), eagerly, to make what serving them first uses.
    pub warmed_only: usize,
    pub segmented: usize,
    pub bytes: usize,
    pub unweighed: usize,
    pub bodies_mem: usize,
    pub bodies: usize,
    pub last_refusal: Option<String>,
    pub unfireable: Vec<String>,
    pub never: usize,
    pub never_from: u32,
    pub belted: bool,
    pub starved: Option<u64>,
    pub priced: Option<(u64, u64)>,
    pub peer_stopped: bool,
    pub declines: u64,
    pub refusals: u64,
    pub seal: Seal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Seal {
    Complete,
    Partial {
        never: usize,
    },
    /// Nothing armed, and the map sealed anyway: an expert-parallel rank's,
    /// whose every composition walks eagerly.
    Empty,
    Open,
}

impl core::fmt::Display for Armed {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let columns = Kind::ALL
            .iter()
            .filter(|kind| **kind != Kind::Idle || self.kinds[kind.at()].1 > 0)
            .map(|kind| {
                format!(
                    "{kind} {}/{}",
                    self.kinds[kind.at()].0,
                    self.kinds[kind.at()].1
                )
            })
            .collect::<Vec<String>>()
            .join(", ");
        write!(
            f,
            "bodies armed {} of {} compositions ({columns}; {} segmented; {} MiB of {} \
             MiB, {} of {} seats)",
            self.armed,
            self.wanted,
            self.segmented,
            self.bytes >> 20,
            self.bodies_mem >> 20,
            self.bodies,
            record::MAX_BODIES,
        )?;
        if self.warmed_only > 0 {
            write!(
                f,
                " ({} more fired eagerly, uncaptured, to warm what serving them uses)",
                self.warmed_only
            )?;
        }
        if self.unweighed > 0 {
            write!(f, " ({} unweighed)", self.unweighed)?;
        }
        write!(f, " ({})", self.pool_line)?;
        if let Some(why) = &self.last_refusal {
            write!(f, " (last refusal: {why})")?;
        }
        if !self.unfireable.is_empty() {
            write!(
                f,
                " [{} key(s) never fired — this deployment cannot synthesize them, or their \
                 present set was already refused admission; e.g. {}]",
                self.unfireable.len(),
                self.unfireable[0],
            )?;
        }
        match self.seal {
            Seal::Complete => write!(f, " [sealed: every key attempted]")?,
            Seal::Partial { never } if never > 0 => write!(
                f,
                " [sealed partial: {never} key(s) never attempted, {} at bucket {}, and they \
                 walk eagerly for the life of this load]",
                match self.starved {
                    _ if self.peer_stopped =>
                        "a peer rank's bound (the stop is agreed across the group)".to_string(),
                    Some(spare) => format!(
                        "the ceiling's spare ran out ({} MiB left beyond the elastic pool's growth)",
                        spare >> 20
                    ),
                    None if self.belted => "record::MAX_BODIES".to_string(),
                    None => match self.priced {
                        Some((price, left)) => format!(
                            "the bodies' hold (the next priced at {} MiB, {} MiB left it)",
                            price >> 20,
                            left >> 20
                        ),
                        None => "the bodies' hold".to_string(),
                    },
                },
                self.never_from,
            )?,
            Seal::Partial { .. } => write!(f, " [sealed partial: a key refused]")?,
            Seal::Empty => write!(
                f,
                " [sealed empty: nothing armed, and an expert-parallel rank captures nothing \
                 past arming, so every composition walks eagerly]"
            )?,
            Seal::Open => write!(f, " [not sealed: nothing armed]")?,
        }
        if self.declines != 0 || self.refusals != 0 {
            write!(
                f,
                " [{} declined a workspace grant, {} inadmissible]",
                self.declines, self.refusals
            )?;
        }
        Ok(())
    }
}

/// Whether arming captures without asking the card for room: on a figure
/// `recorded` when this deployment last armed, `at_load`, or `rearming` what it
/// held. One that arms late, its pool already stated, asks: a record counts the
/// captures alone, and what the warm fires load beside them came out of the one
/// sequence the pool was stated to hold, which no fit after it may shorten.
const fn unpriced(recorded: bool, at_load: bool, rearming: bool) -> bool {
    recorded && at_load || rearming
}

/// Whether a card showing `shown` bytes free captures another body of
/// `price` and still keeps `kept`.
const fn seats_body(shown: u64, kept: u64, price: u64) -> bool {
    shown >= kept.saturating_add(price)
}

/// What the next capture is priced at beside bodies held of these `weights`:
/// twice their average, or the heaviest of them where that is more, the one
/// that reads heaviest counted in neither. A weight is what the card lost
/// across a capture, and one read while another process moves the card's
/// memory can be a hundred times its body's: it is no price of the next one.
/// Beside one alone, whose reading may be such, it is `stated`: what its own
/// launches weigh by an A40's ([`record::weighed_at`]). Not the most launches
/// of any: a speech model's widest took more than was spare, and its second
/// body, a few MiB, was left eager for it. The first is priced at nothing.
fn next_body(weights: impl Iterator<Item = u64>, stated: u64) -> u64 {
    let (mut first, mut second, mut rest, mut bodies) = (0, 0, 0u64, 0u64);
    for weight in weights {
        bodies += 1;
        if weight > first {
            rest += first;
            (first, second) = (weight, first);
        } else {
            rest += weight;
            second = second.max(weight);
        }
    }
    match bodies {
        0 => 0,
        1 => stated,
        _ => second.max(2 * rest / (bodies - 1)),
    }
}

/// Whether bodies weighing `bytes` have spent an allowance of `allowance`:
/// past it, not at it. A re-arm is allowed exactly what the arming before it
/// took (`Shell::measured_refit`), and its compositions past the last new
/// body re-capture bodies it already holds (a wide composition's key a
/// mixed one's): at the allowance they cost nothing, and stopping there
/// would leave them walking eagerly for the life of the load.
fn allowance_spent(bytes: usize, allowance: usize) -> bool {
    bytes > allowance
}

/// Parameters deriving the finite set of synthetic `(decode_lanes, prefill_lanes,
/// prefill_rows)` compositions [`Shell::resolve_stated_arms`] walks at load.
pub(crate) struct ResolveParams {
    pub(crate) max_lanes: u32,
    pub(crate) max_rows: u32,
    pub(crate) decode_top: u32,
    pub(crate) exact_m_cap: u32,
    pub(crate) extra_decode_m: Vec<u32>,
    pub(crate) buckets: Vec<u32>,
}

impl ResolveParams {
    pub(crate) fn from_tuning(
        tuning: &crate::kernels_cuda::tuning::Tuning,
        max_lanes: u32,
        max_rows: u32,
        decode_top: u32,
        buckets: &[u32],
    ) -> Self {
        #[cfg(feature = "rocm")]
        let (exact_m_cap, extra_decode_m) = {
            let exact = crate::kernels_cuda::linear::gemm::FEW_ROWS
                .max(crate::kernels_cuda::hip::lt::EXACT_M_CAP)
                .max(tuning.gemm_skinny_dense_rows())
                .max(tuning.gemm_turn_until().min(16))
                .max(tuning.gemm_turn_wide_until())
                .max(tuning.dense_batch_until());
            // ROCm's hipBLASLt keeps exact-`m` plans up to `EXACT_M_CAP`
            // (already covered by `1..=exact`) and keys larger `m` by
            // quarter-octave buckets. Walk every bucket edge and power-of-two
            // rung up to `max_lanes.min(max_rows)` plus the cap itself (which
            // resolves its ceiling bucket when `cap` is not an edge).
            let cap = max_lanes.min(max_rows);
            let mut extra = crate::kernels_cuda::hip::lt::plan_rungs(cap);
            let mut rung = 1u32;
            while rung <= cap {
                extra.push(rung);
                match rung.checked_mul(2) {
                    Some(next) => rung = next,
                    None => break,
                }
            }
            if cap >= 1 {
                extra.push(cap);
            }
            extra.sort_unstable();
            extra.dedup();
            (exact, extra)
        };
        #[cfg(not(feature = "rocm"))]
        let (exact_m_cap, extra_decode_m) = {
            let exact = crate::kernels_cuda::linear::gemm::FEW_ROWS;
            let skinny_cap = crate::kernels_cuda::linear::skinny::ROWS
                .min(tuning.gemm_skinny_rows())
                .min(max_lanes)
                .min(max_rows);
            let mut extra = Vec::new();
            let mut rung = 16u32;
            while rung <= skinny_cap {
                extra.push(rung);
                rung += 16;
            }
            (exact, extra)
        };
        Self {
            max_lanes,
            max_rows,
            decode_top,
            exact_m_cap,
            extra_decode_m,
            buckets: buckets.to_vec(),
        }
    }
}

/// Pure schedule of `(decode_lanes, prefill_lanes, prefill_rows)` compositions
/// walked by [`Shell::resolve_stated_arms`].
pub(crate) struct ResolvePlan {
    pub(crate) decode_small_cap: u32,
    pub(crate) mixed_decode_cap: u32,
    pub(crate) primary_decode_lanes: Vec<u32>,
    pub(crate) builtin_decode_lanes: Vec<u32>,
    pub(crate) prefill_lens: Vec<u32>,
    pub(crate) mixed_decode_sweep: Vec<(u32, Vec<u32>)>,
    pub(crate) mixed_multi_prefill: Vec<(u32, u32, Vec<u32>)>,
    pub(crate) mixed_prefill_sweep: Vec<u32>,
}

/// Computes the exact set of pure-decode, pure-prefill, and mixed-fire
/// compositions [`Shell::resolve_stated_arms`] walks at load.
#[must_use]
pub(crate) fn stated_resolve_specs(params: &ResolveParams) -> ResolvePlan {
    let max_lanes = params.max_lanes;
    let max_rows = params.max_rows;
    let exact_m_cap = params.exact_m_cap;

    let decode_small_cap = max_lanes.min(max_rows).min(exact_m_cap);
    let prefill_small_cap = max_rows.min(exact_m_cap);
    let mixed_decode_cap = max_lanes
        .saturating_sub(1)
        .min(max_rows.saturating_sub(1))
        .min(exact_m_cap);
    let mixed_prefill_cap = max_rows.saturating_sub(1).min(exact_m_cap);

    let mut primary_decode_lanes: Vec<u32> = (1..=decode_small_cap).collect();
    for &m in &params.extra_decode_m {
        if m >= 1 && m <= max_lanes.min(max_rows) {
            primary_decode_lanes.push(m);
        }
    }
    primary_decode_lanes.sort_unstable();
    primary_decode_lanes.dedup();

    let mut builtin_decode_lanes = primary_decode_lanes.clone();
    if params.decode_top >= 1 && params.decode_top <= max_lanes.min(max_rows) {
        builtin_decode_lanes.push(params.decode_top);
    }
    builtin_decode_lanes.sort_unstable();
    builtin_decode_lanes.dedup();

    let mut prefill_lens: Vec<u32> = (1..=prefill_small_cap).collect();
    for &b in &params.buckets {
        if b >= 1 && b <= max_rows {
            prefill_lens.push(b);
        }
    }
    let mut pow2 = 1u32;
    while pow2 <= max_rows {
        prefill_lens.push(pow2);
        match pow2.checked_mul(2) {
            Some(next) => pow2 = next,
            None => break,
        }
    }
    // ROCm keys hipBLASLt plans past its exact rows by quarter octave: walk
    // every bucket's edges so each plan resolves at load.
    #[cfg(feature = "rocm")]
    prefill_lens.extend(crate::kernels_cuda::hip::lt::plan_rungs(max_rows));
    for extra in [64u32, max_rows] {
        if extra >= 1 && extra <= max_rows {
            prefill_lens.push(extra);
        }
    }
    prefill_lens.sort_unstable();
    prefill_lens.dedup();

    let mut mixed_decode_sweep = Vec::new();
    let mut mixed_multi_prefill = Vec::new();
    let mut mixed_prefill_sweep = Vec::new();
    if max_lanes >= 2 && max_rows >= 2 {
        for d_lanes in 1..=mixed_decode_cap {
            let room = max_rows - d_lanes;
            let p_med = 64u32.min(room).max(1);
            let mut p_targets = vec![p_med];
            if matches!(d_lanes, 1 | 2 | 4 | 5 | 8) && room > p_med {
                p_targets.push(room);
            }
            mixed_decode_sweep.push((d_lanes, p_targets));
        }
        for p_lanes in [2u32, 3, 4] {
            let mut d_wants = vec![1u32, 4, 5];
            let tail = max_lanes.saturating_sub(p_lanes).min(mixed_decode_cap);
            if tail >= 1 {
                d_wants.push(tail);
            }
            d_wants.sort_unstable();
            d_wants.dedup();
            for d_want in d_wants {
                if d_want > mixed_decode_cap
                    || max_lanes < d_want + p_lanes
                    || max_rows < d_want + p_lanes
                {
                    continue;
                }
                let room = max_rows - d_want;
                let p_med = 32u32.min(room / p_lanes).max(1);
                let p_top = (room / p_lanes).max(1);
                let mut each_lens = vec![p_med];
                if p_top > p_med {
                    each_lens.push(p_top);
                }
                mixed_multi_prefill.push((p_lanes, d_want, each_lens));
            }
        }
        mixed_prefill_sweep = (1..=mixed_prefill_cap).collect();
    }

    ResolvePlan {
        decode_small_cap,
        mixed_decode_cap,
        primary_decode_lanes,
        builtin_decode_lanes,
        prefill_lens,
        mixed_decode_sweep,
        mixed_multi_prefill,
        mixed_prefill_sweep,
    }
}

#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
mod resolve_coverage_tests {
    use super::*;
    use std::collections::BTreeSet;

    fn resolved_row_counts(plan: &ResolvePlan, buckets: &[u32]) -> BTreeSet<u32> {
        let mut rows = BTreeSet::new();
        for &m in &plan.primary_decode_lanes {
            rows.insert(m);
        }
        for &m in &plan.builtin_decode_lanes {
            rows.insert(m);
        }
        for &m in &plan.prefill_lens {
            rows.insert(m);
        }
        for &(d, ref p_targets) in &plan.mixed_decode_sweep {
            rows.insert(d);
            rows.insert(d + 1);
            for &p in p_targets {
                rows.insert(p);
                let total = d + p;
                if let Some(&b) = buckets.iter().find(|&&b| b >= total) {
                    rows.insert(b);
                }
            }
        }
        for &(p_lanes, d_want, ref each_lens) in &plan.mixed_multi_prefill {
            rows.insert(d_want);
            rows.insert(d_want + p_lanes);
            for &each in each_lens {
                let total = d_want + p_lanes * each;
                if let Some(&b) = buckets.iter().find(|&&b| b >= total) {
                    rows.insert(b);
                }
            }
        }
        for &p in &plan.mixed_prefill_sweep {
            rows.insert(p);
            rows.insert(p + 1);
        }
        rows
    }

    /// Host-only structural coverage gate: calls the backend's actual linear
    /// dispatch selector across every `(fresh, continuing, programs, prefill_bucket)`
    /// mixed-fire combination a scheduler can form up to `max_lanes`, asserting
    /// that every selected instantiation key is covered by `stated_resolve_specs`.
    #[test]
    fn stated_resolve_covers_every_mixed_fire_instantiation() {
        let buckets = vec![
            1u32, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512, 1024, 2048, 4096,
            8192,
        ];
        let max_lanes = 32u32;
        let max_rows = 8192u32;
        let decode_top = 32u32;
        // Representative Qwen3.5 / dense model projections: narrow GDN a/b
        // (n=32, k=1024), square, wide-K, packed gate_up, wide-K down,
        // vocab-wide lm_head, and ViT vision-tower projections (exercised
        // eagerly by mixed image+decode fires).
        let shapes: &[(u32, u32)] = &[
            (32, 1024),
            (768, 768),
            (2304, 768),
            (3072, 768),
            (768, 3072),
            (1024, 1024),
            (1024, 2048),
            (6144, 1024),
            (3584, 1024),
            (1024, 3584),
            (248_320, 1024),
        ];
        // Arbitrary unpadded prefill token counts across `1..=max_rows`
        // (including non-buckets, odd counts, and `m=6860` observed on
        // Qwen3.5 GDN mixed prefill).
        // Quarter-octave bucket edges on both sides too (41, 2049, 2561, ...).
        let arbitrary_prefill_m: &[u32] = &[
            1, 2, 3, 5, 7, 17, 31, 32, 33, 37, 40, 41, 48, 49, 63, 65, 80, 81, 96, 127, 137, 192,
            255, 257, 513, 1023, 1966, 2048, 2049, 2051, 2560, 2561, 2945, 3584, 3585, 4095, 4097,
            5121, 6859, 6860, 7169, 8191, 8192,
        ];

        #[cfg(feature = "rocm")]
        {
            use crate::kernels_cuda::linear::dense::select_instantiation_key;
            use crate::kernels_cuda::linear::routes::Kind;

            let mut tuning = crate::kernels_cuda::tuning::Tuning::DEFAULT;
            // Exercise MI300X-like turned + wide-turned + dense-batch windows.
            tuning.gemm_turn_from = 1;
            tuning.gemm_turn_until = 16;
            tuning.gemm_turn_wide_until = 24;
            tuning.dense_batch_from = 8;
            tuning.dense_batch_until = 16;

            let params =
                ResolveParams::from_tuning(&tuning, max_lanes, max_rows, decode_top, &buckets);
            let plan = stated_resolve_specs(&params);
            let resolved_m = resolved_row_counts(&plan, &buckets);

            // Verify `(fresh=3, continuing=5)`, `(fresh=4, continuing=4)`, and
            // `(fresh=2, continuing=6)` are explicitly represented.
            assert!(
                plan.mixed_multi_prefill
                    .iter()
                    .any(|&(p, d, _)| p == 3 && d == 5),
                "fresh=3 continuing=5 must be explicitly walked in mixed_multi_prefill"
            );

            let cus = 304u32;
            for &kind in &Kind::ALL {
                for &(n, k) in shapes {
                    let resolved_keys: BTreeSet<String> = resolved_m
                        .iter()
                        .map(|&m| select_instantiation_key(&tuning, cus, kind, m, n, k))
                        .collect();

                    for &m_seen in arbitrary_prefill_m {
                        let key = select_instantiation_key(&tuning, cus, kind, m_seen, n, k);
                        assert!(
                            resolved_keys.contains(&key),
                            "ROCm resolve missed key `{key}` for arbitrary prefill \
                                 m={m_seen} kind={kind:?} n={n} k={k}"
                        );
                    }

                    for fresh in 1..=max_lanes {
                        for continuing in 1..=(max_lanes - fresh) {
                            let readout_m = fresh + continuing;
                            for &prefill_bucket in &buckets {
                                if prefill_bucket < readout_m {
                                    continue;
                                }
                                for m_seen in [continuing, readout_m, prefill_bucket] {
                                    let key =
                                        select_instantiation_key(&tuning, cus, kind, m_seen, n, k);
                                    assert!(
                                        resolved_keys.contains(&key),
                                        "ROCm resolve missed key `{key}` for fresh={fresh} \
                                             continuing={continuing} bucket={prefill_bucket} \
                                             m={m_seen} kind={kind:?} n={n} k={k}"
                                    );
                                }
                            }
                        }
                    }
                }
            }

            // Non-power-of-two `max_rows` (e.g. 6860) with sparse buckets:
            // walking `prefill_lens` must still cover every arbitrary `m` in
            // `1..=max_rows` (including the top ceiling rung `8192`).
            let sparse_buckets = vec![1u32, 4, 16, 64, 512, 4096];
            let np2_max_rows = 6860u32;
            let np2_params = ResolveParams::from_tuning(
                &tuning,
                max_lanes,
                np2_max_rows,
                decode_top,
                &sparse_buckets,
            );
            let np2_plan = stated_resolve_specs(&np2_params);
            let np2_resolved_m = resolved_row_counts(&np2_plan, &sparse_buckets);
            let np2_keys: BTreeSet<String> = np2_resolved_m
                .iter()
                .map(|&m| select_instantiation_key(&tuning, cus, Kind::Plain, m, 32, 1024))
                .collect();
            for m_seen in 1..=np2_max_rows {
                let key = select_instantiation_key(&tuning, cus, Kind::Plain, m_seen, 32, 1024);
                assert!(
                    np2_keys.contains(&key),
                    "ROCm non-pow2 max_rows={np2_max_rows} missed `{key}` for m={m_seen}"
                );
            }
        }

        #[cfg(all(feature = "cuda", not(feature = "rocm")))]
        {
            use crate::kernels_cuda::linear::gemm::cublas::select_instantiation_key;
            use crate::kernels_cuda::linear::skeleton::Epilogue;

            if !crate::device::present() {
                eprintln!("skipping: no CUDA device on this machine");
                return;
            }

            let tuning = crate::kernels_cuda::tuning::Tuning::DEFAULT;
            let params =
                ResolveParams::from_tuning(&tuning, max_lanes, max_rows, decode_top, &buckets);
            let plan = stated_resolve_specs(&params);
            let resolved_m = resolved_row_counts(&plan, &buckets);

            let sms = 104u32;
            let epi = Epilogue::store();
            for prefer_skinny in [false, true] {
                for &(n, k) in shapes {
                    let resolved_keys: BTreeSet<String> = resolved_m
                        .iter()
                        .filter_map(|&m| {
                            select_instantiation_key(&tuning, sms, epi, m, n, k, prefer_skinny)
                        })
                        .collect();

                    for &m_seen in arbitrary_prefill_m {
                        if let Some(key) =
                            select_instantiation_key(&tuning, sms, epi, m_seen, n, k, prefer_skinny)
                        {
                            assert!(
                                resolved_keys.contains(&key),
                                "CUDA resolve missed key `{key}` for arbitrary prefill \
                                 m={m_seen} n={n} k={k} prefer_skinny={prefer_skinny}"
                            );
                        }
                    }

                    for fresh in 1..=max_lanes {
                        for continuing in 1..=(max_lanes - fresh) {
                            let readout_m = fresh + continuing;
                            for &prefill_bucket in &buckets {
                                if prefill_bucket < readout_m {
                                    continue;
                                }
                                for m_seen in [continuing, readout_m, prefill_bucket] {
                                    if let Some(key) = select_instantiation_key(
                                        &tuning,
                                        sms,
                                        epi,
                                        m_seen,
                                        n,
                                        k,
                                        prefer_skinny,
                                    ) {
                                        assert!(
                                            resolved_keys.contains(&key),
                                            "CUDA resolve missed key `{key}` for fresh={fresh} \
                                             continuing={continuing} bucket={prefill_bucket} \
                                             m={m_seen} n={n} k={k} prefer_skinny={prefer_skinny}"
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod seats_body_tests {
    use super::seats_body;

    /// That mixture's bodies of 12 MiB, and one that takes 90: seated at
    /// their price, it leaves the card under the driver's floor and is given
    /// back; one of their own weight is not.
    #[test]
    fn a_body_heavier_than_its_price_leaves_the_driver_its_floor() {
        const MIB: u64 = 1 << 20;
        let (floor, shown) = (engine::SAFETY_FLOOR_BYTES, 128 * MIB);
        let price = super::next_body([12 * MIB; 40].into_iter(), 0);
        assert!(seats_body(shown, floor, price));
        assert!(!seats_body(shown - 90 * MIB, floor, 0));
        assert!(seats_body(shown - 12 * MIB, floor, 0));
    }

    /// A speech model at 7900 MiB and at 8190: its bodies took the 112 MiB
    /// recorded, their warm fires 155 more, and either load was refused for the
    /// same 154 MiB once armed.
    #[test]
    fn a_late_arming_asks_for_room_whatever_is_recorded() {
        assert!(!super::unpriced(true, false, false));
        assert!(super::unpriced(true, true, false));
        assert!(super::unpriced(true, false, true), "what it held");
    }

    /// VoxCPM2 at 8 GiB on a shared A40: bodies of 2 to 14 MiB, and one read
    /// at 168 while its neighbours moved. The next one was priced at that,
    /// and an earlier load refused 28 of its 87 with 542 MiB spare.
    #[test]
    fn a_weight_read_while_the_card_moved_prices_no_other_body() {
        const MIB: u64 = 1 << 20;
        let next = |held: &[u64]| {
            super::next_body(held.iter().map(|mib| mib * MIB), 9 * MIB) as f64 / MIB as f64
        };
        // (the others average 8)
        assert_eq!(next(&[2, 4, 14, 12, 168, 8]), 16.0);
        // read so among the first, it is no average's either
        assert_eq!(next(&[168, 2, 4]), 6.0);
        // bodies as heavy as that are priced at it
        assert_eq!(next(&[168, 168]), 336.0);
        // the first of all, read so, is no price of the second
        assert_eq!((next(&[]), next(&[168])), (0.0, 9.0));
    }

    /// A 37B mixture held whole on a 48 GB card: 111 bodies of 1424 MiB
    /// armed with what was given back counted as room, down to 8 MiB of the
    /// card, and the first guest module loaded after found none.
    #[test]
    fn a_capture_leaves_the_driver_its_floor() {
        const MIB: u64 = 1 << 20;
        let (floor, price) = (engine::SAFETY_FLOOR_BYTES, 2 * 1424 * MIB / 111);
        assert!(seats_body(floor + price, floor, price));
        assert!(!seats_body(floor + price - 1, floor, price));
        assert!(!seats_body(8 * MIB, floor, 0), "the first body as well");
    }
}
