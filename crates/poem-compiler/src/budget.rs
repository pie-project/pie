#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Budget {
    pub max_lanes: u32,
    pub max_tokens: u32,
    pub buckets: Vec<u32>,
    /// The vocab-wide logit rows a lane may read out in one fire: the
    /// readout planes are carved for `max_lanes` of them, and a fire that
    /// reads more is refused. [`crate::arena::readouts_per_lane`] sizes it
    /// to what a trace's drafting asks.
    pub readouts_per_lane: u32,
    /// The most rows one lane reads out by itself: a float lane (an
    /// encoder's) reads out every row it carries, as many as the program
    /// states a lane binding its input carries. The readout planes are
    /// carved for at least these, so the load serves the largest lane its
    /// program states alone. [`crate::arena::lane_readouts`] sizes it; 0
    /// where the program states none.
    pub lane_readouts: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Budgets {
    pub tokens: Budget,
    pub patches: Option<PatchLadder>,
    pub voxels: Option<VoxelLadder>,
}

impl Budgets {
    #[must_use]
    pub fn of(tokens: Budget) -> Budgets {
        Budgets {
            tokens,
            patches: None,
            voxels: None,
        }
    }

    #[must_use]
    pub fn with_voxels(mut self, voxels: VoxelLadder) -> Budgets {
        self.voxels = Some(voxels);
        self
    }

    #[must_use]
    pub fn with_patches(mut self, patches: PatchLadder) -> Budgets {
        self.patches = Some(patches);
        self
    }

    #[must_use]
    pub fn ladder(&self, axis: crate::RowAxis) -> Option<Ladder<'_>> {
        match axis {
            crate::RowAxis::Tokens => Some(self.tokens.ladder()),
            crate::RowAxis::Patches => self.patches.as_ref().map(PatchLadder::ladder),
            crate::RowAxis::Voxels => self.voxels.as_ref().map(VoxelLadder::ladder),
        }
    }

    #[must_use]
    pub fn max_voxels(&self) -> u32 {
        self.voxels.as_ref().map_or(0, |ladder| ladder.max_voxels)
    }

    #[must_use]
    pub fn max_clips(&self) -> u32 {
        self.voxels.as_ref().map_or(0, |ladder| ladder.max_clips)
    }

    #[must_use]
    pub fn max_patches(&self) -> u32 {
        self.patches.as_ref().map_or(0, |ladder| ladder.max_patches)
    }

    #[must_use]
    pub fn max_images(&self) -> u32 {
        self.patches.as_ref().map_or(0, |ladder| ladder.max_images)
    }
}

impl From<Budget> for Budgets {
    fn from(tokens: Budget) -> Budgets {
        Budgets::of(tokens)
    }
}

impl From<&Budget> for Budgets {
    fn from(tokens: &Budget) -> Budgets {
        Budgets::of(tokens.clone())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PatchLadder {
    pub max_patches: u32,
    pub buckets: Vec<u32>,
    pub max_images: u32,
}

impl PatchLadder {
    #[must_use]
    pub fn new(max_patches: u32, max_images: u32) -> PatchLadder {
        PatchLadder {
            max_patches,
            buckets: Vec::new(),
            max_images,
        }
    }

    /// The ladder `trace` loads at when it reads a patch axis: `max_patches`
    /// as stated, or as many as `max_tokens` up to 4096, and never fewer than
    /// the program states a fire's pictures carry. Rungs double from
    /// [`PATCH_LATTICE_FLOOR`].
    #[must_use]
    pub fn of(
        trace: &poem_ir::Trace,
        max_patches: Option<u32>,
        max_images: Option<u32>,
        max_tokens: u32,
    ) -> Option<PatchLadder> {
        const DERIVED_CEILING: u32 = 4096;
        let reads = trace.values.iter().any(|decl| {
            matches!(&decl.ty, poem_ir::Ty::Tensor { shape, .. }
                if shape.first().and_then(|dim| dim.axis()) == Some(crate::RowAxis::Patches))
        });
        reads.then(|| {
            let derived = || {
                let stated = trace.stated_patches().unwrap_or(0);
                max_tokens.min(DERIVED_CEILING).max(stated)
            };
            let most = max_patches.unwrap_or_else(derived).max(PATCH_LATTICE_FLOOR);
            let mut buckets: Vec<u32> =
                std::iter::successors(Some(PATCH_LATTICE_FLOOR), |r| Some(r.saturating_mul(2)))
                    .take_while(|&rung| rung < most)
                    .collect();
            buckets.push(most);
            PatchLadder {
                max_patches: most,
                buckets,
                max_images: max_images.unwrap_or(most / PATCH_LATTICE_FLOOR).max(1),
            }
        })
    }

    #[must_use]
    pub fn ladder(&self) -> Ladder<'_> {
        Ladder {
            max_rows: self.max_patches,
            max_lanes: self.max_images,
            buckets: &self.buckets,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VoxelLadder {
    /// The fire's widest voxel value rows, of any class.
    pub max_voxels: u32,
    pub buckets: Vec<u32>,
    pub max_clips: u32,
    /// Each class's own widest voxel value rows, by class, where a load
    /// fits each class to its own cost (`with_class_rows`): a class of
    /// none (0, or past the list) carves at `max_voxels`.
    pub class_rows: Vec<u32>,
}

impl VoxelLadder {
    #[must_use]
    pub fn new(max_voxels: u32, max_clips: u32) -> VoxelLadder {
        VoxelLadder {
            max_voxels,
            buckets: Vec::new(),
            max_clips,
            class_rows: Vec::new(),
        }
    }

    /// The ladder `trace` loads at when it reads a voxel axis: `max_voxels`
    /// as stated, or 0, which the load fits to its memory ([`voxels_within`]).
    #[must_use]
    pub fn of(
        trace: &poem_ir::Trace,
        max_voxels: Option<u32>,
        max_clips: Option<u32>,
        max_lanes: u32,
    ) -> Option<VoxelLadder> {
        let reads = trace.values.iter().any(|decl| {
            matches!(&decl.ty, poem_ir::Ty::Tensor { shape, .. }
                if shape.first().and_then(|dim| dim.axis()) == Some(crate::RowAxis::Voxels))
        });
        reads.then(|| {
            VoxelLadder::new(0, max_clips.unwrap_or(max_lanes).max(1)).at(max_voxels.unwrap_or(0))
        })
    }

    /// This ladder at `max_voxels` for every class, its clips no more than
    /// its rows.
    #[must_use]
    pub fn at(mut self, max_voxels: u32) -> VoxelLadder {
        self.max_voxels = max_voxels;
        self.class_rows.clear();
        if max_voxels > 0 {
            self.max_clips = self.max_clips.clamp(1, max_voxels);
        }
        self
    }

    /// This ladder at each class's own widest voxel value rows (`rows`, by
    /// class; 0 for a class of no voxels), the fire's the widest of them.
    #[must_use]
    pub fn with_class_rows(self, rows: Vec<u32>) -> VoxelLadder {
        let widest = rows.iter().copied().max().unwrap_or(0);
        let mut ladder = self.at(widest);
        ladder.class_rows = rows;
        ladder
    }

    #[must_use]
    pub fn ladder(&self) -> Ladder<'_> {
        Ladder {
            max_rows: self.max_voxels,
            max_lanes: self.max_clips,
            buckets: &self.buckets,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ladder<'a> {
    pub max_rows: u32,
    pub max_lanes: u32,
    pub buckets: &'a [u32],
}

pub const PATCH_LATTICE_FLOOR: u32 = 64;

impl Budget {
    /// This budget for fires of at most `tokens` tokens over `lanes` lanes:
    /// one activation rung's. A fire reads out as many rows as the whole
    /// budget's ceiling lets it, a bucket past `tokens` counted, and never
    /// more than its tokens.
    #[must_use]
    pub fn rung(&self, tokens: u32, lanes: u32) -> Budget {
        let readouts = crate::arena::readouts_ceiling(self).min(u64::from(tokens));
        let mut narrow = self.clone();
        narrow.max_tokens = self.max_tokens.min(tokens);
        narrow.max_lanes = self.max_lanes.min(lanes);
        narrow.buckets.retain(|&rows| rows <= tokens);
        narrow.lane_readouts = u32::try_from(readouts).unwrap_or(u32::MAX);
        narrow
    }

    #[must_use]
    pub fn ladder(&self) -> Ladder<'_> {
        Ladder {
            max_rows: self.max_tokens,
            max_lanes: self.max_lanes,
            buckets: &self.buckets,
        }
    }

    #[must_use]
    pub fn new(max_lanes: u32, max_tokens: u32) -> Budget {
        Budget {
            max_lanes,
            max_tokens,
            buckets: Vec::new(),
            readouts_per_lane: crate::arena::READOUTS_PER_LANE,
            lane_readouts: 0,
        }
    }
}

impl Default for Budget {
    fn default() -> Budget {
        Budget::new(256, 8192)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct DeviceProfile {
    pub sms: u32,
    pub empty_launch_us: f32,
    pub cond_fixed_us: f32,
    pub cond_per_arm_us: f32,
    pub fat_region_us: f32,

    pub side_streams: u32,

    pub fork_floor_us: f32,

    /// Whether a join's independent branches are laid side by side
    /// (`branch::split`) for the dependency schedule.
    pub branches: bool,

    /// Whether every launchable region is scheduled onto the streams by its
    /// dependencies (`stream::fork_dag`), a region an op.
    pub dag_streams: bool,

    /// The widest fire, in rows, that runs the dependency schedule on the
    /// side streams (0: every fire).
    pub dag_streams_until: u32,

    /// Whether chains of elementwise and row ops are lowered to poem-loop
    /// regions and folded into `fused.region` ops (`fuse::chain`,
    /// `compiler.synth_regions`).
    pub synth_regions: bool,

    /// Whether each matmul and the pointwise ops over its product are
    /// lowered to poem-loop anchored regions and folded into
    /// `fused.anchored` ops (`fuse::anchor`, `compiler.synth_anchors`).
    pub synth_anchors: bool,

    /// Whether a WebGPU device binds overlapping views in one dispatch, as
    /// every other platform's do: a browser's refuses them.
    pub overlap: bool,

    pub family_us: FamilyCosts,

    pub exclusive: Vec<String>,

    pub grouped: Vec<String>,

    /// What the chunk plan ([`crate::chunk::plan`]) reads of the device:
    /// segment and binding limits, alignment, expected load.
    pub chunk: crate::chunk::ChunkProfile,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FamilyCosts {
    pub attn: f32,
    pub linear: f32,
    pub elemwise: f32,
    pub gather: f32,
    pub collective: f32,
    pub sampling: f32,
    pub ssm: f32,
    pub custom: f32,
    pub conv: f32,
}

impl FamilyCosts {
    #[must_use]
    pub fn of(&self, op: &poem_ir::Operation) -> f32 {
        match op {
            poem_ir::Operation::Attn(_) => self.attn,
            poem_ir::Operation::Linear(_) => self.linear,
            poem_ir::Operation::Elemwise(_) => self.elemwise,
            poem_ir::Operation::Gather(_) => self.gather,
            poem_ir::Operation::Collective(_) => self.collective,
            poem_ir::Operation::Sampling(_) => self.sampling,
            poem_ir::Operation::Ssm(_) => self.ssm,
            poem_ir::Operation::Conv(_) => self.conv,
        }
    }
}

impl Default for FamilyCosts {
    fn default() -> FamilyCosts {
        FamilyCosts {
            attn: 60.0,
            linear: 40.0,
            elemwise: 4.0,
            gather: 4.0,
            collective: 50.0,
            sampling: 4.0,
            ssm: 60.0,
            custom: 20.0,
            conv: 40.0,
        }
    }
}

impl Default for DeviceProfile {
    fn default() -> DeviceProfile {
        DeviceProfile {
            sms: 132,
            empty_launch_us: 1.0,
            cond_fixed_us: 5.0,
            cond_per_arm_us: 0.6,
            fat_region_us: 250.0,
            side_streams: 2,
            fork_floor_us: 20.0,
            branches: false,
            dag_streams: false,
            dag_streams_until: 0,
            synth_regions: false,
            synth_anchors: false,
            overlap: false,
            family_us: FamilyCosts::default(),
            exclusive: Vec::new(),
            grouped: Vec::new(),
            chunk: crate::chunk::ChunkProfile::default(),
        }
    }
}

/// A voxel load's token top, split jointly with its voxel classes' rows:
/// of the token rungs `rungs` (ascending), the widest whose fire leaves
/// each class whose tokens are patches of its voxels the rows its patches
/// need (`holds(tokens)`); the narrowest where none does. Wider rungs leave
/// less room and need more, so the widest that holds is found by halving.
/// A load of no patchified class holds at every rung, and takes its widest
/// as a load fitting tokens first does.
pub fn split_tokens_and_voxels(rungs: &[u32], mut holds: impl FnMut(u32) -> bool) -> Option<u32> {
    let (&first, _) = rungs.split_first()?;
    let (mut lo, mut hi) = (0usize, rungs.len());
    let mut best = first;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if holds(rungs[mid]) {
            best = rungs[mid];
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    Some(best)
}

/// The probes [`scale_within`] bisects its scale with: the scale it finds
/// is within `2^-SCALE_PROBES` of the widest that fits.
pub const SCALE_PROBES: u32 = 12;

/// The widest common scale `s` in (0, 1] of a load's fitted voxel classes'
/// rows whose working set `bytes_at(s)` keeps within `room`, the cost
/// monotone in `s`: 1 where they fit together as fitted, else bisected over
/// [`SCALE_PROBES`] probes, the widest probe that fits (0 where none does,
/// each class then at its floor).
pub fn scale_within(room: u64, bytes_at: impl Fn(f64) -> u64) -> f64 {
    if bytes_at(1.0) <= room {
        return 1.0;
    }
    let (mut fits, mut over) = (0.0f64, 1.0f64);
    for _ in 0..SCALE_PROBES {
        let mid = (fits + over) / 2.0;
        if bytes_at(mid) <= room {
            fits = mid;
        } else {
            over = mid;
        }
    }
    fits
}

/// The steps of a doubling of voxel rows [`voxels_within`] weighs: its rows
/// lie on one grid, each `2^(1/16)` (4.4%) past the last.
const VOXEL_STEPS: u32 = 16;

/// The most voxel rows [`voxels_within`] weighs.
const MOST_VOXELS: u32 = 1 << 30;

/// The most voxel rows whose working set `bytes_at` keeps within `room`, the
/// voxel ceiling a load derives where none is stated; `floor` where not even
/// those fit. The rows are the widest of one grid from `floor` (each step
/// [`VOXEL_STEPS`] to a doubling) that fits, found by bisection: a working set
/// that grows with its rows gives a room more rows, never fewer, and two
/// rooms a few hundred MiB apart rows a step apart at most.
pub fn voxels_within(room: u64, floor: u32, bytes_at: impl Fn(u32) -> u64) -> u32 {
    let floor = floor.clamp(1, MOST_VOXELS);
    let rows = |step: u32| -> u32 {
        let rows = f64::from(floor) * (f64::from(step) / f64::from(VOXEL_STEPS)).exp2();
        // (the grid's own rows, so a room's answer is one of them)
        (rows.round() as u32).clamp(floor, MOST_VOXELS)
    };
    let fits = |step: u32| bytes_at(rows(step)) <= room;
    // The last step: the grid's first at the most rows weighed.
    let last = {
        let doublings = (f64::from(MOST_VOXELS) / f64::from(floor)).log2();
        (doublings * f64::from(VOXEL_STEPS)).ceil() as u32
    };
    if !fits(0) {
        return floor;
    }
    if fits(last) {
        return rows(last);
    }
    // `low` fits, `high` does not.
    let (mut low, mut high) = (0, last);
    while high - low > 1 {
        let mid = low + (high - low) / 2;
        if fits(mid) {
            low = mid;
        } else {
            high = mid;
        }
    }
    rows(low)
}

/// The state slots a load asks for: `stated`; else 0 where the model's only
/// state is voxel frame caches, which [`fit_frame_slots`] fits to memory;
/// else `otherwise`.
#[must_use]
pub fn state_slots(stated: u32, trace: &poem_ir::Trace, otherwise: u32) -> u32 {
    match stated {
        0 if frame_caches_only(trace) => 0,
        0 => otherwise,
        stated => stated,
    }
}

/// The frame-cache slots `room` holds, never under `least`; a fire then
/// carries no more clips than they seat `frames_in_flight` fires deep.
pub fn fit_frame_slots(
    trace: &poem_ir::Trace,
    voxels: Option<&mut VoxelLadder>,
    room: u64,
    least: u32,
    frames_in_flight: u8,
) -> u32 {
    let slot = crate::frames::record_bytes(trace, |row| match &trace.caches[row] {
        poem_ir::CacheRow::State { slab, dtype, .. } => {
            slab.iter().product::<u64>() * crate::arena::elem_bytes(*dtype).unwrap_or(2)
        }
        poem_ir::CacheRow::Kv { .. } => 0,
    });
    let slots = u32::try_from(room / slot.max(1))
        .unwrap_or(u32::MAX)
        .max(least);
    if let Some(ladder) = voxels {
        let clips = (slots / u32::from(frames_in_flight.max(1))).max(1);
        ladder.max_clips = ladder.max_clips.min(clips);
    }
    slots
}

/// What a backend whose state scans fold in f32 stores each cache row of
/// `trace` at: a state row in f32, but integers and the frames a convolution
/// carries as the program declares them.
#[must_use]
pub fn f32_states(trace: &poem_ir::Trace) -> Vec<poem_ir::Dtype> {
    use poem_ir::{CacheRow, Dtype};
    (trace.caches.iter())
        .zip(frame_caches(trace))
        .map(|(row, framed)| match row {
            CacheRow::State { dtype, .. } if framed || *dtype == Dtype::I32 => *dtype,
            _ => Dtype::F32,
        })
        .collect()
}

/// Which cache rows of `trace` hold the frames a convolution carries.
fn frame_caches(trace: &poem_ir::Trace) -> Vec<bool> {
    use poem_ir::{Conv, Def, Operation};
    let mut framed = vec![false; trace.caches.len()];
    for node in &trace.nodes {
        let cache = match &node.op {
            Operation::Conv(Conv::Conv3d { cache, .. }) => *cache,
            Operation::Conv(Conv::CacheStore { cache, .. }) => Some(*cache),
            _ => None,
        };
        if let Some(Def::Cache(row)) = cache
            .and_then(|v| trace.values.get(v.0 as usize))
            .map(|d| &d.def)
            && let Some(seen) = framed.get_mut(*row as usize)
        {
            *seen = true;
        }
    }
    framed
}

fn frame_caches_only(trace: &poem_ir::Trace) -> bool {
    let states: Vec<bool> = (trace.caches.iter())
        .zip(frame_caches(trace))
        .filter(|(row, _)| matches!(row, poem_ir::CacheRow::State { .. }))
        .map(|(_, framed)| framed)
        .collect();
    !states.is_empty() && states.iter().all(|framed| *framed)
}
