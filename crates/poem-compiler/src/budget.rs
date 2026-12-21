#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Budget {
    pub max_lanes: u32,
    pub max_tokens: u32,
    pub buckets: Vec<u32>,
    pub max_adapters: u32,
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
            max_adapters: 0,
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
            poem_ir::Operation::Extern(_) => self.linear,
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

/// The most voxel rows whose working set `bytes_at` keeps within `room`, the
/// voxel ceiling a load derives where none is stated. Past the rows the
/// tokens' working set hides, it grows about linearly in the ceiling: two
/// probes aim, and a few steps settle.
pub fn voxels_within(room: u64, floor: u32, bytes_at: impl Fn(u32) -> u64) -> u32 {
    // The rows `left` bytes hold at `slope` bytes a `probe` rows, the
    // fraction kept: a slope past what is left still aims part of a probe.
    let aimed = |left: u64, slope: u64, probe: u32| -> u64 {
        u64::try_from(u128::from(left) * u128::from(probe) / u128::from(slope.max(1)))
            .unwrap_or(u64::MAX)
    };
    let floor = floor.max(1);
    let mut probe = floor.max(1 << 12);
    let mut voxels = loop {
        let (low, high) = (bytes_at(probe), bytes_at(probe.saturating_mul(2)));
        if high > room || probe >= 1 << 30 {
            break match high.checked_sub(low) {
                Some(slope) if slope > 0 && room > low => {
                    u32::try_from(u64::from(probe).saturating_add(aimed(room - low, slope, probe)))
                        .unwrap_or(u32::MAX)
                }
                _ => probe,
            };
        }
        if high > low {
            let more = aimed(room - high, high - low, probe);
            break u32::try_from((u64::from(probe) * 2).saturating_add(more)).unwrap_or(u32::MAX);
        }
        probe *= 2;
    };
    while voxels > floor && bytes_at(voxels) > room {
        voxels = (voxels - voxels / 8).max(floor);
    }
    voxels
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

/// The frame-cache slots `room` holds; a fire then carries no more clips
/// than they seat `frames_in_flight` fires deep.
///
/// # Errors
///
/// A `room` holding fewer than `least` slots, refused by name: seating
/// `least` anyway would commit past the card.
pub fn fit_frame_slots(
    trace: &poem_ir::Trace,
    voxels: Option<&mut VoxelLadder>,
    room: u64,
    least: u32,
    frames_in_flight: u8,
) -> Result<u32, String> {
    let slot: u64 = trace
        .caches
        .iter()
        .filter_map(|row| match row {
            poem_ir::CacheRow::State { slab, dtype, .. } => {
                Some(slab.iter().product::<u64>() * crate::arena::elem_bytes(*dtype).unwrap_or(2))
            }
            poem_ir::CacheRow::Kv { .. } => None,
        })
        .sum();
    let slots = u32::try_from(room / slot.max(1)).unwrap_or(u32::MAX);
    if slots < least {
        return Err(frame_slots_short(slots, least, slot, room));
    }
    if let Some(ladder) = voxels {
        let clips = (slots / u32::from(frames_in_flight.max(1))).max(1);
        ladder.max_clips = ladder.max_clips.min(clips);
    }
    Ok(slots)
}

fn frame_slots_short(slots: u32, least: u32, slot: u64, room: u64) -> String {
    format!(
        "the frame caches' room ({} MiB) holds {slots} slot(s) of {} MiB, under the {least} a \
         load seats at least: this card cannot carry the model's frame caches",
        room >> 20,
        slot.div_ceil(1 << 20),
    )
}

fn frame_caches_only(trace: &poem_ir::Trace) -> bool {
    use poem_ir::{CacheRow, Conv, Def, Operation};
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
    let states: Vec<bool> = trace
        .caches
        .iter()
        .zip(&framed)
        .filter(|(row, _)| matches!(row, CacheRow::State { .. }))
        .map(|(_, framed)| *framed)
        .collect();
    !states.is_empty() && states.iter().all(|framed| *framed)
}
