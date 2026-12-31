use std::collections::HashSet;

use crate::engine::completion::CellPtr;
use crate::engine::{FrameFire, SchedulerLimits, StepFire};
use crate::scheduler::ProcessId;

use super::fire_plan;
use super::stats::SchedulerStats;
use super::worker::PendingRequest;

pub(crate) struct StepBuild {
    pub(crate) lanes: Vec<::engine::Lane>,
    pub(crate) media: Vec<engine::fire::StepMedia>,
    pub(crate) voxels: Vec<engine::fire::StepVoxels>,
    pub(crate) instance_ids: Vec<::engine::InstanceId>,
    pub(crate) boundary_programs: Vec<bool>,
    pub(crate) member_lane_indptr: Vec<u32>,
    pub(crate) terminal_cells: Vec<CellPtr>,
    pub(crate) completions: Vec<crate::engine::WorkItemCompletion>,
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct RequestCapacityUsage {
    pub(crate) forward_requests: usize,
    pub(crate) forward_tokens: usize,
    /// The recurrent rows the request carries unfolded into its fire: a
    /// step carries no more than its rung's tokens of them, as of its own
    /// rows ([`::engine::fire::rung_holds`]).
    pub(crate) carried_rows: usize,
    /// The buffered recurrent rows its lanes replay, a decode lane's
    /// included ([`crate::engine::FireRequest::replayed`]).
    pub(crate) replayed_rows: usize,
    pub(crate) page_refs: usize,
    /// The rows the request's sequence lanes read out
    /// ([`crate::engine::FireRequest::sequence_readouts`]): what the engine's
    /// fixed readout store holds them to. A float lane's rows land through
    /// the engine's readout landing and are not counted.
    pub(crate) readouts: usize,
    /// The rows every lane of the request reads out through the engine's
    /// table of readout rows, its float lanes' included, and one of a lane
    /// read at its own rows (an encoder's, an embedding's)
    /// ([`crate::engine::FireRequest::readouts`]): what a plane the program
    /// carves at its readouts ceiling holds one fire to,
    /// `max_plane_readouts`, as the load holds one fire's rows to
    /// `max_forward_tokens`.
    pub(crate) plane_readouts: usize,
    /// The images and patch rows carried in `FireRequest::media`.
    pub(crate) images: usize,
    pub(crate) patch_rows: usize,
    /// The voxel clips and voxel rows carried in `FireRequest::voxels`.
    pub(crate) clips: usize,
    pub(crate) voxel_rows: usize,
    /// The voxel rows a fire of its voxel lanes' classes carries at most
    /// (`pipeline::fire::voxel_ceiling`); 0 where it carries none, or no
    /// model is registered (a scheduler built in a test).
    pub(crate) voxel_ceiling: usize,
    /// The token rows of a fire its lanes' classes are in, at most
    /// (`poem_ir::LaneClass::fire_rows`); 0 where none states them.
    pub(crate) row_ceiling: usize,
    /// The recurrent-state snapshots its lanes land inside the fire
    /// (`Lane::rs_snapshots`): a step lands no more than the engine's body
    /// holds ([`snapshot_cap`]), else it walks with no recorded body.
    pub(crate) snapshots: usize,
    /// The attention-mask bits its lanes stating masks stage
    /// ([`mask_bits`]): a step stages no more than the engine's
    /// `max_mask_bits` of them.
    pub(crate) mask_bits: usize,
}

/// The mask bits `lanes` stage, the lanes stating a mask: a plane of a
/// lane's rows by its buffer and its rows ([`::engine::fire::Lane::mask`]).
pub(crate) fn mask_bits<'a>(lanes: impl IntoIterator<Item = &'a ::engine::fire::Lane>) -> usize {
    lanes
        .into_iter()
        .filter(|lane| lane.mask.is_some() && !lane.kv_less)
        .map(|lane| {
            let rows = lane.tokens.len() as u64;
            let buffer = u64::from(lane.kv.held.saturating_sub(lane.kv.folded));
            usize::try_from(rows.saturating_mul(buffer.saturating_add(rows))).unwrap_or(usize::MAX)
        })
        .fold(0usize, usize::saturating_add)
}

/// The rows a step of members of ceilings `a` and `b` carries: the least
/// stated (0: none states one, no bound).
fn least_ceiling(a: usize, b: usize) -> usize {
    match (a, b) {
        (0, 0) => usize::MAX,
        (0, x) | (x, 0) => x,
        (x, y) => x.min(y),
    }
}

pub(crate) fn request_capacity_usage(req: &PendingRequest, page_size: u32) -> RequestCapacityUsage {
    let forward_requests = req.wire_row_count().max(1);
    let _ = page_size;
    let images = req
        .request
        .media
        .iter()
        .map(|m| m.rows.len())
        .fold(0usize, usize::saturating_add);
    let patch_rows = req
        .request
        .media
        .iter()
        .map(|m| m.payload_rows() as usize)
        .fold(0usize, usize::saturating_add);
    let clips = req
        .request
        .voxels
        .iter()
        .map(|v| v.clips.len())
        .fold(0usize, usize::saturating_add);
    let voxel_rows = req
        .request
        .voxels
        .iter()
        .map(|v| usize::try_from(v.voxels()).unwrap_or(usize::MAX))
        .fold(0usize, usize::saturating_add);
    // Admission refused a voxel lane of no class (`admit_pass_voxels`).
    let voxel_ceiling = crate::model::registered()
        .and_then(|model| {
            crate::pipeline::fire::voxel_ceiling(&req.request, model.classes())
                .ok()
                .flatten()
        })
        .map_or(0, |rows| usize::try_from(rows).unwrap_or(usize::MAX));
    let row_ceiling = crate::model::registered()
        .and_then(|model| crate::pipeline::fire::row_ceiling(&req.request, model.classes()))
        .map_or(0, |rows| rows as usize);

    RequestCapacityUsage {
        forward_requests,
        forward_tokens: req.request.tokens(),
        carried_rows: req.request.carried as usize,
        replayed_rows: req.request.replayed as usize,
        page_refs: req.request.pages().count(),
        readouts: req.request.sequence_readouts(),
        plane_readouts: req.request.readouts(),
        images,
        patch_rows,
        clips,
        voxel_rows,
        voxel_ceiling,
        row_ceiling,
        snapshots: req
            .request
            .lanes
            .iter()
            .map(|lane| lane.rs_snapshots.len())
            .fold(0usize, usize::saturating_add),
        mask_bits: mask_bits(req.request.lanes.iter().map(|lane| &lane.lane)),
    }
}

/// The snapshots one step lands where its body was recorded
/// (`EtaCaps::step_snapshots`); 0, no bound (an engine that stages each
/// lane's snapshots in a table of its own; a scheduler built in a test has
/// no model).
fn snapshot_cap() -> usize {
    crate::model::registered().map_or(0, |model| model.eta_caps().step_snapshots as usize)
}

pub(crate) struct AdmissionLimits {
    page_size: u32,
    limits: SchedulerLimits,
}

impl AdmissionLimits {
    pub(crate) fn new(limits: SchedulerLimits, page_size: u32) -> Self {
        Self { page_size, limits }
    }

    pub(crate) fn single_request_limit_error(&self, req: &PendingRequest) -> Option<String> {
        let usage = request_capacity_usage(req, self.page_size);
        if usage.forward_requests > self.limits.max_forward_requests {
            return Some(format!(
                "forward request has {} resolved rows, exceeding engine limit {}",
                usage.forward_requests, self.limits.max_forward_requests
            ));
        }
        if usage.forward_tokens > self.limits.max_forward_tokens {
            return Some(format!(
                "forward request has {} forward tokens, exceeding engine limit {}",
                usage.forward_tokens, self.limits.max_forward_tokens
            ));
        }
        // (a pass of a class the widest fires are laid without)
        if usage.row_ceiling > 0 && usage.forward_tokens > usage.row_ceiling {
            return Some(crate::planner::lead_code(
                crate::planner::NEVER_FITS,
                format!(
                    "forward request of instance {} has {} forward tokens, exceeding the {} a \
                     fire of its classes holds",
                    req.instance_id.0, usage.forward_tokens, usage.row_ceiling
                ),
            ));
        }
        // Sequence lanes reading out more than the readout store holds: no
        // fire, however narrow, seats them. Their bind refuses them first
        // (`SharedPool::readouts_refused`); this names a request that came
        // past it. A float lane's rows (an encoder's, an embedding's every
        // row) are not counted: they land through the engine's readout
        // landing whatever the store holds.
        if self.limits.readout_store > 0 && usage.readouts > self.limits.readout_store {
            return Some(format!(
                "forward request of instance {} reads out {} rows, more than the {} rows \
                 the engine's readout store holds for a fire",
                req.instance_id.0, usage.readouts, self.limits.readout_store
            ));
        }
        // Lanes reading out more rows than the load reserved for one fire's
        // readout plane: no step seats them, as no step seats a request past
        // the tokens one fire carries.
        if self.limits.max_plane_readouts > 0
            && usage.plane_readouts > self.limits.max_plane_readouts
        {
            return Some(format!(
                "forward request of instance {} reads out {} rows, more than the {} rows \
                 the load reserved for one fire's readout plane",
                req.instance_id.0, usage.plane_readouts, self.limits.max_plane_readouts
            ));
        }
        if usage.page_refs > self.limits.max_page_refs {
            return Some(format!(
                "forward request has {} page refs, exceeding engine limit {}",
                usage.page_refs, self.limits.max_page_refs
            ));
        }
        if self.limits.max_images > 0 && usage.images > self.limits.max_images {
            return Some(format!(
                "forward request of instance {} carries {} images, exceeding engine limit {}",
                req.instance_id.0, usage.images, self.limits.max_images
            ));
        }
        if self.limits.max_patch_rows > 0 && usage.patch_rows > self.limits.max_patch_rows {
            return Some(format!(
                "forward request of instance {} carries {} patch rows, exceeding engine limit {}",
                req.instance_id.0, usage.patch_rows, self.limits.max_patch_rows
            ));
        }
        if self.limits.max_clips > 0 && usage.clips > self.limits.max_clips {
            return Some(format!(
                "forward request of instance {} carries {} voxel clips, exceeding engine limit {}",
                req.instance_id.0, usage.clips, self.limits.max_clips
            ));
        }
        // The same refusal as admission's (`pipeline::fire::admit_pass_voxels`),
        // led by its code: the request is too large for this deployment.
        if usage.voxel_ceiling > 0 && usage.voxel_rows > usage.voxel_ceiling {
            return Some(crate::planner::lead_code(
                crate::planner::NEVER_FITS,
                format!(
                    "forward request of instance {} carries {} voxel rows, exceeding the {} a \
                     fire of its classes holds",
                    req.instance_id.0, usage.voxel_rows, usage.voxel_ceiling
                ),
            ));
        }
        // Lanes stating masks past what the engine's staging holds a fire:
        // a lone masked lane's pass is cut to it (`pipeline::fire::rows::
        // mask_share`), so this names lanes stating masks together.
        if self.limits.max_mask_bits > 0 && usage.mask_bits > self.limits.max_mask_bits {
            return Some(format!(
                "forward request of instance {} stages {} attention-mask bits over its lanes, \
                 more than the {} one fire's staging holds",
                req.instance_id.0, usage.mask_bits, self.limits.max_mask_bits
            ));
        }
        // A request whose lanes alone make a step outside the set the load
        // stated. A request here is one piece of its pass, already cut to a
        // fire (`pipeline::fire::pass_pieces`): a long prompt arrives as
        // pieces, each inside the set. What is refused is a piece the cut
        // could not bring inside it, a step no bound above names (its
        // sequence readouts past the rows one fire reads out, a buffered
        // step on a load with no rs list, a lane attachment the load does
        // not serve); the gap names which.
        if let Some(shapes) = self.limits.shapes
            && let Err(gap) = shapes.holds(&composition(req))
        {
            return Some(format!(
                "forward request of instance {} is a step no cut makes smaller and no stated \
                 shape holds: {gap}",
                req.instance_id.0
            ));
        }
        None
    }
}

/// The step composition `request`'s lanes make ([`::engine::StepComposition`]).
fn composition(request: &PendingRequest) -> ::engine::StepComposition {
    ::engine::StepComposition::of(request.request.lanes.iter().map(|lane| &lane.lane))
}

/// The stated buffered rung `request`'s step pads up to where its lanes
/// buffer ([`crate::engine::FireRequest::pads_to`]): the rung of the stated
/// shape holding it, buffered steps running at the load's buffered rungs
/// ([`::engine::StepFacts::buffered_rungs`]). 0 where its lanes fold or the
/// limits state no set.
pub(crate) fn pads_to(request: &PendingRequest, shapes: Option<&::engine::StepShapes>) -> u32 {
    let step = composition(request);
    if step.treatment != ::engine::Treatment::Buffers {
        return 0;
    }
    shapes
        .and_then(|shapes| shapes.shape_of(&step).map(|at| shapes.shapes[at].rung))
        .unwrap_or(0)
}

/// The set a step is checked against under the contract check: the load's
/// stated one; in a test building its limits by hand, the one the runtime's
/// rules form over those limits, every rung one fire wide, buffering.
fn checked_shapes(
    limits: &SchedulerLimits,
) -> Option<std::borrow::Cow<'static, ::engine::StepShapes>> {
    if let Some(shapes) = limits.shapes {
        return Some(std::borrow::Cow::Borrowed(shapes));
    }
    #[cfg(test)]
    {
        let count = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
        let facts = ::engine::StepFacts {
            rungs: Vec::new(),
            max_lanes: count(limits.max_forward_requests),
            max_tokens: count(limits.max_forward_tokens),
            max_readouts: count(limits.max_readouts),
            buffers: true,
            attachments: ::engine::Attachments::served(true, true, true),
            mixed: ::engine::MixedLanes::Any,
        };
        Some(std::borrow::Cow::Owned(::engine::StepShapes::of(
            &::engine::StepRules::runtime(),
            &facts,
        )))
    }
    #[cfg(not(test))]
    None
}

/// The contract check on a formed step ([`::engine::shapes::check_on`]):
/// a composition outside the stated set is a contract bug, named with the
/// composition and the nearest stated shapes.
fn check_step(lanes: &[::engine::Lane], limits: &SchedulerLimits) {
    if !::engine::shapes::check_on() {
        return;
    }
    let Some(shapes) = checked_shapes(limits) else {
        return;
    };
    if let Err(gap) = shapes.holds(&::engine::StepComposition::of(lanes)) {
        panic!("{gap}");
    }
}

/// The stated shape a step of `group` is of, as the fire carries it
/// (CONTRACT-BC 24): what [`::engine::StepShapes::shape_of`] answers for the
/// composition its members make, the one `StepGroup::accepts` held to the
/// set. `Ok(None)` where the limits state no set. A step no stated shape
/// holds is a runtime bug (the builder forms none): its gap, named.
fn stated_shape(
    group: &[Box<PendingRequest>],
    limits: &SchedulerLimits,
) -> Result<Option<::engine::FireShape>, ::engine::StepGap> {
    let Some(shapes) = limits.shapes else {
        return Ok(None);
    };
    let step = group
        .iter()
        .fold(::engine::StepComposition::default(), |step, request| {
            step.with(composition(request))
        });
    shapes.fire_shape(&step).map(Some)
}

/// The stated shape a step of `lanes` is of in `shapes`, stated again once
/// members are stripped from a formed step (`scheduler::lane`); `Ok(None)`
/// where no set is stated.
pub(crate) fn restated_shape(
    shapes: Option<&::engine::StepShapes>,
    lanes: &[::engine::Lane],
) -> Result<Option<::engine::FireShape>, ::engine::StepGap> {
    shapes.map_or(Ok(None), |shapes| {
        shapes
            .fire_shape(&::engine::StepComposition::of(lanes))
            .map(Some)
    })
}

/// The verify classes of `request`'s lanes ([`crate::model::Model::verify_class`]),
/// sorted: a step holds requests of one such set, the empty one for every
/// request that verifies nothing.
fn verifies(request: &PendingRequest) -> Vec<usize> {
    let Some(model) = crate::model::registered() else {
        return Vec::new();
    };
    let mut classes: Vec<usize> = request
        .request
        .lanes
        .iter()
        .filter_map(|lane| model.verify_class(lane.word))
        .collect();
    classes.sort_unstable();
    classes.dedup();
    classes
}

#[derive(Default)]
pub(crate) struct StepGroup {
    instances: HashSet<::engine::InstanceId>,
    verifies: Vec<usize>,
    /// The words of its lanes that carry clips ([`clip_words`]).
    clip_words: Vec<u64>,
    pipelines: HashSet<ProcessId>,
    /// The ring ends its fires move: a second fire moving one of them goes
    /// a step later, so a ring's cursor moves once a step at each end.
    ring_ends: HashSet<RingEnd>,
    forward_requests: usize,
    forward_tokens: usize,
    carried_rows: usize,
    replayed_rows: usize,
    page_refs: usize,
    /// The rows its members' sequence lanes read out: no more than the
    /// engine's `max_readouts`, its fixed readout store's rows under its
    /// ceiling ([`SchedulerLimits::read_out_by`]).
    readouts: usize,
    /// The rows every lane of its members reads out, their float lanes'
    /// included: no more than `max_plane_readouts`, where the program
    /// carves a plane at its readouts ceiling.
    plane_readouts: usize,
    images: usize,
    patch_rows: usize,
    clips: usize,
    voxel_rows: usize,
    /// The least of its members' voxel ceilings (0: none carries voxels).
    voxel_ceiling: usize,
    /// The least of its members' row ceilings (0: none states one).
    row_ceiling: usize,
    /// The snapshots its members land: no more than [`snapshot_cap`].
    snapshots: usize,
    /// The mask bits its members' lanes stating masks stage.
    mask_bits: usize,
    /// Lanes taken, and whether any decodes: a step of prompts only holds
    /// no more than `prefill_lanes`.
    lanes: usize,
    decoding: bool,
    /// Every member's rs scratch compact, and the widest rung any asked
    /// ([`crate::engine::FireRequest::replay_rung`]): the step's members
    /// together fit that rung's replay scratch.
    incompact: bool,
    replay_rungs: Option<crate::store::shared::Replays>,
    /// The composition its members make ([`::engine::StepComposition`]): a
    /// member joins only where the step stays inside the load's stated set.
    composition: ::engine::StepComposition,
}

/// Whether `request` has a lane decoding (a row of its own, or none the
/// host states), rather than prompts alone.
fn decodes(request: &PendingRequest) -> bool {
    request
        .request
        .lanes
        .iter()
        .any(|lane| lane.tokens.len() <= 1)
}

/// The words of `request`'s lanes that carry clips, each once.
fn clip_words(request: &PendingRequest) -> Vec<u64> {
    let mut words: Vec<u64> = Vec::new();
    for voxels in &request.request.voxels {
        let Some(lane) = request.request.lanes.get(voxels.lane as usize) else {
            continue;
        };
        if !words.contains(&lane.lane.word) {
            words.push(lane.lane.word);
        }
    }
    words
}

/// One end of a ring: where its fires take (the head) or put (the tail).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct RingEnd {
    channel: ::engine::ChannelId,
    tail: bool,
}

/// The ring ends `request` moves.
fn ring_ends(request: &PendingRequest) -> impl Iterator<Item = RingEnd> + '_ {
    request.request.ring_moves.iter().flat_map(|ring| {
        [(false, ring.takes), (true, ring.puts)]
            .into_iter()
            .filter(|&(_, moved)| moved)
            .map(|(tail, _)| RingEnd {
                channel: ring.channel,
                tail,
            })
    })
}

impl StepGroup {
    pub(crate) fn accepts(
        &self,
        request: &PendingRequest,
        limits: SchedulerLimits,
        page_size: u32,
    ) -> bool {
        if self.instances.contains(&request.instance_id) {
            return false;
        }
        if request
            .pipeline_id
            .is_some_and(|pid| self.pipelines.contains(&pid))
        {
            return false;
        }
        if ring_ends(request).any(|end| self.ring_ends.contains(&end)) {
            return false;
        }
        if self.forward_requests == 0 {
            return true;
        }
        if verifies(request) != self.verifies {
            return false;
        }
        let usage = request_capacity_usage(request, page_size);
        // A member carrying images takes a step of its own: the engine
        // replays a recorded body only for a lone one-image fire, and walks
        // a step mixing images with other members eagerly, every lane in it
        // waiting out the slower step.
        if usage.images > 0 || self.images > 0 {
            return false;
        }
        // The engine seats one voxel class a fire: a member carrying clips
        // of another word than the step's clips goes in a later step.
        if let Some(first) = self.clip_words.first()
            && clip_words(request).iter().any(|word| word != first)
        {
            return false;
        }
        // Prompts only, past what the engine carries a body for: refused
        // until a decoding lane joins.
        let lanes = self.lanes.saturating_add(request.request.lanes.len());
        if limits.prefill_lanes > 0
            && !self.decoding
            && !decodes(request)
            && lanes > limits.prefill_lanes
        {
            return false;
        }
        // Its members' replay together fits the rung their rows together
        // pick (the step's own rung, by width as ever): a fire whose rs
        // scratch that rung would not hold goes in a later step.
        if self.forward_requests > 0 && !self.replay_holds(request) {
            return false;
        }
        // The step it would make is one the load stated: else it goes in a
        // later step, and this one is formed without it.
        // A buffered step pads up to its stated buffered rung: it stays
        // within the activation rung the step may take, else the member goes
        // in a later step (each member's own pad it asked at admission,
        // `FireRequest::pads_to`).
        if let Some(shapes) = limits.shapes {
            match shapes.shape_of(&self.composition.with(composition(request))) {
                None => return false,
                Some(at)
                    if shapes.shapes[at].treatment == ::engine::Treatment::Buffers
                        && shapes.shapes[at].rung as usize > limits.max_forward_tokens =>
                {
                    return false;
                }
                Some(_) => {}
            }
        }
        self.forward_requests.saturating_add(usage.forward_requests) <= limits.max_forward_requests
            && self.forward_tokens.saturating_add(usage.forward_tokens) <= limits.max_forward_tokens
            // A step holding a lane of a class the widest fires are laid
            // without is as narrow as that class's fires.
            && self.forward_tokens.saturating_add(usage.forward_tokens)
                <= least_ceiling(self.row_ceiling, usage.row_ceiling)
            && self.carried_rows.saturating_add(usage.carried_rows) <= limits.max_forward_tokens
            // What the engine's replay table holds a step: a fire that
            // would carry more goes in a step after (never alone: a step's
            // first request is admitted whatever it replays).
            && (limits.max_replayed_rows == 0
                || self.forward_requests == 0
                || self.replayed_rows.saturating_add(usage.replayed_rows)
                    <= limits.max_replayed_rows)
            && self.page_refs.saturating_add(usage.page_refs) <= limits.max_page_refs
            && (limits.max_readouts == 0
                || self.readouts.saturating_add(usage.readouts) <= limits.max_readouts)
            && (limits.max_plane_readouts == 0
                || self.plane_readouts.saturating_add(usage.plane_readouts)
                    <= limits.max_plane_readouts)
            && (limits.max_images == 0
                || self.forward_requests == 0
                || self.images.saturating_add(usage.images) <= limits.max_images)
            && (limits.max_patch_rows == 0
                || self.forward_requests == 0
                || self.patch_rows.saturating_add(usage.patch_rows) <= limits.max_patch_rows)
            && (limits.max_clips == 0
                || self.forward_requests == 0
                || self.clips.saturating_add(usage.clips) <= limits.max_clips)
            // A fire of several voxel classes carries the least of their rows.
            && (self.forward_requests == 0
                || usage.voxel_rows == 0
                || self.voxel_rows.saturating_add(usage.voxel_rows)
                    <= least_ceiling(self.voxel_ceiling, usage.voxel_ceiling))
            // The masks the engine's staging holds a fire: a member stating
            // more goes in a step after.
            && (limits.max_mask_bits == 0
                || self.forward_requests == 0
                || self.mask_bits.saturating_add(usage.mask_bits) <= limits.max_mask_bits)
            // Snapshots past what a body holds would walk the whole step
            // eagerly: the member goes in a later step instead.
            && (usage.snapshots == 0
                || self.forward_requests == 0
                || self.snapshots.saturating_add(usage.snapshots) <= snapshot_cap()
                || snapshot_cap() == 0)
    }

    /// Whether a step holding `request` too keeps its members' replay
    /// within the rung their rows together pick ([`::engine::fire::rung_holds`]'s
    /// carried and scratch bounds; its own rows are what picked it). A step
    /// none of whose members carries recurrent state holds any.
    fn replay_holds(&self, request: &PendingRequest) -> bool {
        let Some(rungs) = self
            .replay_rungs
            .as_ref()
            .or(request.request.replay_rungs.as_ref())
        else {
            return true;
        };
        let usage = request_capacity_usage(request, 0);
        let count = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
        let own = count(self.forward_tokens.saturating_add(usage.forward_tokens));
        let Some((_, rung)) = rungs.iter().find(|&&(tokens, _)| tokens >= own) else {
            // Past every rung: the step's other bounds hold it.
            return true;
        };
        let rows = ::engine::ReplayRows::of_sums(
            own,
            count(self.carried_rows.saturating_add(usage.carried_rows)),
            count(self.replayed_rows.saturating_add(usage.replayed_rows)),
            count(self.lanes.saturating_add(request.request.lanes.len())),
            !self.incompact && request.request.scratch_compact,
        );
        !matches!(
            ::engine::fire::rung_holds(rung, rows),
            Err(past) if past.bound != ::engine::ReplayBound::Own
        )
    }

    pub(crate) fn push(
        &mut self,
        request: &PendingRequest,
        limits: SchedulerLimits,
        page_size: u32,
    ) -> bool {
        let usage = request_capacity_usage(request, page_size);
        if self.forward_requests == 0 {
            self.verifies = verifies(request);
        }
        for word in clip_words(request) {
            if !self.clip_words.contains(&word) {
                self.clip_words.push(word);
            }
        }
        self.instances.insert(request.instance_id);
        if let Some(pid) = request.pipeline_id {
            self.pipelines.insert(pid);
        }
        self.ring_ends.extend(ring_ends(request));
        self.forward_requests = self.forward_requests.saturating_add(usage.forward_requests);
        self.forward_tokens = self.forward_tokens.saturating_add(usage.forward_tokens);
        self.carried_rows = self.carried_rows.saturating_add(usage.carried_rows);
        self.replayed_rows = self.replayed_rows.saturating_add(usage.replayed_rows);
        self.page_refs = self.page_refs.saturating_add(usage.page_refs);
        self.readouts = self.readouts.saturating_add(usage.readouts);
        self.plane_readouts = self.plane_readouts.saturating_add(usage.plane_readouts);
        self.images = self.images.saturating_add(usage.images);
        self.patch_rows = self.patch_rows.saturating_add(usage.patch_rows);
        self.clips = self.clips.saturating_add(usage.clips);
        self.voxel_rows = self.voxel_rows.saturating_add(usage.voxel_rows);
        if usage.voxel_ceiling > 0 {
            self.voxel_ceiling = match self.voxel_ceiling {
                0 => usage.voxel_ceiling,
                held => held.min(usage.voxel_ceiling),
            };
        }
        self.row_ceiling = match least_ceiling(self.row_ceiling, usage.row_ceiling) {
            usize::MAX => 0,
            rows => rows,
        };
        self.snapshots = self.snapshots.saturating_add(usage.snapshots);
        self.mask_bits = self.mask_bits.saturating_add(usage.mask_bits);
        if self.replay_rungs.is_none() {
            self.replay_rungs.clone_from(&request.request.replay_rungs);
        }
        if request.request.replay_rungs.is_some() {
            self.incompact |= !request.request.scratch_compact;
        }
        self.lanes = self.lanes.saturating_add(request.request.lanes.len());
        self.composition = self.composition.with(composition(request));
        self.decoding |= decodes(request);
        (limits.prefill_lanes > 0 && !self.decoding && self.lanes >= limits.prefill_lanes)
            || self.forward_requests >= limits.max_forward_requests
            || self.forward_tokens >= limits.max_forward_tokens
            || self.carried_rows >= limits.max_forward_tokens
            || (limits.max_replayed_rows > 0 && self.replayed_rows >= limits.max_replayed_rows)
            || self.page_refs >= limits.max_page_refs
            || (limits.max_readouts > 0 && self.readouts >= limits.max_readouts)
            || (limits.max_plane_readouts > 0 && self.plane_readouts >= limits.max_plane_readouts)
            || (limits.max_images > 0 && self.images >= limits.max_images)
            || (limits.max_patch_rows > 0 && self.patch_rows >= limits.max_patch_rows)
            || (limits.max_clips > 0 && self.clips >= limits.max_clips)
            || (self.voxel_ceiling > 0 && self.voxel_rows >= self.voxel_ceiling)
            || (self.row_ceiling > 0 && self.forward_tokens >= self.row_ceiling)
            || (limits.max_mask_bits > 0 && self.mask_bits >= limits.max_mask_bits)
    }
}

/// The step `requests` make, their lanes, media and voxels moved into it:
/// a posted request is kept for its completion and its counts alone, so a
/// lane's slot tables are neither copied for the fire nor freed as the frame
/// retires, both on the path from one decode step to the next.
pub(crate) fn build_batch_request(
    requests: &mut [Box<PendingRequest>],
    page_size: u32,
    stats: &SchedulerStats,
) -> StepBuild {
    let _ = page_size;
    crate::probe_fire!(stats.fire.execute.batch_build_us, {
        let mut lanes = Vec::with_capacity(requests.len());
        let mut instance_ids = Vec::with_capacity(requests.len());
        let mut boundary_programs = Vec::with_capacity(requests.len());
        let mut terminal_cells = Vec::with_capacity(requests.len());
        let mut completions = Vec::with_capacity(requests.len());
        let mut member_lane_indptr = Vec::with_capacity(requests.len() + 1);
        member_lane_indptr.push(0);
        let mut media: Vec<engine::fire::StepMedia> = Vec::new();
        let mut voxels: Vec<engine::fire::StepVoxels> = Vec::new();
        // Group ids renumber past earlier members', so two passes' groups never merge.
        let mut groups = 0u32;
        for req in requests.iter_mut() {
            let fires_after = req
                .frame
                .map(|stamp| stamp.fires.saturating_sub(stamp.slot + 1));
            boundary_programs.push(req.request.boundary_program);
            instance_ids.push(req.instance_id);
            terminal_cells.push(req.completion.terminal_cell_ptr());
            completions.push(req.completion.clone());
            let base = u32::try_from(lanes.len()).unwrap_or(u32::MAX);
            let mut own: Vec<u32> = Vec::new();
            // Each lane moves into the step; its page ids stay with the
            // request, which a fire refused for placement goes again by
            // once its lanes come back from the step (`restore_lanes`).
            lanes.extend(req.request.lanes.iter_mut().map(|fire_lane| {
                let mut lane = std::mem::take(&mut fire_lane.lane);
                lane.fires_after = fires_after;
                lane.group = lane.group.map(|id| {
                    let local = own.iter().position(|&seen| seen == id).unwrap_or_else(|| {
                        own.push(id);
                        own.len() - 1
                    });
                    groups + u32::try_from(local).unwrap_or(u32::MAX)
                });
                lane
            }));
            groups = groups.saturating_add(u32::try_from(own.len()).unwrap_or(u32::MAX));
            member_lane_indptr.push(u32::try_from(lanes.len()).unwrap_or(u32::MAX));
            media.extend(
                std::mem::take(&mut req.request.media)
                    .into_iter()
                    .map(|mut row| {
                        row.lane = row.lane.saturating_add(base);
                        row
                    }),
            );
            voxels.extend(
                std::mem::take(&mut req.request.voxels)
                    .into_iter()
                    .map(|mut row| {
                        row.lane = row.lane.saturating_add(base);
                        row
                    }),
            );
        }
        StepBuild {
            lanes,
            media,
            voxels,
            instance_ids,
            boundary_programs,
            member_lane_indptr,
            terminal_cells,
            completions,
        }
    })
}

/// Puts back into `requests` what the build moved out of them into
/// `steps` (a frame the engine refused for where state lies before any of
/// its steps ran): each fire's lanes into the page shells it kept, and its
/// media and voxels, found by its own completion. Says, per request,
/// whether it came back: a fire a refused lane took out of the frame
/// (failed alone) is in no step, and goes nowhere again.
pub(crate) fn restore_lanes(
    requests: &mut [Box<PendingRequest>],
    steps: Vec<StepFire>,
) -> Vec<bool> {
    let mut restored = vec![false; requests.len()];
    for step in steps {
        let ::engine::Step {
            lanes,
            media,
            voxels,
            ..
        } = step.submission;
        let members = step.member_lanes.len().saturating_sub(1);
        let member_of = |lane: u32| {
            step.member_lanes[..members]
                .partition_point(|&start| start <= lane)
                .saturating_sub(1)
        };
        let mut media_of: Vec<Vec<engine::fire::StepMedia>> = vec![Vec::new(); members];
        for row in media {
            if members > 0 {
                media_of[member_of(row.lane)].push(row);
            }
        }
        let mut voxels_of: Vec<Vec<engine::fire::StepVoxels>> = vec![Vec::new(); members];
        for row in voxels {
            if members > 0 {
                voxels_of[member_of(row.lane)].push(row);
            }
        }
        let mut lanes = lanes.into_iter();
        for member in 0..members {
            let span = (step.member_lanes[member + 1] - step.member_lanes[member]) as usize;
            let own: Vec<::engine::Lane> = lanes.by_ref().take(span).collect();
            let Some(completion) = step.completions.get(member) else {
                continue;
            };
            let Some(at) = (0..requests.len())
                .find(|&at| !restored[at] && requests[at].completion.same_request(completion))
            else {
                continue;
            };
            let request = &mut requests[at].request;
            if request.lanes.len() != own.len() {
                debug_assert!(
                    false,
                    "a fire's lanes come back {} for the {} it was built with",
                    own.len(),
                    request.lanes.len()
                );
                continue;
            }
            for (shell, lane) in request.lanes.iter_mut().zip(own) {
                shell.lane = lane;
            }
            let base = step.member_lanes[member];
            request.media = std::mem::take(&mut media_of[member])
                .into_iter()
                .map(|mut row| {
                    row.lane -= base;
                    row
                })
                .collect();
            request.voxels = std::mem::take(&mut voxels_of[member])
                .into_iter()
                .map(|mut row| {
                    row.lane -= base;
                    row
                })
                .collect();
            restored[at] = true;
        }
    }
    restored
}

/// Whether the last frame formed carried a prompt row (a member decoding
/// no lane) beside a decoding member: a prompt is being taken in, piece by
/// piece, while other lanes decode. A frame of prompts alone leaves it
/// clear, so prompt-only passes keep the configured depth.
static PROMPT_IN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn prompt_in() -> bool {
    PROMPT_IN.load(std::sync::atomic::Ordering::Relaxed)
}

#[allow(
    clippy::vec_box,
    reason = "measured: `PendingRequest` is 1408 bytes. This vec is not a store but a \
              conveyor — requests are moved wave -> step_groups -> deferred -> back \
              out repeatedly in this function — and the box makes each of those moves \
              8 bytes instead of 1408. Unboxing would trade one allocation per request \
              for a 1408-byte memcpy on every shuffle and every Vec regrow"
)]
pub(crate) fn build_frame_submission(
    waves: Vec<Vec<Box<PendingRequest>>>,
    limits: SchedulerLimits,
    page_size: u32,
    stats: &SchedulerStats,
) -> (FrameFire, Vec<Box<PendingRequest>>) {
    let mut step_groups: Vec<Vec<Box<PendingRequest>>> = Vec::new();
    PROMPT_IN.store(
        waves.iter().flatten().any(|req| !decodes(req))
            && waves.iter().flatten().any(|req| decodes(req)),
        std::sync::atomic::Ordering::Relaxed,
    );
    for wave in waves {
        if wave.is_empty() {
            continue;
        }
        let mut deferred = wave;
        while !deferred.is_empty() {
            let mut grouping = StepGroup::default();
            let mut group: Vec<Box<PendingRequest>> = Vec::new();
            let mut rest: Vec<Box<PendingRequest>> = Vec::new();
            let mut closed = false;
            for req in deferred {
                if closed || !grouping.accepts(&req, limits, page_size) {
                    rest.push(req);
                    continue;
                }
                closed = grouping.push(&req, limits, page_size);
                group.push(req);
            }
            debug_assert!(!group.is_empty(), "grouping always admits the head");
            if group.is_empty() {
                group.push(rest.remove(0));
            }
            step_groups.push(group);
            deferred = rest;
        }
    }

    let mut steps: Vec<StepFire> = Vec::new();
    let mut flattened: Vec<Box<PendingRequest>> = Vec::new();
    let mut cleared = 0usize;

    for group in step_groups {
        // The step's stated shape, carried by its fire. A step outside the
        // set is a runtime bug: a debug build stops on it; a release build
        // refuses its members by name, never posting an unstated shape.
        let shape = match stated_shape(&group, &limits) {
            Ok(shape) => shape,
            Err(gap) => {
                debug_assert!(false, "the step builder formed {gap}");
                let reason = format!(
                    "scheduler: the step builder formed {gap} (a runtime bug): its fires fail, \
                     never posted"
                );
                tracing::error!("{reason}");
                for request in &group {
                    request.completion.reject_unsubmitted(reason.clone());
                }
                continue;
            }
        };
        let sum = |rows: fn(&PendingRequest) -> usize| -> usize {
            group.iter().map(|request| rows(request)).sum()
        };
        // (a buffered step pads up to its stated rung)
        let padded = (shape.zip(limits.shapes))
            .and_then(|(shape, stated)| stated.shapes.get(shape.id as usize))
            .filter(|stated| stated.treatment == ::engine::Treatment::Buffers)
            .map_or(0, |stated| stated.rung as usize);
        cleared = cleared
            .max(sum(|request| request.request.tokens()))
            .max(sum(|request| request.request.carried as usize))
            .max(padded);
        let facts: Vec<fire_plan::MemberFacts> = group
            .iter()
            .enumerate()
            .map(|(arrival, req)| fire_plan::MemberFacts {
                custom_mask: req.request.has_user_mask,
                multi_token: req.request.lanes.iter().any(|lane| lane.tokens.len() > 1),
                geometry_class: req.request.geometry,
                arrival,
            })
            .collect();
        let mut slots: Vec<Option<Box<PendingRequest>>> = group.into_iter().map(Some).collect();
        let mut group: Vec<Box<PendingRequest>> = fire_plan::member_order(&facts)
            .iter()
            .map(|&index| slots[index].take().expect("member_order is a permutation"))
            .collect();

        // Counted before the build moves the lanes out.
        let traced = tracing::enabled!(tracing::Level::DEBUG).then(|| {
            let (mut tokens, mut page_refs) = (0usize, 0usize);
            for req in &group {
                let usage = request_capacity_usage(req, page_size);
                tokens += usage.forward_tokens;
                page_refs += usage.page_refs;
            }
            let lanes = || group.iter().flat_map(|req| req.request.lanes.iter());
            let prefill_lanes = lanes().filter(|lane| lane.tokens.len() > 1).count();
            let kv_len_max = lanes().map(|lane| lane.pages.len()).max().unwrap_or(0);
            (tokens, page_refs, prefill_lanes, kv_len_max)
        });
        // Each lane's kv set, before the build moves the lanes out.
        let lane_sets: Vec<_> = group
            .iter()
            .flat_map(|req| req.request.lanes.iter().map(|lane| lane.ws))
            .collect();
        let build = build_batch_request(&mut group, page_size, stats);
        if let Some((tokens, page_refs, prefill_lanes, kv_len_max)) = traced {
            tracing::debug!(
                "step lanes: members={} prefill_lanes={prefill_lanes} lanes={} tokens={tokens}/{} \
                 page_refs={page_refs}/{} kv_len_max={kv_len_max}",
                group.len(),
                build.lanes.len(),
                limits.max_forward_tokens,
                limits.max_page_refs,
            );
        }
        let mut instances = Vec::with_capacity(build.lanes.len());
        for (member, &instance) in build.instance_ids.iter().enumerate() {
            let span = build.member_lane_indptr[member + 1] - build.member_lane_indptr[member];
            instances.extend(std::iter::repeat_n(instance, span as usize));
        }
        let mut attachments = Vec::new();
        let lanes = build.lanes;
        check_step(&lanes, &limits);
        for (member, &instance) in build.instance_ids.iter().enumerate() {
            // Only the fire ending a pass runs its program; earlier fires carry the adapter alone.
            let adapter_only = !build.boundary_programs[member];
            if adapter_only && !group[member].lora_program {
                continue;
            }
            let lane = build.member_lane_indptr[member];
            let lanes = build.member_lane_indptr[member + 1] - lane;
            attachments.push(::engine::Attachment {
                lane,
                lanes,
                instance,
                adapter_only,
                scratch: ::engine::ScratchPlace::None,
            });
        }
        steps.push(StepFire {
            fire_stamps: group
                .iter()
                .map(|request| (request.logical_fire_id, request.queued))
                .collect(),
            pipelines: group.iter().map(|request| request.pipeline_id).collect(),
            lane_sets,
            submission: ::engine::Step {
                lanes,
                attachments,
                media: build.media,
                voxels: build.voxels,
                shape,
            },
            terminal_cells: build.terminal_cells,
            completions: build.completions,
            member_lanes: build.member_lane_indptr,
            instances,
            shapes: limits.shapes,
        });
        flattened.extend(group);
    }

    (
        FrameFire {
            steps,
            cleared,
            wave_slot: 0,
        },
        flattened,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{FireRequest, WorkItemCompletion};
    use ::engine::InstanceId;

    fn pending(request: FireRequest, instance_id: InstanceId) -> Box<PendingRequest> {
        Box::new(PendingRequest {
            queued: crate::rt::wall::Instant::now(),
            lora_program: false,
            logical_fire_id: 1,
            request,
            instance_id,
            completion: WorkItemCompletion::new(instance_id.0, 0),
            process_id: None,
            pipeline_id: None,
            frame: None,
            room_held: None,
            behind_held: None,
            held_since: None,
            give_back: None,
        })
    }

    fn decode(token: u32, page: u32) -> FireRequest {
        let mut request =
            FireRequest::one(crate::engine::fire::lane_of(0, vec![token], 0, vec![page]));
        request.single_token_mode = true;
        request
    }

    fn limits() -> SchedulerLimits {
        SchedulerLimits {
            max_forward_requests: 8,
            max_forward_tokens: 64,
            max_page_refs: 64,
            max_context: 0,
            prefill_rows: 0,
            beside_rows: 0,
            prefill_lanes: 0,
            max_readouts: 0,
            readout_store: 0,
            max_plane_readouts: 0,
            max_replayed_rows: 0,
            max_images: 0,
            max_patch_rows: 0,
            max_clips: 0,
            max_mask_bits: 0,
            shapes: None,
        }
    }

    #[test]
    fn batch_every_case() {
        two_passes_groups_never_meet();
        a_frames_cells_are_one_per_member_and_never_shared();
        a_step_carries_no_more_than_its_rungs_tokens();
        a_step_reads_out_no_more_rows_than_the_load_reserved();
        a_step_seats_the_clips_of_one_word();
        a_float_lane_no_plane_bounds_reads_out_past_the_sequence_readouts();
        a_pass_past_the_top_that_no_fire_cuts_is_refused_by_name();
    }

    /// Where the program carves a plane at its readouts ceiling, a float
    /// lane's rows go through it as a sequence lane's do: a step reads out
    /// no more rows than the load reserved, a member past it waiting for a
    /// step after, and a request past it by itself is refused by name.
    fn a_step_reads_out_no_more_rows_than_the_load_reserved() {
        let reserved = SchedulerLimits {
            max_readouts: 8,
            max_plane_readouts: 8,
            ..limits()
        };
        let float = |instance: u64, rows: u32| {
            let mut lane = crate::engine::fire::lane_of(0, vec![1; rows as usize], 0, vec![]);
            lane.kv_less = true;
            lane.readout = ::engine::fire::Readout::Rows((0..rows).collect());
            pending(FireRequest::one(lane), InstanceId(instance))
        };
        let mut step = StepGroup::default();
        assert!(!step.push(&pending(decode(9, 1), InstanceId(1)), reserved, 16));
        assert!(
            step.accepts(&float(2, 6), reserved, 16),
            "within the reservation"
        );
        assert!(!step.push(&float(2, 6), reserved, 16));
        assert!(
            !step.accepts(&float(3, 6), reserved, 16),
            "a float lane past the reservation waits for a step after"
        );
        let mut floats = StepGroup::default();
        assert!(!floats.push(&float(4, 6), reserved, 16));
        assert!(
            !floats.accepts(&float(5, 6), reserved, 16),
            "float lanes together are held to the reservation too"
        );
        let admission = AdmissionLimits::new(reserved, 16);
        let refused = admission
            .single_request_limit_error(&float(6, 9))
            .expect("a request past the reservation by itself is refused");
        assert!(refused.contains("readout plane"), "{refused}");
        assert_eq!(admission.single_request_limit_error(&float(7, 8)), None);
    }

    /// The engine seats one voxel class a fire: requests carrying clips of
    /// one word step together, one of another word goes in a later step,
    /// and a request carrying none joins either.
    fn a_step_seats_the_clips_of_one_word() {
        let clips = |instance: u64, word: u64| {
            let mut lane = crate::engine::fire::lane_of(0, vec![0], 0, Vec::new());
            lane.lane.word = word;
            lane.lane.kv_less = true;
            let request = FireRequest {
                lanes: vec![lane],
                voxels: vec![::engine::fire::StepVoxels {
                    lane: 0,
                    clips: vec![[1, 4, 4]],
                    payload: Vec::new(),
                    input: 0,
                }],
                ..FireRequest::default()
            };
            pending(request, InstanceId(instance))
        };
        let mut group = StepGroup::default();
        assert!(!group.push(&clips(1, 0x10), limits(), 16));
        assert!(
            group.accepts(&clips(2, 0x10), limits(), 16),
            "clips of the step's word"
        );
        assert!(
            !group.accepts(&clips(2, 0x20), limits(), 16),
            "clips of another word, which the engine seats in a fire of their own"
        );
        assert!(
            group.accepts(&pending(decode(9, 1), InstanceId(3)), limits(), 16),
            "a member carrying no clips"
        );
        let mut plain = StepGroup::default();
        assert!(!plain.push(&pending(decode(9, 1), InstanceId(3)), limits(), 16));
        assert!(plain.accepts(&clips(1, 0x20), limits(), 16));
        assert!(!plain.push(&clips(1, 0x20), limits(), 16));
        assert!(!plain.accepts(&clips(2, 0x10), limits(), 16));
    }

    /// A voxel class seated at what its program states, not at a voxel for
    /// each clip a fire carries, holds fewer rows than a fire of every clip:
    /// requests whose clips together pass its rows go in steps of their own,
    /// one each where one more would pass them, though the load's clips
    /// would seat them all; a request past the rows by itself, one clip or
    /// several, is refused by name at admission, its pass too. The class's
    /// rows are the registered model's, so the case runs in a process of its
    /// own ([`crate::model::register_classes`]).
    #[test]
    fn requests_past_a_voxel_class_rows_go_in_steps_of_their_own() {
        const CHILD: &str = "PIE_BATCH_VOXEL_CLASS_ROWS";
        if std::env::var_os(CHILD).is_none() {
            let ran = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "scheduler::batch::tests::requests_past_a_voxel_class_rows_go_in_steps_of_their_own",
                    "--test-threads=1",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .output()
                .unwrap();
            let said = String::from_utf8_lossy(&ran.stdout);
            assert!(
                ran.status.success() && said.contains("1 passed"),
                "{said}{}",
                String::from_utf8_lossy(&ran.stderr)
            );
            return;
        }
        let (word, rows) = (0x10, 1000);
        let classes = poem_ir::LaneClasses {
            mask: 0xff,
            classes: vec![poem_ir::LaneClass {
                words: vec![word],
                reads_kv: false,
                reads_state: false,
                recordless: false,
                pageless: false,
                frames: None,
                embeds: false,
                wide: false,
                outputs: Vec::new(),
                patch: None,
                voxel_rows: Some(rows),
                positions: None,
                positions_less: None,
                tokens: None,
                most: None,
                whole: false,
                reads_out_whole: false,
                reaches: Vec::new(),
                fire_rows: None,
            }],
        };
        crate::model::register_classes(classes.clone());
        let clips = |instance: u64, clips: &[[u32; 3]]| {
            let mut lane = crate::engine::fire::lane_of(0, vec![0], 0, Vec::new());
            lane.lane.word = word;
            lane.lane.kv_less = true;
            let request = FireRequest {
                lanes: vec![lane],
                voxels: vec![::engine::fire::StepVoxels {
                    lane: 0,
                    clips: clips.to_vec(),
                    payload: Vec::new(),
                    input: 0,
                }],
                ..FireRequest::default()
            };
            pending(request, InstanceId(instance))
        };
        // the load's clips seat four a fire; the class's rows, three of these
        let seated = SchedulerLimits {
            max_clips: 4,
            ..limits()
        };
        let clip = [1, 10, 30];
        let mut step = StepGroup::default();
        assert!(!step.push(&clips(1, &[clip]), seated, 16));
        for at in 2..=3 {
            assert!(step.accepts(&clips(at, &[clip]), seated, 16));
            assert!(!step.push(&clips(at, &[clip]), seated, 16));
        }
        assert!(
            !step.accepts(&clips(4, &[clip]), seated, 16),
            "a fourth clip passes the class's rows: it goes in a step after"
        );
        let mut after = StepGroup::default();
        assert!(after.accepts(&clips(4, &[clip]), seated, 16));
        assert!(!after.push(&clips(4, &[clip]), seated, 16));
        // a step at the class's rows is full
        let mut full = StepGroup::default();
        assert!(full.push(&clips(5, &[[1, 20, 50]]), seated, 16));
        // past the rows alone: refused by name, as one clip or as several
        let admission = AdmissionLimits::new(seated, 16);
        assert_eq!(
            admission.single_request_limit_error(&clips(6, &[clip])),
            None
        );
        for past in [
            clips(7, &[[1, 40, 30]]),
            clips(8, &[[1, 20, 30], [1, 20, 30]]),
        ] {
            let refused = admission
                .single_request_limit_error(&past)
                .expect("a request past the class's rows is refused");
            assert!(
                refused.starts_with("[never_fits] ")
                    && refused.contains("1200 voxel rows, exceeding the 1000"),
                "{refused}"
            );
        }
        let pass = |request: &PendingRequest| {
            crate::pipeline::fire::admit_pass_voxels(&request.request, &classes)
        };
        assert_eq!(pass(&clips(9, &[clip])), Ok(()));
        let one = pass(&clips(10, &[[1, 40, 30]])).unwrap_err();
        assert!(one.contains("indivisible voxel clip"), "{one}");
        let several = pass(&clips(11, &[[1, 20, 30], [1, 20, 30]])).unwrap_err();
        assert!(several.contains("1200 voxel rows"), "{several}");
    }

    /// A class the widest fires are laid without (a prompt's, beside a
    /// denoiser's long pass) holds a step to its own rows: a member that would
    /// pass them, of its class or beside it, goes in a step after, a long pass
    /// alone goes past them, and one of the class past them by itself is
    /// refused by name. The class's rows are the registered model's, so the
    /// case runs in a process of its own ([`crate::model::register_classes`]).
    #[test]
    fn a_step_with_a_lane_of_a_narrow_class_holds_that_class_rows() {
        const CHILD: &str = "PIE_BATCH_CLASS_ROWS";
        if std::env::var_os(CHILD).is_none() {
            let ran = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "scheduler::batch::tests::a_step_with_a_lane_of_a_narrow_class_holds_that_class_rows",
                    "--test-threads=1",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .output()
                .unwrap();
            let said = String::from_utf8_lossy(&ran.stdout);
            assert!(
                ran.status.success() && said.contains("1 passed"),
                "{said}{}",
                String::from_utf8_lossy(&ran.stderr)
            );
            return;
        }
        let (prompt, denoise) = (0x10, 0x20);
        let class = |word: u64, fire_rows: Option<u32>| poem_ir::LaneClass {
            words: vec![word],
            reads_kv: false,
            reads_state: false,
            recordless: false,
            pageless: false,
            embeds: true,
            wide: false,
            outputs: Vec::new(),
            patch: None,
            voxel_rows: None,
            positions: None,
            positions_less: None,
            tokens: None,
            most: None,
            whole: true,
            reads_out_whole: false,
            reaches: Vec::new(),
            frames: None,
            fire_rows,
        };
        crate::model::register_classes(poem_ir::LaneClasses {
            mask: 0xff,
            classes: vec![class(prompt, Some(20)), class(denoise, None)],
        });
        let pass = |instance: u64, word: u64, rows: usize| {
            let mut lane = crate::engine::fire::lane_of(0, vec![1; rows], 0, Vec::new());
            lane.lane.word = word;
            lane.lane.kv_less = true;
            lane.readout = ::engine::fire::Readout::Rows(vec![0]);
            pending(FireRequest::one(lane), InstanceId(instance))
        };
        let wide = SchedulerLimits {
            max_forward_tokens: 64,
            ..limits()
        };
        let mut step = StepGroup::default();
        assert!(!step.push(&pass(1, prompt, 12), wide, 16));
        assert!(!step.accepts(&pass(2, prompt, 9), wide, 16));
        assert!(!step.accepts(&pass(3, denoise, 9), wide, 16));
        assert!(step.accepts(&pass(4, denoise, 8), wide, 16));
        assert!(step.push(&pass(4, denoise, 8), wide, 16), "it is full");

        let mut long = StepGroup::default();
        assert!(!long.push(&pass(5, denoise, 40), wide, 16));
        assert!(!long.accepts(&pass(6, prompt, 1), wide, 16));
        assert!(long.accepts(&pass(7, denoise, 24), wide, 16));

        let admission = AdmissionLimits::new(wide, 16);
        assert_eq!(
            admission.single_request_limit_error(&pass(8, denoise, 40)),
            None
        );
        let refused = admission
            .single_request_limit_error(&pass(9, prompt, 21))
            .expect("a pass past its class's rows is refused");
        assert!(
            refused.starts_with("[never_fits] ")
                && refused.contains("21 forward tokens, exceeding the 20"),
            "{refused}"
        );
        // (and a pass of it is cut by them, one beside no lane of it is not)
        let rows = |word| crate::pipeline::fire::class_rows(&pass(10, word, 40).request);
        assert_eq!((rows(prompt), rows(denoise)), (20, u32::MAX));
    }

    /// A pass no fire may cut (a cacheless encoder's lane, which the host
    /// never cuts: `pipeline::fire::separable_rows`) past the tokens one
    /// fire carries is refused by name at admission, never cut.
    fn a_pass_past_the_top_that_no_fire_cuts_is_refused_by_name() {
        let mut lane = crate::engine::fire::lane_of(0, vec![1; 100], 0, Vec::new());
        lane.kv_less = true;
        lane.readout = ::engine::fire::Readout::Rows(vec![0]);
        let request = pending(FireRequest::one(lane), InstanceId(1));
        let refused = AdmissionLimits::new(limits(), 16)
            .single_request_limit_error(&request)
            .expect("a pass past the top is refused");
        assert!(
            refused.contains("100 forward tokens, exceeding engine limit 64"),
            "{refused}"
        );
    }

    /// Where the program carves no plane at its readouts ceiling (a DiT's
    /// velocity, an encoder's rows, each carved for the fire's tokens), a
    /// float lane's rows are bounded by the step's tokens alone, past the
    /// sequence lanes' `max_readouts`.
    fn a_float_lane_no_plane_bounds_reads_out_past_the_sequence_readouts() {
        let unplaned = SchedulerLimits {
            max_readouts: 8,
            max_plane_readouts: 0,
            ..limits()
        };
        let float = |instance: u64, rows: u32| {
            let mut lane = crate::engine::fire::lane_of(0, vec![1; rows as usize], 0, vec![]);
            lane.kv_less = true;
            lane.readout = ::engine::fire::Readout::Rows((0..rows).collect());
            pending(FireRequest::one(lane), InstanceId(instance))
        };
        let admission = AdmissionLimits::new(unplaned, 64);
        assert_eq!(admission.single_request_limit_error(&float(1, 12)), None);
        let mut step = StepGroup::default();
        assert!(!step.push(&pending(decode(9, 1), InstanceId(2)), unplaned, 64));
        assert!(
            step.accepts(&float(3, 12), unplaned, 64),
            "a float lane's rows are no sequence readouts"
        );
        assert!(!step.push(&float(3, 12), unplaned, 64));
        assert!(step.accepts(&float(4, 12), unplaned, 64));
    }

    /// A step's lanes share one rung's replay scratch, which holds the
    /// rung's tokens of carried rows: requests carrying more between them
    /// take steps of their own, and ones carrying none step as before.
    fn a_step_carries_no_more_than_its_rungs_tokens() {
        let carrying = |instance: u64, carried: u32| {
            let mut request = decode(9, 1);
            request.carried = carried;
            pending(request, InstanceId(instance))
        };
        let cap = u32::try_from(limits().max_forward_tokens).unwrap();
        let mut group = StepGroup::default();
        assert!(!group.push(&carrying(1, cap - 10), limits(), 16));
        assert!(
            group.accepts(&carrying(2, 0), limits(), 16),
            "carrying none"
        );
        assert!(
            group.accepts(&carrying(2, 10), limits(), 16),
            "up to the rung"
        );
        assert!(
            !group.accepts(&carrying(2, 11), limits(), 16),
            "past the rung's tokens of carried rows"
        );
        assert!(
            group.push(&carrying(2, 10), limits(), 16),
            "full at the rung's tokens carried"
        );
        // Carrying none, a step fills by its rows alone.
        let mut plain = StepGroup::default();
        for at in 1..=4 {
            assert!(plain.accepts(&carrying(at, 0), limits(), 16));
            assert!(!plain.push(&carrying(at, 0), limits(), 16));
        }
    }

    fn two_passes_groups_never_meet() {
        let grouped = |first: u32| {
            let mut pass = FireRequest {
                lanes: (0..4)
                    .map(|at| crate::engine::fire::lane_of(at + first, vec![1], 0, vec![at]))
                    .collect(),
                ..FireRequest::default()
            };
            for (at, lane) in pass.lanes.iter_mut().enumerate() {
                lane.group = Some(at as u32 / 2);
            }
            pass
        };
        let mut requests = [
            pending(grouped(0), InstanceId(1)),
            pending(grouped(4), InstanceId(2)),
        ];
        let step = build_batch_request(&mut requests, 16, &SchedulerStats::default());
        let groups: Vec<Option<u32>> = step.lanes.iter().map(|lane| lane.group).collect();
        assert_eq!(
            groups,
            [0, 0, 1, 1, 2, 2, 3, 3].map(Some).to_vec(),
            "each pass keeps its own groups"
        );
    }

    fn a_frames_cells_are_one_per_member_and_never_shared() {
        let (frame, flattened) = build_frame_submission(
            vec![
                vec![pending(decode(11, 3), InstanceId(1))],
                vec![pending(decode(22, 4), InstanceId(2))],
            ],
            limits(),
            16,
            &SchedulerStats::default(),
        );
        let cells: Vec<_> = frame.terminal_cells().collect();
        assert_eq!(cells.len(), flattened.len());
        assert_eq!(
            cells
                .iter()
                .map(|cell| std::sync::Arc::as_ptr(&cell.0))
                .collect::<std::collections::HashSet<_>>()
                .len(),
            cells.len(),
            "no cell is owned by two members"
        );
    }

    /// The set the runtime's rules form over `limits` at `rungs`, as a load
    /// states it.
    fn stated(limits: SchedulerLimits, rungs: &[u32], buffers: bool) -> ::engine::StepShapes {
        ::engine::StepShapes::of(
            &::engine::StepRules::runtime(),
            &facts(limits, rungs, buffers),
        )
    }

    /// The facts a load of `rungs` under `limits` states.
    fn facts(limits: SchedulerLimits, rungs: &[u32], buffers: bool) -> ::engine::StepFacts {
        ::engine::StepFacts {
            rungs: rungs.to_vec(),
            max_lanes: limits.max_forward_requests as u32,
            max_tokens: limits.max_forward_tokens as u32,
            max_readouts: limits.max_readouts as u32,
            buffers,
            attachments: ::engine::Attachments::served(true, true, true),
            mixed: ::engine::MixedLanes::Any,
        }
    }

    fn holding(limits: SchedulerLimits, shapes: ::engine::StepShapes) -> SchedulerLimits {
        SchedulerLimits {
            shapes: Some(Box::leak(Box::new(shapes))),
            ..limits
        }
    }

    fn prompt(instance: u64, rows: u32) -> Box<PendingRequest> {
        let lane = crate::engine::fire::lane_of(0, (0..rows).collect(), 0, vec![1]);
        pending(FireRequest::one(lane), InstanceId(instance))
    }

    fn buffered_decode(instance: u64) -> Box<PendingRequest> {
        let mut request = decode(1, 1);
        request.lanes[0].lane.rs = ::engine::RsVerb::Buffer {
            pages: vec![1],
            base: 0,
            folded: 0,
            fold: ::engine::fire::FoldLen::Host(0),
            lineage: ::engine::fire::Lineage::Set,
        };
        pending(request, InstanceId(instance))
    }

    fn compositions(frame: &FrameFire) -> Vec<::engine::StepComposition> {
        frame
            .steps
            .iter()
            .map(|step| ::engine::StepComposition::of(&step.submission.lanes))
            .collect()
    }

    /// Waves of decodes (folded and buffered), prompts of every width and
    /// both together, on a load of rungs 4, 16 and 64: every step the
    /// builder forms is a composition of the set the load stated, and
    /// every lane is served. A buffered step pads to a stated buffered rung
    /// (16 and 64: the lattice's widest spacing is 4), never past its
    /// folded rung by more than that spacing, and each buffered member
    /// asks the rung it pads to.
    #[test]
    fn every_step_the_builder_forms_is_in_the_stated_set() {
        let base = limits();
        let facts = facts(base, &[4, 16, 64], true);
        let shapes = stated(base, &[4, 16, 64], true);
        let limits = holding(base, shapes.clone());
        let buffered_rungs = facts.buffered_rungs();
        assert_eq!(buffered_rungs, vec![16, 64]);
        let (upper, lower) = facts.spacing();
        let lattice = facts.lattice();
        let mut buffered_steps = 0;
        let mut instance = 0u64;
        let mut next = || {
            instance += 1;
            instance
        };
        for decodes in [0usize, 1, 3, 7, 12] {
            for prompts in [0u32, 2, 5, 30, 63] {
                for buffered in [false, true] {
                    let mut wave: Vec<Box<PendingRequest>> = (0..decodes)
                        .map(|_| {
                            if buffered {
                                buffered_decode(next())
                            } else {
                                pending(decode(1, 1), InstanceId(next()))
                            }
                        })
                        .collect();
                    if prompts > 1 {
                        wave.push(prompt(next(), prompts));
                        wave.push(prompt(next(), 2));
                    }
                    let lanes: usize = wave.iter().map(|r| r.request.lanes.len()).sum();
                    if lanes == 0 {
                        continue;
                    }
                    for member in &mut wave {
                        member.request.pads_to = pads_to(member, limits.shapes);
                        if composition(member).treatment == ::engine::Treatment::Buffers {
                            assert!(
                                buffered_rungs.contains(&member.request.pads_to),
                                "a buffered member asks its buffered rung"
                            );
                            assert!(member.request.rung_rows() >= member.request.pads_to as usize);
                        } else {
                            assert_eq!(member.request.pads_to, 0);
                        }
                    }
                    let (frame, flattened) =
                        build_frame_submission(vec![wave], limits, 16, &SchedulerStats::default());
                    assert_eq!(
                        flattened.len(),
                        frame
                            .steps
                            .iter()
                            .map(|s| s.fire_stamps.len())
                            .sum::<usize>()
                    );
                    let served: usize = frame.steps.iter().map(|s| s.submission.lanes.len()).sum();
                    assert_eq!(served, lanes, "every lane is served");
                    for step in compositions(&frame) {
                        shapes.holds(&step).unwrap_or_else(|gap| panic!("{gap}"));
                    }
                    for step in &frame.steps {
                        let shape = step
                            .submission
                            .shape
                            .expect("a formed step carries its shape");
                        shapes
                            .agrees(shape, &step.submission.lanes)
                            .unwrap_or_else(|why| panic!("{why}"));
                        if shape.treatment != ::engine::Treatment::Buffers {
                            continue;
                        }
                        buffered_steps += 1;
                        let rung = shapes.shapes[shape.id as usize].rung;
                        assert!(buffered_rungs.contains(&rung), "r{rung} is a buffered rung");
                        let floor = ::engine::StepComposition::of(&step.submission.lanes).floor();
                        let folded = *lattice.iter().find(|&&r| r >= floor).unwrap();
                        assert!(
                            u64::from(rung) * u64::from(lower)
                                <= u64::from(upper) * u64::from(folded),
                            "{floor} rows: r{rung} over folded r{folded} past {upper}/{lower}"
                        );
                        assert!(rung as usize <= limits.max_forward_tokens);
                    }
                }
            }
        }
        assert!(buffered_steps > 0, "buffered steps were formed");
    }

    /// A prompt of 21,250 tokens, past ten times the widest rung (2048), on
    /// a load stating its set: its pass is cut into pieces of a fire each
    /// (`pass_pieces`), every piece is admitted, the builder forms each in a
    /// step of the set, beside decodes too, and every row is served once,
    /// the last piece reading out. A long prompt is never refused.
    #[test]
    fn a_prompt_past_every_rung_is_cut_and_served_never_refused() {
        let base = SchedulerLimits {
            max_forward_requests: 8,
            max_forward_tokens: 2048,
            max_page_refs: 4096,
            max_context: 32_768,
            ..limits()
        };
        let rungs = [16, 64, 256, 1024, 2048];
        for buffers in [false, true] {
            let shapes = stated(base, &rungs, buffers);
            let limits = holding(base, shapes.clone());
            let admission = AdmissionLimits::new(limits, 16);
            let rows = 21_250u32;
            let mut lane = crate::engine::fire::lane_of(
                0,
                (0..rows).map(|t| t + 100).collect(),
                0,
                Vec::new(),
            );
            lane.pages = (0..rows.div_ceil(16)).collect();
            lane.readout = ::engine::Readout::Last;
            let mut full = FireRequest::one(lane);
            full.boundary_program = true;
            let whole = pending(full.clone(), InstanceId(1));
            assert!(
                admission.single_request_limit_error(&whole).is_some(),
                "uncut, the pass is no fire"
            );
            let pieces = crate::pipeline::fire::pass_pieces(&full, true, true, 2048, 16, &[], &[]);
            assert!(pieces.len() >= 11, "cut into fires: {}", pieces.len());
            let mut served = 0u32;
            let mut read = 0usize;
            for (at, piece) in pieces.iter().enumerate() {
                let last = at + 1 == pieces.len();
                let request = crate::pipeline::fire::rows_of_lanes(&full, piece, last, 16);
                let request = pending(request, InstanceId(1));
                assert_eq!(
                    admission.single_request_limit_error(&request),
                    None,
                    "piece {at} is admitted"
                );
                // Each piece steps beside a few decodes, as a frame would.
                let mut wave = vec![request];
                wave.extend((10..13).map(|i| pending(decode(1, 1), InstanceId(i))));
                let (frame, flattened) =
                    build_frame_submission(vec![wave], limits, 16, &SchedulerStats::default());
                assert_eq!(flattened.len(), 4, "no member is dropped");
                for step in &frame.steps {
                    let composition = ::engine::StepComposition::of(&step.submission.lanes);
                    shapes
                        .holds(&composition)
                        .unwrap_or_else(|gap| panic!("piece {at}: {gap}"));
                    for lane in step
                        .submission
                        .lanes
                        .iter()
                        .filter(|lane| lane.tokens.len() > 1 || lane.tokens.first() != Some(&1))
                    {
                        served += lane.rows();
                        read += match &lane.readout {
                            ::engine::Readout::Last => 1,
                            ::engine::Readout::Rows(rows) => rows.len(),
                            ::engine::Readout::None => 0,
                        };
                    }
                }
            }
            assert_eq!(served, rows, "every row of the prompt served once");
            assert_eq!(read, 1, "the last piece reads out");
        }
    }
}
