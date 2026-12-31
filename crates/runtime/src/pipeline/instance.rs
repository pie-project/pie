use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use super::program::RegisteredProgram;

static NEXT_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

pub fn next_instance_id() -> u64 {
    NEXT_INSTANCE_ID.fetch_add(1, Ordering::Relaxed)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChannelSeed {
    pub channel: u32,
    pub data: Vec<u8>,
}

#[derive(Debug)]
pub struct Instance {
    pub program: Arc<RegisteredProgram>,
    pub instance_id: u64,
    pub seeds: Vec<ChannelSeed>,
}

impl Instance {
    pub fn channel_values(&self) -> Vec<Option<Vec<u8>>> {
        let mut v = vec![None; self.program.bound.container.channels.len()];
        for s in &self.seeds {
            v[s.channel as usize] = Some(s.data.clone());
        }
        v
    }
}

#[derive(Default)]
pub struct ForwardBindings {
    pub embed: Option<EmbedBinding>,
    pub state: Option<StateBinding>,
    pub readout: Option<u32>,
    pub mask: Option<u32>,
    pub checkpoints: Vec<u32>,
    /// The program stated its sampled rows final (`forward.wit`
    /// `final-rows`, CONTRACT-BC 25): its fires fold every row they hold
    /// and are never taken back.
    pub final_rows: bool,
    /// By lane, up to the highest lane a verb named.
    pub lanes: Vec<LaneBinding>,
}

impl ForwardBindings {
    pub fn lane_mut(&mut self, lane: usize) -> &mut LaneBinding {
        if self.lanes.len() <= lane {
            self.lanes.resize_with(lane + 1, LaneBinding::default);
        }
        &mut self.lanes[lane]
    }
}

#[derive(Clone, Default)]
pub struct LaneBinding {
    pub switches: Vec<(String, String)>,
    pub group: Option<u32>,
    pub inputs: Vec<InputBinding>,
    pub media: Vec<crate::pipeline::media::Bound>,
    /// The clip's rows its input feeds, by the clip's name and the first of
    /// them ([`crate::pipeline::fire::heard_name`]).
    pub heard: Option<HeardRows>,
}

/// What a program states its lane's rows are: a clip's, from its row `first`.
#[derive(Clone, Debug)]
pub struct HeardRows {
    pub program: String,
    pub clip: Vec<u8>,
    pub how: Vec<u8>,
    pub first: u32,
}

/// A channel bound to model input `id`: its rows (row input) or clip (voxel input).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputBinding {
    pub name: String,
    pub id: u32,
    pub channel_rep: u32,
    pub channel_id: ::engine::ChannelId,
    pub rows: Option<u32>,
    pub clip: Option<[u32; 3]>,
}

impl InputBinding {
    #[must_use]
    pub fn feed(&self) -> ::engine::fire::InputFeed {
        ::engine::fire::InputFeed {
            id: self.id,
            channel: self.channel_id,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LaneFacts {
    pub switches: Vec<(String, String)>,
    /// Its reading keeps nothing in a record.
    pub recordless: bool,
    /// Its reading reads no row of the kv list: its rows take no pages.
    pub pageless: bool,
    pub group: Option<u32>,
    pub inputs: Vec<::engine::fire::InputFeed>,
    /// The clips its voxel inputs carry.
    pub clips: Vec<[u32; 3]>,
    /// The patch its reading's token grid reads, where it reads one: what
    /// links its token rows to its clips.
    pub patch: Option<[u32; 3]>,
    /// The adapter it is computed with, where it binds no working set, whose
    /// own is taken.
    pub adapter: Option<u32>,
}

impl LaneFacts {
    /// Stamps each lane's group, inputs, clips and adapter on `req`, whatever else
    /// its rows are: one rule for every pass. A lane may embed tokens (or
    /// read kv) and carry clips at once. Where its reading reads a token
    /// grid, that grid lays a patch of its clips on each of its first token
    /// rows, so the lane's rows must hold its clips' patches, and a lane
    /// that does not is refused by name. A lane whose reading reads no
    /// token grid (a text beside a picture it attends to by other means)
    /// has rows and clips that state nothing of each other.
    ///
    /// # Errors
    ///
    /// A lane whose token grid lays more patches than it has rows.
    pub fn stamp(lanes: &[LaneFacts], req: &mut crate::engine::FireRequest) -> Result<(), String> {
        for (at, (lane, facts)) in req.lanes.iter_mut().zip(lanes).enumerate() {
            lane.group = facts.group;
            lane.inputs = facts.inputs.clone();
            lane.adapter = facts.adapter;
            if facts.pageless && !lane.kv_less {
                lane.pageless = true;
                lane.pages.clear();
            }
            if facts.clips.is_empty() {
                continue;
            }
            if let Some(p) = facts.patch {
                let patches: u64 = (facts.clips.iter())
                    .map(|clip| {
                        (0..3)
                            .map(|d| u64::from(clip[d] / p[d].max(1)))
                            .product::<u64>()
                    })
                    .sum();
                let rows = u64::from(lane.rows());
                if patches > rows {
                    return Err(format!(
                        "lane {at} carries {rows} rows and its clips {:?} hold {patches} patches \
                         of {p:?}; its reading's token grid lays a patch on each of the lane's \
                         first rows, so the lane's rows hold its clips' patches",
                        facts.clips
                    ));
                }
            }
            if !req.voxels.iter().any(|voxels| voxels.lane as usize == at) {
                req.voxels.push(::engine::fire::StepVoxels {
                    lane: at as u32,
                    clips: facts.clips.clone(),
                    payload: Vec::new(),
                    input: 0,
                });
            }
        }
        Ok(())
    }
}

/// A lane whose rows the host counts: its tokens, or its inputs' rows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CountedLane {
    pub rows: u32,
    pub clips: Vec<[u32; 3]>,
}

/// A pass whose rows the host counts: a float pass (its lanes carry no
/// state), or a sequence pass that binds no geometry (its lanes read a
/// recurrent state and embed nothing), whose fire folds one slot of each
/// state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CountedPass {
    pub lanes: Vec<CountedLane>,
    pub embed: bool,
}

#[derive(Clone, Copy)]
pub struct EmbedBinding {
    pub tokens: u32,
    pub indptr: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateBinding {
    pub lanes: Vec<u32>,
    pub positions: Option<u32>,
    pub slots: Option<u32>,
    pub kv_len: Option<u32>,
    pub fold: Option<u32>,
    /// Per lane, the beam it continues (`forward.wit` `state-geometry.parents`).
    pub parents: Option<u32>,
    /// With `parents`, the slot past the search's last row: its depth, which
    /// the bind lays its group's page lists for (`state-geometry.parents-end`).
    pub parents_end: Option<u32>,
}

impl StateBinding {
    /// Whether it states where its lanes' rows land: their positions,
    /// slots, lengths, fold or beams. One that states none leaves the host
    /// to count its rows ([`CountedPass`]).
    pub fn states_geometry(&self) -> bool {
        [
            self.positions,
            self.slots,
            self.kv_len,
            self.fold,
            self.parents,
            self.parents_end,
        ]
        .iter()
        .any(Option::is_some)
    }
}

#[derive(Default)]
pub struct ForwardPass {
    pub bindings: ForwardBindings,
    bound: Option<Box<BoundForwardPass>>,
}

impl ForwardPass {
    pub fn is_bound(&self) -> bool {
        self.bound.is_some()
    }

    pub fn attach_bound(&mut self, bound: BoundForwardPass) -> Result<(), String> {
        if self.bound.is_some() {
            return Err("forward pass program is already attached".to_string());
        }
        self.bound = Some(Box::new(bound));
        Ok(())
    }

    pub fn take_bound(&mut self) -> Option<Box<BoundForwardPass>> {
        self.bound.take()
    }

    pub fn bound(&self) -> Result<&BoundForwardPass, String> {
        self.bound
            .as_deref()
            .ok_or_else(|| "forward pass program is not attached".to_string())
    }

    pub fn bound_mut(&mut self) -> Result<&mut BoundForwardPass, String> {
        self.bound
            .as_deref_mut()
            .ok_or_else(|| "forward pass program is not attached".to_string())
    }
}

impl std::ops::Deref for ForwardPass {
    type Target = BoundForwardPass;

    fn deref(&self) -> &Self::Target {
        self.bound
            .as_deref()
            .expect("forward-pass runtime use requires an attached program")
    }
}

impl std::ops::DerefMut for ForwardPass {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.bound
            .as_deref_mut()
            .expect("forward-pass runtime use requires an attached program")
    }
}

pub struct BoundForwardPass {
    pub instance: Instance,
    pub bound_instance: crate::engine::BoundInstance,
    pub scheduler: crate::scheduler::worker::SchedulerHandle,
    pub cells: crate::pipeline::channel::BoundCells,
    pub channel_reps: Vec<u32>,
    pub fires: Option<crate::pipeline::fire::PendingFires>,
    pub lanes: Vec<u32>,
    pub kv_lanes: Vec<u32>,
    pub rs_ws: Vec<u32>,
    pub failed: Option<String>,
    pub devgeo: Option<Vec<u32>>,
    pub decode_envelope: Option<eta_ir::registry::PortMask>,
    /// Bound with a [`crate::pipeline::fire::host_geometry::HostGeometry`]:
    /// each fire resolves its geometry on the host, and is counted here
    /// (`host_geometry::counter`, under its engine and program).
    pub host_geometry: Option<std::sync::Arc<std::sync::atomic::AtomicU64>>,
    pub host_shadow: crate::pipeline::fire::shadow::HostShadow,
    pub facts: Vec<LaneFacts>,
    pub counted: Option<CountedPass>,
    pub(crate) closed: bool,
}

impl BoundForwardPass {
    pub fn replace_lanes(
        &mut self,
        lanes: Vec<u32>,
        kv_lanes: Vec<u32>,
        rs_ws: Vec<u32>,
    ) -> Result<(), String> {
        let pending = self
            .fires
            .as_ref()
            .map(|fifo| fifo.lock().unwrap().len())
            .unwrap_or(0);
        if pending != 0 {
            return Err(format!(
                "cannot bind other working sets while {pending} operation(s) remain in the pass FIFO"
            ));
        }
        self.lanes = lanes;
        self.kv_lanes = kv_lanes;
        self.rs_ws = rs_ws;
        Ok(())
    }

    pub fn close_native(&mut self) {
        if std::mem::replace(&mut self.closed, true) {
            return;
        }
        if let Err(error) = self.scheduler.close_instance(
            self.bound_instance.instance_id,
            self.bound_instance.pacing_wait_id,
        ) {
            tracing::warn!(
                instance_id = self.bound_instance.instance_id.0,
                %error,
                "forward-pass native cleanup: close_instance failed"
            );
        }
        for cell in &self.cells {
            cell.lock().unwrap().detach(self.instance.instance_id);
        }
    }

    pub(crate) fn can_close_native_on_drop(&self) -> bool {
        match &self.fires {
            None => true,
            Some(fifo) => fifo.lock().unwrap().is_empty(),
        }
    }
}

impl Drop for BoundForwardPass {
    fn drop(&mut self) {
        if self.closed {
            return;
        }
        if self.can_close_native_on_drop() {
            self.close_native();
        } else {
            tracing::error!(
                instance_id = self.bound_instance.instance_id.0,
                pending_fires = self
                    .fires
                    .as_ref()
                    .map(|fifo| fifo.lock().unwrap().len())
                    .unwrap_or(0),
                "forward pass dropped with fires in flight; its engine instance and \
                 channel attachments leak until exit rather than race a live completion"
            );
        }
    }
}
