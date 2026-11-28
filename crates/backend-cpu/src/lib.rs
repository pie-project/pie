//! Reference CPU backend implementing [`engine::wire::Backend`] over
//! [`engine_cpu::Forward`] for deterministic GPU-less CI verification across
//! `Shard::local` and `Shard::loopback` (Rev 7 §2.2 & Phase 0a).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use engine::caps::{
    Capabilities, DeviceFacts, FireLimits, GuestCost, HostOps, LibraryForms, MixedLanes, PoolFacts,
};
use engine::chunk::ChunkFacts;
use engine::error::{Error, Result};
use engine::fire::{FireId, FireTicket, LaneReadout, Readout};
use engine::load::{LoadFacts, Loaded};
use engine::program::ReadoutFacts;
use engine::transfer::MemoryDomain;
use engine::wire::{
    ApplyAck, ApplyResult, Backend, EventSink, FrameAck, FramePacket, PageKind, ShardEvent,
    ShardFacts, ShardLoadPlan, ShardMutation, StepControl, UnpinMode, WIRE_PROTOCOL_VERSION,
};
use engine::{StatedSteps, StepDone, StepOutcome};
use engine_cpu::exchange::MeshComm;
use engine_cpu::forward::{Forward, Values};
use eta_ir::registry::{GeometryClass, PortMask};
use poem_ir::Trace;

/// Weight source supplying dense f32 planes for a [`Trace`].
pub type WeightFn = Arc<dyn Fn(&str, usize) -> Vec<f32> + Send + Sync>;

/// Deterministic pseudo-random weight generator keyed by `(name, element_index)`
/// so GPU-less CI tests get reproducible non-trivial activations across ranks.
#[must_use]
pub fn deterministic_weights(seed: u64) -> WeightFn {
    Arc::new(move |name: &str, count: usize| {
        let mut h = seed ^ 0xcbf2_9ce4_8422_2325u64;
        for &b in name.as_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        let mut out = Vec::with_capacity(count);
        let mut state = h.max(1);
        for _ in 0..count {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            // Small bounded values in [-0.05, 0.05] to keep activations numerically well-scaled.
            let unit = ((state >> 40) as f32) / ((1u32 << 24) as f32);
            out.push((unit * 2.0 - 1.0) * 0.05);
        }
        out
    })
}

/// Logical page residency state tracked for Phase 0b Pin/Unpin verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PageState {
    Pinned,
    Unpinned(UnpinMode),
}

/// Reference CPU [`Backend`] wrapping per-slot [`engine_cpu::Forward`] runners
/// and logical VM `Pin`/`Unpin` state tracking.
pub struct CpuBackend {
    weights: WeightFn,
    mesh: Option<MeshComm>,
    trace: Option<Trace>,
    page_size: u32,
    max_context: u32,
    max_fire_tokens: u32,
    /// Per-lane-slot stateful `Forward` instances (each keeps its own KV/conv state).
    slots: BTreeMap<u32, Forward>,
    /// Per-`WaveSlot` last staged [`StepControl`].
    wave_controls: BTreeMap<u32, StepControl>,
    /// Logical pages tracked per [`PageKind`].
    pages: BTreeMap<(PageKind, u32), PageState>,
    /// Logical records tracked by ID.
    records: BTreeMap<u32, PageState>,
    /// Simulated device page capacity for budget/eviction testing.
    target_capacity_pages: u32,
    next_fire_id: u64,
    /// Optional deterministic fault injected on a specific `FrameId` (for fault-isolation tests).
    fault_on_frame: Option<(u64, String)>,
    sink: Option<EventSink>,
    events: Vec<ShardEvent>,
}

impl CpuBackend {
    /// Creates a [`CpuBackend`] backed by a custom weight generator.
    #[must_use]
    pub fn with_weights(weights: WeightFn) -> Self {
        Self {
            weights,
            mesh: None,
            trace: None,
            page_size: 16,
            max_context: 4096,
            max_fire_tokens: 2048,
            slots: BTreeMap::new(),
            wave_controls: BTreeMap::new(),
            pages: BTreeMap::new(),
            records: BTreeMap::new(),
            target_capacity_pages: 4096,
            next_fire_id: 1,
            fault_on_frame: None,
            sink: None,
            events: Vec::new(),
        }
    }

    /// Creates a [`CpuBackend`] wired into an in-process `PP x TP x EP` [`MeshComm`] grid.
    #[must_use]
    pub fn with_mesh(weights: WeightFn, mesh: MeshComm) -> Self {
        Self {
            mesh: Some(mesh),
            ..Self::with_weights(weights)
        }
    }

    /// Configures a deterministic fault returned when firing `frame_id` (testing helper).
    #[must_use]
    pub fn with_fault_on_frame(mut self, frame_id: u64, reason: impl Into<String>) -> Self {
        self.fault_on_frame = Some((frame_id, reason.into()));
        self
    }

    /// Creates a [`CpuBackend`] with deterministic pseudo-random weights.
    #[must_use]
    pub fn deterministic(seed: u64) -> Self {
        Self::with_weights(deterministic_weights(seed))
    }

    /// Last [`StepControl`] executed on `wave_slot`.
    #[must_use]
    pub fn last_control(&self, wave_slot: u32) -> Option<&StepControl> {
        self.wave_controls.get(&wave_slot)
    }

    fn emit(&mut self, event: ShardEvent) {
        if let Some(sink) = &self.sink {
            sink(event);
        } else {
            self.events.push(event);
        }
    }

    fn build_forward(&self, trace: Trace) -> Result<Forward> {
        let weights = Arc::clone(&self.weights);
        let fwd = if let Some(mesh) = &self.mesh {
            Forward::with_mesh(trace, mesh.clone(), &move |name, n| weights(name, n))
        } else {
            Forward::new(trace, None, &move |name, n| weights(name, n))
        }
        .map_err(Error::Device)?;
        Ok(fwd.at_context(self.max_context, self.page_size))
    }

    fn ensure_slot(&mut self, slot: u32) -> Result<&mut Forward> {
        if !self.slots.contains_key(&slot) {
            let trace = self
                .trace
                .as_ref()
                .ok_or_else(|| Error::Invalid("CpuBackend fired before Open".into()))?
                .clone();
            let fwd = self.build_forward(trace)?;
            self.slots.insert(slot, fwd);
        }
        Ok(self.slots.get_mut(&slot).expect("slot just inserted"))
    }

    fn reclaim_droppable_if_over_budget(&mut self) {
        let total = u32::try_from(self.pages.len()).unwrap_or(u32::MAX);
        if total <= self.target_capacity_pages {
            return;
        }
        let excess = (total - self.target_capacity_pages) as usize;
        let mut to_evict: BTreeMap<PageKind, Vec<u32>> = BTreeMap::new();
        let mut removed = 0usize;
        for (&(kind, page), &state) in &self.pages {
            if removed >= excess {
                break;
            }
            if state == PageState::Unpinned(UnpinMode::Droppable) {
                to_evict.entry(kind).or_default().push(page);
                removed += 1;
            }
        }
        for (kind, pages) in to_evict {
            for &p in &pages {
                self.pages.remove(&(kind, p));
            }
            self.emit(ShardEvent::EvictedDroppable { kind, pages });
        }
    }

    fn pinned_page_count(&self) -> u32 {
        u32::try_from(
            self.pages
                .values()
                .filter(|&&s| s == PageState::Pinned)
                .count(),
        )
        .unwrap_or(u32::MAX)
    }
}

fn select_readout(out: &engine_cpu::forward::Output, readout: &Readout) -> Option<LaneReadout> {
    if matches!(readout, Readout::None) {
        return None;
    }
    let values: Vec<f32> = match &out.values {
        Values::F32(v) => v.clone(),
        Values::I32(v) => v.iter().map(|&x| x as f32).collect(),
    };
    let width = out.width;
    if width == 0 || out.rows == 0 {
        return Some(LaneReadout {
            output: out.name.clone(),
            rows: 0,
            width: u32::try_from(width).unwrap_or(u32::MAX),
            values: Vec::new(),
            clips: Vec::new(),
        });
    }
    let selected_rows: Vec<usize> = match readout {
        Readout::Last => vec![out.rows - 1],
        Readout::Rows(idxs) => idxs
            .iter()
            .filter_map(|&idx| {
                let i = idx as usize;
                (i < out.rows).then_some(i)
            })
            .collect(),
        Readout::None => Vec::new(),
    };
    let mut picked = Vec::with_capacity(selected_rows.len() * width);
    for r in &selected_rows {
        let start = r * width;
        if start + width <= values.len() {
            picked.extend_from_slice(&values[start..start + width]);
        }
    }
    Some(LaneReadout {
        output: out.name.clone(),
        rows: u32::try_from(selected_rows.len()).unwrap_or(u32::MAX),
        width: u32::try_from(width).unwrap_or(u32::MAX),
        values: picked,
        clips: Vec::new(),
    })
}

impl Backend for CpuBackend {
    fn kind(&self) -> &str {
        "cpu"
    }

    fn open(&mut self, plan: ShardLoadPlan) -> Result<ShardFacts> {
        if plan.handshake.protocol_version != WIRE_PROTOCOL_VERSION {
            return Err(Error::Load(format!(
                "wire protocol version mismatch: expected {WIRE_PROTOCOL_VERSION}, got {}",
                plan.handshake.protocol_version
            )));
        }
        let page_size = plan.request.budgets.page_size.max(1);
        let max_context = plan.request.budgets.max_context.max(page_size);
        let max_lanes = plan.request.budgets.max_lanes.max(1);
        let max_tokens = plan.request.budgets.max_tokens.max(1);

        // Validate that the trace constructs cleanly with our weights at Open time.
        let _probe = self
            .build_forward(plan.request.trace.clone())
            .map_err(|e| Error::Load(e.to_string()))?;

        let classes = poem_ir::LaneClasses::default();
        let inputs = Vec::new();
        let facts = plan.request.trace.facts.clone();

        let shard_layout = Some(engine::wire::shard_layout_from_trace(
            &plan.request.trace,
            plan.coord,
            page_size,
        ));

        self.trace = Some(plan.request.trace);
        self.page_size = page_size;
        self.max_context = max_context;
        self.max_fire_tokens = max_tokens;
        self.slots.clear();
        self.wave_controls.clear();

        self.emit(ShardEvent::CapacityChanged {
            target_capacity_pages: self.target_capacity_pages,
            pinned_pages: 0,
            max_fire_tokens: self.max_fire_tokens,
            pressure: 0.0,
            host_room: None,
        });

        let caps = Capabilities {
            device: DeviceFacts {
                backend: "cpu".into(),
                domain: MemoryDomain::HostPinned,
                sms: 1,
                unified_memory: true,
                fp8_native: false,
                native_mxfp4_moe: false,
                storage_alignment: 64,
                storage_max_tile_bytes: 0,
                codegen_backend: None,
                library_forms: LibraryForms::default(),
            },
            pools: PoolFacts::default(),
            chunks: ChunkFacts::default(),
            limits: FireLimits {
                max_lanes,
                max_tokens,
                max_page_refs: max_context.div_ceil(page_size).max(1) * max_lanes,
                max_context,
                prefill_rows: 0,
                prefill_lanes: 0,
                max_readouts: 0,
                replayed_rows: 0,
                dispatch_depth: 1,
            },
            ports: PortMask::NONE,
            geometry: GeometryClass::Host,
            kv_handle: None,
            media_encode: false,
            rs_verbs: false,
            windowed_state: false,
            rs_snapshots: 0,
            bidirectional_attention: false,
            adapter_attachments: false,
            has_lora: false,
            has_attn_page_mask: false,
            draft_block: 0,
            draft_mask_token: 0,
            draft_proposals_from: 0,
            facts,
            inputs,
            classes,
            guest_cost: GuestCost::default(),
            frames_in_flight: 1,
            mixed_lanes: MixedLanes::default(),
            host_ops: HostOps::default(),
            steps: StatedSteps::default(),
        };

        Ok(ShardFacts {
            kind: "cpu".into(),
            page_size,
            loaded: Loaded {
                facts: LoadFacts::default(),
                caps,
            },
            device_facts: None,
            readout_facts: ReadoutFacts::default(),
            fire_ceiling: None,
            tap_groups: None,
            cover_fingerprint: None,
            committed_covers: Vec::new(),
            skips_measuring: true,
            measured_at_load: Vec::new(),
            asynchronous: false,
            disk_kv_tier: false,
            supports_programs: false,
            supports_channels: false,
            supports_pool: false,
            supports_tiers: false,
            supports_weights: false,
            supports_peers: false,
            supports_taps: false,
            supports_vm_memory: true,
            shard_layout,
        })
    }

    fn apply(&mut self, mutations: Vec<ShardMutation>) -> Result<ApplyAck> {
        let mut results = Vec::with_capacity(mutations.len());
        for m in mutations {
            match m {
                ShardMutation::AllocPages { kind, pages } => {
                    for p in pages {
                        self.pages.insert((kind, p), PageState::Pinned);
                    }
                    results.push(ApplyResult::Unit);
                }
                ShardMutation::UnpinPages { kind, pages, mode } => {
                    for p in pages {
                        if let Some(state) = self.pages.get_mut(&(kind, p)) {
                            *state = PageState::Unpinned(mode);
                        }
                    }
                    self.reclaim_droppable_if_over_budget();
                    results.push(ApplyResult::Unit);
                }
                ShardMutation::PinPages { kind, pages } => {
                    for &p in &pages {
                        if !self.pages.contains_key(&(kind, p)) {
                            return Err(Error::Exhausted {
                                resource: "kv_pages",
                                wanted: 1,
                                available: 0,
                            });
                        }
                    }
                    for p in pages {
                        self.pages.insert((kind, p), PageState::Pinned);
                    }
                    results.push(ApplyResult::Unit);
                }
                ShardMutation::FreePages { kind, pages } => {
                    for p in pages {
                        self.pages.remove(&(kind, p));
                    }
                    results.push(ApplyResult::Unit);
                }
                ShardMutation::AllocRecord(id) => {
                    self.records.insert(id, PageState::Pinned);
                    results.push(ApplyResult::Unit);
                }
                ShardMutation::ForkRecord { src, dst } => {
                    if !self.records.contains_key(&src) {
                        return Err(Error::Invalid(format!("unknown source record {src}")));
                    }
                    self.records.insert(dst, PageState::Pinned);
                    results.push(ApplyResult::Unit);
                }
                ShardMutation::UnpinRecords { records, mode } => {
                    for id in records {
                        if let Some(state) = self.records.get_mut(&id) {
                            *state = PageState::Unpinned(mode);
                        }
                    }
                    results.push(ApplyResult::Unit);
                }
                ShardMutation::PinRecords(records) => {
                    for &id in &records {
                        if !self.records.contains_key(&id) {
                            return Err(Error::Exhausted {
                                resource: "state_slots",
                                wanted: 1,
                                available: 0,
                            });
                        }
                    }
                    for id in records {
                        self.records.insert(id, PageState::Pinned);
                    }
                    results.push(ApplyResult::Unit);
                }
                ShardMutation::FreeRecords(records) => {
                    for id in records {
                        self.records.remove(&id);
                    }
                    results.push(ApplyResult::Unit);
                }
                ShardMutation::EnsureFireTokens(min_tokens) => {
                    self.max_fire_tokens = self.max_fire_tokens.max(min_tokens);
                    results.push(ApplyResult::U32(self.max_fire_tokens));
                }
                ShardMutation::UpdateBudget {
                    device_bytes,
                    yield_ratio,
                } => {
                    if let Some(bytes) = device_bytes {
                        // Treat each simulated page as 4 KiB for deterministic budget tests.
                        self.target_capacity_pages =
                            u32::try_from((bytes / 4096).max(1)).unwrap_or(u32::MAX);
                    }
                    self.reclaim_droppable_if_over_budget();
                    let pinned = self.pinned_page_count();
                    let ev = ShardEvent::CapacityChanged {
                        target_capacity_pages: self.target_capacity_pages,
                        pinned_pages: pinned,
                        max_fire_tokens: self.max_fire_tokens,
                        pressure: yield_ratio.clamp(0.0, 1.0),
                        host_room: None,
                    };
                    self.emit(ev);
                    results.push(ApplyResult::Unit);
                }
                ShardMutation::SettleFrame(_)
                | ShardMutation::ExpectFire(_)
                | ShardMutation::PublishLanded => {
                    results.push(ApplyResult::Unit);
                }
                _ => {
                    return Err(Error::unsupported("cpu", "apply_mutation"));
                }
            }
        }
        Ok(ApplyAck { results })
    }

    fn fire(&mut self, packet: FramePacket) -> Result<FrameAck> {
        if let Some((fault_frame, reason)) = &self.fault_on_frame
            && packet.frame_id.0 == *fault_frame
        {
            let msg = reason.clone();
            if let Some(mesh) = &self.mesh {
                mesh.abort_outgoing(&msg);
            }
            self.emit(ShardEvent::Fault(msg.clone()));
            return Err(Error::Device(msg));
        }
        if packet.steps.is_empty() {
            return Err(Error::Invalid("FramePacket carries no steps".into()));
        }
        let mut tickets = Vec::with_capacity(packet.steps.len());

        for (step_idx, step_pkt) in packet.steps.into_iter().enumerate() {
            let ctrl = step_pkt.control.base().clone();
            if ctrl.lanes() != step_pkt.step.lanes.len() {
                return Err(Error::Invalid(format!(
                    "StepControl lane count ({}) != Step lane count ({})",
                    ctrl.lanes(),
                    step_pkt.step.lanes.len()
                )));
            }
            let total_rows = ctrl.rows();
            if total_rows > self.max_fire_tokens {
                return Err(Error::Exhausted {
                    resource: "chunks",
                    wanted: u64::from(total_rows),
                    available: u64::from(self.max_fire_tokens),
                });
            }

            let mut seen_slots = BTreeSet::new();
            let mut step_readouts = Vec::new();
            for (lane_idx, lane) in step_pkt.step.lanes.iter().enumerate() {
                if !lane.kv_less && !seen_slots.insert(lane.slot) {
                    return Err(Error::Invalid(format!(
                        "slot {} appears twice in step {step_idx}",
                        lane.slot
                    )));
                }
                let start_row = ctrl.qo_indptr[lane_idx] as usize;
                let end_row = ctrl.qo_indptr[lane_idx + 1] as usize;
                let tokens = &ctrl.tokens[start_row..end_row];
                let start_pos = ctrl
                    .positions
                    .get(start_row)
                    .copied()
                    .unwrap_or(lane.kv.held);

                let fwd = self.ensure_slot(lane.slot)?;
                let outs = fwd
                    .step(tokens, start_pos, lane.word)
                    .map_err(Error::Device)?;
                for out in &outs {
                    if let Some(ro) = select_readout(out, &lane.readout) {
                        step_readouts.push(ro);
                    }
                }
            }

            self.wave_controls.insert(packet.wave_slot.0, ctrl);
            let fire_id = FireId(self.next_fire_id);
            self.next_fire_id = self.next_fire_id.wrapping_add(1).max(1);
            tickets.push(FireTicket {
                id: fire_id,
                readouts: step_readouts,
            });

            self.emit(ShardEvent::StepSettled {
                done: StepDone {
                    frame: packet.frame_id,
                    step: u32::try_from(step_idx).unwrap_or(u32::MAX),
                },
                outcome: StepOutcome::committed(),
                outbound_cells: Vec::new(),
                outbound_drained: false,
            });
        }

        Ok(FrameAck {
            frame_id: packet.frame_id,
            steps: tickets,
            refused: Vec::new(),
        })
    }

    fn drain_events(&mut self) -> Vec<ShardEvent> {
        std::mem::take(&mut self.events)
    }

    fn set_event_sink(&mut self, sink: EventSink) {
        self.sink = Some(sink);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine::Engine;
    use engine::fire::{FrameSubmission, KvDelta, Lane, Step};
    use engine::load::{Budgets, Checkpoint, LoadRequest, Residency};
    use engine::wire::{ControlPlan, ShardCoord, ShardHandshake, StepPacket, WaveSlot};
    use engine::{FrameId, StepRules};
    use poem_ir::{Dtype, Platform};
    use shard::Shard;

    fn tiny_trace() -> Trace {
        use poem::{ForwardHybrid, Input, StateRows, Weight, ops};

        struct Micro;

        impl ForwardHybrid for Micro {
            fn states(&self) -> StateRows {
                let mut spec = StateRows::new();
                spec.kv("kv", Dtype::Bf16, [16, 16], 8);
                spec
            }

            fn forward(&self, inputs: Input) {
                let w =
                    |name: &str, out: u64, inner: u64| Weight::sym(name, [out, inner], Dtype::Bf16);
                let table = w("embed", 32, 16);
                let x = ops::gather::embed(&inputs.tokens(), &table, 32);
                let q = ops::linear::matmul(&x, &w("q", 16, 16));
                let k = ops::linear::matmul(&x, &w("k", 16, 16));
                let v = ops::linear::matmul(&x, &w("v", 16, 16));
                ops::attn::kv_append(
                    &k,
                    Some(&v),
                    inputs.kv("kv"),
                    &inputs.write_page("kv"),
                    &inputs.write_offset("kv"),
                );
                let a = ops::attn::attend(
                    &q,
                    &inputs,
                    "kv",
                    2,
                    2,
                    8,
                    0.353_553_4,
                    None,
                    None,
                    None,
                    true,
                    None,
                    None,
                    false,
                    false,
                );
                let h = ops::linear::matmul(&a, &w("o", 16, 16));
                let y = ops::elemwise::add(&x, &h);
                let logits = ops::linear::lm_head(&y, &table);
                poem::output("logits", &logits, None);
            }
        }

        poem::trace_hybrid("cpu-tiny", &Micro, Platform::Cuda)
    }

    fn load_req(trace: Trace) -> LoadRequest {
        LoadRequest {
            trace,
            checkpoint: Checkpoint::None,
            budgets: Budgets {
                max_lanes: 8,
                max_tokens: 256,
                page_size: 16,
                max_context: 256,
                ..Budgets::default()
            },
            residency: Residency::default(),
            ordinal: 0,
            frames_in_flight: 1,
            steps: StepRules::default(),
        }
    }

    fn run_sequence_through_shard(mut shard: Shard, trace: Trace) -> (Vec<f32>, Vec<f32>) {
        let _loaded = shard.load(load_req(trace)).expect("load on shard");

        // Step 1: 3-token prefill
        let prefill = Step {
            lanes: vec![Lane {
                slot: 0,
                tokens: vec![3, 7, 11],
                positions: vec![0, 1, 2],
                kv: KvDelta {
                    held: 0,
                    ..KvDelta::default()
                },
                readout: Readout::Last,
                ..Lane::default()
            }],
            ..Step::default()
        };
        let t1 = shard
            .submit(&FrameSubmission::of(prefill))
            .expect("prefill submit");
        let r1 = t1.steps[0].readouts[0].values.clone();

        // Step 2: 1-token decode
        let decode = Step {
            lanes: vec![Lane {
                slot: 0,
                tokens: vec![19],
                positions: vec![3],
                kv: KvDelta {
                    held: 3,
                    ..KvDelta::default()
                },
                readout: Readout::Last,
                ..Lane::default()
            }],
            ..Step::default()
        };
        let t2 = shard
            .submit(&FrameSubmission::of(decode))
            .expect("decode submit");
        let r2 = t2.steps[0].readouts[0].values.clone();
        (r1, r2)
    }

    #[test]
    fn cpu_backend_local_and_loopback_match_forward_bitwise() {
        let trace = tiny_trace();
        let seed = 0x51a2_d00d_u64;

        // Oracle: direct engine_cpu::Forward
        let weights = deterministic_weights(seed);
        let mut oracle =
            Forward::new(trace.clone(), None, &move |n, c| weights(n, c)).expect("oracle forward");
        let o1 = oracle.step(&[3, 7, 11], 0, 0).expect("oracle prefill");
        let o2 = oracle.step(&[19], 3, 0).expect("oracle decode");
        let oracle_r1 = select_readout(&o1[0], &Readout::Last).unwrap().values;
        let oracle_r2 = select_readout(&o2[0], &Readout::Last).unwrap().values;

        // Shard::local
        let (local_r1, local_r2) = run_sequence_through_shard(
            Shard::local(Box::new(CpuBackend::deterministic(seed))),
            trace.clone(),
        );
        // Shard::loopback (full binary rmp-serde round-trip)
        let (loop_r1, loop_r2) = run_sequence_through_shard(
            Shard::loopback(Box::new(CpuBackend::deterministic(seed))),
            trace,
        );

        let bits = |v: &[f32]| -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() };
        assert_eq!(bits(&local_r1), bits(&oracle_r1), "local prefill bitwise");
        assert_eq!(bits(&local_r2), bits(&oracle_r2), "local decode bitwise");
        assert_eq!(bits(&loop_r1), bits(&oracle_r1), "loopback prefill bitwise");
        assert_eq!(bits(&loop_r2), bits(&oracle_r2), "loopback decode bitwise");
    }

    #[test]
    fn cpu_backend_loopback_multi_lane_and_pin_unpin_eviction() {
        let trace = tiny_trace();
        let mut shard = Shard::loopback(Box::new(CpuBackend::deterministic(7)));
        let _facts = shard
            .open(ShardLoadPlan {
                handshake: ShardHandshake::default(),
                coord: ShardCoord::default(),
                request: load_req(trace),
                comm: Default::default(),
                global_analysis: None,
            })
            .expect("open");

        // Allocate 4 pages, mark 2 droppable, then shrink budget to 2 pages -> autonomous eviction.
        shard
            .apply(vec![
                ShardMutation::AllocPages {
                    kind: PageKind::Kv,
                    pages: vec![10, 11, 12, 13],
                },
                ShardMutation::UnpinPages {
                    kind: PageKind::Kv,
                    pages: vec![12, 13],
                    mode: UnpinMode::Droppable,
                },
                ShardMutation::UpdateBudget {
                    device_bytes: Some(2 * 4096),
                    yield_ratio: 0.75,
                },
            ])
            .expect("apply budget shrink");

        // Trying to Pin an evicted Droppable page fails cleanly with Exhausted.
        let pin_err = shard
            .apply(vec![ShardMutation::PinPages {
                kind: PageKind::Kv,
                pages: vec![12],
            }])
            .expect_err("evicted droppable page must fail pin");
        assert!(matches!(pin_err, Error::Exhausted { .. }));

        // Multi-lane fire executes both lanes independently on one WaveSlot.
        let step = Step {
            lanes: vec![
                Lane {
                    slot: 0,
                    tokens: vec![1, 2],
                    positions: vec![0, 1],
                    kv: KvDelta::default(),
                    readout: Readout::Last,
                    ..Lane::default()
                },
                Lane {
                    slot: 1,
                    tokens: vec![5, 6, 7],
                    positions: vec![0, 1, 2],
                    kv: KvDelta::default(),
                    readout: Readout::Last,
                    ..Lane::default()
                },
            ],
            ..Step::default()
        };
        let ctrl = StepControl::from_step(&step, 16);
        let ack = shard
            .fire(FramePacket {
                frame_id: FrameId(1),
                wave_slot: WaveSlot(0),
                steps: vec![StepPacket {
                    step,
                    control: ControlPlan::Inline(ctrl),
                    inbound_cells: Vec::new(),
                }],
            })
            .expect("multi-lane fire");
        assert_eq!(ack.steps[0].readouts.len(), 2);
        assert_ne!(
            ack.steps[0].readouts[0].values,
            ack.steps[0].readouts[1].values
        );
    }
}
