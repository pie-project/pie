//! Adapts any [`engine::Engine`] implementation behind the shard-internal
//! [`engine::wire::Backend`] trait.

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex};

use engine::error::{Error, Result};
use engine::fire::{FrameId, FrameSubmission};
use engine::wire::{
    ApplyAck, ApplyResult, Backend, ChannelHoldPolicy, EventSink, FrameAck, FramePacket, PageKind,
    ShardEvent, ShardFacts, ShardLoadPlan, ShardMutation,
};
use engine::{Engine, StepDone, StepOutcome};

fn arm_boot_activation_rung(
    pool: &mut dyn engine::Pool,
    act_rungs: &[(u32, u32)],
    span_on_demand: bool,
    seg_chunks: u32,
    act_span_chunks: Option<u32>,
) -> Result<usize> {
    let (Some(&(first_tokens, _)), Some(&(_, widest_chunks))) = (act_rungs.first(), act_rungs.last()) else {
        return Ok(0);
    };
    let span_chunks = act_span_chunks.unwrap_or(widest_chunks);
    if span_on_demand && span_chunks > 0 {
        let _ = pool.commit_span(span_chunks.div_ceil(seg_chunks));
    }
    for idx in (1..act_rungs.len()).rev() {
        let target_tokens = act_rungs[idx].0;
        if target_tokens <= first_tokens {
            return Ok(idx);
        }
        match pool.set_rung(first_tokens, target_tokens) {
            Ok(()) => return Ok(idx),
            Err(Error::Exhausted { .. }) => {
                #[cfg(not(target_arch = "wasm32"))]
                tracing::debug!(
                    first_tokens,
                    target_tokens,
                    "boot activation rung exhausted under concurrent device pressure; stepping down"
                );
            }
            Err(err) => return Err(err),
        }
    }
    Ok(0)
}

fn push_event(sink: &Arc<Mutex<Option<EventSink>>>, events: &Arc<Mutex<Vec<ShardEvent>>>, ev: ShardEvent) {
    if let Some(cb) = sink.lock().unwrap().as_ref().cloned() {
        cb(ev);
    } else {
        events.lock().unwrap().push(ev);
    }
}

#[derive(Default)]
struct FrameIdMap {
    pending_submit: VecDeque<(FrameId, u32, bool)>,
    engine_to_client: BTreeMap<FrameId, (FrameId, u32, bool)>,
    emitted_sync_steps: BTreeMap<FrameId, u32>,
}

impl FrameIdMap {
    fn resolve(&mut self, engine_frame: FrameId, step: u32) -> FrameId {
        let entry = if let Some(&e) = self.engine_to_client.get(&engine_frame) {
            if step.saturating_add(1) >= e.1 { self.engine_to_client.remove(&engine_frame); }
            Some(e)
        } else if let Some(e) = self.pending_submit.pop_front() {
            if step.saturating_add(1) < e.1 { self.engine_to_client.insert(engine_frame, e); }
            Some(e)
        } else {
            None
        };
        if let Some((client_frame, _, track)) = entry {
            if track { *self.emitted_sync_steps.entry(client_frame).or_insert(0) += 1; }
            client_frame
        } else {
            engine_frame
        }
    }

    fn finish_sync_frame(&mut self, client_frame: FrameId) -> u32 {
        self.pending_submit.retain(|(cf, _, _)| *cf != client_frame);
        self.engine_to_client.retain(|_, (cf, _, _)| *cf != client_frame);
        self.emitted_sync_steps.remove(&client_frame).unwrap_or(0)
    }

    fn cancel_submitted(&mut self, client_frame: FrameId) {
        self.pending_submit.retain(|(cf, _, _)| *cf != client_frame);
        self.engine_to_client.retain(|_, (cf, _, _)| *cf != client_frame);
        self.emitted_sync_steps.remove(&client_frame);
    }

    fn confirm_submitted(&mut self, client_frame: FrameId, engine_frame: FrameId, fired_steps: u32) {
        if fired_steps == 0 {
            self.cancel_submitted(client_frame);
            return;
        }
        if let Some(pos) = self.pending_submit.iter().position(|(cf, _, _)| *cf == client_frame) {
            let (_, _, track) = self.pending_submit.remove(pos).unwrap();
            self.engine_to_client.insert(engine_frame, (client_frame, fired_steps, track));
        } else if let Some(entry) = self.engine_to_client.get_mut(&engine_frame)
            && entry.0 == client_frame
        {
            entry.1 = fired_steps;
        }
    }
}

/// Wraps an [`engine::Engine`] inside [`Backend`], driving `VmPool` and forwarding `ShardEvent`s.
pub struct EngineBackendAdapter {
    inner: Box<dyn Engine>,
    sink: Arc<Mutex<Option<EventSink>>>,
    events: Arc<Mutex<Vec<ShardEvent>>>,
    frame_map: Arc<Mutex<FrameIdMap>>,
    vm_pool: crate::vm_pool::VmPool,
    auth_token: Option<String>,
    checkpoint_override: Option<std::path::PathBuf>,
    blob_cache_dir: Option<std::path::PathBuf>,
    multi_shard: bool,
    stated_steps: engine::StatedSteps,
    shard_layout: Option<state::ShardLayout>,
    asynchronous: bool,
    has_completion: bool,
    page_size: u32,
}

impl EngineBackendAdapter {
    pub fn new<E: Engine + 'static>(inner: E) -> Self { Self::from_box(Box::new(inner)) }

    pub fn from_box(inner: Box<dyn Engine>) -> Self {
        Self {
            inner,
            sink: Arc::new(Mutex::new(None)),
            events: Arc::new(Mutex::new(Vec::new())),
            frame_map: Arc::new(Mutex::new(FrameIdMap::default())),
            vm_pool: crate::vm_pool::VmPool::new(),
            auth_token: None,
            checkpoint_override: None,
            blob_cache_dir: None,
            multi_shard: false,
            stated_steps: engine::StatedSteps::default(),
            shard_layout: None,
            asynchronous: false,
            has_completion: false,
            page_size: 16,
        }
    }

    #[must_use]
    pub fn with_auth_token(mut self, token: String) -> Self { self.auth_token = Some(token); self }
    #[must_use]
    pub fn with_checkpoint_override(mut self, path: std::path::PathBuf) -> Self { self.checkpoint_override = Some(path); self }
    #[must_use]
    pub fn with_blob_cache_dir(mut self, dir: std::path::PathBuf) -> Self { self.blob_cache_dir = Some(dir); self }
    pub fn into_inner(self) -> Box<dyn Engine> { self.inner }
    pub fn inner(&self) -> &dyn Engine { self.inner.as_ref() }
    pub fn inner_mut(&mut self) -> &mut dyn Engine { self.inner.as_mut() }

    /// Installs completion/tap sinks and captures sync/async flags without running
    /// [`Engine::load`], for unit tests wrapping mock engines.
    pub fn prime_without_load(&mut self) -> ShardFacts {
        self.install_sinks();
        let has_completion = self.inner.completion().is_some();
        let asynchronous = self.inner.completion().is_some_and(|c| c.asynchronous());
        self.has_completion = has_completion;
        self.asynchronous = asynchronous;
        let channel_hold_policy = match self.inner.channels_ref() {
            None => ChannelHoldPolicy::None,
            Some(ch) => {
                let probe = engine::ChannelRegistration {
                    id: engine::ChannelId(0),
                    shape: vec![1],
                    dtype: eta_ir::container::ChanDType::Act,
                    host_role: eta_ir::container::HostRole::Reader,
                    seeded: false,
                    extern_dir: None,
                    capacity: 1,
                    extern_name: Vec::new(),
                    slots: Vec::new(),
                };
                if ch.holds(&probe) { ChannelHoldPolicy::All } else { ChannelHoldPolicy::DeviceOnly }
            }
        };
        ShardFacts {
            kind: self.inner.kind().to_string(),
            page_size: self.page_size,
            loaded: engine::load::Loaded {
                caps: engine::caps::Capabilities {
                    device: engine::caps::DeviceFacts {
                        backend: self.inner.kind().to_string(),
                        domain: engine::transfer::MemoryDomain::HostPinned,
                        sms: 1,
                        unified_memory: true,
                        fp8_native: false,
                        native_mxfp4_moe: false,
                        storage_alignment: 64,
                        storage_max_tile_bytes: 0,
                        codegen_backend: None,
                        library_forms: engine::caps::LibraryForms::default(),
                    },
                    pools: engine::caps::PoolFacts::default(),
                    chunks: engine::chunk::ChunkFacts::default(),
                    limits: engine::caps::FireLimits {
                        max_lanes: 16,
                        max_tokens: 2048,
                        max_page_refs: 256,
                        max_context: 2048,
                        prefill_rows: 0,
                        prefill_lanes: 0,
                        max_readouts: 0,
                        replayed_rows: 0,
                        dispatch_depth: 1,
                    },
                    ports: eta_ir::registry::PortMask::NONE,
                    geometry: eta_ir::registry::GeometryClass::Host,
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
                    facts: Default::default(),
                    inputs: Vec::new(),
                    classes: Default::default(),
                    guest_cost: engine::caps::GuestCost::default(),
                    frames_in_flight: 1,
                    mixed_lanes: engine::caps::MixedLanes::default(),
                    host_ops: engine::caps::HostOps::default(),
                    steps: engine::StatedSteps::default(),
                    pages_per_lane: false,
                    hold_for_arrivals: false,
                },
                facts: engine::load::LoadFacts::default(),
            },
            device_facts: self.inner.device_facts().cloned(),
            readout_facts: self.inner.readout_facts().unwrap_or_default(),
            fire_ceiling: self.inner.fire_ceiling(),
            tap_groups: self.inner.taps().and_then(|t| t.groups()),
            cover_fingerprint: self.inner.cover_fingerprint(),
            committed_covers: self.inner.committed_covers().iter().map(|s| (*s).to_string()).collect(),
            skips_measuring: self.inner.skips_measuring(),
            measured_at_load: self.inner.measured_at_load(),
            asynchronous,
            disk_kv_tier: self.inner.disk_kv_tier(),
            supports_programs: self.inner.programs_ref().is_some(),
            supports_channels: self.inner.channels_ref().is_some(),
            channel_hold_policy,
            supports_peers: self.inner.peers().is_some(),
            supports_taps: self.inner.taps().is_some(),
            supports_vm_memory: self.inner.vm_memory().is_some(),
            vm_swap_pages: 0,
            shard_layout: None,
        }
    }

    fn emit(&self, event: ShardEvent) { push_event(&self.sink, &self.events, event); }

    fn run_vm<T>(&mut self, f: impl FnOnce(&mut crate::vm_pool::VmPool, &mut dyn Engine, &mut Vec<ShardEvent>) -> Result<T>) -> Result<T> {
        let mut evs = Vec::new();
        let res = f(&mut self.vm_pool, self.inner.as_mut(), &mut evs);
        for ev in evs { self.emit(ev); }
        res
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn translate_kv_pages(&self, pages: Vec<u32>) -> Result<Vec<u32>> {
        if self.vm_pool.is_initialized() {
            pages.iter().map(|&p| self.vm_pool.translate_kv_page(p)).collect()
        } else {
            Ok(pages)
        }
    }

    fn install_sinks(&mut self) {
        if let Some(completion) = self.inner.completion() {
            let (sink, events, frame_map) = (
                Arc::clone(&self.sink), Arc::clone(&self.events), Arc::clone(&self.frame_map),
            );
            completion.on_complete(Arc::new(move |mut done: StepDone, outcome: StepOutcome| {
                done.frame = frame_map.lock().unwrap().resolve(done.frame, done.step);
                push_event(&sink, &events, ShardEvent::StepSettled {
                    done,
                    outcome,
                    outbound_cells: Vec::new(),
                    outbound_drained: false,
                });
            }));
        }
        if let Some(taps) = self.inner.taps() {
            let (sink, events) = (Arc::clone(&self.sink), Arc::clone(&self.events));
            taps.subscribe(Arc::new(move |t| push_event(&sink, &events, ShardEvent::Tapped(t))));
        }
    }

    fn apply_one(&mut self, mutation: ShardMutation) -> Result<ApplyResult> {
        self.inner.bind_thread()?;
        let kind = self.inner.kind();
        macro_rules! sub {
            ($acc:ident, $verb:literal) => {
                self.inner.$acc().ok_or_else(|| Error::unsupported(kind, $verb))?
            };
        }
        match mutation {
            ShardMutation::RegisterProgram { reg, prewarm_only } => {
                if prewarm_only {
                    sub!(programs, "prewarm_programs").prewarm(&[reg])?;
                    Ok(ApplyResult::Unit)
                } else {
                    let id = sub!(programs, "register_program").register(&reg)?;
                    let fire_facts = if self.vm_pool.is_initialized() {
                        engine::FireFacts::default()
                    } else {
                        self.inner
                            .programs_ref()
                            .and_then(|p| p.fire_facts(id, &engine::BindExtents::default()).ok())
                            .unwrap_or_default()
                    };
                    Ok(ApplyResult::ProgramRegistered { id, fire_facts })
                }
            }
            ShardMutation::CloseProgram(id) => { sub!(programs, "close_program").close_program(id)?; Ok(ApplyResult::Unit) }
            ShardMutation::BindInstance(mut binding) => {
                let guard = self.run_vm(|vm, eng, evs| vm.prepare_instance(eng, &mut binding, evs))?;
                let bound = match sub!(programs, "bind_instance").bind(&binding) {
                    Ok(b) => b,
                    Err(e) => { self.vm_pool.release_instance_guard(guard); return Err(e); }
                };
                self.vm_pool.track_instance(bound.id, guard);
                Ok(ApplyResult::BoundInstance(bound))
            }
            ShardMutation::CloseInstance(id) => {
                let freed = sub!(programs, "close_instance").close(id)?;
                self.vm_pool.release_instance(id);
                Ok(ApplyResult::U64(freed))
            }
            ShardMutation::BeamList { instance, beam } => {
                let phys = sub!(programs, "beam_list").beam_list(instance, beam)?;
                Ok(ApplyResult::U32Vec(self.vm_pool.reverse_translate_kv_pages(phys)))
            }
            ShardMutation::RegisterAdapter(reg) => {
                sub!(programs, "register_adapter").adapter(&reg)?;
                Ok(ApplyResult::Unit)
            }
            ShardMutation::OpenChannel(mut reg) => {
                let slots = self.run_vm(|vm, eng, evs| vm.prepare_channel(eng, &mut reg, evs))?;
                let registered = match sub!(channels, "register_channel").open(&reg) {
                    Ok(r) => r,
                    Err(e) => { self.vm_pool.release_untracked_channel_slots(slots); return Err(e); }
                };
                self.vm_pool.track_channel(registered.id, slots);
                Ok(ApplyResult::RegisteredChannel(registered))
            }
            ShardMutation::CloseChannel(id) => {
                sub!(channels, "close_channel").close(id)?;
                self.vm_pool.release_channel(id);
                Ok(ApplyResult::Unit)
            }
            ShardMutation::PublishChannel { instance, channel, cell } => Ok(ApplyResult::Bool(sub!(channels, "publish_channel").publish(instance, channel, &cell)?)),
            ShardMutation::TakeChannel { instance, channel } => Ok(ApplyResult::OptBytes(sub!(channels, "take_channel").take(instance, channel)?)),
            ShardMutation::ExportKvToPool { pool_addr, logical_keys, pages } => {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let layout = self.shard_layout.clone().ok_or_else(|| Error::Invalid("ExportKvToPool before Open".into()))?;
                    let phys = self.translate_kv_pages(pages)?;
                    let data = sub!(peers, "export_kv_to_pool").read_device_kv_bytes(&phys)?;
                    let bytes_transferred = transport::reshard::push_shard_to_pool_sync(&pool_addr, &layout, &logical_keys, data).map_err(Error::Device)?;
                    Ok(ApplyResult::KvExported { bytes_transferred, layout: Box::new(layout) })
                }
                #[cfg(target_arch = "wasm32")]
                { let _ = (pool_addr, logical_keys, pages); Err(Error::unsupported(kind, "export_kv_to_pool")) }
            }
            ShardMutation::ImportKvFromPool { pool_addr, src_layouts, logical_keys, local_pages } => {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let layout = self.shard_layout.clone().ok_or_else(|| Error::Invalid("ImportKvFromPool before Open".into()))?;
                    let phys = self.translate_kv_pages(local_pages)?;
                    let (buf, bytes_transferred) = transport::reshard::fetch_resharded_from_pool_sync(&pool_addr, &src_layouts, &layout, &logical_keys).map_err(Error::Device)?;
                    sub!(peers, "import_kv_from_pool").write_device_kv_bytes(&phys, &buf)?;
                    Ok(ApplyResult::KvImported { bytes_transferred })
                }
                #[cfg(target_arch = "wasm32")]
                { let _ = (pool_addr, src_layouts, logical_keys, local_pages); Err(Error::unsupported(kind, "import_kv_from_pool")) }
            }
            ShardMutation::ResolveStepControl { mut step, control } => {
                if self.vm_pool.is_initialized() { self.vm_pool.translate_step(&mut step)?; }
                Ok(ApplyResult::StepControl(Box::new(self.inner.resolve_step_control(&step, control)?)))
            }
            ShardMutation::AllocPages { kind: PageKind::Record, pages } => {
                self.run_vm(|vm, e, evs| {
                    for &id in &pages { vm.alloc_record(e, id, evs)?; }
                    Ok(())
                })?;
                Ok(ApplyResult::Unit)
            }
            ShardMutation::AllocPages { kind, pages } => { self.run_vm(|vm, e, evs| vm.alloc_pages(e, kind, &pages, evs))?; Ok(ApplyResult::Unit) }
            ShardMutation::ClonePages { kind: PageKind::Record, pairs } => {
                self.run_vm(|vm, e, evs| {
                    for &(src, dst) in &pairs { vm.fork_record(e, src, dst, evs)?; }
                    Ok(())
                })?;
                Ok(ApplyResult::Unit)
            }
            ShardMutation::ClonePages { kind, pairs } => { self.run_vm(|vm, e, evs| vm.clone_pages(e, kind, &pairs, evs))?; Ok(ApplyResult::Unit) }
            ShardMutation::UnpinPages { kind: PageKind::Record, pages, mode } => { self.run_vm(|vm, e, evs| vm.unpin_records(e, &pages, mode, evs))?; Ok(ApplyResult::Unit) }
            ShardMutation::UnpinPages { kind, pages, mode } => { self.run_vm(|vm, e, evs| vm.unpin_pages(e, kind, &pages, mode, evs))?; Ok(ApplyResult::Unit) }
            ShardMutation::PinPages { kind: PageKind::Record, pages } => { self.run_vm(|vm, e, evs| vm.pin_records(e, &pages, evs))?; Ok(ApplyResult::Unit) }
            ShardMutation::PinPages { kind, pages } => { self.run_vm(|vm, e, evs| vm.pin_pages(e, kind, &pages, evs))?; Ok(ApplyResult::Unit) }
            ShardMutation::FreePages { kind: PageKind::Record, pages } => { self.vm_pool.free_records(&pages)?; Ok(ApplyResult::Unit) }
            ShardMutation::FreePages { kind, pages } => { self.vm_pool.free_pages(kind, &pages)?; Ok(ApplyResult::Unit) }
            ShardMutation::EnsureFireTokens(tokens) => Ok(ApplyResult::U32(self.run_vm(|vm, e, evs| vm.ensure_fire_tokens(e, tokens, evs))?)),
            ShardMutation::UpdateBudget { device_bytes, yield_ratio } => {
                self.run_vm(|vm, e, evs| vm.update_budget(e, device_bytes, yield_ratio, evs))?;
                Ok(ApplyResult::Unit)
            }
        }
    }
}

impl Backend for EngineBackendAdapter {
    fn kind(&self) -> &str { self.inner.kind() }

    fn open(&mut self, mut plan: ShardLoadPlan) -> Result<ShardFacts> {
        plan.handshake.verify(&engine::wire::ShardHandshake::default())?;
        self.install_sinks();
        self.multi_shard = plan.coord.pp_size > 1 || plan.coord.tp_size > 1;
        if let Some(ckpt) = &self.checkpoint_override {
            plan.request.checkpoint = engine::load::Checkpoint::Path(ckpt.clone());
        } else if let engine::load::Checkpoint::Remote { local_path, stream_addr, model_tag } = &plan.request.checkpoint {
            if local_path.is_file() {
                plan.request.checkpoint = engine::load::Checkpoint::Path(local_path.clone());
            } else {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let cache_dir = self.blob_cache_dir.clone().unwrap_or_else(|| {
                        std::env::temp_dir().join("pie-blob-cache")
                    });
                    let params = plan
                        .request
                        .trace
                        .params
                        .iter()
                        .filter(|p| p.source == poem_ir::ParamSource::Checkpoint)
                        .map(|p| checkpoint::stream::ParamSliceRequest {
                            name: p.name.clone(),
                            block_group: 1,
                            cut: match &p.shard {
                                poem_ir::Split::Cut { axis, segments, heads } => Some(checkpoint::stream::ParamCut {
                                    axis: *axis,
                                    segments: segments.clone(),
                                    heads: heads.clone(),
                                }),
                                _ => None,
                            },
                        })
                        .collect();
                    let req = checkpoint::stream::RankSliceRequest {
                        model_tag: model_tag.clone(),
                        tp_rank: plan.coord.tp_rank,
                        tp_world: plan.coord.tp_size.max(1),
                        params,
                        have_key: None,
                        auth_token: self.auth_token.clone(),
                    };
                    let mat = checkpoint::stream::fetch_rank_slices_to_cache(
                        stream_addr,
                        &req,
                        &cache_dir,
                        checkpoint::stream::DEFAULT_BLOB_CACHE_BYTES,
                    )
                    .map_err(|e| Error::Load(format!("remote weight slice stream: {e}")))?;
                    tracing::info!(
                        path = %mat.path.display(),
                        key = %mat.manifest_key,
                        bytes = mat.bytes_transferred,
                        cache_hit = mat.cache_hit,
                        "materialized remote shard weights"
                    );
                    plan.request.checkpoint = engine::load::Checkpoint::Path(mat.path);
                }
                #[cfg(target_arch = "wasm32")]
                {
                    let _ = (stream_addr, model_tag);
                    return Err(Error::Load("remote weight streaming is unavailable on wasm32".into()));
                }
            }
        }
        self.inner.configure_shard(plan.coord, &plan.comm, self.auth_token.as_deref())?;
        let page_size = plan.request.budgets.page_size.max(1);
        let shard_layout = Some(engine::wire::shard_layout_from_trace(&plan.request.trace, plan.coord, page_size));
        self.shard_layout = shard_layout.clone();
        let mut loaded = self.inner.load(plan.request)?;
        self.page_size = page_size;
        self.stated_steps = loaded.caps.steps.clone();
        let readout_facts = self.inner.readout_facts()?;
        let device_facts = self.inner.device_facts().cloned();
        let device_domain = device_facts.as_ref().map_or(engine::transfer::MemoryDomain::HostPinned, |f| f.domain);
        let initial_table = self.inner.pool().and_then(|pool| pool.chunk_table().ok());
        if !loaded.caps.chunks.shapes.is_empty() {
            let (act_rungs, span_on_demand, seg_chunks, act_span_chunks) = (
                loaded.caps.chunks.act_chunks.clone(),
                loaded.caps.chunks.span_backed_on_demand,
                loaded.caps.chunks.segment_chunks.max(1),
                loaded.caps.chunks.act_span_chunks,
            );
            self.vm_pool.init(&loaded.caps.chunks, device_domain, initial_table);
            if let Some(pool) = self.inner.pool() {
                let armed_idx = arm_boot_activation_rung(pool, &act_rungs, span_on_demand, seg_chunks, act_span_chunks)?;
                self.vm_pool.set_current_rung_idx(armed_idx);
            }
            self.vm_pool.boot_weights(&mut *self.inner)?;
            loaded.caps.chunks = self.vm_pool.logical_chunk_facts();
        }
        let vm_active = self.vm_pool.is_initialized();
        let has_completion = self.inner.completion().is_some();
        let asynchronous = self.inner.completion().is_some_and(|c| c.asynchronous());
        self.has_completion = has_completion;
        self.asynchronous = asynchronous;
        let channel_hold_policy = match self.inner.channels_ref() {
            None => ChannelHoldPolicy::None,
            Some(ch) => {
                let probe_host = engine::ChannelRegistration {
                    id: engine::ChannelId(0),
                    shape: vec![1],
                    dtype: eta_ir::container::ChanDType::Act,
                    host_role: eta_ir::container::HostRole::Reader,
                    seeded: false,
                    extern_dir: None,
                    capacity: 1,
                    extern_name: Vec::new(),
                    slots: Vec::new(),
                };
                if ch.holds(&probe_host) {
                    ChannelHoldPolicy::All
                } else {
                    ChannelHoldPolicy::DeviceOnly
                }
            }
        };
        Ok(ShardFacts {
            kind: self.inner.kind().to_string(),
            page_size,
            loaded,
            device_facts,
            readout_facts,
            fire_ceiling: self.inner.fire_ceiling(),
            tap_groups: self.inner.taps().and_then(|t| t.groups()),
            cover_fingerprint: self.inner.cover_fingerprint(),
            committed_covers: self.inner.committed_covers().iter().map(|s| (*s).to_string()).collect(),
            skips_measuring: self.inner.skips_measuring(),
            measured_at_load: self.inner.measured_at_load(),
            asynchronous,
            disk_kv_tier: !vm_active && self.inner.disk_kv_tier(),
            supports_programs: self.inner.programs_ref().is_some(),
            supports_channels: self.inner.channels_ref().is_some(),
            channel_hold_policy,
            supports_peers: self.inner.peers().is_some(),
            supports_taps: self.inner.taps().is_some(),
            supports_vm_memory: vm_active,
            vm_swap_pages: self.vm_pool.swap_kv_pages(),
            shard_layout,
        })
    }

    fn apply(&mut self, mutations: Vec<ShardMutation>) -> Result<ApplyAck> {
        let mut results = Vec::with_capacity(mutations.len());
        for m in mutations { results.push(self.apply_one(m)?); }
        Ok(ApplyAck { results })
    }

    fn fire(&mut self, packet: FramePacket) -> Result<FrameAck> {
        if packet.steps.is_empty() { return Err(Error::Invalid("FramePacket carries no steps".into())); }
        if self.multi_shard { self.inner.bind_thread()?; }
        let (client_frame_id, step_count) = (packet.frame_id, u32::try_from(packet.steps.len()).unwrap_or(u32::MAX));
        let mut steps = Vec::with_capacity(packet.steps.len());
        for mut sp in packet.steps {
            let ctrl = sp.control.base();
            if ctrl.lanes() != sp.step.lanes.len() {
                return Err(Error::Invalid(format!("StepControl lane count ({}) != Step lanes ({})", ctrl.lanes(), sp.step.lanes.len())));
            }
            if self.multi_shard && sp.step.attachments.is_empty() && !ctrl.tokens.is_empty() && ctrl.qo_indptr.len() == sp.step.lanes.len() + 1 {
                for (i, lane) in sp.step.lanes.iter_mut().enumerate() {
                    let (s, e) = (ctrl.qo_indptr[i] as usize, ctrl.qo_indptr[i + 1] as usize);
                    if e <= ctrl.tokens.len() && e >= s {
                        lane.tokens.clear();
                        lane.tokens.extend_from_slice(&ctrl.tokens[s..e]);
                    }
                }
            }
            if self.vm_pool.is_initialized() { self.vm_pool.translate_step(&mut sp.step)?; }
            if sp.step.shape.is_none() && !self.stated_steps.shapes.is_empty() {
                let comp = engine::StepComposition::of(&sp.step.lanes);
                let shape = self.stated_steps.shapes.fire_shape(&comp).map_err(|gap| {
                    Error::Invalid(format!("shard {} has no covering recorded rung for step: {gap}", self.inner.kind()))
                })?;
                if self.stated_steps.eager.contains(&shape.id) {
                    return Err(Error::Invalid(format!("shard {} matched eager rung {} for step {comp}", self.inner.kind(), shape.id)));
                }
                sp.step.shape = Some(shape);
            }
            let kind = self.inner.kind();
            for (instance, channel, cell) in sp.inbound_cells {
                let channels = self.inner.channels().ok_or_else(|| Error::unsupported(kind, "publish_channel"))?;
                let _ = channels.publish(instance, channel, &cell)?;
            }
            steps.push(sp.step);
        }

        let sync_settle = !self.asynchronous || packet.barrier;
        if let Some(c) = self.inner.completion() {
            for s in &steps {
                c.expect_fire(s);
            }
        }
        if self.has_completion {
            self.frame_map.lock().unwrap().pending_submit.push_back((client_frame_id, step_count, sync_settle));
        }
        let step_shapes: Vec<_> = if self.multi_shard { steps.iter().map(|s| s.shape).collect() } else { Vec::new() };
        let mut ticket = match self.inner.submit(&FrameSubmission { steps }) {
            Ok(t) => {
                if self.has_completion {
                    self.frame_map.lock().unwrap().confirm_submitted(
                        client_frame_id,
                        t.id,
                        u32::try_from(t.steps.len()).unwrap_or(u32::MAX),
                    );
                }
                if self.multi_shard {
                    let live = self.inner.live();
                    for shape in step_shapes { live.fired(shape); }
                }
                t
            }
            Err(err) => {
                if self.has_completion { self.frame_map.lock().unwrap().cancel_submitted(client_frame_id); }
                return Err(err);
            }
        };

        if sync_settle {
            self.inner.settle_frame(&mut ticket)?;
            if let Some(c) = self.inner.completion() {
                let _ = c.publish_landed();
            }
            let already = if self.has_completion { self.frame_map.lock().unwrap().finish_sync_frame(client_frame_id) } else { 0 };
            for idx in (already as usize)..ticket.steps.len() {
                self.emit(ShardEvent::StepSettled {
                    done: StepDone { frame: client_frame_id, step: u32::try_from(idx).unwrap_or(u32::MAX) },
                    outcome: StepOutcome::committed(),
                    outbound_cells: Vec::new(),
                    outbound_drained: false,
                });
            }
        }
        let ack = FrameAck {
            frame_id: client_frame_id,
            steps: ticket.steps,
            refused: ticket.refused,
            live_tallies: self.inner.live().snapshot(),
        };
        Ok(ack)
    }

    fn drain_events(&mut self) -> Vec<ShardEvent> { std::mem::take(&mut *self.events.lock().unwrap()) }
    fn set_event_sink(&mut self, sink: EventSink) { *self.sink.lock().unwrap() = Some(sink); }
    fn bind_thread(&mut self) -> Result<()> { self.inner.bind_thread() }
    fn live(&self) -> engine::live::Live { self.inner.live() }
    fn host_room(&self) -> Option<engine::HostRoom> { self.inner.host_room() }
    fn committed_covers_static(&self) -> &'static [&'static str] { self.inner.committed_covers() }
    fn set_piggyback_channels(&mut self, _enabled: bool) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine::fire::FrameTicket;
    use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};

    #[test]
    fn frame_id_map_drops_zero_step_refusal_without_stealing_next_frame() {
        let mut map = FrameIdMap::default();
        // Frame 100 submitted, then refused with 0 fired steps.
        map.pending_submit.push_back((FrameId(100), 4, false));
        map.confirm_submitted(FrameId(100), FrameId(1), 0);
        // Frame 101 submitted and accepted with 2 fired steps on engine frame 2.
        map.pending_submit.push_back((FrameId(101), 2, false));
        map.confirm_submitted(FrameId(101), FrameId(2), 2);
        // Engine completions for frame 2 must resolve to client frame 101, not 100.
        assert_eq!(map.resolve(FrameId(2), 0), FrameId(101));
        assert_eq!(map.resolve(FrameId(2), 1), FrameId(101));
        assert!(map.pending_submit.is_empty() && map.engine_to_client.is_empty());
    }

    #[derive(Debug)]
    struct MirrorProbe(Arc<[AtomicU64; 2]>);
    impl engine::channel::MirrorMemory for MirrorProbe {
        fn words(&self) -> &[AtomicU64] { &self.0[..] }
        fn cells(&self) -> &[AtomicU8] { &[] }
        fn cell_words(&self) -> &[AtomicU64] { &[] }
    }

    struct ChannelCursorEngine {
        words: Arc<[AtomicU64; 2]>,
    }
    impl Engine for ChannelCursorEngine {
        fn kind(&self) -> &'static str { "cpu" }
        fn committed_covers(&self) -> &'static [&'static str] { &[] }
        fn skips_measuring(&self) -> bool { true }
        fn measured_at_load(&self) -> Vec<String> { Vec::new() }
        fn load(&mut self, _: engine::load::LoadRequest) -> Result<engine::load::Loaded> {
            Err(Error::unsupported("cpu", "load"))
        }
        fn submit(&mut self, f: &FrameSubmission) -> Result<FrameTicket> {
            self.words[1].fetch_add(1, Ordering::Release);
            Ok(FrameTicket { id: FrameId(1), steps: vec![engine::fire::FireTicket::default(); f.steps.len()], refused: vec![] })
        }
        fn settle_frame(&mut self, _: &mut FrameTicket) -> Result<()> { Ok(()) }
        fn channels(&mut self) -> Option<&mut dyn engine::Channels> { Some(self) }
        fn channels_ref(&self) -> Option<&dyn engine::Channels> { Some(self) }
    }
    impl engine::Channels for ChannelCursorEngine {
        fn holds(&self, _: &engine::channel::ChannelRegistration) -> bool { true }
        fn open(&mut self, _: &engine::channel::ChannelRegistration) -> Result<engine::channel::RegisteredChannel> {
            Ok(engine::channel::RegisteredChannel {
                id: engine::channel::ChannelId(1),
                reader_wait_id: 0,
                writer_wait_id: 0,
                mirror: Some(engine::channel::HostMirror {
                    capacity: 4,
                    cell_bytes: 4,
                    memory: Arc::new(MirrorProbe(Arc::clone(&self.words))),
                }),
            })
        }
        fn close(&mut self, _: engine::channel::ChannelId) -> Result<()> { Ok(()) }
        fn publish(&mut self, _: engine::program::InstanceId, _: u32, _: &[u8]) -> Result<bool> { Ok(true) }
        fn take(&mut self, _: engine::program::InstanceId, _: u32) -> Result<Option<Vec<u8>>> {
            let h = self.words[0].load(Ordering::Acquire);
            let t = self.words[1].load(Ordering::Acquire);
            if h < t {
                self.words[0].store(h + 1, Ordering::Release);
                Ok(Some(vec![1, 2, 3, 4]))
            } else {
                Ok(None)
            }
        }
    }

    #[test]
    fn adapter_completion_does_not_mutate_channel_mirror_behind_engine() {
        let words = Arc::new([AtomicU64::new(0), AtomicU64::new(0)]);
        let mut adapter = EngineBackendAdapter::new(ChannelCursorEngine { words: Arc::clone(&words) });
        adapter.set_piggyback_channels(true);
        let step = engine::fire::Step::default();
        let pkt = FramePacket {
            frame_id: FrameId(1),
            wave_slot: engine::wire::WaveSlot(0),
            steps: vec![engine::wire::StepPacket {
                control: engine::wire::ControlPlan::Inline(engine::wire::StepControl::from_step(&step, 16)),
                step,
                inbound_cells: vec![],
            }],
            barrier: false,
        };
        adapter.fire(pkt).unwrap();
        let evs = adapter.drain_events();
        assert!(matches!(evs.as_slice(), [ShardEvent::StepSettled { outbound_drained: false, .. }]));
        // Mirror HEAD_WORD must remain untouched until `Channels::take` runs.
        assert_eq!(words[0].load(Ordering::Acquire), 0);
        assert_eq!(words[1].load(Ordering::Acquire), 1);
        let ack = adapter.apply(vec![ShardMutation::TakeChannel { instance: engine::program::InstanceId(1), channel: 0 }]).unwrap();
        match ack.results.as_slice() {
            [ApplyResult::OptBytes(Some(b))] => assert_eq!(b.as_slice(), &[1, 2, 3, 4]),
            other => panic!("unexpected TakeChannel ack: {other:?}"),
        }
        assert_eq!(words[0].load(Ordering::Acquire), 1);
    }

    #[test]
    fn boot_activation_rung_steps_down_on_exhausted() {
        struct CapPool { max_tokens: u32, attempted: Vec<(u32, u32)> }
        impl Engine for CapPool {
            fn kind(&self) -> &'static str { "cpu" }
            fn committed_covers(&self) -> &'static [&'static str] { &[] }
            fn skips_measuring(&self) -> bool { true }
            fn measured_at_load(&self) -> Vec<String> { Vec::new() }
            fn load(&mut self, _: engine::load::LoadRequest) -> Result<engine::load::Loaded> { Err(Error::unsupported("cpu", "load")) }
            fn submit(&mut self, _: &FrameSubmission) -> Result<FrameTicket> { Err(Error::unsupported("cpu", "submit")) }
            fn settle_frame(&mut self, _: &mut FrameTicket) -> Result<()> { Ok(()) }
        }
        impl engine::Pool for CapPool {
            fn commit(&mut self, _: u32) -> Result<()> { Ok(()) }
            fn release(&mut self, _: u32) -> Result<()> { Ok(()) }
            fn evacuate(&mut self, _: &engine::chunk::Evacuation) -> Result<()> { Ok(()) }
            fn chunk_table(&self) -> Result<engine::ChunkTable> { Ok(engine::ChunkTable::identity(64)) }
            fn set_rung(&mut self, from: u32, to: u32) -> Result<()> {
                self.attempted.push((from, to));
                if to > self.max_tokens {
                    Err(Error::Exhausted { resource: "device memory", wanted: u64::from(to), available: u64::from(self.max_tokens) })
                } else {
                    Ok(())
                }
            }
        }
        let rungs = [(64, 2), (512, 8), (2048, 24), (4096, 48)];
        let mut pool = CapPool { max_tokens: 2048, attempted: Vec::new() };
        let idx = arm_boot_activation_rung(&mut pool, &rungs, true, 4, None).unwrap();
        assert_eq!(idx, 2);
        assert_eq!(pool.attempted, vec![(64, 4096), (64, 2048)]);

        let mut tight = CapPool { max_tokens: 64, attempted: Vec::new() };
        let idx0 = arm_boot_activation_rung(&mut tight, &rungs, false, 4, None).unwrap();
        assert_eq!(idx0, 0);
    }
}
