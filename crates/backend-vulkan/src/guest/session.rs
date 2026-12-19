#![allow(unsafe_code)]
use std::sync::Arc;

use ash::vk;
use eta_compiler::codegen::launch::LaunchPackage;
use eta_exec::{Extents, ValueDesc};

use crate::device::Context;
use crate::device::alloc::Buffer;
use crate::device::ctx::{Core, Frame, Pending};
use backend_gpu::error::{Fault, Result};
use backend_gpu::store::Pools;
use backend_gpu::store::layout::INSTANCE;

use crate::serve::GuestRing;
use backend_gpu::backend::Buffer as _;
use backend_gpu::guest::held::{self, TableLayout, consecutive};
use backend_gpu::guest::ring::{Berth, PassLayout};
use backend_gpu::guest::session::{
    Bases, HEAP_BINDING, STATUS_BINDING, STATUS_SPAN, STEP_BINDING, StageTables, TABLES_BINDING,
    run_bases, stage_tables, step_groups, step_records, step_stride,
};
use backend_gpu::guest::state::{GuestLayout, Side};
use engine::guest_claims::{Claims, Holder, PairClaim, Run};

/// Where an instance's or its pair's state lies
/// ([`backend_gpu::guest::state::Placed`]).
pub type Pair = backend_gpu::guest::state::Placed<crate::device::Api>;

/// A span of a pool slot (or run) a guest holds.
pub type Held = held::Held<crate::device::Api>;

/// Every guest pipeline: one a call of the closed set
/// ([`backend_gpu::guest::step_calls`]), each from a module of its own, all
/// on one layout. Built at load, before the engine serves, and shared by
/// every session: a program registered while serving dispatches these and
/// builds none. One a bind finds missing it builds then and counts
/// ([`Library::built_serving`]).
pub struct Library {
    core: Arc<Core>,
    layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
    /// Set 1's layout: the fire's readout seat ([`super::SEAT_BINDING`]).
    seat_layout: vk::DescriptorSetLayout,
    /// By call; why one is missing where it did not lower or build.
    pipelines: std::sync::Mutex<Vec<std::result::Result<vk::Pipeline, String>>>,
    /// Pipelines [`Library::forget`] took out, which a session may still
    /// dispatch: destroyed with the library.
    retired: std::sync::Mutex<Vec<vk::Pipeline>>,
    /// Pipelines built after the load, at a bind.
    serving: std::sync::atomic::AtomicU64,
    /// Where every live instance's slots and heap lie ([`Claims`]).
    claims: Claims,
}

impl Drop for Library {
    fn drop(&mut self) {
        let d = &self.core.device;
        // SAFETY: the last `Arc<Library>` is gone with the plane and every
        // session that ran its pipelines; each session settles its frames
        // before it drops, so no pending command uses them.
        let built = self.pipelines.get_mut().expect("library lock poisoned");
        let retired = self.retired.get_mut().expect("library lock poisoned");
        unsafe {
            for pipeline in built.iter().flatten().chain(retired.iter()) {
                d.destroy_pipeline(*pipeline, None);
            }
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
            d.destroy_descriptor_set_layout(self.seat_layout, None);
        }
    }
}

impl std::fmt::Debug for Library {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Library")
            .field("calls", &backend_gpu::guest::step_calls())
            .field("built", &self.built())
            .finish()
    }
}

impl Library {
    /// Lowers and builds every call, spread over the host's cores: a driver
    /// takes tens of milliseconds a pipeline.
    pub fn build(device: &Context) -> Result<Library> {
        let core = device.core();
        let bindings: Vec<vk::DescriptorSetLayoutBinding> = crate::guest::stage_layout()
            .into_iter()
            .map(|(i, slot)| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i)
                    .descriptor_type(crate::guest::descriptor_type(slot))
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let seat_bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(super::SEAT_BINDING)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE)];
        let d = &core.device;
        // SAFETY: `d` is live; the create infos and what they borrow are
        // locals that outlive their calls; each set layout made is
        // destroyed if a later create is refused.
        let (set_layout, seat_layout, layout) = unsafe {
            let set_layout = d
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )
                .map_err(|e| core.fault("vkCreateDescriptorSetLayout", e))?;
            let seat_layout = match d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&seat_bindings),
                None,
            ) {
                Ok(seat_layout) => seat_layout,
                Err(e) => {
                    d.destroy_descriptor_set_layout(set_layout, None);
                    return Err(core.fault("vkCreateDescriptorSetLayout", e));
                }
            };
            let set_layouts = [set_layout, seat_layout];
            match d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts),
                None,
            ) {
                Ok(layout) => (set_layout, seat_layout, layout),
                Err(e) => {
                    d.destroy_descriptor_set_layout(set_layout, None);
                    d.destroy_descriptor_set_layout(seat_layout, None);
                    return Err(core.fault("vkCreatePipelineLayout", e));
                }
            }
        };
        let lowered = lowered_calls();
        let calls = lowered.len();
        let threads = host_threads(calls);
        let cache = device.pipeline_cache();
        let handle = cache.handle();
        let pipelines = spread(calls, threads, |call| {
            lowered[call]
                .as_ref()
                .map_err(Clone::clone)
                .and_then(|code| build_call(core, handle, layout, code))
        });
        cache.built();
        for (call, why) in pipelines
            .iter()
            .enumerate()
            .filter_map(|(at, built)| built.as_ref().err().map(|why| (at, why)))
        {
            tracing::warn!(call, %why, "a guest step's pipeline did not build");
        }
        Ok(Library {
            core: Arc::clone(core),
            layout,
            set_layout,
            seat_layout,
            pipelines: std::sync::Mutex::new(pipelines),
            retired: std::sync::Mutex::default(),
            serving: std::sync::atomic::AtomicU64::new(0),
            claims: Claims::default(),
        })
    }

    /// Claims every holder's runs where an evacuation left them, in one
    /// step ([`Claims::claim_all`]): refused by name, every claim as it
    /// stood, where one lands on another's.
    pub fn claim_moved(&self, moved: &[(Holder, Vec<Run>)]) -> Result<()> {
        self.claims.claim_all(moved)?;
        Ok(())
    }

    /// The calls whose pipelines are built.
    #[must_use]
    pub fn built(&self) -> usize {
        let pipelines = self.pipelines.lock().expect("library lock poisoned");
        pipelines.iter().filter(|built| built.is_ok()).count()
    }

    /// Why call `call` has no pipeline built, or `None` where it has one.
    #[must_use]
    pub fn unbuilt(&self, call: u32) -> Option<String> {
        let pipelines = self.pipelines.lock().expect("library lock poisoned");
        match pipelines.get(call as usize) {
            Some(Ok(_)) => None,
            Some(Err(why)) => Some(why.clone()),
            None => Some(format!(
                "call {call} is past the {} the library holds",
                pipelines.len()
            )),
        }
    }

    /// The pipelines built after the load, each at a bind that found its
    /// call missing: none, where the load built every call.
    #[must_use]
    pub fn built_serving(&self) -> u64 {
        self.serving.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Takes call `call`'s pipeline out, so the next bind that dispatches
    /// it builds it: the counter's control.
    pub fn forget(&self, call: u32) {
        let mut pipelines = self.pipelines.lock().expect("library lock poisoned");
        if let Some(slot) = pipelines.get_mut(call as usize) {
            let was = std::mem::replace(slot, Err("forgotten".to_owned()));
            if let Ok(pipeline) = was {
                self.retired
                    .lock()
                    .expect("library lock poisoned")
                    .push(pipeline);
            }
        }
    }

    /// Call `call`'s pipeline; one the load did not build is built now,
    /// counted, and named.
    fn pipeline(&self, device: &Context, call: u32) -> Result<vk::Pipeline> {
        let mut pipelines = self.pipelines.lock().expect("library lock poisoned");
        let count = pipelines.len();
        let slot = pipelines
            .get_mut(call as usize)
            .ok_or_else(|| Fault::Program {
                at: "guest::session",
                why: format!("guest step call {call} is past the {count} the library holds"),
            })?;
        if let Ok(pipeline) = slot {
            return Ok(*pipeline);
        }
        let built = lowered_calls()[call as usize]
            .as_ref()
            .map_err(Clone::clone)
            .and_then(|code| {
                build_call(
                    &self.core,
                    device.pipeline_cache().handle(),
                    self.layout,
                    code,
                )
            });
        self.serving
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        tracing::error!(
            call,
            "a bind built a guest step's pipeline the load did not"
        );
        *slot = built.clone();
        built.map_err(|why| Fault::Program {
            at: "guest::session",
            why: format!("guest step call {call} has no pipeline: {why}"),
        })
    }
}

/// The host threads a build of `items` spreads over.
fn host_threads(items: usize) -> usize {
    std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .clamp(1, items.max(1))
}

/// Every call's SPIR-V, lowered once a process (it names no device), over
/// the host's cores.
fn lowered_calls() -> &'static [std::result::Result<Vec<u32>, String>] {
    static LOWERED: std::sync::OnceLock<Vec<std::result::Result<Vec<u32>, String>>> =
        std::sync::OnceLock::new();
    LOWERED.get_or_init(|| {
        let calls = backend_gpu::guest::step_calls();
        spread(calls, host_threads(calls), |call| {
            backend_gpu::guest::step_module(call)
                .ok_or_else(|| format!("no step call {call}"))
                .and_then(|source| {
                    <crate::device::Api as backend_gpu::guest::Lower>::lower(call, source)
                        .map_err(|why| why.to_string())
                })
        })
    })
}

/// `work` of every index below `items`, over `threads` host threads, each
/// taking the next index left: the costly ones (a sort's, a select's) do
/// not queue behind one another on one thread.
fn spread<T: Send>(items: usize, threads: usize, work: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut done: Vec<(usize, T)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let at = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if at >= items {
                            return mine;
                        }
                        mine.push((at, work(at)));
                    }
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|handle| handle.join().expect("a build thread panicked"))
            .collect()
    });
    done.sort_unstable_by_key(|(at, _)| *at);
    done.into_iter().map(|(_, value)| value).collect()
}

/// Builds the pipeline of a call's SPIR-V on `layout`.
fn build_call(
    core: &Arc<Core>,
    cache: vk::PipelineCache,
    layout: vk::PipelineLayout,
    code: &[u32],
) -> std::result::Result<vk::Pipeline, String> {
    let d = &core.device;
    let name =
        std::ffi::CString::new(backend_gpu::guest::ENTRY).expect("the entry name holds no nul");
    // SAFETY: `d` is live and its pipeline cache is internally synchronised;
    // `code` is SPIR-V naga emitted for `stage_layout`'s bindings, which
    // `layout` binds; the module is destroyed only after the pipeline is
    // built from it.
    unsafe {
        let module = d
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(code), None)
            .map_err(|e| core.fault("vkCreateShaderModule", e).to_string())?;
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(module)
                    .name(&name),
            )
            .layout(layout);
        let built = d.create_compute_pipelines(cache, &[info], None);
        d.destroy_shader_module(module, None);
        built
            .map(|pipelines| pipelines[0])
            .map_err(|(_, e)| core.fault("vkCreateComputePipelines", e).to_string())
    }
}

struct Stage {
    /// Its steps' pipelines, in dispatch order.
    steps: Vec<vk::Pipeline>,
    /// Its steps' records in the instance's `Instance` slots, `stride`
    /// apart ([`STEP_BINDING`]), each with the instance's bases in the run
    /// its tables lie in: written once, at the bind.
    args: Held,
    stride: u64,

    /// Each step's workgroups ([`backend_gpu::guest::session::step_groups`]).
    groups: Vec<u32>,
    set: vk::DescriptorSet,

    offsets: Vec<u64>,

    descriptors: Vec<ValueDesc>,
    /// The stage's bind-time tables in the instance's `Instance` slots, in
    /// the order they lie: descriptors, op params, offsets, config.
    tables: [Held; 4],

    /// Its heap ([`backend_gpu::guest::state`]): the side whose state it
    /// lies in, its first byte there and its bytes.
    heap: (Side, u64, u64),

    /// The output it reads where it lies (`codegen::wgsl_rows`), and the seat its
    /// next pass reads it from ([`Session::seat`]): the buffer and the
    /// span of it set 1 binds, taken by that pass's dispatch, so no pass
    /// reads a window an earlier fire's seat stated.
    seated: Option<u32>,
    seat: std::cell::Cell<Option<(vk::Buffer, u64, u64)>>,
}

/// A pass of one stage: its berth in the guest ring the load laid, which
/// its host-held roots stage through and its status and the values the
/// host reads land in, held until the pass lands.
pub struct Pass {
    berth: Berth<Buffer>,
    layout: PassLayout,
}

impl std::fmt::Debug for Pass {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Pass")
            .field("at", &self.berth.at())
            .field("bytes", &self.berth.bytes())
            .finish()
    }
}

impl Pass {
    /// The fault code the landed pass's status holds, if it faulted.
    pub fn status(&self) -> Result<Option<u32>> {
        let at = self.layout.status_at().ok_or_else(|| Fault::Program {
            at: "guest::session",
            why: "a pass's status was read before it was copied back".into(),
        })?;
        let mut word = [0u8; 4];
        self.berth.buffer().read(self.berth.at() + at, &mut word)?;
        let code = u32::from_le_bytes(word);
        Ok((code != 0).then_some(code))
    }

    /// The bytes of `value` the landed pass read back.
    pub fn value(&self, value: u32) -> Result<Vec<u8>> {
        let (at, bytes) = self.layout.read_at(value).ok_or_else(|| Fault::Program {
            at: "guest::session",
            why: format!("value {value} was not read back by this pass"),
        })?;
        self.read(at, bytes)
    }

    /// Bytes `[at, at + bytes)` of its berth.
    pub fn read(&self, at: u64, bytes: u64) -> Result<Vec<u8>> {
        let mut out = vec![0u8; bytes as usize];
        self.berth.buffer().read(self.berth.at() + at, &mut out)?;
        Ok(out)
    }

    /// Where value `value` was read back to in its berth, and its bytes.
    #[must_use]
    pub fn read_at(&self, value: u32) -> Option<(u64, u64)> {
        self.layout.read_at(value)
    }
}

/// The cells channels keep on the device, shared by every engine's guest
/// passes (`backend_gpu::guest::defer`).
pub type Kept = backend_gpu::guest::defer::Kept<crate::device::Api>;
pub type Cell = backend_gpu::guest::defer::Cell<crate::device::Api>;

/// Where an instance's tables go: the `Instance` slots the runtime took
/// for them, and a table's alignment there.
pub struct Tables<'a> {
    pub pools: &'a Pools<crate::device::Api>,
    pub slots: &'a [u32],
    pub align: u64,
}

/// What a stage's set binds: each binding's buffer, offset and range, and
/// its descriptor type.
type SetBuffers = [(u32, (vk::Buffer, u64, u64), vk::DescriptorType); 4];

/// Where an evacuation leaves a session ([`Session::resolve`]), to put it
/// there once the copies are committed ([`Session::install`]).
pub struct Rebound {
    status: Held,
    stages: Vec<([Held; 4], Held)>,
    instance: Pair,
    pair: Pair,
    /// Each stage's set as it binds the session there; none for a parked
    /// session, whose sets its unpark points.
    sets: Option<Vec<SetBuffers>>,
    /// The runs its own state takes there, by its claims' name.
    pub own: (Holder, Vec<Run>),
    /// Its pair group's there, where it is bound on one.
    pub pair_runs: Option<(Holder, Vec<Run>)>,
}

pub struct Session {
    core: Arc<Core>,

    /// The status word the stages share, in the instance's `Instance`
    /// slots: a pass copies it into its berth.
    status: Held,
    stages: Vec<Stage>,
    /// The instance's state and its pair's ([`backend_gpu::guest::state`]),
    /// which its stages' heaps and the pair's score room lie in, their
    /// contents dead between fires.
    instance: Pair,
    pair: Pair,
    /// The score room's first byte in the pair's state and its bytes.
    scores: Option<(u64, u64)>,
    pool: vk::DescriptorPool,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    /// What the stages' pipelines and layouts belong to.
    library: Arc<Library>,
    /// The `Instance` slots the stages' tables lie in: one run.
    slots: Vec<u32>,
    /// An `Instance` slot's bytes.
    slot_bytes: u64,
    /// The name its slots and heap are claimed by ([`Claims`]).
    claim: u64,
    /// The group bound on its pair's taking that it is a member of: the
    /// group's name and the taking ([`Session::join_pair`]).
    pair_group: Option<(u64, u64)>,

    /// The cells its channels keep on the device, by the program's index.
    cells: backend_gpu::guest::defer::Cells<crate::device::Api>,

    /// Passes submitted and not yet waited on, oldest first.
    airborne: std::collections::VecDeque<Pending>,
    /// The ring a pass takes its berth of ([`Session::pass`]).
    ring: GuestRing,
}

impl std::fmt::Debug for Session {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Session")
            .field("stages", &self.stages.len())
            .field("heap", &self.stages.iter().map(|s| s.heap.2).sum::<u64>())
            .finish()
    }
}

impl Session {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &Context,
        package: &LaunchPackage,
        code: &[backend_gpu::guest::Lowered],
        extents: &Extents,
        library: &Arc<Library>,
        kept: Kept,
        channels: Vec<engine::channel::ChannelId>,
        tables: &Tables<'_>,
        [instance, pair]: [Pair; 2],
        layout: &GuestLayout,
        ring: GuestRing,
    ) -> Result<Session> {
        let plans = &package.plans;
        if code.len() != plans.len() {
            return Err(Fault::Program {
                at: "guest::session",
                why: format!(
                    "{} stage plans but {} compiled forms; a session runs every stage or none",
                    plans.len(),
                    code.len()
                ),
            });
        }

        let core = device.core().clone();
        let resolved = plans
            .iter()
            .map(|plan| {
                stage_tables(plan, extents).map_err(|why| Fault::Program {
                    at: "guest::session",
                    why,
                })
            })
            .collect::<Result<Vec<StageTables>>>()?;
        if layout.stages.len() != plans.len()
            || resolved
                .iter()
                .zip(&layout.stages)
                .any(|(stage, &(_, _, bytes))| stage.scratch != bytes)
            || instance.bytes() < layout.instance
            || pair.bytes() < layout.pair
        {
            return Err(Fault::Program {
                at: "guest::session",
                why: format!(
                    "a guest's state of {} bytes an instance and {} its pair lays heaps {:?}, \
                     and these {} stage(s) take {:?}",
                    instance.bytes(),
                    pair.bytes(),
                    layout.stages,
                    plans.len(),
                    resolved
                        .iter()
                        .map(|stage| stage.scratch)
                        .collect::<Vec<_>>()
                ),
            });
        }
        // A pass of each stage takes a berth of the ring the load laid:
        // a stage whose pass could outgrow the whole ring binds no session.
        for (at, stage) in resolved.iter().enumerate() {
            let need = backend_gpu::guest::ring::stage_need(package, at, STATUS_SPAN, |value| {
                stage
                    .descriptors
                    .get(value as usize)
                    .map(ValueDesc::device_bytes)
            })?;
            if need > ring.bytes() {
                return Err(Fault::Ceiling {
                    what: "bytes a pass of one guest stage may take of the guest ring the load laid",
                    need,
                    have: ring.bytes(),
                });
            }
        }
        // Every stage's tables and step records, then the status word, in
        // one run of the instance's slots
        // ([`backend_gpu::guest::session::instance_table_sizes`]), written at
        // once. A record states its tables' words in the run, which the
        // run's layout fixes before anything is written, and which hold
        // wherever the run moves.
        let stride = step_stride(device.table_align());
        let slot_bytes = tables.pools.slot_bytes(INSTANCE)?;
        let mut sizes: Vec<u64> = Vec::with_capacity(plans.len() * 5 + 1);
        for (stage, lowered) in resolved.iter().zip(code) {
            sizes.extend(stage.tables.iter().map(|table| table.len() as u64));
            sizes.push(lowered.steps.len().max(1) as u64 * stride);
        }
        sizes.push(STATUS_SPAN);
        let places = TableLayout::of(&sizes, slot_bytes, tables.align).places;
        let word = |at: u64| {
            u32::try_from(at / 4).map_err(|_| Fault::Program {
                at: "guest::session",
                why: format!(
                    "a table at byte {at} of its run lies past the words a kernel indexes"
                ),
            })
        };
        let mut bytes: Vec<Vec<u8>> = Vec::with_capacity(sizes.len());
        let mut bases = Vec::with_capacity(plans.len());
        for (at, (stage, lowered)) in resolved.iter().zip(code).enumerate() {
            let laid = &places[at * 5..at * 5 + 4];
            let stated = Bases {
                status: 0,
                descs: word(laid[0])?,
                params: word(laid[1])?,
                offs: word(laid[2])?,
                cfg: word(laid[3])?,
                heap: 0,
            };
            bytes.extend(stage.tables.iter().cloned());
            bytes.push(step_records(&lowered.steps, &stage.areas, stride, stated));
            bases.push(stated);
        }
        bytes.push(vec![0u8; eta_exec::STATUS_BYTES]);
        let placed =
            held::place_tables(tables.pools, INSTANCE, tables.slots, &bytes, tables.align)?;
        let mut placed = placed.into_iter();
        let status = placed
            .next_back()
            .expect("the status word is the last table placed");
        let mut stages = Vec::with_capacity(plans.len());
        for ((((lowered, resolved), &heap), stated), plan) in code
            .iter()
            .zip(resolved)
            .zip(&layout.stages)
            .zip(bases)
            .zip(plans.iter())
        {
            let tables = [(); 4].map(|()| placed.next().expect("four tables a stage"));
            let args = placed.next().expect("a stage's step records");
            // The records state the words the run's layout laid the tables
            // at: the bind checks the tables lie there.
            let (laid, _) = run_bases(&tables, slot_bytes)?;
            if laid != stated {
                return Err(Fault::Program {
                    at: "guest::session",
                    why: format!(
                        "a stage's tables lie at {laid:?} in their run and its step records \
                         state {stated:?}"
                    ),
                });
            }
            stages.push(build_stage(
                device, plan, lowered, resolved, tables, library, args, stride, heap,
            )?);
        }

        let sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(3 * stages.len() as u32),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
                .descriptor_count(stages.len() as u32),
        ];
        // A package with no stages holds no sets, and Vulkan has no empty pool.
        let pool = if stages.is_empty() {
            vk::DescriptorPool::null()
        } else {
            // SAFETY: `core.device` is live and the create info and `sizes`
            // outlive the call.
            unsafe {
                core.device
                    .create_descriptor_pool(
                        &vk::DescriptorPoolCreateInfo::default()
                            .max_sets(stages.len() as u32)
                            .pool_sizes(&sizes),
                        None,
                    )
                    .map_err(|e| core.fault("vkCreateDescriptorPool", e))?
            }
        };

        let mut session = Session {
            core,
            status,
            stages,
            pool,
            set_layout: library.set_layout,
            layout: library.layout,
            library: Arc::clone(library),
            slots: tables.slots.to_vec(),
            slot_bytes,
            claim: library.claims.instance(),
            pair_group: None,
            instance,
            pair,
            scores: layout.scores,
            cells: backend_gpu::guest::defer::Cells::new(channels, kept),
            airborne: std::collections::VecDeque::new(),
            ring,
        };
        session.bind_sets()?;
        Ok(session)
    }

    fn bind_sets(&mut self) -> Result<()> {
        let d = &self.core.device;
        for at in 0..self.stages.len() {
            // SAFETY: `&mut self` owns the pool, so its external sync holds;
            // it was sized for one set per stage and this runs once, at
            // construction. The layout is the stage's live set layout.
            let set = unsafe {
                let layouts = [self.set_layout];
                d.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(self.pool)
                        .set_layouts(&layouts),
                )
                .map_err(|e| self.core.fault("vkAllocateDescriptorSets", e))?[0]
            };
            self.stages[at].set = set;
        }
        self.write_sets()
    }

    /// Claims the instance's slots and heap ([`Claims`]), then points its
    /// sets there ([`Self::point_sets`]).
    fn write_sets(&self) -> Result<()> {
        // Claimed before a set is pointed there.
        self.claim_runs()?;
        let sets = self.sets()?;
        self.point_sets(&sets);
        Ok(())
    }

    /// What each stage's set binds where the session lies now, each span
    /// checked; nothing written.
    fn sets(&self) -> Result<Vec<SetBuffers>> {
        let mut sets = Vec::with_capacity(self.stages.len());
        for (at, stage) in self.stages.iter().enumerate() {
            let (heap, base) = self.heap_at(at)?;
            // The run moved with the tables, and their bases in it did not.
            let (_, (_, start, end)) = run_bases(&stage.tables, self.slot_bytes)?;
            sets.push([
                (
                    STATUS_BINDING,
                    (
                        self.status.buffer().slab().buffer,
                        self.status.offset(),
                        STATUS_SPAN,
                    ),
                    vk::DescriptorType::STORAGE_BUFFER,
                ),
                (
                    TABLES_BINDING,
                    (stage.tables[0].buffer().slab().buffer, start, end - start),
                    vk::DescriptorType::STORAGE_BUFFER,
                ),
                (
                    HEAP_BINDING,
                    (heap.slab().buffer, base, stage.heap.2),
                    vk::DescriptorType::STORAGE_BUFFER,
                ),
                (
                    STEP_BINDING,
                    (
                        stage.args.buffer().slab().buffer,
                        stage.args.offset(),
                        u64::from(eta_compiler::codegen::wgsl::STEP_BYTES),
                    ),
                    vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC,
                ),
            ]);
        }
        Ok(sets)
    }

    /// Writes each stage's set as [`Self::sets`] resolved it. Nothing on
    /// the queue uses the sets (see [`Self::write_sets`]).
    fn point_sets(&self, sets: &[SetBuffers]) {
        let d = &self.core.device;
        for (stage, buffers) in self.stages.iter().zip(sets) {
            let infos: Vec<[vk::DescriptorBufferInfo; 1]> = buffers
                .iter()
                .map(|&(_, (buffer, offset, range), _)| {
                    [vk::DescriptorBufferInfo::default()
                        .buffer(buffer)
                        .offset(offset)
                        .range(range)]
                })
                .collect();
            let writes: Vec<vk::WriteDescriptorSet> = buffers
                .iter()
                .zip(&infos)
                .map(|((binding, _, kind), info)| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(stage.set)
                        .dst_binding(*binding)
                        .descriptor_type(*kind)
                        .buffer_info(info)
                })
                .collect();
            // SAFETY: no command on the queue uses `stage.set` (see above);
            // each write names a live buffer (a pool segment at a table's,
            // the status's or the records' offset, aligned to the device's
            // storage and uniform descriptor offset alignments by the table
            // layout, or a heap's) with the descriptor type its layout
            // binding declares, and the `infos` it points into outlive the
            // call.
            unsafe { d.update_descriptor_sets(&writes, &[]) };
        }
    }

    /// Each stage's run of table slots.
    fn table_runs(&self) -> Result<Vec<Run>> {
        let mut runs = Vec::new();
        for stage in &self.stages {
            let (_, (segment, start, end)) = run_bases(&stage.tables, self.slot_bytes)?;
            runs.push(Run {
                segment,
                start,
                end,
            });
        }
        Ok(runs)
    }

    /// The runs the instance's own state takes: each stage's run of table
    /// slots, and its state, its heaps' place.
    fn own_runs(&self) -> Result<Vec<Run>> {
        let mut runs = self.table_runs()?;
        if let Some((buffer, at)) = self.instance.span() {
            runs.push(Run {
                segment: buffer.slab_id(),
                start: at,
                end: at + self.instance.bytes(),
            });
        }
        Ok(runs)
    }

    /// The runs its pair's state takes, which the group of instances bound
    /// on its taking claims ([`Claims::claim_with_pair`]).
    fn pair_runs(&self) -> Vec<Run> {
        self.pair
            .span()
            .map(|(buffer, at)| Run {
                segment: buffer.slab_id(),
                start: at,
                end: at + self.pair.bytes(),
            })
            .into_iter()
            .collect()
    }

    /// Claims its own state's runs, and joins its pair's group where it is
    /// bound on one.
    fn claim_runs(&self) -> Result<()> {
        let runs = self.own_runs()?;
        match self.pair_group {
            Some((pair, taking)) => {
                self.library.claims.claim_with_pair(
                    self.claim,
                    &runs,
                    &PairClaim {
                        pair,
                        taking,
                        runs: self.pair_runs(),
                    },
                )?;
            }
            None => self.library.claims.claim(self.claim, &runs)?,
        }
        Ok(())
    }

    /// Joins the group bound on its pair's taking `group` (its name and the
    /// taking, [`backend_gpu::guest::state::Takings::group`]), claiming its
    /// own runs with it: refused by name, and its claims as they stood,
    /// where either overlaps another holder's.
    pub fn join_pair(&mut self, group: Option<(u64, u64)>) -> Result<()> {
        let was = self.pair_group;
        self.pair_group = group;
        if let Err(why) = self.claim_runs() {
            self.pair_group = was;
            return Err(why);
        }
        Ok(())
    }

    /// Where the stages' tables and records, the status and, bound, the
    /// guest's state lie under `pools`' chunk table, an evacuation's not yet
    /// committed, each set's spans checked as [`Self::write_sets`] checks
    /// them, with the runs the session and its pair would hold there;
    /// nothing changed. A park that kept its tables in place (`parked`)
    /// holds them alone: its state and its share of its pair went back at
    /// its park, and its sets are pointed at its unpark. The caller has
    /// settled the session's passes ([`Self::settle`]), claims every
    /// holder's runs in one step ([`Library::claim_moved`]), then installs
    /// each ([`Self::install`]).
    pub fn resolve(&mut self, pools: &Pools<crate::device::Api>, parked: bool) -> Result<Rebound> {
        let mut rebound = Rebound {
            status: self.status.clone(),
            stages: self
                .stages
                .iter()
                .map(|stage| (stage.tables.clone(), stage.args.clone()))
                .collect(),
            instance: self.instance.clone(),
            pair: self.pair.clone(),
            sets: None,
            own: (Holder::Instance(self.claim), Vec::new()),
            pair_runs: None,
        };
        for (tables, args) in &mut rebound.stages {
            for table in tables.iter_mut().chain(std::iter::once(args)) {
                table.rebind(pools)?;
            }
        }
        rebound.status.rebind(pools)?;
        if !parked {
            rebound.instance.rebind(pools)?;
            rebound.pair.rebind(pools)?;
        }
        // Checked as the session would lie there, then put back.
        self.swap(&mut rebound);
        let sets = (!parked).then(|| self.sets()).transpose();
        let own = if parked {
            self.table_runs()
        } else {
            self.own_runs()
        };
        let pair = self.pair_runs();
        self.swap(&mut rebound);
        rebound.sets = sets?;
        rebound.own.1 = own?;
        // The pair's state moved for every instance on it: the group's.
        if !parked {
            rebound.pair_runs = self
                .pair_group
                .map(|(group, _)| (Holder::Pair(group), pair));
        }
        Ok(rebound)
    }

    /// Puts the session where [`Self::resolve`] resolved it, the
    /// evacuation's copies committed and its runs claimed: its sets point
    /// there, where it is bound. Its passes were settled before the
    /// resolve, and none was queued since.
    pub fn install(&mut self, mut rebound: Rebound) {
        self.swap(&mut rebound);
        if let Some(sets) = &rebound.sets {
            self.point_sets(sets);
        }
    }

    /// The session's places and `rebound`'s, each the other's.
    fn swap(&mut self, rebound: &mut Rebound) {
        std::mem::swap(&mut self.status, &mut rebound.status);
        for (stage, (tables, args)) in self.stages.iter_mut().zip(&mut rebound.stages) {
            std::mem::swap(&mut stage.tables, tables);
            std::mem::swap(&mut stage.args, args);
        }
        std::mem::swap(&mut self.instance, &mut rebound.instance);
        std::mem::swap(&mut self.pair, &mut rebound.pair);
    }

    /// Stage `stage`'s heap: the segment buffer it lies in, and its first
    /// byte there.
    fn heap_at(&self, stage: usize) -> Result<(&Buffer, u64)> {
        let stage = self.stages.get(stage).ok_or_else(|| Fault::Program {
            at: "guest::session",
            why: format!("stage {stage} is past this package's {}", self.stages.len()),
        })?;
        let (side, at, _) = stage.heap;
        let place = match side {
            Side::Instance => &self.instance,
            Side::Pair => &self.pair,
        };
        let (buffer, base) = place.span().ok_or_else(|| Fault::Program {
            at: "guest::session",
            why: format!("a stage's heap on the {side:?}'s side, which keeps no state"),
        })?;
        Ok((buffer, base + at))
    }

    /// The pair's score room, where its program reads captured scores.
    #[must_use]
    pub fn scores(&self) -> Option<backend_gpu::serve::DeviceCell<crate::device::Api>> {
        let (at, bytes) = self.scores?;
        let (buffer, base) = self.pair.span()?;
        Some(backend_gpu::serve::DeviceCell {
            buffer: buffer.clone(),
            at: base + at,
            bytes,
        })
    }

    /// Moves the tables to `slots` (`Instance` slot refs, as many as they
    /// lie in, in order), whose bytes the runtime copied there, and the
    /// instance's state and its pair's to `scratch` and `pair`, fresh room
    /// whose contents are dead.
    /// Zeroes the instance's state and, where `pair` (a new taking of the
    /// pair's slots), the pair's: room another owner left as it stood.
    pub fn clear(&self, pair: bool) -> Result<()> {
        self.instance.clear()?;
        if pair {
            self.pair.clear()?;
        }
        Ok(())
    }

    /// [`Self::clear`] at an unpark: the instance's place past its resident
    /// state, which the runtime copied in with it, and the pair's where
    /// `pair`.
    pub fn clear_moved(&self, pair: bool) -> Result<()> {
        self.instance.clear_dead()?;
        if pair {
            self.pair.clear()?;
        }
        Ok(())
    }

    /// Where its pair's state lies.
    #[must_use]
    pub fn pair_place(&self) -> &engine::program::ScratchPlace {
        self.pair.place()
    }

    pub fn retarget(
        &mut self,
        pools: &Pools<crate::device::Api>,
        slots: &[u32],
        scratch: &engine::program::ScratchPlace,
        pair: &engine::program::ScratchPlace,
        pair_group: Option<(u64, u64)>,
    ) -> Result<()> {
        if slots.len() != self.slots.len() || !consecutive(slots) {
            return Err(Fault::Program {
                at: "guest::session",
                why: format!(
                    "tables in a run of {} instance slot(s) rebound to {slots:?}",
                    self.slots.len()
                ),
            });
        }
        self.settle()?;
        let held = self
            .stages
            .iter_mut()
            .flat_map(|stage| {
                stage
                    .tables
                    .iter_mut()
                    .chain(std::iter::once(&mut stage.args))
            })
            .chain(std::iter::once(&mut self.status));
        for table in held {
            let at = self
                .slots
                .iter()
                .position(|&slot| slot == table.slot())
                .expect("a table lies in one of the session's slots");
            table.retarget(pools, slots[at])?;
        }
        self.slots = slots.to_vec();
        self.instance.retarget(pools, scratch)?;
        self.pair.retarget(pools, pair)?;
        self.pair_group = pair_group;
        self.write_sets()
    }

    #[must_use]
    pub fn stages(&self) -> usize {
        self.stages.len()
    }

    #[must_use]
    pub fn span(&self, stage: usize, value: u32) -> Option<(u64, u64)> {
        let stage = self.stages.get(stage)?;
        let at = value as usize;
        Some((
            *stage.offsets.get(at)?,
            stage.descriptors.get(at)?.device_bytes(),
        ))
    }

    /// Stage `stage`'s heap: the segment buffer it lies in and its first
    /// byte there.
    #[must_use]
    pub fn heap(&self, stage: usize) -> Option<(&Buffer, u64)> {
        self.heap_at(stage).ok()
    }

    /// A pass of stage `stage` over its roots `roots` and the values
    /// `wanted` the host may read back (global ids of `package`): a berth of
    /// the guest ring of what its layout ([`backend_gpu::guest::ring::pass_layout`],
    /// the computation the bind sized the stage's most by) lays, taken now
    /// and given back as the pass drops.
    pub fn pass(
        &self,
        package: &LaunchPackage,
        stage: usize,
        roots: &[u32],
        wanted: &[u32],
    ) -> Result<Pass> {
        let layout = backend_gpu::guest::ring::pass_layout(
            package,
            stage,
            roots,
            wanted,
            STATUS_SPAN,
            |value| self.span(stage, value).map(|(_, bytes)| bytes),
        )?;
        Ok(Pass {
            berth: self.ring.take(layout.bytes())?,
            layout,
        })
    }

    pub fn stage_in(
        &mut self,
        pass: &mut Pass,
        stage: usize,
        value: u32,
        bytes: &[u8],
    ) -> Result<()> {
        let (_, len) = self.span(stage, value).ok_or_else(|| Fault::Program {
            at: "guest::session",
            why: format!("value {value} is not stage {stage}'s"),
        })?;
        if bytes.len() as u64 != len {
            return Err(Fault::Program {
                at: "guest::session",
                why: format!(
                    "value {value} of stage {stage} holds {len} bytes, and a root of \
                     {} was offered; a short root leaves the last fire's tail under it",
                    bytes.len()
                ),
            });
        }
        // A pass still on the queue may read the heap the copy writes.
        self.settle()?;
        let (at, _) = pass.layout.stage(value)?;
        pass.berth
            .buffer()
            .write_shared(pass.berth.at() + at, bytes)?;
        Ok(())
    }

    /// Copies what `pass` staged into stage `at_stage`'s heap.
    pub fn flush(&mut self, frame: &mut Frame, pass: &Pass, at_stage: usize) -> Result<()> {
        let (heap, base) = self.heap_at(at_stage)?;
        for (value, at, len) in pass.layout.staged() {
            let (into, _) = self.span(at_stage, value).ok_or_else(|| Fault::Program {
                at: "guest::session",
                why: format!("value {value} is not stage {at_stage}'s"),
            })?;
            frame.copy(
                pass.berth.buffer(),
                pass.berth.at() + at,
                heap,
                base + into,
                len,
            )?;
        }
        Ok(())
    }

    /// Copies the status word into `pass`'s berth, behind the stage's
    /// dispatch.
    pub fn read_status(&self, frame: &mut Frame, pass: &mut Pass) -> Result<()> {
        let at = pass.layout.status();
        frame.copy(
            self.status.buffer(),
            self.status.offset(),
            pass.berth.buffer(),
            pass.berth.at() + at,
            STATUS_SPAN,
        )?;
        Ok(())
    }

    /// Copies `value` of stage `stage` into `pass`'s berth, behind the
    /// stage's dispatch.
    pub fn read_back(
        &self,
        frame: &mut Frame,
        pass: &mut Pass,
        stage: usize,
        value: u32,
    ) -> Result<()> {
        let (from, len) = self.span(stage, value).ok_or_else(|| Fault::Program {
            at: "guest::session",
            why: format!("value {value} is not stage {stage}'s"),
        })?;
        let (heap, base) = self.heap_at(stage)?;
        let (at, _) = pass.layout.read_back(value)?;
        frame.copy(
            heap,
            base + from,
            pass.berth.buffer(),
            pass.berth.at() + at,
            len,
        )?;
        Ok(())
    }

    /// Copies `value` into the device's cell for `channel`, in place of a
    /// read back: the next fire's take of the channel restores it.
    pub fn keep(
        &mut self,
        frame: &mut Frame,
        stage: usize,
        value: u32,
        channel: u32,
    ) -> Result<()> {
        let (at, len) = self.span(stage, value).ok_or_else(|| Fault::Program {
            at: "guest::session",
            why: format!("value {value} is not stage {stage}'s"),
        })?;
        let (heap, base) = self.heap_at(stage)?;
        self.cells.keep(frame, heap, base + at, len, channel)
    }

    /// The cells its channels keep on the device.
    #[must_use]
    pub fn cells(&self) -> &backend_gpu::guest::defer::Cells<crate::device::Api> {
        &self.cells
    }

    /// The device cell a kept channel holds.
    #[must_use]
    pub fn kept_cell(
        &self,
        channel: u32,
    ) -> Option<backend_gpu::serve::DeviceCell<crate::device::Api>> {
        self.cells.kept_cell(channel)
    }

    pub fn depart(&mut self, pending: Pending) {
        while self.airborne.front().is_some_and(Pending::landed) {
            self.airborne.pop_front();
        }
        self.airborne.push_back(pending);
    }

    /// Waits for every pass this session has on the queue.
    pub fn settle(&mut self) -> Result<()> {
        while let Some(pending) = self.airborne.pop_front() {
            pending.wait()?;
        }
        Ok(())
    }

    #[must_use]
    pub fn keeps(&self, channel: u32) -> bool {
        self.cells.keeps(channel)
    }

    /// Drops the device's cell for `channel`, so the next take reads the
    /// ring, which the host has written.
    pub fn forget(&mut self, channel: u32) {
        self.cells.forget(channel);
    }

    /// Copies `channel`'s kept cell into `value`; false when the device keeps
    /// no cell for it.
    pub fn restore(
        &mut self,
        frame: &mut Frame,
        stage: usize,
        value: u32,
        channel: u32,
    ) -> Result<bool> {
        if !self.cells.keeps(channel) {
            return Ok(false);
        }
        let (at, len) = self.span(stage, value).ok_or_else(|| Fault::Program {
            at: "guest::session",
            why: format!("value {value} is not stage {stage}'s"),
        })?;
        let (heap, base) = self.heap_at(stage)?;
        self.cells.restore(frame, heap, base + at, len, channel)
    }

    /// Stage `stage`'s output read where it lies, if it reads one so.
    #[must_use]
    pub fn seated(&self, stage: usize) -> Option<u32> {
        self.stages.get(stage).and_then(|stage| stage.seated)
    }

    /// Seats stage `stage`'s output read where it lies (`codegen::wgsl_rows`)
    /// for this pass: its rows are `bytes` bytes at byte `at` of `seat`, of
    /// `dtype`. Set 1 binds the seat over those bytes alone (from the
    /// offset alignment below them), and the stage's config states the
    /// window within that binding, which every read of the seat is checked
    /// against: the seat holds every lane's readout of the fire, and this
    /// pass reads its own rows alone.
    pub fn seat(
        &mut self,
        stage: usize,
        seat: &Buffer,
        at: u64,
        bytes: u64,
        dtype: eta_ir::Dtype,
    ) -> Result<()> {
        let refused = |why: String| Fault::Program {
            at: "guest::session",
            why,
        };
        let limits = &self.core.limits;
        let align = limits.min_storage_buffer_offset_alignment.max(4);
        let from = at - at % align;
        let end = at
            .checked_add(bytes)
            .ok_or_else(|| refused(format!("a seated output of {bytes} bytes at {at}")))?;
        let size = (end - from).next_multiple_of(4);
        if from + size > seat.bytes() || size > u64::from(limits.max_storage_buffer_range) {
            return Err(refused(format!(
                "a seated output's rows at bytes {at}..{end} of a {}-byte seat bind no window \
                 of at most {} bytes",
                seat.bytes(),
                limits.max_storage_buffer_range
            )));
        }
        let wire = match dtype {
            eta_ir::Dtype::Bf16 => u32::from(eta_ir::types::WIRE_BF16),
            eta_ir::Dtype::F32 => 0,
            other => return Err(refused(format!("a seated output of {other:?} rows"))),
        };
        let word = |value: u64| {
            u32::try_from(value).map_err(|_| refused(format!("a seat window's byte {value}")))
        };
        let stage = self
            .stages
            .get_mut(stage)
            .ok_or_else(|| refused(format!("stage {stage} is past this package's")))?;
        stage.tables[3].write(
            eta_exec::tables::SEAT_WINDOW_BYTE,
            &eta_exec::tables::seat_window(word(at - from)?, word(end - from)?, wire),
        )?;
        stage.seat.set(Some((seat.vk_buffer(), from, size)));
        Ok(())
    }

    pub fn dispatch(&self, frame: &Frame, at: usize) -> Result<()> {
        let stage = self.stages.get(at).ok_or_else(|| Fault::Program {
            at: "guest::session",
            why: format!("stage {at} is past this package's {}", self.stages.len()),
        })?;
        // Set 1: the seat over this pass's window, or, where the stage
        // seats none, the status span, which no step reads through it.
        let seated = stage.seat.take();
        if stage.seated.is_some() && seated.is_none() {
            return Err(Fault::Program {
                at: "guest::session",
                why: format!(
                    "stage {at} reads its output where it lies in the fire's seat, and this pass \
                     seated none"
                ),
            });
        }
        let (seat_buffer, seat_from, seat_size) = seated.unwrap_or((
            self.status.buffer().slab().buffer,
            self.status.offset(),
            STATUS_SPAN,
        ));
        let seat_set = frame.descriptor_set(self.library.seat_layout)?;
        {
            let info = [vk::DescriptorBufferInfo::default()
                .buffer(seat_buffer)
                .offset(seat_from)
                .range(seat_size)];
            let write = [vk::WriteDescriptorSet::default()
                .dst_set(seat_set)
                .dst_binding(super::SEAT_BINDING)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&info)];
            // SAFETY: the set is the frame's, fresh and used by no command
            // yet; the write names a live buffer (the fire's seat, which
            // lives past the frame, or the session's status) at a storage
            // offset aligned as the device asks, with the type its layout
            // binds, and `info` outlives the call.
            unsafe { self.core.device.update_descriptor_sets(&write, &[]) };
        }
        let groups = stage
            .groups
            .iter()
            .map(|&wanted| {
                backend_gpu::workgroups(
                    "guest",
                    [wanted, 1, 1],
                    self.core.limits.max_compute_work_group_count,
                )
                .map(|[groups, ..]| groups)
            })
            .collect::<Result<Vec<u32>>>()?;
        let d = &self.core.device;
        // SAFETY: `cmd` is the open frame's buffer, recorded only on this
        // thread (`Frame` is not `Sync`). The set, layout and pipelines are
        // this session's own and stay alive until it settles the frame; the
        // set was written once at construction and matches the layout.
        unsafe {
            let cmd = frame.cmd();

            let before = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::HOST_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
            d.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::HOST,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[before],
                &[],
                &[],
            );

            let between = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
            for (step, &pipeline) in stage.steps.iter().enumerate() {
                if step > 0 {
                    d.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[between],
                        &[],
                        &[],
                    );
                }
                // The step's node, rung and selector, at its own offset.
                let offset = u32::try_from(step as u64 * stage.stride)
                    .expect("a stage's step uniforms fit a dynamic offset");
                d.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.layout,
                    0,
                    &[stage.set, seat_set],
                    &[offset],
                );
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                d.cmd_dispatch(cmd, groups[step], 1, 1);
            }

            let after = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(
                    vk::AccessFlags::SHADER_READ
                        | vk::AccessFlags::TRANSFER_READ
                        | vk::AccessFlags::HOST_READ,
                );
            d.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER
                    | vk::PipelineStageFlags::TRANSFER
                    | vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[after],
                &[],
                &[],
            );
        }
        Ok(())
    }

    /// Its process parked (`engine::Rebind::Parked`): the passes on the
    /// queue land, and it claims only its tables, where they stayed in
    /// place (`kept`); its state and its share of its pair are another
    /// owner's to take until [`Self::retarget`] claims where it lies again.
    pub fn park(&mut self, kept: bool) -> Result<()> {
        self.settle()?;
        let runs = if kept { self.table_runs()? } else { Vec::new() };
        self.library.claims.park(self.claim, &runs);
        self.pair_group = None;
        Ok(())
    }

    /// Clears the status word a faulted stage left in the instance's slots.
    pub fn clear_status(&mut self) -> Result<()> {
        self.status.write(0, &[0u8; eta_exec::STATUS_BYTES])
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        let _ = self.settle();
        self.library.claims.release(self.claim);
        // SAFETY: `settle` waited every frame this session sent out, so no
        // pending command uses its descriptor sets; destroying the pool frees
        // them with it.
        unsafe {
            let d = &self.core.device;
            d.destroy_descriptor_pool(self.pool, None);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_stage(
    device: &Context,
    plan: &eta_compiler::codegen::launch::LaunchStagePlan,
    lowered: &backend_gpu::guest::Lowered,
    resolved: StageTables,
    tables: [Held; 4],
    library: &Library,
    args: Held,
    stride: u64,
    heap: (Side, u64, u64),
) -> Result<Stage> {
    let StageTables {
        descriptors,
        offsets,
        ..
    } = resolved;
    let steps = lowered
        .steps
        .iter()
        .map(|step| library.pipeline(device, step.call))
        .collect::<Result<Vec<_>>>()?;
    Ok(Stage {
        seated: eta_compiler::codegen::wgsl_rows::Rows::of(plan).seated(plan),
        seat: std::cell::Cell::new(None),
        steps,
        args,
        stride,
        groups: if lowered.strides_the_grid {
            step_groups(
                plan,
                &descriptors,
                &lowered.steps,
                device.resident().ok_or_else(|| Fault::Device {
                    call: "guest stage",
                    why: "a guest step strides the grid by the workgroups the device holds, which the load measures before it binds a guest"
                        .into(),
                })?,
            )
        } else {
            vec![1; lowered.steps.len()]
        },
        set: vk::DescriptorSet::null(),
        offsets,
        descriptors,
        tables,
        heap,
    })
}
