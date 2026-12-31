use anyhow::Context;
use anyhow::{Result, ensure};

use std::borrow::Cow;
#[cfg(not(target_arch = "wasm32"))]
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

#[cfg(not(target_arch = "wasm32"))]
use tracing_subscriber::layer::SubscriberExt;
#[cfg(not(target_arch = "wasm32"))]
use tracing_subscriber::util::SubscriberInitExt;

use crate::engine;
use crate::inferlet::sandbox::{FsPolicy, NetworkPolicy};
use crate::inferlet::{linker, process, program};
use crate::model::{self, ModelMetadata};
use crate::server;
#[cfg(not(target_arch = "wasm32"))]
use crate::telemetry;

static RUNTIME_ACTIVE: AtomicBool = AtomicBool::new(false);

struct ActiveRuntimeGuard {
    armed: bool,
}

impl ActiveRuntimeGuard {
    fn acquire() -> Result<Self> {
        ensure!(
            !RUNTIME_ACTIVE.swap(true, Ordering::AcqRel),
            "runtime bootstrap is single-use in this process; start a fresh process for another runtime"
        );
        Ok(Self { armed: true })
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for ActiveRuntimeGuard {
    fn drop(&mut self) {
        if self.armed {
            #[cfg(not(target_arch = "wasm32"))]
            crate::handle::snapshot::reset();
            RUNTIME_ACTIVE.store(false, Ordering::Release);
        }
    }
}

struct RuntimeShutdown {
    scheduler: crate::scheduler::SchedulerShutdownHandle,
    engine_ids: Vec<usize>,
}

impl RuntimeShutdown {
    async fn shutdown(self) -> Result<()> {
        // Each planner's census once more at the end: a clean run shows
        // its passes, the map's, and the wakes the edge-triggering skipped.
        for planner in crate::planner::planners() {
            let pass = planner.pass_census();
            let map = planner.map_census();
            let edge = planner.edge_census();
            let stuck = planner.stuck_census();
            tracing::info!(
                passes = pass.0,
                pass_ms = pass.1 / 1000,
                pass_mean_us = pass.2,
                map_passes = map.0,
                map_pass_ms = map.1 / 1000,
                quiet_waits = map.2,
                skipped_wakes = edge.0,
                map_cache_hits = edge.1,
                stuck_settles = stuck.0,
                forced_passes = stuck.1,
                oldest_wait_ms = stuck.2,
                refusal_repeats = planner.refusal_repeats(),
                "planner census at shutdown"
            );
        }
        // Every process ends as the host ends it, and its teardown closes
        // its channels and instances on the schedulers, before they stop:
        // a step queued for a lane whose process went is dropped with the
        // process, never fired into a ring the gone process fills no more.
        let live = crate::inferlet::process::list();
        for &pid in &live {
            crate::inferlet::process::terminate_by(
                pid,
                Err("the server is shutting down".to_string()),
                crate::policy::By::Host,
            );
        }
        crate::inferlet::process::teardown::all_torn_down().await;
        tracing::info!(
            processes = live.len(),
            "every process ended and its instances closed before the schedulers stop"
        );
        let scheduler_result = self.scheduler.shutdown().await;
        for engine_id in self.engine_ids {
            let _ = engine::backend::unregister_engine(engine_id);
        }
        scheduler_result
    }
}

/// Clears what a boot set process-wide, and frees bootstrap for the next
/// boot in this process, which may serve another model. Call it once the
/// boot's [`BootstrapHandle::shutdown`] returned and the tokio runtime it
/// ran on is dropped, so no task of the boot is left to see the state go.
pub fn reset() {
    server::reset();
    process::reset();
    linker::stop();
    program::stop();
    crate::policy::reset();
    crate::pipeline::reset();
    crate::offload::reset();
    #[cfg(not(target_arch = "wasm32"))]
    crate::handle::snapshot::reset();
    crate::scheduler::reset();
    crate::planner::reset();
    crate::store::reset();
    model::reset();
    let _ = crate::catalog::set_overlay_dir(None);
    crate::catalog::clear_program();
    crate::inferlet::passes::reset();
    engine::backend::reset();
    RUNTIME_ACTIVE.store(false, Ordering::Release);
}

pub struct Config {
    pub host: String,
    pub port: u16,
    /// Optional persistent directory for installed inferlets (`[runtime] inferlets_dir`);
    /// `None` keeps built-ins and dynamic uploads purely in memory.
    pub inferlets_dir: Option<PathBuf>,
    /// Where snapshots of handles are kept, and how many bytes of them.
    pub snapshots: Option<(PathBuf, u64)>,
    /// The built-in inferlets: the system's programs, each under whatever
    /// the operator installs of its name in `inferlets_dir`.
    pub builtin_programs: Vec<BuiltinProgram>,
    /// The drivers mounted on the HTTP API's paths (`[routes]`), each
    /// among `builtin_programs` under its program's name.
    pub routes: Vec<crate::inferlet::routes::Mount>,
    pub verbose: bool,
    pub log_dir: Option<PathBuf>,
    pub telemetry: TelemetryConfig,
    pub runtime: RuntimeConfig,
    pub model: ModelConfig,
    pub skip_tracing: bool,
    pub max_concurrent_processes: Option<usize>,
    /// The worker policy (name, component). Every native worker runs one
    /// (`noop` writes no rows); the browser runs none.
    pub policy: Option<(String, Cow<'static, [u8]>)>,
}

#[derive(Debug, Clone, Copy)]
pub struct BuiltinProgram {
    pub name: &'static str,
    pub component: &'static [u8],
    /// What it is, by content: the digest of the component read.
    pub source: &'static str,
}

#[derive(Debug, Clone)]
pub struct RuntimeConfig {
    /// Instances the wasmtime pool holds; `None` holds what this process's
    /// address space fits.
    pub wasm_max_instances: Option<u32>,
    pub wasm_max_memory_mb: usize,
    pub wasm_warm_memory_mb: usize,
    pub wasm_warm_slots: u32,

    pub allow_fs: bool,
    pub fs_scratch_dir: PathBuf,

    pub allow_network: bool,
    pub network_allowed_hosts: Vec<String>,

    pub max_upload_mb: usize,
    /// Whether a client may install its own programs; without, the
    /// system's alone run.
    pub allow_upload: bool,
    pub allow_weight_reload: bool,
    /// Whether forward passes keep the prompt checkpoints programs ask for
    /// (`[runtime] prefix_caching`); `false` keeps none.
    pub prefix_caching: bool,
    /// Optional directory where `<language>.wasm` language components live;
    /// `None` searches `<exe_dir>/../share/pie/languages` and `<exe_dir>/languages`.
    pub languages_dir: Option<PathBuf>,
    /// Where wasmtime caches compiled code across boots; `None` compiles
    /// every component on every boot.
    pub compile_cache_dir: Option<PathBuf>,
}

pub struct ModelConfig {
    /// How much of the device budget this load gives back to the system's
    /// memory pressure (`[engine.memory] yield`); `None` where the
    /// deployment states none, `0` at load ([`crate::governor::yield_for`]).
    pub memory_yield: Option<crate::governor::Yield>,
    pub name: String,
    pub model_id: String,
    pub kv_page_size: usize,
    pub tokenizer_path: PathBuf,
    pub metadata: ModelMetadata,
    pub engines: Vec<EngineConfig>,
    pub scheduler: SchedulerConfig,
    /// The CUDA device a media encode (NVENC) runs on: the engine's own.
    pub media_device: u32,
}

pub struct EngineConfig {
    /// The pools as chunks: what the engine states
    /// ([`::engine::Capabilities::chunks`]).
    pub chunks: ::engine::chunk::ChunkFacts,
    /// The engine serves windowed layers as ring + buffer
    /// (`Capabilities::windowed_state`, CONTRACT-BC 19, 21).
    pub windowed_state: bool,
    pub has_attn_page_mask: bool,
    /// [`::engine::Capabilities::pages_per_lane`].
    pub pages_per_lane: bool,
    /// [`::engine::Capabilities::hold_for_arrivals`].
    pub hold_for_arrivals: bool,
    pub has_lora: bool,
    /// The engine takes an attachment for an adapter alone
    /// ([`::engine::fire::Attachment::adapter_only`]): an adapted pass can be cut.
    pub adapter_attachments: bool,
    /// The rows inside a lane whose recurrent state one fire lands.
    pub rs_snapshots: u32,
    /// [`::engine::Capabilities::picture_row_cuts`].
    pub picture_row_cuts: bool,
    /// [`::engine::Capabilities::picture_ceilings`].
    pub picture_ceilings: bool,
    /// What a guest stage's cost is held to
    /// ([`::engine::Capabilities::guest_cost`]).
    pub guest_cost: ::engine::GuestCost,
    /// The frames the engine keeps in flight
    /// ([`::engine::Capabilities::frames_in_flight`]): the scheduler's
    /// dispatch depth and a beam group's pool's `F`.
    pub frames_in_flight: u32,
    /// The most cells one channel's ring holds
    /// ([`::engine::Capabilities::ring_cells`]): the host cover and every
    /// channel a request takes are held to it.
    pub ring_cells: Option<u32>,
    pub device_geometry_port_mask: eta_ir::registry::PortMask,
    /// The host ops the engine serves ([`::engine::Capabilities::host_ops`]):
    /// a program needing another is refused at its bind.
    pub host_ops: ::engine::HostOps,
    pub limits: crate::engine::SchedulerLimits,
    /// The step compositions the engine computed before its arm walk and
    /// those it runs eager ([`::engine::Capabilities::steps`]): held to the
    /// set the runtime's rules form over the load's stated facts.
    pub steps: ::engine::StatedSteps,
    /// The mixed steps the engine lays out ([`::engine::Capabilities::mixed_lanes`]):
    /// the set the runtime forms holds no mixed step past them.
    pub mixed_lanes: ::engine::MixedLanes,
    /// The facts the engine's trace branches on.
    pub facts: poem_ir::Facts,
    pub inputs: Vec<poem_ir::InputDecl>,
    pub classes: poem_ir::LaneClasses,
    pub engine_backend: crate::engine::EngineBox,
}

/// The budget a guest program binds within on every engine of the model
/// ([`model::guest_budget`]): the least room of theirs. A model served by
/// one stating no state room binds no guest program, and is refused by name
/// here rather than refuse each registration. A runtime with no engine
/// (`engine = false`) runs no forward pass: its budget is no room, so a
/// guest program's registration is refused by its own stages.
fn guest_budget(engines: &[EngineConfig]) -> Result<eta_ir::validate::Budget> {
    if engines.is_empty() {
        return Ok(eta_ir::validate::Budget {
            room_bytes: 0,
            stages_whole: true,
            submit: None,
        });
    }
    let budgets = engines
        .iter()
        .map(|engine| model::guest_budget(&engine.chunks, &engine.guest_cost))
        .collect::<std::result::Result<Vec<_>, String>>()
        .map_err(anyhow::Error::msg)?;
    // The least room, and of the bounds stated the tightest, at the
    // slowest launch and elementwise rate any engine measured: a stage
    // within it is within every engine's.
    let submit = budgets
        .iter()
        .filter_map(|budget| budget.submit)
        .reduce(|a, b| eta_ir::validate::SubmitBound {
            bound_ns: a.bound_ns.min(b.bound_ns),
            launch_ns: a.launch_ns.max(b.launch_ns),
            elementwise_bytes_per_ns: a.elementwise_bytes_per_ns.min(b.elementwise_bytes_per_ns),
        });
    let budget = budgets
        .iter()
        .map(|budget| eta_ir::validate::Budget {
            submit,
            stages_whole: budgets.iter().any(|budget| budget.stages_whole),
            ..*budget
        })
        .min_by_key(|budget| budget.room_bytes)
        .ok_or_else(|| anyhow::anyhow!("a model served by no engine has no guest budget"))?;
    if budget.room_bytes == 0 {
        anyhow::bail!(
            "an engine of this model states no state room past what it holds back \
             ({} state chunks of {} bytes, {} held back); no guest program could bind",
            engines
                .iter()
                .map(|e| e.chunks.state_chunks())
                .min()
                .unwrap_or(0),
            engines.first().map_or(0, |e| e.chunks.chunk_bytes),
            engines.first().map_or(0, |e| e.chunks.held_bytes),
        );
    }
    tracing::info!(
        room_bytes = budget.room_bytes,
        submit = ?budget.submit,
        "a guest program's stages bind within an instance's state room and, where \
         the device states one, its bound on one submission"
    );
    Ok(budget)
}

/// The frames the model's engines keep in flight
/// ([`::engine::Capabilities::frames_in_flight`]): one number, so engines
/// stating different ones are refused by name.
fn frames_in_flight(engines: &[EngineConfig]) -> Result<u32> {
    let mut stated = engines.iter().map(|e| e.frames_in_flight);
    let Some(first) = stated.next() else {
        anyhow::bail!("a model served by no engine states no frames in flight");
    };
    if first == 0 {
        anyhow::bail!("an engine states no frame in flight; a fire needs one");
    }
    if let Some(other) = stated.find(|&f| f != first) {
        anyhow::bail!(
            "the model's engines keep {first} and {other} frames in flight; the scheduler \
             dispatches by one number"
        );
    }
    Ok(first)
}

#[derive(Debug, Clone)]
pub struct SchedulerConfig {
    pub frame_size: u32,
    pub frame_dispatch_depth: u32,
}

#[derive(Debug, Clone)]
pub struct TelemetryConfig {
    pub enabled: bool,
    pub endpoint: String,
    pub service_name: String,
}

pub struct BootstrapHandle {
    pub port: u16,
    shutdown: Option<RuntimeShutdown>,
}

impl BootstrapHandle {
    pub async fn shutdown(mut self) -> Result<()> {
        if let Some(shutdown) = self.shutdown.take() {
            shutdown.shutdown().await
        } else {
            Ok(())
        }
    }
}

/// Records the address space and memory maps this process holds before
/// its engines load: what the sandbox pool leaves the rest of the process
/// to grow by. Call
/// it before the engines load; [`bootstrap`] comes after them.
#[cfg(not(any(
    target_arch = "wasm32",
    all(target_vendor = "apple", not(target_os = "macos"))
)))]
pub use crate::sandbox_pool::note_maps_before_engines;
/// No sandbox pool sizes itself by the process's maps on this target.
#[cfg(any(
    target_arch = "wasm32",
    all(target_vendor = "apple", not(target_os = "macos"))
))]
pub fn note_maps_before_engines() {}

pub async fn bootstrap(config: Config) -> Result<BootstrapHandle> {
    bootstrap_inner(config).await
}

async fn bootstrap_inner(config: Config) -> Result<BootstrapHandle> {
    let mut active_guard = ActiveRuntimeGuard::acquire()?;
    verify_config(&config)?;
    #[cfg(not(target_arch = "wasm32"))]
    if let Some((dir, budget)) = &config.snapshots {
        crate::handle::snapshot::configure(dir.clone(), *budget)?;
    }

    if !config.skip_tracing {
        init_tracing(config.log_dir.as_deref(), config.verbose, &config.telemetry)?;
    }
    crate::policy::share::set_prefix_caching(config.runtime.prefix_caching);
    let max_upload_bytes = config.runtime.max_upload_mb.saturating_mul(1024 * 1024);
    server::init(
        max_upload_bytes,
        config.runtime.allow_upload,
        config.runtime.allow_weight_reload,
    );
    let bound_port = config.port;

    let ModelConfig {
        memory_yield,
        name,
        model_id,
        kv_page_size,
        tokenizer_path,
        metadata,
        engines: mut engine_configs,
        scheduler,
        media_device,
    } = config.model;
    crate::inferlet::host::frames::set_media_device(media_device);

    // The library forms programs are planned with: what every engine served
    // here states (`pipeline::program::serve_forms`), before any program
    // (the standard samplers first) is registered.
    for d in engine_configs.iter() {
        let facts = d.engine_backend.device_facts().ok_or_else(|| {
            anyhow::anyhow!(
                "an engine states no device facts, so no library forms its emitters serve; \
                 programs are planned with the forms every engine states"
            )
        })?;
        crate::pipeline::program::serve_forms(&facts.backend, facts.library_forms);
    }
    let (memory_yield, stated) = crate::governor::yield_for(memory_yield);
    tracing::info!("{stated}");
    crate::policy::budgets::set_static_floor(None, memory_yield.share() as f32);

    // Each engine's readouts, a fire bound (`Engine::readout_facts`): a
    // fixed store's rows bound the rows one fire reads out, which the
    // scheduler cuts its fires to; rows that land beside the activation
    // are counted at every rung of a shared pool, below.
    let readouts = engine_configs
        .iter_mut()
        .map(|d| {
            let facts = d
                .engine_backend
                .readout_facts()
                .map_err(|error| anyhow::anyhow!("engine readout facts: {error}"))?;
            d.limits = d.limits.read_out_by(&facts);
            // The step compositions the step builder forms (CONTRACT-BC 24):
            // the runtime's rules over the load's stated facts, the set the
            // engine walked before ready, or the load is refused by name.
            let rules = ::engine::StepRules::runtime();
            let step_facts = d
                .limits
                .step_facts(
                    &d.chunks,
                    ::engine::Attachments::served(
                        d.has_lora,
                        !d.inputs.is_empty(),
                        d.rs_snapshots > 0,
                    ),
                )
                .with_mixed(d.mixed_lanes.clone());
            d.steps.agrees(&rules, &step_facts).map_err(|why| {
                anyhow::anyhow!("engine {}: step shapes: {why}", d.engine_backend.kind())
            })?;
            tracing::info!(
                engine = d.engine_backend.kind(),
                eager = d.steps.eager.len(),
                "the step builder forms {}; each is armed before ready or stated eager",
                d.steps.shapes.census()
            );
            // One set a load, shared by every step it builds for its life.
            d.limits.shapes = Some(Box::leak(Box::new(d.steps.shapes.clone())));
            Ok(facts)
        })
        .collect::<Result<Vec<::engine::ReadoutFacts>>>()?;

    // The frames the engines keep in flight: the one number the scheduler
    // dispatches by and a beam group's pool is sized with. A runtime with no
    // engine (`engine = false`) fires nothing: the configured depth stands.
    let engine_frames = if engine_configs.is_empty() {
        scheduler.frame_dispatch_depth.max(1)
    } else {
        frames_in_flight(&engine_configs)?
    };
    // the warm run that measures the host cover stays within every engine's
    // context (`measure_host_cover`)
    let warm_context = engine_configs
        .iter()
        .map(|d| d.limits.max_context)
        .filter(|&c| c > 0)
        .min()
        .unwrap_or(0);
    // The frame size, its ceiling and the depth, before anything reads a
    // channel's capacity (`scheduler::channel_capacity`): the standard
    // samplers' prewarm below traces its programs at the capacity a
    // request's programs take.
    crate::scheduler::set_frame_size(scheduler.frame_size as usize);
    crate::scheduler::set_frame_ceiling(scheduler.frame_size as usize);
    crate::scheduler::set_dispatch_depth(engine_frames as usize);
    // The engines' rings, the least any states: no channel a request takes
    // is past it, so frames in flight that alone are past it stop the boot
    // here, not every request after it.
    let ring_cells = engine_configs.iter().filter_map(|d| d.ring_cells).min();
    crate::scheduler::set_ring_cells(ring_cells);
    if let Some(cells) = ring_cells
        && crate::scheduler::most_cover().is_none()
    {
        let frame = crate::scheduler::configured_frame_size();
        anyhow::bail!(
            "the engines' channel rings hold {cells} cells, and {engine_frames} frames in \
             flight of {frame} rows each take {} with no cover past them (a channel of \
             frames x rows + 1, and its ring one cell more): lower `[runtime] frame_size` \
             (now {frame}) or `[runtime] frame_dispatch_depth` (now {engine_frames})",
            engine_frames as usize * frame + 2
        );
    }
    // No count stands for memory: a newcomer is admitted once its first
    // ask, what it holds at its first step, passes the planner's capacity
    // gate at the order's last place (`ResidencyPlanner::admits`). A
    // count of sequences at the declared context seated too few where
    // prompts are short (gpt-oss-20b c64: 62 of 64) and stood for no
    // model's mix. What stays is a count stated as one: the operator's, or
    // the most requests an engine takes into one fire.
    let admission_cap = config.max_concurrent_processes.or_else(|| {
        engine_configs
            .iter()
            .map(|d| d.limits.max_forward_requests)
            .min()
            .filter(|&r| r > 0)
    });
    process::init_admission(admission_cap);

    // Windowed layers as ring + buffer (CONTRACT-BC 19, 21): stated only by
    // an engine that serves them so, and the same way by every engine of
    // the model; such a load is a recurrent-state load whose record holds
    // the rings.
    for (at, d) in engine_configs.iter().enumerate() {
        anyhow::ensure!(
            d.chunks.windowed.is_empty() || d.windowed_state,
            "engine {at} states windowed layers served as ring + buffer \
             (ChunkFacts::windowed) but not Capabilities::windowed_state"
        );
    }
    let window_state = engine_configs
        .first()
        .is_some_and(|d| d.chunks.window_buffer().is_some());
    if let Some(at) = engine_configs
        .iter()
        .position(|d| d.chunks.window_buffer().is_some() != window_state)
    {
        anyhow::bail!(
            "engine {at} serves the model's windowed layers otherwise than engine 0 (a window \
             buffer on one, none on the other); the engines of one model hold one state"
        );
    }
    let rs_caps = {
        let d0 = engine_configs.first();
        let mut caps = model::RsCaps {
            state_size: d0.map_or(0, |d| d.chunks.record_bytes),
            buffer_page_size: 0,
            window_state,
            folds_as_run: d0.is_some_and(|d| {
                let buffers =
                    |shape: &::engine::SlotShape| shape.role == ::engine::SlotRole::RsBuffer;
                d.chunks.record_bytes > d.chunks.ring_bytes()
                    && !d.chunks.shapes.iter().any(buffers)
            }),
            ring_cut: d0.and_then(|d| d.chunks.ring_cut()),
        };
        if caps.has_state() {
            caps.buffer_page_size = kv_page_size as u32;
        }
        caps
    };
    let all = |has: fn(&EngineConfig) -> bool| {
        !engine_configs.is_empty() && engine_configs.iter().all(has)
    };
    let eta_caps = model::EtaCaps {
        has_lora: all(|d| d.has_lora),
        has_attn_page_mask: all(|d| d.has_attn_page_mask),
        pages_per_lane: engine_configs.iter().any(|d| d.pages_per_lane),
        hold_for_arrivals: all(|d| d.hold_for_arrivals),
        adapter_attachments: all(|d| d.adapter_attachments),
        rs_snapshots: engine_configs
            .iter()
            .map(|d| d.rs_snapshots)
            .min()
            .unwrap_or(0),
        step_snapshots: if all(|d| d.chunks.snapshots_per_lane) {
            0
        } else {
            engine_configs
                .iter()
                .map(|d| d.rs_snapshots)
                .min()
                .unwrap_or(0)
        },
        budget: guest_budget(&engine_configs)?,
        pass_room: (engine_configs.iter())
            .filter_map(|engine| engine.chunks.pass_room)
            .min_by_key(|room| u64::from(room.run_chunks.min(room.chunks)) * room.chunk_bytes),
    };
    let facts = engine_configs
        .first()
        .map(|engine| engine.facts.clone())
        .unwrap_or_default();
    if let Some(other) = engine_configs.iter().find(|engine| engine.facts != facts) {
        anyhow::bail!(
            "the engines of one model classify requests by different facts ({:?} and {:?}); \
             they run different traces",
            facts.table,
            other.facts.table
        );
    }
    let inputs = engine_configs
        .first()
        .map(|engine| engine.inputs.clone())
        .unwrap_or_default();
    if engine_configs.iter().any(|engine| engine.inputs != inputs) {
        anyhow::bail!(
            "the engines of one model read different guest inputs; they run different traces"
        );
    }
    // A class that reads no kv is a float lane's (an encoder's, an
    // embedding's): it reads out every row through the readout landing.
    let float_lanes = engine_configs
        .first()
        .is_some_and(|engine| engine.classes.classes.iter().any(|class| !class.reads_kv));
    let mut classes = engine_configs
        .first()
        .map(|engine| engine.classes.clone())
        .unwrap_or_default();
    // One trace's classes on every engine; a voxel class carries what every
    // engine's rung holds, each engine fitting its own.
    let unrunged = |classes: &poem_ir::LaneClasses| {
        let mut classes = classes.clone();
        for class in &mut classes.classes {
            class.voxel_rows = None;
            class.fire_rows = None;
        }
        classes
    };
    for engine in &engine_configs {
        if unrunged(&engine.classes) != unrunged(&classes) {
            anyhow::bail!(
                "the engines of one model run different classes; they run different traces"
            );
        }
        for (class, theirs) in classes.classes.iter_mut().zip(&engine.classes.classes) {
            class.voxel_rows = match (class.voxel_rows, theirs.voxel_rows) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            };
            class.fire_rows = (class.fire_rows.into_iter().chain(theirs.fire_rows)).min();
        }
    }
    model::register(
        name.clone(),
        &model_id,
        facts,
        inputs,
        classes,
        kv_page_size as u32,
        rs_caps,
        eta_caps,
        tokenizer_path.clone(),
        &metadata,
    )?;

    // The standard samplers' guest code, built before ready: a request that
    // registers one of them builds nothing. One that cannot be built fails
    // the load, as a rung that cannot be armed does; a backend that builds
    // no guest code keeps the default, which builds nothing.
    // Registered as a request's are: a per-row channel declared at the rows
    // one fire binds, `model.max-pass-rows()` (the first engine's).
    let rows = engine_configs.first().map_or(u32::MAX, |engine| {
        u32::try_from(engine.limits.max_forward_tokens).unwrap_or(u32::MAX)
    });
    for (at, engine) in engine_configs.iter_mut().enumerate() {
        let backend =
            crate::engine::verbs::codegen_backend(&engine.engine_backend).map(str::to_owned);
        let registrations = crate::pipeline::standard::registrations(backend.as_deref(), rows)?;
        if !engine.engine_backend.supports_programs() {
            continue;
        }
        engine
            .engine_backend
            .prewarm_programs(&registrations)
            .map_err(|error| {
                anyhow::anyhow!("engine {at}: the standard samplers' guest code: {error}")
            })?;
    }

    // The inferlet sandbox, laid after the engines load and the standard
    // samplers' guest code is built: the pool takes the commit left
    // (`sandbox_pool`), so what those hold is already out of it.
    let wasm_engine = match crate::inferlet::passes::take_engine() {
        Some(engine) => engine,
        None => init_wasmtime(&config.runtime)?,
    };

    crate::inferlet::routes::mount(config.routes.clone());
    program::spawn(
        &wasm_engine,
        config.inferlets_dir.clone(),
        config.runtime.languages_dir.clone(),
        &config.builtin_programs,
    )?;

    let fs_policy = FsPolicy {
        allow: config.runtime.allow_fs,
        base_dir: config.runtime.fs_scratch_dir.clone(),
    };
    let network_policy = NetworkPolicy::parse(
        config.runtime.allow_network,
        &config.runtime.network_allowed_hosts,
    )?;

    linker::spawn(
        &wasm_engine,
        fs_policy,
        network_policy,
        config
            .runtime
            .wasm_max_memory_mb
            .saturating_mul(1024 * 1024),
    );
    // The built-ins compiled and linked beside the model's load: a request
    // that launches one compiles and links nothing.
    let builtins_ready = {
        let names: Vec<&'static str> = config.builtin_programs.iter().map(|b| b.name).collect();
        let (tx, rx) = tokio::sync::oneshot::channel();
        crate::rt::spawn(async move {
            let _ = tx.send(prepare_builtins(names).await);
        });
        rx
    };

    let scales: Vec<crate::policy::pressure::Scale> = engine_configs
        .iter()
        .map(|d| {
            crate::store::shared::SharedPool::scale_of(&d.chunks).unwrap_or(
                crate::policy::pressure::Scale {
                    kv_page_bytes: 0,
                    state_slot_bytes: d.chunks.record_bytes,
                },
            )
        })
        .collect();
    // Each engine's pools as chunks: the shared pool it states.
    let arena_stores = engine_configs
        .iter()
        .zip(&readouts)
        .map(|(d, readouts)| {
            let pools = crate::store::chunks::StorePools::of(&d.chunks)
                .map_err(|error| anyhow::anyhow!("engine pools: {error}"))?;
            // An engine that states a shared pool: the stores draw from one
            // pool built of its facts.
            let shared = if pools.shared {
                anyhow::ensure!(
                    pools.page_size == 0 || pools.page_size as usize == kv_page_size,
                    "engine pools: the shared pool's slots hold {} tokens, the kv pages {kv_page_size}",
                    pools.page_size
                );
                let pool = crate::store::shared::SharedPool::new(
                    &d.chunks,
                    u32::try_from(d.limits.max_context).unwrap_or(u32::MAX),
                )
                .map_err(|error| anyhow::anyhow!("engine pools: {error}"))?;
                let mut pool = pool;
                // What the engine holds back of the range it stated is no
                // sequence's from the first page on: a load fact, seeded
                // here. An engine that arms at the weight residency it
                // starts with says there what it still holds
                // (`Shared::<Steered>::boot`), before the load returns.
                pool.hold_back(d.chunks.held_bytes);
                if d.engine_backend.vm_packs_records() {
                    pool.shard_packs_records();
                }
                // A rung of `r` tokens carries `min(r, max_lanes)` lanes, as
                // the engine counts them: what a program's fire term takes.
                pool.set_max_lanes(u32::try_from(d.limits.max_forward_requests).unwrap_or(u32::MAX));
                // The rows a fire reads out: counted beside the guest term
                // where they land beside the activation, a lane reading
                // more than a fixed store holds refused at its bind.
                pool.set_readouts(
                    readouts,
                    u32::try_from(d.limits.max_readouts).unwrap_or(u32::MAX),
                    float_lanes,
                );
                Some(std::sync::Arc::new(std::sync::Mutex::new(pool)))
            } else {
                None
            };
            // Below a shared pool: the host chunks and the kv list's disk
            // slots the engine states (CONTRACT-BC 22).
            let tiers = if pools.shared {
                crate::store::shared::Tiers::of(&d.chunks)
                    .map_err(|error| anyhow::anyhow!("engine tiers: {error}"))?
            } else {
                crate::store::shared::Tiers::default()
            };
            Ok(crate::store::registry::EngineStores {
                pools,
                max_context: d.limits.max_context,
                shared,
                tiers,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    // A shared pool's tiers are its host chunks and disk slots; on VM-backed
    // shards the shard reports its scalar autonomous swap capacity via `swap_pages()`.
    let vm_swap_pages: Vec<u32> = engine_configs
        .iter()
        .map(|d| {
            if d.engine_backend.supports_vm_memory() {
                d.engine_backend.swap_pages()
            } else {
                0
            }
        })
        .collect();
    let kv_swap_capable = vm_swap_pages.first().copied().unwrap_or(0) > 0
        || engine_configs.first().is_some_and(|d| {
            if crate::store::shared::SharedPool::states_shared(&d.chunks) {
                d.chunks.host_chunks > 0 || d.chunks.disk_chunks > 0
            } else {
                d.chunks.kv_host_pages() > 0 || d.chunks.kv_disk_pages() > 0
            }
        });
    if let Some(d) = engine_configs.first() {
        // What the planner admits against on a shared pool (its total,
        // `SharedPool::room`), beside the facts' count: the two count the
        // same pages, the span a lowered rung lends in neither; said once
        // here so they cannot part silently.
        let (planner_pages, lent_chunks) = arena_stores
            .first()
            .and_then(|stores| stores.shared.as_ref())
            .map_or((d.chunks.kv_device_pages(), 0), |shared| {
                let room = shared.lock().unwrap().room();
                (u64::from(room.list_slots), room.lent_chunks)
            });
        if planner_pages != d.chunks.kv_device_pages() {
            tracing::warn!(
                facts_pages = d.chunks.kv_device_pages(),
                planner_pages,
                "the planner's kv total is not the engine's: the pinned weights or the \
                 pool's ceiling take the difference"
            );
        }
        let unified = d
            .engine_backend
            .device_facts()
            .is_some_and(|facts| facts.unified_memory);
        let (eff_host_chunks, eff_disk_chunks) = if d.engine_backend.supports_vm_memory() {
            (
                d.engine_backend.swap_host_chunks(),
                d.engine_backend.swap_disk_chunks(),
            )
        } else {
            (d.chunks.host_chunks, d.chunks.disk_chunks)
        };
        if kv_swap_capable && unified && eff_host_chunks == 0 {
            // No host tier: on a device whose memory is the host's a move to
            // the host frees nothing, so the engine states none.
            tracing::info!(
                device_pages = d.chunks.kv_device_pages(),
                planner_pages,
                lent_chunks,
                host = "none",
                disk_chunks = eff_disk_chunks,
                chunk_bytes = d.chunks.chunk_bytes,
                "kv tiers: no host tier (the device's memory is the host's); suspended kv \
                 goes to the disk"
            );
        } else if kv_swap_capable && crate::store::shared::SharedPool::states_shared(&d.chunks) {
            // A shared pool states its tiers in chunks, not in the page
            // fields its engine leaves at 0. In VM mode, physical swap chunks
            // live in the shard's VmPool (`swap_host_chunks` / `swap_disk_chunks`).
            tracing::info!(
                device_pages = d.chunks.kv_device_pages(),
                planner_pages,
                lent_chunks,
                host_chunks = eff_host_chunks,
                disk_chunks = eff_disk_chunks,
                vm_swap_pages = vm_swap_pages.first().copied().unwrap_or(0),
                chunk_bytes = d.chunks.chunk_bytes,
                "kv tiers: suspended kv goes to {}",
                below_device(eff_host_chunks > 0, eff_disk_chunks > 0)
            );
        } else if kv_swap_capable {
            tracing::info!(
                device_pages = d.chunks.kv_device_pages(),
                planner_pages,
                host_pages = d.chunks.kv_host_pages(),
                disk_pages = d.chunks.kv_disk_pages(),
                "kv tiers: suspended kv goes to {}",
                below_device(d.chunks.kv_host_pages() > 0, d.chunks.kv_disk_pages() > 0)
            );
        } else {
            tracing::warn!(
                device_pages = d.chunks.kv_device_pages(),
                planner_pages,
                lent_chunks,
                "no host or disk kv tier: pie cannot compute kv again, so kv \
                 pressure restarts processes"
            );
        }
    }
    let engine_count = engine_configs.len();
    // Each engine's share of the host's room, where its device shares the
    // host's memory: its governor holds its pool within it. Every engine of
    // this process is on one host, so they share one ledger of its room (the
    // first reader stated reads it for all), and each pool's grant is
    // debited before the next reads: N pools are granted the room once.
    // Where the host cover is kept between boots, keyed by every engine's
    // fingerprint (`host_cover`): none where an engine states none.
    let cover_prints = engine_configs
        .iter()
        .map(|d| d.engine_backend.cover_fingerprint())
        .collect::<Option<Vec<String>>>()
        .filter(|prints| !prints.is_empty());
    if let Some(prints) = &cover_prints {
        crate::model::set_cover_fingerprint(prints.join(";"));
    }
    let cover_cache = cover_prints
        .zip(
            // The home's cache: where wasmtime's compile cache lies in it.
            config
                .runtime
                .compile_cache_dir
                .as_ref()
                .and_then(|wasmtime| wasmtime.parent())
                .map(Path::to_path_buf),
        )
        .map(|(prints, dir)| CoverCache {
            dir,
            engines: prints.join(";"),
            deployment: model_id.clone(),
            sampler_builtin: (config.builtin_programs.iter())
                .find(|b| b.name == WARM_PROGRAM)
                .map(|b| (program::ProgramHash::of(b.component), b.source)),
            committed: engine_configs
                .iter()
                .flat_map(|d| d.engine_backend.committed_covers().iter().copied())
                .collect(),
        });
    // Every engine skips measuring (`[engine] measure = false`), or there is
    // none to run a warm run on (`engine = false`): the host cover no layer
    // states is taken by its estimate, not warm runs.
    let cover_skipped = engine_configs
        .iter()
        .all(|d| d.engine_backend.skips_measuring());
    // The cover is timed by a text decode at the model's defaults (the warm
    // run switches nothing): a model whose default lanes read out no
    // `logits` (a diffusion model's, or a speech model's whose first reading
    // hears audio), or read them over rows they keep nowhere (an encoder's
    // masked-LM head), or read out more than its tokens (a speech model's
    // codes), has none to time.
    let cover_decodes = engine_configs
        .iter()
        .any(|d| decodes_at_defaults(&d.facts, &d.classes));
    // Every engine's own measurements beside the cover's, said once the
    // load stands: "measured 0" where none was timed.
    let mut measured: Vec<String> = Vec::new();
    for d in &engine_configs {
        measured.extend(d.engine_backend.measured_at_load());
    }
    let mut vm_trackers: Vec<Option<std::sync::Arc<crate::store::vm::VmTracker>>> = Vec::new();
    let engines: Vec<usize> = engine_configs
        .into_iter()
        .map(|mut d| {
            let vm_tracker = if d.engine_backend.supports_vm_memory() {
                // The shard boots a pooled driver at its first rung and
                // raises it on `EnsureFireTokens`: the first fire wider than
                // this asks for the rung that holds it.
                let initial_max_tokens = d
                    .chunks
                    .act_chunks
                    .first()
                    .map_or(u32::MAX, |&(tokens, _)| tokens);
                let tracker = std::sync::Arc::new(
                    crate::store::vm::VmTracker::new(initial_max_tokens).over(&d.chunks),
                );
                let t_ev = std::sync::Arc::clone(&tracker);
                d.engine_backend
                    .on_evicted(std::sync::Arc::new(move |kind, pages| {
                        t_ev.on_evicted(kind, pages);
                    }));
                let t_cap = std::sync::Arc::clone(&tracker);
                d.engine_backend
                    .on_capacity(std::sync::Arc::new(move |update| {
                        t_cap.on_capacity(update);
                    }));
                Some(tracker)
            } else {
                None
            };
            if let Some(why) = pictures_unserved(&d.facts, d.picture_ceilings) {
                tracing::warn!("{why}");
            }
            let engine = engine::register_engine_backend(
                engine::EngineSpec {
                    device_domain: ::engine::MemoryDomain::HostPinned,
                    limits: d.limits,
                    device_geometry_port_mask: d.device_geometry_port_mask,
                    host_ops: d.host_ops,
                    kind: "",
                    codegen_backend: None,
                    pp_stages: 1,
                    picture_row_cuts: d.picture_row_cuts,
                    picture_ceilings: d.picture_ceilings,
                },
                d.engine_backend,
                d.chunks.eager_rungs,
            );
            if let Some(tracker) = &vm_tracker {
                crate::store::vm::register_tracker(engine, std::sync::Arc::clone(tracker));
            }
            vm_trackers.push(vm_tracker);
            // What the driver holds outside the engine's span is a load
            // fact: the policy's ledger takes it once.
            crate::policy::pressure::set_outside(engine, d.chunks.outside_bytes);
            engine
        })
        .collect();
    if let (Some(spec), Ok(blocks @ 1..)) = (
        crate::model::model().image(),
        crate::inferlet::host::media::picture_blocks(),
    ) {
        let side = u64::from(spec.patch) * u64::from(spec.block);
        tracing::info!(
            "a picture is read as it is up to {} pixels; a larger one is scaled to them",
            u64::from(blocks) * side * side,
        );
    }

    let _ = engine_count;
    let arena_model_idx =
        crate::store::registry::register_model_with_chunks(kv_page_size as u32, &arena_stores);
    for (d, tracker) in vm_trackers.iter().enumerate() {
        if let Some(tracker) = tracker {
            let stores = crate::store::registry::get(arena_model_idx, d);
            crate::store::registry::with_kv_lock(&stores.kv, "attach-vm", |kv| {
                kv.attach_vm_tracker(std::sync::Arc::clone(tracker));
            });
            stores
                .rs
                .lock()
                .unwrap()
                .attach_vm_tracker(std::sync::Arc::clone(tracker));
            // Page reservations and guest takes lock the take gate before
            // either store. This callback enters with tracker state unlocked
            // and may take it under the store lock when it calls note_free.
            let kv_ref = std::sync::Arc::clone(&stores.kv);
            let rs_ref = std::sync::Arc::clone(&stores.rs);
            tracker.set_eviction_handler(std::sync::Arc::new(move |kind, pages| {
                if kind == ::engine::wire::PageKind::Kv {
                    crate::store::registry::with_kv_lock(&kv_ref, "vm-evict", |kv| {
                        let _ = kv.on_vm_evicted_pages(pages);
                    });
                } else {
                    let _ = rs_ref.lock().unwrap().on_vm_evicted(kind, pages);
                }
            }));
        }
    }
    // The worker policy reads tier bytes off the stores' slot pools.
    crate::policy::pressure::install_meter(Some(std::sync::Arc::new(
        crate::store::chunks::SlotMeter,
    )));
    // A planner for each engine: each holds its own kv pages, and a process
    // runs on one of them.
    for engine in 0..engines.len().max(1) {
        // What the worker policy reads tier bytes at; a page of unknown size
        // leaves them unread.
        crate::policy::pressure::scale(engine, scales.get(engine).copied().unwrap_or_default());
        let swap_pages = vm_swap_pages.get(engine).copied().unwrap_or(0);
        let pool = crate::planner::RegistryPool::new(
            arena_model_idx,
            engine,
            kv_swap_capable || swap_pages > 0,
        )
        .with_vm_swap_pages(swap_pages);
        crate::planner::init_planner(
            arena_model_idx,
            engine,
            crate::planner::ResidencyPlanner::new(std::sync::Arc::new(pool)),
        );
        if let Some(Some(tracker)) = vm_trackers.get(engine)
            && let Some(planner) = crate::planner::planner_for(arena_model_idx, engine)
        {
            tracker.set_debt_handler(planner.pin_debt_handler());
        }
    }
    // After the gates and the planner it orders exist.
    #[cfg(not(target_arch = "wasm32"))]
    {
        let (name, component) = config
            .policy
            .as_ref()
            .context("a worker names its policy (`noop` writes no rows)")?;
        crate::policy::start(name, component).with_context(|| format!("worker policy {name}"))?;
    }

    let scheduler_shutdown = crate::scheduler::spawn(&engines, kv_page_size as u32).await?;
    let builtins = match builtins_ready.await {
        Ok(prepared) => prepared,
        Err(_) => Err(anyhow::anyhow!(
            "preparing the built-in programs ended unanswered"
        )),
    };
    if let Err(error) = builtins {
        scheduler_shutdown.shutdown().await.ok();
        return Err(error);
    }
    // A route mounts a driver, and nothing else: a program built for the
    // other world stops the start.
    if let Err(error) = check_routes().await {
        scheduler_shutdown.shutdown().await.ok();
        return Err(error);
    }
    // The host cover, measured through the ordinary pipeline before ready,
    // or read where an earlier boot measured it under the same key.
    match host_cover(
        warm_context,
        cover_cache.as_ref(),
        cover_skipped,
        cover_decodes,
    )
    .await
    {
        Ok((cover, timed)) => {
            crate::scheduler::set_host_cover(cover);
            if crate::scheduler::host_cover() < cover {
                tracing::warn!(
                    cover,
                    held = crate::scheduler::host_cover(),
                    ring_cells = ?crate::scheduler::ring_cells(),
                    "the host cover is held to what a channel ring holds: a request's \
                     channel would be past it"
                );
            }
            if timed {
                measured.push("host cover".to_string());
            }
            if measured.is_empty() {
                tracing::info!("load: measured 0");
            } else {
                tracing::info!("load: measured {}: {}", measured.len(), measured.join(", "));
            }
        }
        Err(error) => {
            tracing::error!(%error, "measuring the host cover at load");
            scheduler_shutdown.shutdown().await.ok();
            return Err(error.context("measuring the host cover at load"));
        }
    }
    active_guard.disarm();
    // Ready: what an engine left to measure behind serving runs from here,
    // where its lane idles.
    crate::scheduler::open_behind();
    Ok(BootstrapHandle {
        port: bound_port,
        shutdown: Some(RuntimeShutdown {
            scheduler: scheduler_shutdown,
            engine_ids: engines,
        }),
    })
}

/// The host cover (`scheduler::host_cover`), measured before ready on warm
/// runs of the runtime's `warm` inferlet ([`WARM_PROGRAM`]), launched as a
/// program is and decoding through the guest's step loop, at one frame
/// in flight: the cover is a lane's guest turnaround (its frame landing to
/// its next frame's submit, the quorum probes' turnaround) over one frame's
/// device time (the fires' launch to retire, at depth 1 nothing queued),
/// rounded up. Rounds of twice the tokens each, from one frame's; each
/// round's counters' growth over it alone, and the cover from two rounds'
/// difference (a decode frame's marginal cost: the prompt fire and every
/// fixed cost cancel, as in the beam rule's T(256) - T(32)), until two
/// successive differences agree ([`settled_cover`]). A difference spanning
/// few frames swings with the turnaround's noise: one busy turnaround of
/// 18 ms gave 35 beside three of 1. Where none agree before a round would
/// pass the engines' context, [`unsettled_cover`]'s, kept nowhere.
/// The host cover: read from `cache` (`<cache>/cover/<key>.json`) where an
/// earlier boot measured it under the same key, else measured
/// ([`measure_host_cover`]) and written there. The key names what the cover
/// depends on: each engine's [`::engine::Engine::cover_fingerprint`] (its
/// device, driver, kernels and guest code), the deployment, the sampler
/// program's own hash, the frame size, the frames in flight and the warm
/// runs' context. Not the runtime's build: a build that changes none of
/// those reuses the cover. `cache` is `None` where an engine states no
/// fingerprint: the cover is measured.
/// Looked up the home's own cache first, then the covers committed for the
/// engines' devices (`::engine::Engine::committed_covers`, the same entries
/// under the same key), then measured; where every engine skips measuring
/// (`skipped`, `[engine] measure = false`), or the runtime's `warm`
/// inferlet is not installed, the estimate in place of the warm runs
/// ([`cover_estimate`]), said by name and kept nowhere.
async fn host_cover(
    context: usize,
    cache: Option<&CoverCache>,
    skipped: bool,
    decodes: bool,
) -> Result<(usize, bool)> {
    if !decodes {
        return Ok((
            cover_estimate(
                "the model's default lanes decode nothing (no `logits` of its tokens over a kv \
                 cache or a recurrent state), which the warm decode that times it needs",
            ),
            false,
        ));
    }
    // What the warm runs launch: the runtime's own `warm` inferlet, on the
    // path a launched program runs (no driver, no HTTP). One not installed
    // names no key, and runs no warm decode.
    let sampler = match program::resolve(None, &program::ProgramRef::parse(WARM_PROGRAM)?).await {
        Ok(built) => Some(built),
        Err(why) => {
            tracing::info!(%why, "no `{WARM_PROGRAM}` inferlet: the host cover is keyed by none");
            None
        }
    };
    let keyed = cache
        .zip(sampler.as_ref())
        .map(|(cache, built)| (cache, cover_key(cache, &built.hash, context)));
    let stored = keyed
        .as_ref()
        .and_then(|(cache, (key, path))| stored_cover(cache, key, path))
        .filter(|&cover| fits_the_ring(cover));
    match cover_choice(skipped, keyed.is_some(), stored) {
        CoverChoice::Stored(cover) => Ok((cover, false)),
        CoverChoice::Estimate(why) => Ok((cover_estimate(why), false)),
        CoverChoice::Measure => {
            let Some(sampler) = &sampler else {
                return Ok((
                    cover_estimate("the runtime's `warm` inferlet is not installed"),
                    false,
                ));
            };
            let (cover, frame_us, turnaround_us, settled) =
                measure_host_cover(sampler, context).await?;
            if !settled {
                return Ok((cover, true));
            }
            if let Some((cache, (key, path))) = &keyed {
                // Kept as served: a cover past the rings is held to them.
                let kept = cover.min(crate::scheduler::most_cover().unwrap_or(0));
                let held = serde_json::json!({
                    "key": key,
                    "cover": kept,
                    "frame_us": frame_us,
                    "turnaround_us": turnaround_us,
                });
                if let Err(why) = std::fs::create_dir_all(path.parent().unwrap_or(&cache.dir))
                    .and_then(|()| std::fs::write(path, held.to_string()))
                {
                    tracing::warn!(%why, path = %path.display(), "the host cover is not kept for the next boot");
                }
            }
            Ok((cover, true))
        }
    }
}

/// Whether a kept cover fits the engines' rings at this load's frame size
/// and depth ([`crate::scheduler::most_cover`]); one past them is measured
/// anew, said by name.
fn fits_the_ring(cover: usize) -> bool {
    let fits = crate::scheduler::most_cover().is_some_and(|most| cover <= most);
    if !fits {
        tracing::info!(
            cover,
            most = ?crate::scheduler::most_cover(),
            ring_cells = ?crate::scheduler::ring_cells(),
            "a kept host cover is past what a channel ring holds at this load's frame size \
             and depth: measured anew"
        );
    }
    fits
}

/// What a boot's host cover is: a stored one wherever one is held under its
/// key; else, under `measure = false` (`skipped`), the estimate, named;
/// else measured.
#[derive(Debug, PartialEq)]
enum CoverChoice {
    Stored(usize),
    Estimate(&'static str),
    Measure,
}

fn cover_choice(skipped: bool, keyed: bool, stored: Option<usize>) -> CoverChoice {
    match (stored, skipped) {
        (Some(cover), _) => CoverChoice::Stored(cover),
        (None, true) if keyed => CoverChoice::Estimate(
            "`[engine] measure = false`; neither the home's cache nor a committed cover \
                 holds this key",
        ),
        (None, true) => {
            CoverChoice::Estimate("`[engine] measure = false`; no engine or sampler keys the cover")
        }
        (None, false) => CoverChoice::Measure,
    }
}

/// The cover's key under `cache` for a sampler of `sampler` hash, and the
/// home's file for it.
fn cover_key(
    cache: &CoverCache,
    sampler: &program::ProgramHash,
    context: usize,
) -> (String, PathBuf) {
    // The sampler by what it was built from where it is the built-in (its
    // bytes differ tree to tree, its source does not), else by its hash.
    let sampler = match &cache.sampler_builtin {
        Some((hash, source)) if hash == sampler => format!("source {source}"),
        _ => sampler.to_string(),
    };
    let key = format!(
        "{COVER_KEY_VERSION}|{}|{}|sampler {sampler}|frame {}|depth {}|context {context}",
        cache.engines,
        cache.deployment,
        crate::scheduler::configured_frame_size().max(1),
        crate::scheduler::configured_dispatch_depth(),
    );
    let name = key.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    });
    let path = cache.dir.join("cover").join(format!("{name:016x}.json"));
    (key, path)
}

/// The first part of every cover's key: what measured it. A cover kept under
/// another (one measured before two differences had to agree, `cover v1`
/// unnamed) is found by no boot and carried by no export.
pub const COVER_KEY_VERSION: &str = "cover v2";

/// The cover held under `key`: the home's file at `path`, else one
/// committed for the engines' devices.
fn stored_cover(cache: &CoverCache, key: &str, path: &Path) -> Option<usize> {
    let read = std::fs::read_to_string(path)
        .ok()
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
        .filter(|held| held.get("key").and_then(serde_json::Value::as_str) == Some(key));
    if let Some(held) = read {
        let field = |name: &str| held.get(name).and_then(serde_json::Value::as_f64);
        if let (Some(cover), Some(frame_us), Some(turnaround_us)) =
            (field("cover"), field("frame_us"), field("turnaround_us"))
        {
            let cover = cover as usize;
            tracing::info!(
                cover,
                frame_us,
                turnaround_us,
                path = %path.display(),
                "the host cover, read where an earlier boot measured it under this key"
            );
            return Some(cover);
        }
    }
    let held = cache
        .committed
        .iter()
        .find_map(|text| committed_cover(text, key))?;
    tracing::info!(
        cover = held.cover,
        frame_us = held.frame_us,
        turnaround_us = held.turnaround_us,
        "the host cover, committed for the engines' devices under this key; nothing measured"
    );
    Some(held.cover)
}

/// Where the host cover is kept between boots, and what of the load its key
/// names ([`host_cover`]).
struct CoverCache {
    dir: PathBuf,
    /// Each engine's `cover_fingerprint`, in order.
    engines: String,
    /// The model the cover's warm runs serve.
    deployment: String,
    /// The covers committed for the engines' devices: each file's text.
    committed: Vec<&'static str>,
    /// The built-in sampler's hash and source fingerprint, where it is
    /// installed: the key names its source where the resolved sampler is it.
    sampler_builtin: Option<(program::ProgramHash, &'static str)>,
}

/// One kept host cover, as the cache and a committed file state it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeldCover {
    pub cover: usize,
    pub frame_us: f64,
    pub turnaround_us: f64,
}

/// The entry of `text` (a committed covers file: a JSON list of the cache's
/// entries) whose key is `key`, where it holds one.
#[must_use]
pub fn committed_cover(text: &str, key: &str) -> Option<HeldCover> {
    let all: Vec<serde_json::Value> = serde_json::from_str(text).ok()?;
    all.iter()
        .find(|entry| entry.get("key").and_then(serde_json::Value::as_str) == Some(key))
        .and_then(|entry| {
            let field = |name: &str| entry.get(name).and_then(serde_json::Value::as_f64);
            Some(HeldCover {
                cover: field("cover")? as usize,
                frame_us: field("frame_us")?,
                turnaround_us: field("turnaround_us")?,
            })
        })
}

/// The line a load says where the model's pictures read their own rows ahead
/// ([`poem_ir::Facts::picture_ceilings`]) and the engine's attention does not
/// (`reads_ahead`, [`::engine::Capabilities::picture_ceilings`]): its text is
/// served, its pictures are refused.
fn pictures_unserved(facts: &poem_ir::Facts, reads_ahead: bool) -> Option<String> {
    (facts.picture_ceilings && !reads_ahead).then(|| {
        format!(
            "pictures are not served: {}",
            crate::pipeline::fire::PICTURES_READ_AHEAD
        )
    })
}

/// Whether the warm run's lanes decode: its prompt's and its decode's, each
/// at the model's defaults (the `warm` inferlet switches nothing), read out
/// `logits` of its tokens, none past the table they are fed to, and keep what
/// a decode extends, a kv cache or a recurrent state.
fn decodes_at_defaults(facts: &poem_ir::Facts, classes: &poem_ir::LaneClasses) -> bool {
    [
        poem_ir::Request::new(2, false),
        poem_ir::Request::new(1, false),
    ]
    .iter()
    .all(|request| {
        classes.of(facts.word(request)).is_some_and(|class| {
            (class.reads_kv || class.reads_state)
                && class.outputs.iter().any(|output| {
                    output.name == "logits" && class.tokens.is_none_or(|rows| output.width <= rows)
                })
        })
    })
}

/// The host cover where every engine skips measuring and no layer states
/// it: the frames the scheduler dispatches ahead at most
/// (`scheduler::configured_dispatch_depth`). A cover is a guest turnaround
/// over one frame's device time; one too small leaves the device idle
/// between frames, one too large costs only window, never a result, so the
/// most the dispatch depth allows is the estimate that never idles the
/// device. Said by name.
fn cover_estimate(why: &str) -> usize {
    let cover = crate::scheduler::configured_dispatch_depth().max(1);
    tracing::info!(
        cover,
        "the host cover: not measured ({why}), served by the estimate: \
         the frames dispatched ahead at most, so no turnaround idles the device (a cover too \
         large costs window, never a result); no warm runs, kept nowhere"
    );
    cover
}

/// The runtime's own inferlet the warm runs launch (`crates/server/inferlets/warm`):
/// it decodes from a prompt of token ids through the guest's step loop.
pub const WARM_PROGRAM: &str = "warm";

/// Each mounted route's program, loaded and built for `world driver`.
async fn check_routes() -> Result<()> {
    for mount in crate::inferlet::routes::mounted() {
        let reference = program::ProgramRef::parse(&mount.program)?;
        let driver = program::resolve(None, &reference).await?;
        program::load(&driver).await?;
        program::expect_world(&driver, program::World::Driver)
            .await
            .map_err(|why| anyhow::anyhow!("the route `{}`: {why:#}", mount.prefix))?;
        if let Some(why) = unserved(&mount, driver).await? {
            tracing::error!(
                route = mount.prefix,
                driver = mount.program,
                "this route's driver does not serve the loaded model, and answers every \
                 request 501: {why}"
            );
        }
    }
    Ok(())
}

/// Why the driver `mount` runs serves no request to the loaded model: what
/// it answers an `OPTIONS` with a 501. A driver that answers another status,
/// or none in [`ROUTE_WORD`], says nothing of it. The start goes on: a
/// program launched by itself needs no route.
async fn unserved(
    mount: &crate::inferlet::routes::Mount,
    driver: program::Program,
) -> Result<Option<String>> {
    use crate::inferlet::host::serve::{Arriving, SERVE_EVENTS_HELD, ServeEvent};
    let (sink, mut events) = tokio::sync::mpsc::channel(SERVE_EVENTS_HELD);
    let served = process::Served {
        request: process::ServedRequest {
            method: crate::inferlet::host::pie::inferlet::serve::Method::Options,
            path: mount.prefix.clone(),
            query: String::new(),
            headers: Vec::new(),
            websocket: false,
            body: Arriving::Whole(bytes::Bytes::new()),
        },
        args: mount.args.to_string(),
        sink,
        route: mount.prefix.clone(),
        request_id: "start".to_string(),
    };
    let (id, _ending) = process::spawn_served(
        "pie".to_string(),
        driver,
        served,
        crate::policy::Arrival::default(),
        Vec::new(),
    )?;
    let read = async {
        let mut body = Vec::new();
        while let Some(event) = events.recv().await {
            match event {
                ServeEvent::Head { status: 501, .. } => {}
                ServeEvent::Head { .. } | ServeEvent::Abort => return None,
                ServeEvent::Chunk { data, .. } => body.extend_from_slice(&data),
                ServeEvent::End => break,
            }
        }
        let said: Option<serde_json::Value> = serde_json::from_slice(&body).ok();
        said.as_ref()
            .and_then(|said| said.pointer("/error/message")?.as_str())
            .map(str::to_string)
    };
    if let Ok(why) = crate::rt::time::timeout(ROUTE_WORD, read).await {
        return Ok(why);
    }
    process::terminate(id, Err("its word at the start came too late".to_string()));
    Ok(None)
}

/// How long the start waits for a route's driver to say whether it serves
/// the loaded model.
const ROUTE_WORD: std::time::Duration = std::time::Duration::from_secs(10);

/// One warm run: `sampler` decoding as `input` asks, launched as a program
/// is (`pie run`'s path), to its end.
async fn warm_run(sampler: &program::Program, input: serde_json::Value) -> Result<()> {
    let (sent, answered) = tokio::sync::oneshot::channel();
    process::spawn(
        "pie".to_string(),
        sampler.clone(),
        input.to_string(),
        std::sync::Arc::new(client::Files::new()),
        None,
        false,
        Some(sent),
        None,
        crate::policy::Arrival::default(),
        Vec::new(),
    )?;
    match answered.await {
        Ok(Ok(_)) => Ok(()),
        Ok(Err(why)) => anyhow::bail!("the warm run failed: {why}"),
        Err(_) => anyhow::bail!("the warm run ended unanswered"),
    }
}

/// The cover the warm runs measured, its frame's and turnaround's times,
/// and whether two differences agreed on it (else it is kept nowhere).
async fn measure_host_cover(
    sampler: &program::Program,
    context: usize,
) -> Result<(usize, f64, f64, bool)> {
    let depth = crate::scheduler::configured_dispatch_depth();
    crate::scheduler::set_dispatch_depth(1);
    let measured = warm_runs(sampler, context).await;
    crate::scheduler::set_dispatch_depth(depth);
    let (cover, frame_us, turnaround_us, settled) = measured?;
    tracing::info!(
        cover,
        frame_us,
        turnaround_us,
        frames_in_flight = depth,
        settled,
        "the host cover, measured at load: a guest turnaround over one frame's device time"
    );
    Ok((cover, frame_us, turnaround_us, settled))
}

/// The cover two successive differences of the warm runs agree on, the
/// last two of `covers`: at most one apart, the larger. A ratio near a
/// whole number measures 3, 4, 3, 4 and settles at 4; too small a cover
/// idles the device between frames (at one frame of cover 378 of 525 seals
/// waited on an idle device, at three 17), too large costs only window. A
/// lone busy turnaround (35 beside 1) agrees with neither neighbour.
fn settled_cover(covers: &[usize]) -> Option<usize> {
    match covers {
        [.., a, b] if a.abs_diff(*b) <= 1 => Some(*a.max(b)),
        _ => None,
    }
}

/// The cover where no two successive differences agreed before the
/// engines' context: the lower median of those measured. Which of them kept
/// the ring fed the warm runs do not show (they run at one frame in
/// flight), so neither a lone high one nor a lone low one decides.
fn unsettled_cover(covers: &[usize]) -> usize {
    let mut sorted = covers.to_vec();
    sorted.sort_unstable();
    sorted
        .get(sorted.len().saturating_sub(1) / 2)
        .copied()
        .unwrap_or(1)
}

/// [`measure_host_cover`]'s runs, at the dispatch depth it set.
async fn warm_runs(sampler: &program::Program, context: usize) -> Result<(usize, f64, f64, bool)> {
    program::load(sampler).await?;
    let frame = crate::scheduler::configured_frame_size().max(1);
    let mut tokens = frame;
    let mut covers: Vec<usize> = Vec::new();
    // the previous round's growth: fires, device us, turnarounds, turnaround us
    let mut prev: Option<(u64, u64, u64, u64)> = None;
    loop {
        let before = crate::scheduler::get_stats().await;
        // A prompt of token ids: no tokenizer, no template.
        let input = serde_json::json!({
            "tokens": [1, 2, 3, 4, 5, 6, 7, 8],
            "max_tokens": tokens,
            "temperature": 0.8,
            "top_p": 0.9,
        });
        warm_run(sampler, input).await?;
        let after = crate::scheduler::get_stats().await;
        let fires = after.total_batches.saturating_sub(before.total_batches);
        let device_us = after
            .cumulative_batch_latency_us
            .saturating_sub(before.cumulative_batch_latency_us);
        let turns = after
            .fire
            .quorum
            .turnaround_n
            .saturating_sub(before.fire.quorum.turnaround_n);
        let turn_us = after
            .fire
            .quorum
            .turnaround_sum_us
            .saturating_sub(before.fire.quorum.turnaround_sum_us);
        let grown = (fires, device_us, turns, turn_us);
        let next = tokens.saturating_mul(2);
        let past_context = context > 0 && next >= context;
        if let Some((f0, d0, n0, t0)) = prev {
            let (df, dd, dn, dt) = (
                fires.saturating_sub(f0),
                device_us.saturating_sub(d0),
                turns.saturating_sub(n0),
                turn_us.saturating_sub(t0),
            );
            // too short a difference to hold a frame and a turnaround: the
            // next round, twice as long, measures
            if df == 0 || dn == 0 || dd == 0 {
                if past_context {
                    anyhow::bail!(
                        "warm runs up to the engines' context of {context} timed no decode \
                         frame's turnaround ({df} fires, {dn} turnarounds more)"
                    );
                }
                prev = Some(grown);
                tokens = next;
                continue;
            }
            let frame_us = dd as f64 / df as f64;
            let turnaround_us = dt as f64 / dn as f64;
            let cover = (turnaround_us / frame_us).ceil() as usize;
            tracing::info!(
                tokens,
                frame_us,
                turnaround_us,
                cover,
                "a warm run of the `warm` inferlet, measuring the host cover"
            );
            covers.push(cover);
            if let Some(settled) = settled_cover(&covers) {
                break Ok((settled, frame_us, turnaround_us, true));
            }
            if past_context {
                let cover = unsettled_cover(&covers);
                tracing::info!(
                    ?covers,
                    cover,
                    "no two successive warm runs agreed on the host cover before the \
                     engines' context: the lower median of what they gave, kept nowhere"
                );
                break Ok((cover, frame_us, turnaround_us, false));
            }
        } else if past_context {
            anyhow::bail!("the engines' context of {context} holds no second warm run");
        }
        prev = Some(grown);
        tokens = next;
    }
}

/// What each built-in's name runs for the system (the operator's install of
/// that name, else the built-in), compiled and linked.
async fn prepare_builtins(names: Vec<&'static str>) -> Result<()> {
    for name in names {
        let reference = program::ProgramRef::parse(name)?;
        let built = program::resolve(None, &reference).await?;
        program::load(&built)
            .await
            .with_context(|| format!("the built-in program {name}"))?;
    }
    Ok(())
}

fn verify_config(config: &Config) -> Result<()> {
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(dir) = &config.inferlets_dir {
        fs::create_dir_all(dir)
            .with_context(|| format!("Could not create inferlets dir: {:?}", dir))?;
    }

    let model = &config.model;
    ensure!(
        model.metadata.tokenizer.is_some()
            || model::states_tokenizers(&model.model_id, &model.tokenizer_path)
            || model::tokenizers::may_hold(&model.tokenizer_path)
            || model::deployment_allows_absent_tokenizer(&model.model_id, &model.tokenizer_path),
        "Model {:?} has no tokenizer: {}",
        model.name,
        model::tokenizers::wanted(&model.tokenizer_path)
    );
    for (i, dev) in model.engines.iter().enumerate() {
        ensure!(
            dev.limits.max_forward_tokens > 0,
            "Model {:?} engine {i}: max_forward_tokens must be > 0",
            model.name
        );
        ensure!(
            dev.limits.max_forward_requests > 0,
            "Model {:?} engine {i}: max_forward_requests must be > 0",
            model.name
        );
        ensure!(
            dev.limits.max_page_refs > 0,
            "Model {:?} engine {i}: max_page_refs must be > 0",
            model.name
        );
    }
    Ok(())
}

#[cfg(not(any(
    target_arch = "wasm32",
    all(target_vendor = "apple", not(target_os = "macos"))
)))]
const CORE_RESOURCES_PER_COMPONENT: u32 = 16;

/// The tables one component's core instances may define, in the pool. Every
/// component measured defines 2: the 41 inferlets of `examples/`, the
/// built-ins (`compat-*`, `prefill`), the policies and the 0.6.0 Python and
/// JavaScript language runtimes. Twice that. A pooled instance commits its
/// tables whole on Windows, so this and [`TABLE_ELEMENTS`] are what an
/// instance commits.
pub(crate) const TABLES_PER_COMPONENT: u32 = 4;

/// The elements one pooled table holds: wasmtime's default, the limit every
/// table had before it was stated (160 KiB a table). A declared minimum must
/// fit (the largest measured is the 0.6.0 JavaScript runtime's 7847; a Rust
/// inferlet's at most 245, a policy's 21), but a table with no declared
/// maximum (the Python runtime's, minimum 6014) grows at run time to this
/// limit, and a growth past it fails where no load-time check sees it; so
/// the limit is kept where it was, and the commit is cut by the table count.
pub(crate) const TABLE_ELEMENTS: usize = 20_000;

/// A component the sandbox refused, with the pool limit it passed where the
/// refusal was the pooling allocator's: wasmtime names the numbers, not the
/// limits that set them.
pub(crate) fn sandbox_refusal(error: &impl std::fmt::Display) -> String {
    let said = format!("{error:#}");
    if said.contains("pooling allocator") {
        format!(
            "{said} (the inferlet sandbox holds a component to {TABLES_PER_COMPONENT} tables, \
             TABLES_PER_COMPONENT, of {TABLE_ELEMENTS} elements each, TABLE_ELEMENTS)"
        )
    } else {
        said
    }
}

/// Has the load to come ask `drivers` what passes they make of its model
/// ([`crate::inferlet::passes`]), on the engine the bootstrap after it then
/// runs on.
pub fn ask_drivers(
    drivers: Vec<crate::inferlet::passes::Asked>,
    runtime: &RuntimeConfig,
) -> Result<()> {
    crate::inferlet::passes::ask_at_load(drivers, init_wasmtime(runtime)?);
    Ok(())
}

#[cfg(target_arch = "wasm32")]
fn init_wasmtime(_runtime: &RuntimeConfig) -> Result<wasmtime::Engine> {
    Ok(browser_wasm_engine())
}

/// The engine inferlets run on in a browser tab. A component precompiled for
/// it (`program::precompile_component`) loads only into an engine built the
/// same way, so precompiling goes through here too.
#[cfg(target_arch = "wasm32")]
pub fn browser_wasm_engine() -> wasmtime::Engine {
    let mut wasm_config = wasmtime::Config::default();
    wasmtime_web::configure(&mut wasm_config).expect("configure wasmtime for the browser");
    wasm_config.wasm_component_model_async(true);
    wasmtime::Engine::new(&wasm_config).unwrap()
}

#[cfg(not(target_arch = "wasm32"))]
fn init_wasmtime(runtime: &RuntimeConfig) -> Result<wasmtime::Engine> {
    let mut wasm_config = wasmtime::Config::default();
    configure_execution(&mut wasm_config, runtime)?;

    if let Some(dir) = &runtime.compile_cache_dir {
        let mut cache_config = wasmtime::CacheConfig::new();
        cache_config.with_directory(dir);
        match wasmtime::Cache::new(cache_config) {
            Ok(cache) => {
                wasm_config.cache(Some(cache));
            }
            Err(error) => tracing::warn!(
                "compile cache at {} unavailable, every component compiles on this boot: {error:#}",
                dir.display()
            ),
        }
    }

    wasmtime::Engine::new(&wasm_config)
        .map_err(|error| anyhow::anyhow!("the inferlet sandbox's wasmtime engine: {error:#}"))
}

/// Where an app may not JIT, inferlets run as the policies do
/// ([`policy::runtime::interpret_where_no_jit`]).
#[cfg(all(target_vendor = "apple", not(target_os = "macos")))]
fn configure_execution(wasm_config: &mut wasmtime::Config, _runtime: &RuntimeConfig) -> Result<()> {
    policy::runtime::interpret_where_no_jit(wasm_config).map_err(|error| anyhow::anyhow!(error))
}

/// The pooling allocator, its instance count held to what this process's
/// address space fits (`sandbox_pool`).
#[cfg(not(any(
    target_arch = "wasm32",
    all(target_vendor = "apple", not(target_os = "macos"))
)))]
fn configure_execution(wasm_config: &mut wasmtime::Config, runtime: &RuntimeConfig) -> Result<()> {
    use crate::sandbox_pool;

    let mut pooling_config = wasmtime::PoolingAllocationConfig::default();
    pooling_config.max_core_instances_per_component(CORE_RESOURCES_PER_COMPONENT);
    pooling_config.max_tables_per_component(TABLES_PER_COMPONENT);
    pooling_config.table_elements(TABLE_ELEMENTS);
    pooling_config.max_memory_size(runtime.wasm_max_memory_mb.saturating_mul(1024 * 1024));
    pooling_config
        .linear_memory_keep_resident(runtime.wasm_warm_memory_mb.saturating_mul(1024 * 1024));
    pooling_config.max_unused_warm_slots(runtime.wasm_warm_slots);

    // What an instance reserves, read off an engine of this configuration
    // that allocates on demand (it reserves nothing): its memory
    // reservation, guard and stack, as wasmtime resolves them.
    let probe = wasmtime::Engine::new(wasm_config)
        .map_err(|error| anyhow::anyhow!("the inferlet sandbox's wasmtime engine: {error:#}"))?;
    let layout = sandbox_pool::PoolLayout {
        page_bytes: sandbox_pool::page_bytes(),
        memory_reservation: probe.get_memory_reservation(),
        max_memory: pooling_config.get_max_memory_size() as u64,
        memory_guard: probe.get_memory_guard_size(),
        guard_before: probe.get_guard_before_linear_memory(),
        stack_bytes: probe.get_async_stack_size() as u64,
        tables_per_instance: u64::from(TABLES_PER_COMPONENT),
        table_elements: pooling_config.get_table_elements() as u64,
        table_element_bytes: std::mem::size_of::<usize>() as u64,
        // wasmtime lays its table pool accessible whole, which Windows
        // commits (`MEM_COMMIT`); elsewhere it is only mapped.
        tables_committed: cfg!(windows),
    };
    drop(probe);
    let cost = layout.cost();
    let space = sandbox_pool::read_address_space();
    let has = space.as_ref().ok().map_or_else(
        || "an address space not read".to_string(),
        |space| {
            format!(
                "{}, {} and {}",
                space.bytes_shown(),
                space.maps_shown(),
                space.commit_shown()
            )
        },
    );
    let instances = sandbox_pool::size_pool(runtime.wasm_max_instances, space, &cost)?;
    tracing::info!(
        "sandbox pool: {instances} instances{}, {} of address space ({} and {} memory maps each); \
         this process has {has}",
        if runtime.wasm_max_instances.is_some() {
            " as configured"
        } else {
            " (what this process's address space fits)"
        },
        sandbox_pool::show(cost.bytes(u64::from(instances))),
        sandbox_pool::show(cost.instance_bytes),
        cost.instance_maps,
    );

    pooling_config.total_component_instances(instances);
    pooling_config.total_memories(instances);
    pooling_config.total_stacks(instances);
    pooling_config.total_core_instances(instances.saturating_mul(CORE_RESOURCES_PER_COMPONENT));
    pooling_config.total_tables(instances.saturating_mul(TABLES_PER_COMPONENT));

    wasm_config.allocation_strategy(wasmtime::InstanceAllocationStrategy::Pooling(
        pooling_config,
    ));
    Ok(())
}

#[cfg(target_arch = "wasm32")]
fn init_tracing(
    _log_dir: Option<&Path>,
    _verbose: bool,
    _telemetry_config: &TelemetryConfig,
) -> Result<()> {
    Ok(())
}

/// Crates whose own debug output buries the runtime's, held down under a
/// level that would let it through: naga's WGSL frontend writes ~880k lines
/// at `debug` while a load builds its pipelines, and tarpc writes seven per
/// gateway heartbeat. A filter that names either target keeps its own say,
/// and one whose base level is already as quiet gets nothing added: a quiet
/// target is never made louder than the operator's level.
#[cfg(not(target_arch = "wasm32"))]
const QUIET: [(&str, tracing_subscriber::filter::LevelFilter); 2] = [
    ("naga", tracing_subscriber::filter::LevelFilter::WARN),
    ("tarpc", tracing_subscriber::filter::LevelFilter::INFO),
];

/// The tracing filter for `level`: `RUST_LOG` when it is set, as it says;
/// otherwise `level` with [`QUIET`]'s targets held down.
#[cfg(not(target_arch = "wasm32"))]
#[must_use]
pub fn log_filter(level: &str) -> tracing_subscriber::EnvFilter {
    tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new(quieted(level)))
}

/// `filter` with a directive for each [`QUIET`] target it names nowhere and
/// whose quiet level is below the filter's base level. The base level is
/// the last directive with no target (`off` where there is none, as an
/// `EnvFilter` reads it); a directive's target is what precedes its `[`
/// span or its `=`.
#[cfg(not(target_arch = "wasm32"))]
fn quieted(filter: &str) -> String {
    use tracing_subscriber::filter::LevelFilter;

    let directives: Vec<&str> = filter
        .split(',')
        .map(str::trim)
        .filter(|d| !d.is_empty())
        .collect();
    let target_of = |directive: &str| -> Option<String> {
        let head = directive.split(['[', '=']).next().unwrap_or("");
        let names_a_target = directive.contains('=') || directive.contains('[');
        (names_a_target || head.parse::<LevelFilter>().is_err()).then(|| head.trim().to_owned())
    };
    let base = directives
        .iter()
        .rev()
        .filter(|d| target_of(d).is_none())
        .find_map(|d| d.parse::<LevelFilter>().ok())
        .unwrap_or(LevelFilter::OFF);
    let named = |target: &str| {
        directives.iter().filter_map(|d| target_of(d)).any(|t| {
            t == target
                || t.starts_with(&format!("{target}::"))
                || target.starts_with(&format!("{t}::"))
        })
    };
    QUIET
        .iter()
        .filter(|(target, at)| *at < base && !named(target))
        .fold(filter.to_owned(), |filter, (target, at)| {
            format!("{filter},{target}={}", at.to_string().to_lowercase())
        })
}

#[cfg(not(target_arch = "wasm32"))]
fn init_tracing(
    log_dir: Option<&Path>,
    verbose: bool,
    telemetry_config: &TelemetryConfig,
) -> Result<()> {
    use tracing_subscriber::fmt;

    let filter = log_filter(if verbose { "debug" } else { "info" });

    let file_layer = if let Some(dir) = log_dir {
        fs::create_dir_all(dir)
            .with_context(|| format!("Failed to create log directory: {dir:?}"))?;

        let file_appender = tracing_appender::rolling::daily(dir, "pie.log");
        let (non_blocking, guard) = tracing_appender::non_blocking(file_appender);
        std::mem::forget(guard);

        Some(fmt::layer().with_writer(non_blocking).with_ansi(false))
    } else {
        None
    };
    let otel_layer = if telemetry_config.enabled {
        telemetry::init_otel_layer(&telemetry_config.endpoint, &telemetry_config.service_name)
    } else {
        None
    };

    let stdout_layer = if log_dir.is_none() {
        Some(fmt::layer())
    } else {
        None
    };

    tracing_subscriber::registry()
        .with(filter)
        .with(file_layer)
        .with(otel_layer)
        .with(stdout_layer)
        .init();

    Ok(())
}

/// The tiers below the device suspended kv goes to, as a load stated them.
fn below_device(host: bool, disk: bool) -> &'static str {
    match (host, disk) {
        (true, true) => "the host, then the disk",
        (true, false) => "the host (no disk tier)",
        (false, true) => "the disk (no host tier)",
        (false, false) => "nowhere: no tier below the device",
    }
}

#[cfg(test)]
mod tests {

    /// A model whose pictures read their own rows ahead, on an engine whose
    /// attention does not: the load says its pictures are not served, and
    /// why. On an engine that reads them, or for a model whose pictures do
    /// not read so, it says nothing.
    #[test]
    fn a_load_says_its_pictures_are_not_served_where_the_engine_reads_none_ahead() {
        let ahead = poem_ir::Facts {
            picture_ceilings: true,
            ..poem_ir::Facts::default()
        };
        let said = super::pictures_unserved(&ahead, false)
            .unwrap_or_else(|| panic!("a load whose engine reads no picture ahead says so"));
        assert!(said.starts_with("pictures are not served: "), "{said}");
        assert!(said.contains("`attn.paged`'s `ceiling`"), "{said}");
        assert_eq!(super::pictures_unserved(&ahead, true), None);
        assert_eq!(
            super::pictures_unserved(&poem_ir::Facts::default(), false),
            None
        );
    }

    /// A speech model's first reading hears audio: its default lanes read
    /// out no `logits`, though its decode reading does; an encoder's
    /// masked-LM head reads them out over no kv cache; a speech model's are
    /// of codes, more than its table of tokens has rows. No warm decode times
    /// the cover of any.
    #[test]
    fn the_cover_is_timed_only_where_the_default_lanes_decode() {
        use poem_ir::trace::{LaneClass, LaneClasses, OutputDecl};
        use poem_ir::value::{Dtype, InputAxis};
        let class = |word: u64, reads_kv: bool, outputs: &[&str]| LaneClass {
            words: vec![word],
            reads_kv,
            reads_state: false,
            recordless: false,
            pageless: false,
            frames: None,
            embeds: false,
            wide: false,
            voxel_rows: None,
            positions: None,
            positions_less: None,
            tokens: Some(8),
            most: None,
            whole: false,
            reads_out_whole: false,
            reaches: Vec::new(),
            fire_rows: None,
            outputs: outputs
                .iter()
                .map(|name| OutputDecl {
                    name: (*name).to_string(),
                    axis: InputAxis::Row,
                    width: 8,
                    dtype: Dtype::F32,
                    layers: 1,
                    readout: true,
                    tail: 0,
                    planes: Vec::new(),
                })
                .collect(),
            patch: None,
        };
        let facts = poem_ir::Facts::default();
        let hears = LaneClasses {
            mask: 1,
            classes: vec![class(0, true, &["hidden"]), class(1, true, &["logits"])],
        };
        assert!(!super::decodes_at_defaults(&facts, &hears));
        let masked_lm = LaneClasses {
            mask: 1,
            classes: vec![class(0, false, &["logits"])],
        };
        assert!(!super::decodes_at_defaults(&facts, &masked_lm));
        let decodes = LaneClasses {
            mask: 1,
            classes: vec![class(0, true, &["logits"]), class(1, true, &["hidden"])],
        };
        assert!(super::decodes_at_defaults(&facts, &decodes));
        let mut codes = decodes;
        codes.classes[0].tokens = Some(7);
        assert!(!super::decodes_at_defaults(&facts, &codes));
    }

    /// The covers the warm runs' differences gave on boots of ours, in
    /// order: each settles where two successive ones agree, never at a lone
    /// busy turnaround's. The first five took 35, 54, 24, 19 and 4 as the
    /// largest any gave; 35 and 54 opened channels past a 64-cell ring.
    #[test]
    fn two_successive_differences_settle_the_cover_not_the_largest() {
        use super::{settled_cover, unsettled_cover};
        let settles =
            |covers: &[usize]| (1..=covers.len()).find_map(|n| settled_cover(&covers[..n]));
        assert_eq!(settles(&[35, 0, 1, 1]), Some(1));
        assert_eq!(settles(&[54, 0, 1, 1]), Some(1));
        assert_eq!(settles(&[0, 24, 0, 1, 1]), Some(1));
        assert_eq!(settles(&[1, 19, 0, 1, 1]), Some(1));
        assert_eq!(settles(&[0, 4, 1, 2, 0, 1, 1]), Some(2));
        // a ratio near a whole number: the larger of two one apart
        assert_eq!(settles(&[3, 4, 3, 4]), Some(4));
        assert_eq!(settles(&[0, 1]), Some(1));
        assert_eq!(settles(&[35, 1, 9]), None);
        assert_eq!(unsettled_cover(&[35, 1, 9]), 9);
        assert_eq!(unsettled_cover(&[35, 1]), 1);
    }

    /// A kept cover past a 64-cell ring at two frames in flight of two rows
    /// (29 at most) is measured anew; one within it serves; an engine
    /// stating no bound holds any.
    #[test]
    fn a_kept_cover_past_the_ring_is_measured_anew() {
        crate::scheduler::set_ring_cells(Some(64));
        assert!(!super::fits_the_ring(35));
        assert!(super::fits_the_ring(29));
        crate::scheduler::set_ring_cells(None);
        assert!(super::fits_the_ring(35));
    }

    /// A cover kept before covers had to settle is found by no boot.
    #[test]
    fn a_cover_of_the_last_version_is_found_by_no_boot() {
        use super::{COVER_KEY_VERSION, CoverCache, cover_key, stored_cover};
        let dir = std::env::temp_dir().join(format!("pie-cover-version-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cache = CoverCache {
            dir: dir.clone(),
            engines: "engine|a device".to_string(),
            deployment: "m".to_string(),
            committed: Vec::new(),
            sampler_builtin: None,
        };
        let hash = crate::inferlet::program::ProgramHash::of(b"sampler");
        let (key, path) = cover_key(&cache, &hash, 64);
        assert!(key.starts_with(&format!("{COVER_KEY_VERSION}|engine|a device|m|")));
        let old = key
            .trim_start_matches(&format!("{COVER_KEY_VERSION}|"))
            .to_string();
        std::fs::create_dir_all(path.parent().expect("a parent")).expect("the cover dir");
        let held =
            serde_json::json!({"key": old, "cover": 35, "frame_us": 1.0, "turnaround_us": 2.0});
        std::fs::write(&path, held.to_string()).expect("the cover writes");
        assert_eq!(stored_cover(&cache, &key, &path), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn under_measure_false_a_stored_cover_serves_else_the_estimate_and_nothing_measures() {
        use super::{CoverCache, CoverChoice, cover_choice, cover_key, stored_cover};
        let dir = std::env::temp_dir().join(format!("pie-cover-order-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let hash = crate::inferlet::program::ProgramHash::of(b"sampler");
        let mut cache = CoverCache {
            dir: dir.clone(),
            engines: "Wgsl|wgpu BrowserWebGpu".to_string(),
            deployment: "m".to_string(),
            committed: Vec::new(),
            sampler_builtin: None,
        };
        let (key, path) = cover_key(&cache, &hash, 64);
        // No store: skipped takes the estimate, measuring does not.
        assert_eq!(stored_cover(&cache, &key, &path), None);
        assert!(matches!(
            cover_choice(true, true, None),
            CoverChoice::Estimate(_)
        ));
        assert!(matches!(
            cover_choice(true, false, None),
            CoverChoice::Estimate(_)
        ));
        assert_eq!(cover_choice(false, true, None), CoverChoice::Measure);
        assert_eq!(cover_choice(false, false, None), CoverChoice::Measure);
        // A committed cover under another fingerprint is no match.
        let other = format!(
            r#"[{{"key":"{}","cover":3,"frame_us":1.0,"turnaround_us":1.0}}]"#,
            key.replace("BrowserWebGpu", "Native")
        );
        cache.committed = vec![Box::leak(other.into_boxed_str())];
        assert_eq!(stored_cover(&cache, &key, &path), None);
        // The home's file under this key serves, skipped or not.
        std::fs::create_dir_all(path.parent().expect("a parent")).expect("the cover dir");
        let held =
            serde_json::json!({"key": key, "cover": 5, "frame_us": 1.0, "turnaround_us": 2.0});
        std::fs::write(&path, held.to_string()).expect("the cover writes");
        let stored = stored_cover(&cache, &key, &path);
        assert_eq!(stored, Some(5));
        assert_eq!(cover_choice(true, true, stored), CoverChoice::Stored(5));
        assert_eq!(cover_choice(false, true, stored), CoverChoice::Stored(5));
        // A committed cover under this key serves where the home holds none.
        std::fs::remove_file(&path).expect("the cover removes");
        let mine = format!(r#"[{{"key":"{key}","cover":7,"frame_us":1.0,"turnaround_us":1.0}}]"#);
        cache.committed.push(Box::leak(mine.into_boxed_str()));
        assert_eq!(stored_cover(&cache, &key, &path), Some(7));
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod sandbox_refusal_tests {
    /// A refusal of the pooling allocator keeps wasmtime's whole chain (the
    /// numbers) and names the limits that set them; any other error is its
    /// chain alone.
    #[test]
    fn a_pool_refusal_names_the_limit_it_passed() {
        let refused = anyhow::anyhow!(
            "table index 0 has a minimum element size of 40000 which exceeds the limit of 20000"
        )
        .context("module table does not fit in pooling allocator requirements");
        assert_eq!(
            super::sandbox_refusal(&refused),
            "module table does not fit in pooling allocator requirements: table index 0 has a \
             minimum element size of 40000 which exceeds the limit of 20000 (the inferlet sandbox \
             holds a component to 4 tables, TABLES_PER_COMPONENT, of 20000 elements each, \
             TABLE_ELEMENTS)"
        );
        let other = anyhow::anyhow!("magic header not detected").context("failed to parse");
        assert_eq!(
            super::sandbox_refusal(&other),
            "failed to parse: magic header not detected"
        );
    }
}
