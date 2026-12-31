use std::path::Path;

use anyhow::{Context, Result, anyhow};
use serde::Serialize;

use crate::backend::flavor::Flavor;
use crate::backend::{EngineCapabilities, EngineOptions, GroupEngine, ModelEngines};
use crate::config;
use crate::translate;
use crate::weights;

pub(crate) struct LoadedModelEngines {
    pub(crate) model: String,
    pub(crate) caps: EngineCapabilities,
    pub(crate) kv_handle: Option<engine::KvHandle>,
    pub(crate) engines: ModelEngines,
    pub(crate) metadata: runtime::model::ModelMetadata,
    #[cfg(feature = "net")]
    pub(crate) ep_watch_guard: Option<crate::rendezvous::EpWatchGuard>,
}

/// The wafer's token loops answer each lane as far as its guest has posted,
/// so a cerebras engine serves at the runtime's most `frame_size` (4)
/// and, unstated, the engine's `frame_dispatch_depth`
/// (127 with a posted loop): below them fewer lanes ride each loop (the
/// 8B ring's 12 streams took turns, 6 a launch, at frame_size 2). Advice only;
/// the configuration stands.
fn advise_cerebras_frames(runtime: &config::RuntimeConfig) {
    let (size, depth) = (
        u32::from(engine::runahead::Runahead::STEPS_MAX),
        u32::from(engine::runahead::Runahead::MAX_FRAMES),
    );
    if runtime.frame_size < size || runtime.frame_dispatch_depth.is_some_and(|d| d < depth) {
        tracing::warn!(
            frame_size = runtime.frame_size,
            frame_dispatch_depth = runtime.dispatch_depth(0),
            "cerebras serves at [runtime] frame_size = {size}, frame_dispatch_depth unstated \
             (the engine's) or at least {depth}: below them fewer lanes ride each wafer loop"
        );
    }
}

/// The model's engines, the allocator's freed pages held while their
/// weights land and returned once they have: a backend that states its
/// landing's end ([`engine::memory::return_freed_heap`]) returns them
/// there, and every load returns them here, landed or failed.
pub(crate) fn load_model_engines(
    user_cfg: &config::Config,
    opened: Option<crate::backend::DriverBox>,
    #[cfg(feature = "net")] mesh: Option<crate::rendezvous::RendezvousMesh>,
) -> Result<LoadedModelEngines> {
    #[cfg(feature = "net")]
    engine::memory::on_return_freed_heap(crate::return_freed_heap);
    // A Mac holds none from the first: what its landing's threads free stays
    // committed past the landing's end, in the memory the model has.
    #[cfg(all(feature = "net", target_vendor = "apple"))]
    crate::hold_no_freed_heap();
    let loaded = load_engines(
        user_cfg,
        opened,
        #[cfg(feature = "net")]
        mesh,
    );
    engine::memory::return_freed_heap();
    loaded
}

fn load_engines(
    user_cfg: &config::Config,
    mut opened: Option<crate::backend::DriverBox>,
    #[cfg(feature = "net")] mesh: Option<crate::rendezvous::RendezvousMesh>,
) -> Result<LoadedModelEngines> {
    let m = &user_cfg.model;
    let e = &user_cfg.engine;
    let flavor = crate::backend::flavor::resolve(e.kind, &m.name)?;
    if e.kind == config::EngineKind::Cerebras {
        advise_cerebras_frames(&user_cfg.runtime);
    }

    let world_size = e.device.len();
    let tp_degree = if e.tensor_parallel_size == 0 {
        world_size.max(1)
    } else {
        e.tensor_parallel_size as usize
    };
    let pp_degree = e.pipeline_parallel_size.max(1) as usize;

    #[cfg(feature = "net")]
    let is_cpu = flavor == Flavor::Cpu;
    #[cfg(not(feature = "net"))]
    let is_cpu = false;

    #[cfg(feature = "net")]
    let (mut prepared_mesh, ep_watch_guard) = crate::backend::PreparedMesh::from_rendezvous(
        mesh,
        user_cfg,
        flavor.as_str(),
        pp_degree,
        tp_degree,
    )?;

    #[cfg(feature = "net")]
    let has_synthesized_mesh = prepared_mesh.has_synthesized_mesh();
    #[cfg(not(feature = "net"))]
    let has_synthesized_mesh = false;

    let topology = if is_cpu || has_synthesized_mesh {
        vec![vec![0]]
    } else {
        crate::backend::calculate_topology(world_size, tp_degree)
            .with_context(|| format!("model {:?} topology", m.name))?
    };

    #[allow(unreachable_patterns)]
    if tp_degree > 1 {
        match flavor {
            #[cfg(feature = "net")]
            Flavor::Cpu => {}
            #[cfg(feature = "net")]
            _ if has_synthesized_mesh => {}
            _ => anyhow::bail!(
                "model {:?}: tensor_parallel_size={tp_degree} requires a multi-process \
                     pull-rendezvous mesh (`pie-worker --tp {tp_degree} --rendezvous <bind_addr>` \
                     with `pie-worker --join <leader_addr>`, or `--engine cpu`)",
                m.name,
            ),
        }
    }
    #[allow(unreachable_patterns)]
    if pp_degree > 1 {
        match flavor {
            #[cfg(feature = "net")]
            Flavor::Cpu => {}
            #[cfg(feature = "net")]
            _ if has_synthesized_mesh => {}
            _ => anyhow::bail!(
                "model {:?}: pipeline_parallel_size={pp_degree} requires a multi-process \
                     pull-rendezvous mesh (`pie-worker --pp {pp_degree} --rendezvous <bind_addr>` \
                     with `pie-worker --join <leader_addr>`, or `--engine cpu`)",
                m.name,
            ),
        }
    }
    #[cfg(feature = "net")]
    if prepared_mesh.ep_wire.ep_size > 1 && !is_cpu && prepared_mesh.ep_wire.wire_channel.is_none()
    {
        anyhow::bail!(
            "model {:?}: expert_parallel_size={} requires a pull-rendezvous mesh \
                 (`pie-worker --ep {} --rendezvous <bind_addr>` with `pie-worker --join <leader_addr>`)",
            m.name,
            prepared_mesh.ep_wire.ep_size,
            prepared_mesh.ep_wire.ep_size,
        );
    }

    let mut embedded_base_opts = crate::backend::build_options(e, flavor)?;
    apply_embedded_verbose(&mut embedded_base_opts, user_cfg.server.verbose);
    // Checked whatever the build: a kv dtype this build does not know is
    // refused here, before anything loads.
    let base_overrides = m.overrides()?;
    #[cfg(not(feature = "net"))]
    drop(base_overrides);
    let backend = if is_cpu { "cuda" } else { flavor.as_str() };
    let resolved_model = weights::resolve(&m.weights, Some(&m.stated()?))
        .with_context(|| format!("resolving the model for {:?}", m.name))?;
    let (arch, _) = m.arch(resolved_model.path())?;
    served_program(
        m,
        &user_cfg.adapters,
        user_cfg.engine.max_context,
        &arch,
        resolved_model.path(),
        platform_of(backend),
        unread_stored(backend, is_cpu),
    )?;
    let lifted = resolved_model
        .metadata()
        .with_context(|| format!("reading the model metadata for {:?}", m.name))?;
    let snapshot_dir = resolved_model.path().to_path_buf();

    #[cfg(feature = "net")]
    let model_overrides = {
        let mut ov = base_overrides;
        if prepared_mesh.ep_wire.ep_size > 1 {
            ov.ep = Some(prepared_mesh.ep_wire.ep_size);
            ov.rank = Some(prepared_mesh.ep_wire.ep_rank);
            if e.expert_replicas > 0 {
                ov.expert_replicas = Some(e.expert_replicas);
            }
        }
        ov
    };

    let cache_dir = user_cfg.effective_cache_dir();
    let profiles_path = user_cfg.effective_profiles_path();
    let shard_snapshot_dir = user_cfg
        .runtime
        .snapshot_dir
        .as_deref()
        .map(shard::local_snapshot_dir);
    let mut group_engines: Vec<GroupEngine> = Vec::with_capacity(topology.len());
    let frames_in_flight = u8::try_from(user_cfg.runtime.dispatch_depth(0)).unwrap_or(u8::MAX);
    for (group_idx, group) in topology.iter().enumerate() {
        let mut residency = user_cfg.engine.memory.residency();
        residency.kv_seats = user_cfg
            .runtime
            .max_concurrent_processes
            .and_then(|n| u32::try_from(n).ok());
        residency.kv_export = user_cfg.offload.transfer == crate::config::OffloadTransfer::Nixl;

        #[cfg(feature = "net")]
        #[allow(irrefutable_let_patterns)]
        if let EngineOptions::Cpu(opts) = &embedded_base_opts {
            let ctx = crate::backend::ShardGroupContext {
                snapshot_dir: &snapshot_dir,
                cache_dir: &cache_dir,
                profiles_path: &profiles_path,
                shard_snapshot_dir: shard_snapshot_dir.as_deref(),
                group_id: group_idx,
                auth_token_file: e.auth_token_file.as_deref(),
                frames_in_flight,
                residency,
                max_context: e.max_context,
                max_patches: e.max_patches,
                measure: e.measure,
                overrides: &model_overrides,
            };
            group_engines.push(
                crate::backend::create_cpu_shard_group(
                    opts,
                    pp_degree,
                    tp_degree,
                    ctx,
                    &mut prepared_mesh,
                )
                .map_err(|why| naming_patches(why, e.max_patches))?,
            );
            continue;
        }
        #[cfg(feature = "net")]
        if prepared_mesh.has_distributed_gpu_mesh() {
            let ctx = crate::backend::ShardGroupContext {
                snapshot_dir: &snapshot_dir,
                cache_dir: &cache_dir,
                profiles_path: &profiles_path,
                shard_snapshot_dir: shard_snapshot_dir.as_deref(),
                group_id: group_idx,
                auth_token_file: e.auth_token_file.as_deref(),
                frames_in_flight,
                residency,
                max_context: e.max_context,
                max_patches: e.max_patches,
                measure: e.measure,
                overrides: &model_overrides,
            };
            group_engines.push(
                crate::backend::create_gpu_shard_group(
                    &embedded_base_opts,
                    ctx,
                    &mut prepared_mesh,
                )
                .map_err(|why| naming_patches(why, e.max_patches))?,
            );
            continue;
        }
        group_engines.push(
            create_engine_group(
                user_cfg,
                residency,
                group_idx,
                group,
                flavor,
                &embedded_base_opts,
                &snapshot_dir,
                &cache_dir,
                &profiles_path,
                shard_snapshot_dir.as_deref(),
                tp_degree,
                frames_in_flight,
                opened.take(),
            )
            .map_err(|why| naming_patches(why, e.max_patches))?,
        );
    }
    let engine_groups = ModelEngines {
        groups: group_engines,
    };
    let metadata = lifted;

    let caps = engine_groups
        .groups
        .first()
        .map(|group| group.caps.clone())
        .context("no engine capabilities available for control-plane registration")?;
    let kv_handle = None;
    Ok(LoadedModelEngines {
        metadata,
        model: user_cfg.model.name.clone(),
        caps,
        kv_handle,
        engines: engine_groups,
        #[cfg(feature = "net")]
        ep_watch_guard,
    })
}

/// What a boot runs the model on.
pub enum Engine {
    /// The one `[engine]` names, opened here.
    Configured,
    /// One the host opened itself, such as the browser's WebGPU device.
    Opened(crate::backend::DriverBox),
    /// None: the runtime serves programs that never run a forward pass.
    None,
}

/// What booted.
#[derive(Debug, Clone, Serialize)]
pub struct Summary {
    pub model: String,
    pub deployment: String,
    pub trace: String,
    pub weight_bytes: u64,
    pub kv_pages: u32,
    pub kv_page_size: u32,
    pub max_lanes: u32,
    pub max_tokens: u32,
}

/// A booted runtime; dropping it leaves the runtime running. The runtime
/// boots once per process.
pub struct Embedded {
    pub(crate) runtime: runtime::bootstrap::BootstrapHandle,
    #[cfg(feature = "net")]
    pub(crate) ep_watch_guard: Option<crate::rendezvous::EpWatchGuard>,
    pub summary: Summary,
}

impl Embedded {
    /// Loads the model onto `engine`, blocking: the weights land here and the
    /// runtime is not up yet; [`Loaded::start`] boots it with `builtins`.
    pub fn load(
        config: &config::Config,
        engine: Engine,
        builtins: Vec<runtime::bootstrap::BuiltinProgram>,
    ) -> Result<Loaded> {
        load(
            config,
            engine,
            builtins,
            #[cfg(feature = "net")]
            None,
        )
    }

    #[cfg(feature = "net")]
    pub fn load_with_mesh(
        config: &config::Config,
        engine: Engine,
        builtins: Vec<runtime::bootstrap::BuiltinProgram>,
        mesh: Option<crate::rendezvous::RendezvousMesh>,
    ) -> Result<Loaded> {
        load(config, engine, builtins, mesh)
    }

    pub async fn shutdown(self) -> Result<()> {
        #[cfg(feature = "net")]
        if let Some(guard) = &self.ep_watch_guard {
            guard.mark_clean_shutdown();
        }
        self.runtime.shutdown().await
    }
}

/// A model on its engine, the runtime not yet booted over it.
pub struct Loaded {
    #[cfg_attr(
        not(feature = "net"),
        allow(
            dead_code,
            reason = "only the networked worker names its model to peers"
        )
    )]
    pub(crate) model: String,
    /// The kv the engine exported, for peers to read in place.
    #[cfg_attr(
        not(feature = "net"),
        allow(dead_code, reason = "only the networked worker offers its kv to peers")
    )]
    pub(crate) kv_handle: Option<engine::KvHandle>,
    #[cfg(feature = "net")]
    pub(crate) ep_watch_guard: Option<crate::rendezvous::EpWatchGuard>,
    summary: Summary,
    config: runtime::bootstrap::Config,
}

impl Loaded {
    pub fn summary(&self) -> &Summary {
        &self.summary
    }

    pub async fn start(self) -> Result<Embedded> {
        let runtime = runtime::bootstrap::bootstrap(self.config)
            .await
            .context("the runtime does not start")?;
        Ok(Embedded {
            runtime,
            #[cfg(feature = "net")]
            ep_watch_guard: self.ep_watch_guard,
            summary: self.summary,
        })
    }
}

fn load(
    user_cfg: &config::Config,
    engine: Engine,
    builtins: Vec<runtime::bootstrap::BuiltinProgram>,
    #[cfg(feature = "net")] mesh: Option<crate::rendezvous::RendezvousMesh>,
) -> Result<Loaded> {
    // A route's driver or a policy that is not there is refused before any
    // weight is read or kernel timed.
    let routes = translate::configured_routes(user_cfg)?;
    let policy = translate::configured_policy(user_cfg)?;
    // Before any engine loads: what the sandbox pool leaves the rest of
    // the process to grow by (what an engine maps does not grow after its
    // load).
    runtime::bootstrap::note_maps_before_engines();
    runtime::catalog::set_overlay_dir(user_cfg.runtime.models_dir.as_deref())
        .map_err(|e| anyhow!("{}", e.0))?;
    tracing::info!("{}", runtime::catalog::programs_source());
    poem_compiler::kernels::set_kernel_overlay_dir(user_cfg.engine.kernels_dir.clone());
    let opened = match engine {
        Engine::None => return load_without_engine(user_cfg, builtins, routes, policy),
        Engine::Configured => None,
        Engine::Opened(engine) => Some(engine),
    };
    translate::ask_drivers(user_cfg, &routes)?;
    let LoadedModelEngines {
        model,
        caps,
        kv_handle,
        engines,
        metadata,
        #[cfg(feature = "net")]
        ep_watch_guard,
    } = load_model_engines(
        user_cfg,
        opened,
        #[cfg(feature = "net")]
        mesh,
    )?;
    let group = &engines.groups[0];
    let summary = Summary {
        model: artifact_name(&group.snapshot_dir),
        deployment: group.deployment.clone(),
        trace: group.facts.trace_name.clone(),
        weight_bytes: group.facts.weight_bytes,
        kv_pages: u32::try_from(caps.chunks.kv_device_pages()).unwrap_or(u32::MAX),
        kv_page_size: caps.chunks.page_tokens(),
        max_lanes: caps.limits.max_lanes,
        max_tokens: caps.limits.max_tokens,
    };
    let config = translate::build(user_cfg, builtins, engines, metadata, routes, policy)
        .context("translating to bootstrap::Config")?;
    Ok(Loaded {
        model,
        kv_handle,
        #[cfg(feature = "net")]
        ep_watch_guard,
        summary,
        config,
    })
}

/// The runtime with no engine: the deployment is the one `[model] arch`
/// serves the artifact as.
fn load_without_engine(
    user_cfg: &config::Config,
    builtins: Vec<runtime::bootstrap::BuiltinProgram>,
    routes: Vec<runtime::inferlet::routes::Routed>,
    policy: Option<translate::Policy>,
) -> Result<Loaded> {
    let m = &user_cfg.model;
    let resolved = weights::resolve(&m.weights, Some(&m.stated()?))
        .with_context(|| format!("resolving the model for {:?}", m.name))?;
    let (arch, _) = m.arch(resolved.path())?;
    let artifact = resolved.path().to_path_buf();
    let metadata = resolved
        .metadata()
        .with_context(|| format!("reading the model metadata for {:?}", m.name))?;
    // Laid out for the platform `[engine] type` names, as a boot with that
    // engine lays it out, though no forward pass reads its planes.
    let kind = user_cfg.engine.kind;
    let backend = if kind == config::EngineKind::Cpu {
        "cuda"
    } else {
        kind.as_str()
    };
    let deployment = served_program(
        m,
        &user_cfg.adapters,
        user_cfg.engine.max_context,
        &arch,
        &artifact,
        platform_of(backend),
        unread_stored(backend, kind == config::EngineKind::Cpu),
    )?;
    let config = translate::build_without_engine(
        user_cfg,
        builtins,
        &artifact,
        &deployment,
        metadata,
        routes,
        policy,
    )
    .context("translating to bootstrap::Config")?;
    Ok(Loaded {
        model: m.name.clone(),
        kv_handle: None,
        #[cfg(feature = "net")]
        ep_watch_guard: None,
        summary: Summary {
            model: artifact_name(&artifact),
            deployment: deployment.clone(),
            trace: deployment,
            weight_bytes: 0,
            kv_pages: 0,
            kv_page_size: translate::ENGINELESS_PAGE_SIZE,
            max_lanes: 0,
            max_tokens: 0,
        },
        config,
    })
}

/// Serves the architecture `arch` names under its arguments over the
/// artifact at `checkpoint` (its planes lowered for `platform`, the boot's
/// backend): its deployment's name.
fn served_program(
    m: &config::ModelConfig,
    adapters: &[config::AdapterConfig],
    max_context: Option<u32>,
    arch: &runtime::arch::Arch,
    checkpoint: &Path,
    platform: Option<poem_ir::Platform>,
    unread: &[poem_ir::Unread],
) -> Result<String> {
    runtime::catalog::clear_program();
    let served = runtime::catalog::serve_program(arch, checkpoint, platform, unread)
        .map_err(|why| anyhow!("model {:?}: {why}", m.name))?;
    let platform = platform.unwrap_or(poem_ir::Platform::Cuda);
    let served = served_within(served, max_context, platform)?;
    let served = served_adapters(served, adapters, platform)?;
    tracing::info!(
        model = m.name,
        arch = arch.file,
        entry = served.origin_name(),
        deployment = served.name,
        parts = ?served.deploy.parts,
        drafter = ?served.deploy.drafter,
        weights = ?served.deploy.weights,
        "the architecture serves the artifact as stored"
    );
    Ok(served.name)
}

/// `served` where the configuration serves no sequence past `max_context`.
fn served_within(
    served: runtime::catalog::Deployment,
    max_context: Option<u32>,
    platform: poem_ir::Platform,
) -> Result<runtime::catalog::Deployment> {
    let Some(context) = max_context else {
        return Ok(served);
    };
    let within = (served.within(context, platform)).map_err(|why| anyhow!("{why}"))?;
    if let Some(original) = within.served.knobs.context {
        tracing::info!(
            max_context = context,
            original,
            "the rope turns by its short factors: no sequence passes the original context"
        );
        runtime::catalog::serve(within.clone());
    }
    Ok(within)
}

/// `served` with the adapters the configuration states beside it.
fn served_adapters(
    served: runtime::catalog::Deployment,
    adapters: &[config::AdapterConfig],
    platform: poem_ir::Platform,
) -> Result<runtime::catalog::Deployment> {
    if adapters.is_empty() {
        runtime::adapters::clear();
        return Ok(served);
    }
    let methods = (adapters.iter())
        .map(|adapter| match &adapter.method {
            Some(file) => runtime::adapters::method(file),
            None => Ok(None),
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(|why| anyhow!("[[adapters]] {why}"))?;
    let stated = || adapters.iter().zip(&methods);
    let folders: Vec<runtime::adapters::Asked<'_>> = stated()
        .filter_map(|(adapter, method)| {
            let (name, path) = adapter.served()?;
            Some(runtime::adapters::Asked {
                name,
                path,
                method: method.as_ref(),
                rank: adapter.rank,
            })
        })
        .collect();
    let places: Vec<_> = stated()
        .filter_map(|(adapter, method)| Some((adapter.place()?, method.as_ref())))
        .flat_map(|((ends, rank), method)| ends.iter().map(move |end| (end.as_str(), rank, method)))
        .collect();
    let adapting = runtime::adapters::serve(&served, &folders, &places, platform)
        .map_err(|why| anyhow!("[[adapters]] {why}"))?;
    runtime::catalog::serve(adapting.clone());
    for asked in folders {
        let method = asked.method.map_or("lora.poem", |method| method.name());
        tracing::info!(adapter = asked.name, path = %asked.path.display(), method, "an adapter is served");
    }
    Ok(adapting)
}

/// The stored formats the engine `backend` has no kernel for, though the
/// platform it lowers for reads them as stored: a PTQ1_0 ternary bank on the
/// CPU engine (served on CUDA's platform), and what the CUDA engine says of
/// this build ([`backend_cuda::UNREAD_STORED`]). Such a weight is held
/// widened.
#[cfg_attr(not(feature = "backend-cuda"), allow(unused_variables))]
fn unread_stored(backend: &str, cpu: bool) -> &'static [poem_ir::Unread] {
    if cpu {
        return &[poem_ir::Unread {
            dtype: poem_ir::Dtype::Ptq1_0,
            step: None,
            dense: false,
        }];
    }
    #[cfg(feature = "backend-cuda")]
    if backend == "cuda" {
        return backend_cuda::UNREAD_STORED;
    }
    &[]
}

/// The platform whose planes the backend `backend` reads.
fn platform_of(backend: &str) -> Option<poem_ir::Platform> {
    [
        poem_ir::Platform::Cuda,
        poem_ir::Platform::Metal,
        poem_ir::Platform::Wgpu,
        poem_ir::Platform::Vulkan,
        poem_ir::Platform::Xla,
        poem_ir::Platform::Cerebras,
    ]
    .into_iter()
    .find(|p| p.backend() == backend)
}

fn artifact_name(path: &Path) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default()
}

#[allow(
    clippy::too_many_arguments,
    reason = "independent inputs to one engine launch; a struct here \
              would be a parameter list with a name"
)]
#[cfg_attr(
    not(feature = "backend-cuda"),
    allow(
        unused_variables,
        unreachable_code,
        reason = "with no `engine-*` feature `EngineOptions` is uninhabited, so \
                  every path that takes one diverges"
    )
)]
fn create_engine_group(
    cfg: &config::Config,
    residency: engine::Residency,
    group_idx: usize,
    group: &[usize],
    flavor: Flavor,
    base_opts: &EngineOptions,
    snapshot_dir: &Path,
    cache_dir: &Path,
    profiles_path: &Path,
    shard_snapshot_dir: Option<&Path>,
    tp_degree: usize,
    frames_in_flight: u8,
    opened: Option<crate::backend::DriverBox>,
) -> Result<GroupEngine> {
    let m = &cfg.model;
    let _ = (flavor, tp_degree);

    let first_engine_idx = group.first().copied().ok_or_else(|| {
        anyhow!(
            "model {:?}: group {group_idx} is empty; topology calculation produced no ranks",
            m.name,
        )
    })?;
    let device = group_engine(&cfg.engine, group_idx, first_engine_idx)?;
    let opts = embedded_opts_for_device(base_opts, device);

    crate::backend::create_engine_backend(
        &opts,
        snapshot_dir,
        cache_dir,
        profiles_path,
        shard_snapshot_dir,
        group_idx,
        frames_in_flight,
        residency,
        cfg.engine.max_context,
        cfg.engine.max_patches,
        cfg.engine.measure,
        &runtime::engine::load::Overrides {
            retraction: cfg.runtime.retraction,
            ..m.overrides()?
        },
        opened,
    )
    .with_context(|| format!("creating engine for model {:?} group {group_idx}", m.name,))
}

/// A load's refusal, naming the `[engine] max_patches` it stated: every fire
/// is laid for that many, which an engine's own words count as its span.
fn naming_patches(why: anyhow::Error, max_patches: Option<u32>) -> anyhow::Error {
    match max_patches {
        Some(patches) => why.context(format!(
            "with [engine] max_patches = {patches} (every fire has room for that many: a lower \
             one takes less memory)"
        )),
        None => why,
    }
}

fn embedded_opts_for_device(base_opts: &EngineOptions, device: String) -> EngineOptions {
    #[cfg(not(feature = "backend-cuda"))]
    let _ = &device;

    #[allow(unreachable_patterns)]
    match base_opts {
        #[cfg(feature = "backend-cuda")]
        EngineOptions::Cuda(opts) => {
            let mut opts = opts.clone();
            opts.device = device;
            EngineOptions::Cuda(opts)
        }
        other => other.clone(),
    }
}

fn apply_embedded_verbose(options: &mut EngineOptions, verbose: bool) {
    #[cfg(feature = "backend-cuda")]
    #[allow(
        irrefutable_let_patterns,
        reason = "`EngineOptions` has one variant in a CUDA-only build"
    )]
    if let EngineOptions::Cuda(opts) = options {
        opts.verbose = verbose;
    }

    #[cfg(not(feature = "backend-cuda"))]
    let _ = (options, verbose);
}

fn group_engine(e: &config::EngineConfig, group_idx: usize, engine_idx: usize) -> Result<String> {
    e.device.get(engine_idx).cloned().ok_or_else(|| {
        anyhow!(
            "[engine] group {group_idx} references device index {} but only {} devices configured",
            engine_idx,
            e.device.len(),
        )
    })
}

#[cfg(test)]
mod a_ternary_bank_is_held_widened_where_the_engine_has_no_kernel_for_it {
    use super::unread_stored;
    use poem_ir::Dtype;

    /// The CPU engine, though served on CUDA's platform, holds a PTQ1_0
    /// bank widened; the CUDA engine as its build says, other engines not.
    #[test]
    fn a_ternary_bank_is_held_widened_where_the_engine_has_no_kernel_for_it() {
        let ternary = |unread: &poem_ir::Unread| unread.holds(Dtype::Ptq1_0, &[2, 256]);
        assert!(unread_stored("cuda", true).iter().any(ternary));
        assert!(unread_stored("metal", false).is_empty());
        #[cfg(feature = "backend-cuda")]
        assert_eq!(unread_stored("cuda", false), backend_cuda::UNREAD_STORED);
    }
}
