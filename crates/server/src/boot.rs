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
/// so a cerebras engine serves at the runtime's most `frame_size` (4: `pie
/// config init` writes it) and, unstated, the engine's `frame_dispatch_depth`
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

pub(crate) fn load_model_engines(
    user_cfg: &config::Config,
    mut opened: Option<crate::backend::DriverBox>,
    #[cfg(feature = "net")] mesh: Option<crate::rendezvous::RendezvousMesh>,
) -> Result<LoadedModelEngines> {
    #[cfg(feature = "net")]
    engine::memory::on_return_freed_heap(crate::return_freed_heap);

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
    let base_overrides = m.overrides()?;
    let resolved_model = weights::resolve(
        &m.source,
        weights::Want {
            backend: Some(if is_cpu { "cuda" } else { flavor.as_str() }),
            overrides: Some(&base_overrides),
        },
    )
    .with_context(|| format!("resolving the model for {:?}", m.name))?;
    let backend = if is_cpu { "cuda" } else { flavor.as_str() };
    let platform = [
        poem_ir::Platform::Cuda,
        poem_ir::Platform::Metal,
        poem_ir::Platform::Wgpu,
        poem_ir::Platform::Vulkan,
        poem_ir::Platform::Xla,
        poem_ir::Platform::Cerebras,
    ]
    .into_iter()
    .find(|p| p.backend() == backend);
    served_program(m, resolved_model.path(), &base_overrides, platform)?;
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
        .as_ref()
        .map(|d| d.join("shards"));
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
                measure: e.measure,
                overrides: &model_overrides,
            };
            group_engines.push(crate::backend::create_cpu_shard_group(
                opts,
                pp_degree,
                tp_degree,
                ctx,
                &mut prepared_mesh,
            )?);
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
                measure: e.measure,
                overrides: &model_overrides,
            };
            group_engines.push(crate::backend::create_gpu_shard_group(
                &embedded_base_opts,
                ctx,
                &mut prepared_mesh,
            )?);
            continue;
        }
        group_engines.push(create_engine_group(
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
        )?);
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
            .map_err(|e| anyhow!("runtime::bootstrap::bootstrap: {e}"))?;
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
    // A driver that is not there is refused before any weight is read.
    let driver = translate::configured_driver(&user_cfg.model)?;
    // Before any engine loads: what the sandbox pool leaves the rest of
    // the process to grow by (what an engine maps does not grow after its
    // load).
    runtime::bootstrap::note_maps_before_engines();
    runtime::catalog::set_overlay_dir(user_cfg.runtime.models_dir.as_deref())
        .map_err(|e| anyhow!("{}", e.0))?;
    poem_compiler::kernels::set_kernel_overlay_dir(user_cfg.engine.kernels_dir.clone());
    let opened = match engine {
        Engine::None => return load_without_engine(user_cfg, builtins, driver),
        Engine::Configured => None,
        Engine::Opened(engine) => Some(engine),
    };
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
    let config = translate::build(user_cfg, builtins, engines, metadata, driver)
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

/// The runtime with no engine: the deployment is the artifact's serving stamp's.
fn load_without_engine(
    user_cfg: &config::Config,
    builtins: Vec<runtime::bootstrap::BuiltinProgram>,
    driver: Option<runtime::inferlet::driver::Driver>,
) -> Result<Loaded> {
    let m = &user_cfg.model;
    let want = weights::Want {
        backend: None,
        overrides: Some(&m.overrides()?),
    };
    let resolved = weights::resolve(&m.source, want)
        .with_context(|| format!("resolving the model for {:?}", m.name))?;
    let artifact = resolved.path().to_path_buf();
    let metadata = resolved
        .metadata()
        .with_context(|| format!("reading the model metadata for {:?}", m.name))?;
    let deployment = match served_program(m, &artifact, &m.overrides()?, None)? {
        Some(name) => name,
        None => checkpoint::file::serve::stamp_of(&artifact)?
            .map(|stamp| stamp.deployment)
            .ok_or_else(|| anyhow!("{} carries no serving stamp", artifact.display()))?,
    };
    let config = translate::build_without_engine(
        user_cfg,
        builtins,
        &artifact,
        &deployment,
        metadata,
        driver,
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

/// Serves a program over the checkpoint at `checkpoint` (an artifact's
/// planes lowered for `platform`, the boot's backend): the one `[model] spec`
/// names, else the one an artifact's stamp names or a checkpoint is read by.
/// Its deployment's name. None where a package serves: by the artifact's
/// stamp, or because no entry reads the checkpoint.
fn served_program(
    m: &config::ModelConfig,
    checkpoint: &Path,
    overrides: &runtime::engine::load::Overrides,
    platform: Option<poem_ir::Platform>,
) -> Result<Option<String>> {
    runtime::catalog::clear_program();
    let said = |why: &dyn std::fmt::Display| anyhow!("model {:?}: {why}", m.name);
    let (spec, picked) = match &m.spec {
        Some(spec) => (spec.clone(), "named by `[model] spec`"),
        None => match unnamed_entry(checkpoint, platform).map_err(|why| said(&why))? {
            Unnamed::Entry(entry, picked) => {
                m.refuse_unserved_keys(&entry)?;
                (entry, picked)
            }
            Unnamed::Package(picked) => {
                tracing::info!(
                    model = m.name,
                    "an older package serves the checkpoint: {picked}"
                );
                return Ok(None);
            }
        },
    };
    let served = runtime::catalog::serve_program(&spec, checkpoint, overrides.kv, platform)
        .map_err(|why| said(&why))?;
    // With none configured, the entry's driver is refused as early.
    if m.driver.is_none()
        && let Some(served) = served.program()
    {
        translate::stated_driver(&served.program).map_err(|why| said(&format_args!("{why:#}")))?;
    }
    tracing::info!(
        model = m.name,
        entry = served.origin_name(),
        deployment = served.name,
        parts = ?served.deploy.parts,
        drafter = ?served.deploy.drafter,
        weights = ?served.deploy.weights,
        "a model entry serves the checkpoint as stored, {picked}"
    );
    Ok(Some(served.name))
}

/// What serves a checkpoint no `spec` names an entry for, and how it was
/// picked.
enum Unnamed {
    Entry(String, &'static str),
    Package(String),
}

/// What serves `checkpoint`, no `spec` naming an entry: the entry an
/// artifact's stamp names, or the one that reads a checkpoint
/// ([`runtime::catalog::identify_entry`]), else a package.
fn unnamed_entry(checkpoint: &Path, platform: Option<poem_ir::Platform>) -> Result<Unnamed> {
    use runtime::catalog::Unidentified;
    use runtime::engine::load;
    runtime::catalog::require().map_err(|why| anyhow!("{why}"))?;
    if let Some(stamp) = checkpoint::file::serve::stamp_of(checkpoint)? {
        // An entry pie ships. Another's (a path's) is the config's
        // to name: the load says so.
        let entry = stamp
            .package
            .strip_suffix(".poem")
            .filter(|stem| runtime::catalog::entries().iter().any(|held| held == stem));
        return Ok(match entry {
            Some(entry) => Unnamed::Entry(entry.to_string(), "named by the artifact's stamp"),
            None => Unnamed::Package(format!(
                "`{}` as `{}`, named by the artifact's stamp",
                stamp.package, stamp.deployment
            )),
        });
    }
    let Some(platform) = platform else {
        return Ok(Unnamed::Package("no backend to read it for".to_string()));
    };
    let source = load::open_source(checkpoint)?;
    let metadata = load::checkpoint_metadata(checkpoint)?;
    match runtime::catalog::identify_entry(checkpoint, &source, &metadata, platform) {
        Ok(served) => Ok(Unnamed::Entry(served.name, "identified by its weights")),
        Err(several @ Unidentified::Several { .. }) => Err(anyhow!(
            "{checkpoint:?}: {}\nor state it in a config, as `[model] spec`",
            several.naming_each(|entry| format!("pie-server {entry} {checkpoint:?}"))
        )),
        Err(none) => Ok(Unnamed::Package(format!("the first that fits, as {none}"))),
    }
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
        cfg.engine.measure,
        &m.overrides()?,
        opened,
    )
    .with_context(|| format!("creating engine for model {:?} group {group_idx}", m.name,))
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
