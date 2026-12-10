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
    home: &Path,
    mut opened: Option<crate::backend::DriverBox>,
) -> Result<LoadedModelEngines> {
    #[cfg(feature = "net")]
    engine::memory::on_return_freed_heap(crate::return_freed_heap);
    let (engine_groups, metadata) = {
        let m = &user_cfg.model;
        let e = &user_cfg.engine;
        let flavor = crate::backend::flavor::resolve(e.kind, &m.name)?;
        if e.kind == config::EngineKind::Cerebras {
            advise_cerebras_frames(&user_cfg.runtime);
        }

        let cluster_topo = match &e.topology_file {
            Some(path) => Some(crate::topology::ClusterTopology::load(path)?),
            None => None,
        };
        let effective_pp_shards: Vec<String> = if !e.pp_shards.is_empty() {
            e.pp_shards.clone()
        } else if let Some(topo) = &cluster_topo
            && topo.staged()
        {
            topo.pp_shards()
        } else {
            Vec::new()
        };
        let effective_tp_shards: Vec<String> = if !e.tp_shards.is_empty() {
            e.tp_shards.clone()
        } else if let Some(topo) = &cluster_topo
            && !topo.staged()
            && topo.stages.len() == 1
            && topo.stages[0].members.len() > 1
        {
            topo.stages[0]
                .members
                .iter()
                .map(|m| topo.nodes[m].shard.clone())
                .collect()
        } else {
            Vec::new()
        };

        let world_size = e.device.len();
        let tp_degree = if !effective_tp_shards.is_empty() {
            effective_tp_shards.len()
        } else if e.tensor_parallel_size == 0 {
            world_size
        } else {
            e.tensor_parallel_size as usize
        };
        let pp_degree = if !effective_pp_shards.is_empty() {
            effective_pp_shards.len()
        } else {
            e.effective_pp_degree()
        };
        let tp_per_stage = if !effective_pp_shards.is_empty() && e.pp_shards.is_empty() {
            crate::config::parse_pp_stage_shards(&effective_pp_shards)?
                .iter()
                .map(|g| u32::try_from(g.len()).context("stage TP fits u32"))
                .collect::<Result<Vec<_>>>()?
        } else {
            e.effective_tp_per_stage(tp_degree as u32)?
        };
        let stage_cut = if !e.pp_cuts.is_empty() || !e.pp_weights.is_empty() {
            e.pp_stage_cut()?
        } else if let Some(topo) = &cluster_topo {
            topo.stage_cut()?
        } else {
            e.pp_stage_cut()?
        };
        let max_stage_tp = tp_per_stage.iter().copied().max().unwrap_or(1) as usize;
        #[cfg(feature = "net")]
        let is_cpu = flavor == Flavor::Cpu;
        #[cfg(not(feature = "net"))]
        let is_cpu = false;
        let topology =
            if is_cpu || !effective_tp_shards.is_empty() || !effective_pp_shards.is_empty() {
                vec![vec![0]]
            } else {
                crate::backend::calculate_topology(world_size, tp_degree)
                    .with_context(|| format!("model {:?} topology", m.name))?
            };

        #[allow(unreachable_patterns)]
        if tp_degree > 1 || max_stage_tp > 1 {
            match flavor {
                #[cfg(feature = "net")]
                Flavor::Cpu => {}
                #[cfg(feature = "net")]
                _ if !effective_tp_shards.is_empty() || !effective_pp_shards.is_empty() => {}
                _ => anyhow::bail!(
                    "model {:?}: tensor_parallel_size={max_stage_tp} uses the distributed \
                     ShardGroup path (pass `--tp-shards`, `+`-grouped `--pp-shards`, `--topology`, \
                     or `--engine cpu`)",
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
                _ if !effective_pp_shards.is_empty() => {}
                _ => anyhow::bail!(
                    "model {:?}: pipeline_parallel_size={pp_degree} requires `--pp-shards` or \
                     `--topology` for GPU backends (or `--engine cpu`)",
                    m.name,
                ),
            }
        }
        #[cfg(not(feature = "net"))]
        let _ = (&tp_per_stage, &stage_cut, &cluster_topo);

        let mut embedded_base_opts = crate::backend::build_options(e, flavor)?;
        apply_embedded_verbose(&mut embedded_base_opts, user_cfg.server.verbose);
        let resolved_model = weights::resolve(
            &m.source,
            weights::Want {
                backend: Some(if is_cpu { "cuda" } else { flavor.as_str() }),
                overrides: Some(&m.overrides()?),
            },
            home,
        )
        .with_context(|| format!("resolving the model for {:?}", m.name))?;
        let lifted = resolved_model
            .metadata()
            .with_context(|| format!("reading the model metadata for {:?}", m.name))?;
        let snapshot_dir = resolved_model.path().to_path_buf();
        let mut group_engines: Vec<GroupEngine> = Vec::with_capacity(topology.len());
        for (group_idx, group) in topology.iter().enumerate() {
            // The default swap tiers hold every seat the runtime admits.
            let mut residency = user_cfg.engine.memory.residency();
            residency.kv_seats = user_cfg
                .runtime
                .max_concurrent_processes
                .and_then(|n| u32::try_from(n).ok());
            // Other workers read this one's kv in place where the
            // configuration asks for NIXL (a build without it refuses that).
            residency.kv_export = user_cfg.offload.transfer == crate::config::OffloadTransfer::Nixl;
            #[cfg(feature = "net")]
            #[allow(irrefutable_let_patterns)]
            if let EngineOptions::Cpu(opts) = &embedded_base_opts {
                group_engines.push(crate::backend::create_cpu_shard_group(
                    opts,
                    &snapshot_dir,
                    home,
                    pp_degree,
                    &tp_per_stage,
                    &stage_cut,
                    &effective_pp_shards,
                    e.auth_token_file.as_deref(),
                    u8::try_from(user_cfg.runtime.dispatch_depth(0)).unwrap_or(u8::MAX),
                    residency,
                    e.max_context,
                    &m.overrides()?,
                )?);
                continue;
            }
            #[cfg(feature = "net")]
            {
                let staged = cluster_topo
                    .as_ref()
                    .is_some_and(crate::topology::ClusterTopology::staged);
                if (pp_degree > 1 || staged) && !effective_pp_shards.is_empty() {
                    group_engines.push(crate::backend::create_gpu_pp_shard_group(
                        &embedded_base_opts,
                        &snapshot_dir,
                        home,
                        group_idx,
                        &effective_pp_shards,
                        &stage_cut,
                        e.pp_topology,
                        cluster_topo.as_ref(),
                        e.auth_token_file.as_deref(),
                        u8::try_from(user_cfg.runtime.dispatch_depth(0)).unwrap_or(u8::MAX),
                        residency,
                        e.max_context,
                        e.measure,
                        &m.overrides()?,
                    )?);
                    continue;
                }
            }
            #[cfg(feature = "net")]
            if tp_degree > 1 && !effective_tp_shards.is_empty() {
                group_engines.push(crate::backend::create_gpu_tp_shard_group(
                    &embedded_base_opts,
                    &snapshot_dir,
                    home,
                    group_idx,
                    &effective_tp_shards,
                    e.pp_topology,
                    cluster_topo.as_ref(),
                    e.auth_token_file.as_deref(),
                    u8::try_from(user_cfg.runtime.dispatch_depth(0)).unwrap_or(u8::MAX),
                    residency,
                    e.max_context,
                    e.measure,
                    &m.overrides()?,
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
                home,
                tp_degree,
                u8::try_from(user_cfg.runtime.dispatch_depth(0)).unwrap_or(u8::MAX),
                opened.take(),
            )?);
        }
        (
            ModelEngines {
                groups: group_engines,
            },
            lifted,
        )
    };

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
    pub summary: Summary,
}

impl Embedded {
    /// The model onto `engine`, blocking: the weights land here and the
    /// runtime is not up yet; [`Loaded::start`] boots it with `builtins`.
    /// `home` holds the runtime's files: installed inferlets, languages and
    /// caches, and the model store.
    pub fn load(
        config: &config::Config,
        home: &Path,
        engine: Engine,
        builtins: Vec<runtime::bootstrap::BuiltinProgram>,
    ) -> Result<Loaded> {
        load(config, home, engine, builtins)
    }

    pub async fn shutdown(self) -> Result<()> {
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
            summary: self.summary,
        })
    }
}

fn load(
    user_cfg: &config::Config,
    home: &Path,
    engine: Engine,
    builtins: Vec<runtime::bootstrap::BuiltinProgram>,
) -> Result<Loaded> {
    // Before any engine loads: what the sandbox pool leaves the rest of
    // the process to grow by (what an engine maps does not grow after its
    // load).
    runtime::bootstrap::note_maps_before_engines();
    runtime::catalog::install(&home.join("models"));
    let opened = match engine {
        Engine::None => return load_without_engine(user_cfg, home, builtins),
        Engine::Configured => None,
        Engine::Opened(engine) => Some(engine),
    };
    let LoadedModelEngines {
        model,
        caps,
        kv_handle,
        engines,
        metadata,
    } = load_model_engines(user_cfg, home, opened)?;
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
    let config = translate::build(user_cfg, home, builtins, engines, metadata)
        .context("translating to bootstrap::Config")?;
    Ok(Loaded {
        model,
        kv_handle,
        summary,
        config,
    })
}

/// The runtime with no engine: the deployment is the artifact's serving stamp's.
fn load_without_engine(
    user_cfg: &config::Config,
    home: &Path,
    builtins: Vec<runtime::bootstrap::BuiltinProgram>,
) -> Result<Loaded> {
    let m = &user_cfg.model;
    let want = weights::Want {
        backend: None,
        overrides: Some(&m.overrides()?),
    };
    let resolved = weights::resolve(&m.source, want, home)
        .with_context(|| format!("resolving the model for {:?}", m.name))?;
    let artifact = resolved.path().to_path_buf();
    let metadata = resolved
        .metadata()
        .with_context(|| format!("reading the model metadata for {:?}", m.name))?;
    let deployment = checkpoint::file::serve::stamp_of(&artifact)?
        .map(|stamp| stamp.deployment)
        .ok_or_else(|| anyhow!("{} carries no serving stamp", artifact.display()))?;
    let config =
        translate::build_without_engine(user_cfg, home, builtins, &artifact, &deployment, metadata)
            .context("translating to bootstrap::Config")?;
    Ok(Loaded {
        model: m.name.clone(),
        kv_handle: None,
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
    home: &Path,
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
        home,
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
