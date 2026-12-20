pub mod flavor;

use std::path::Path;
use std::path::PathBuf;

#[cfg(feature = "net")]
use anyhow::Context;
use anyhow::{Result, anyhow};

#[cfg(feature = "backend-cuda")]
use backend_cuda::comm::Transport;
#[cfg(feature = "backend-cuda")]
use backend_cuda::{DeviceBoot, Diagnostics, Knobs, QueueMasks, World, ordinal_of};

#[cfg(feature = "cuda")]
fn ensure_nvenc_registered() {
    runtime::inferlet::register_h264_encoder(media::nvenc::encode_h264);
}

use crate::backend::flavor::Flavor;
use crate::config;
#[cfg(feature = "cerebras")]
use crate::config::CerebrasEngineOptions;
#[cfg(feature = "net")]
use crate::config::CpuEngineOptions;
#[cfg(feature = "backend-cuda")]
use crate::config::CudaEngineOptions;
#[cfg(all(feature = "metal", target_vendor = "apple"))]
use crate::config::MetalEngineOptions;
#[cfg(feature = "vulkan")]
use crate::config::VulkanEngineOptions;
#[cfg(feature = "wgpu")]
use crate::config::WgpuEngineOptions;
#[cfg(feature = "xla")]
use crate::config::XlaEngineOptions;

#[derive(Clone)]
#[allow(clippy::large_enum_variant)]
pub enum EngineOptions {
    #[cfg(feature = "backend-cuda")]
    Cuda(CudaEngineOptions),
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    Metal(MetalEngineOptions),
    #[cfg(feature = "vulkan")]
    Vulkan(VulkanEngineOptions),
    #[cfg(feature = "wgpu")]
    Wgpu(WgpuEngineOptions),
    #[cfg(feature = "xla")]
    Xla(XlaEngineOptions),
    #[cfg(feature = "cerebras")]
    Cerebras(CerebrasEngineOptions),
    #[cfg(feature = "net")]
    Cpu(CpuEngineOptions),
}

pub use engine::Capabilities as EngineCapabilities;

/// Pre-shard hardware driver handle wrapped directly into [`shard::ShardCore`].
pub type DriverBox = Box<dyn engine::driver::DeviceDriver>;

/// The index in a device name (`vulkan:1`, `tpu:0`), for a shell that drives
/// one device; its family must be one of `families`.
#[cfg(any(feature = "vulkan", feature = "wgpu", feature = "xla"))]
fn device_index(devices: &[String], families: &[&str]) -> Result<u32> {
    let [device] = devices else {
        anyhow::bail!(
            "[engine] device: this engine drives one device, named as `{}:<n>`; got {devices:?}",
            families[0]
        );
    };
    let (family, index) = device.split_once(':').unwrap_or((device.as_str(), "0"));
    anyhow::ensure!(
        families.contains(&family),
        "[engine] device {device:?}: this engine's devices are named `{}:<n>`",
        families.join(":<n>`, `")
    );
    index
        .parse()
        .map_err(|_| anyhow!("[engine] device {device:?}: {index:?} is not a device number"))
}

/// The budgets a shell with no planner loads at: the fire ceiling its
/// engine states ([`engine::Engine::fire_ceiling`]) and the stated context
/// (a stated 0 is unstated; at least one page), which binds where the
/// engine's program is built for it.
#[cfg(any(
    feature = "vulkan",
    feature = "wgpu",
    feature = "xla",
    feature = "cerebras",
    all(feature = "metal", target_vendor = "apple")
))]
fn ceiling_budgets(
    engine: &dyn engine::driver::DeviceDriver,
    max_context: Option<u32>,
    declared: Option<u32>,
) -> Result<engine::Budgets> {
    let ceiling = engine.fire_ceiling().ok_or_else(|| {
        anyhow!(
            "[engine] the {} engine states no fire ceiling, and the worker has no planner to \
             derive one",
            engine.kind()
        )
    })?;
    Ok(budgets_of_ceiling(ceiling, max_context, declared))
}

/// [`ceiling_budgets`] over a stated ceiling: a local engine's, or the one a
/// remote shard's facts carry.
#[cfg_attr(not(feature = "net"), allow(dead_code))]
fn budgets_of_ceiling(
    ceiling: engine::load::FireCeiling,
    max_context: Option<u32>,
    declared: Option<u32>,
) -> engine::Budgets {
    use engine::load::{ContextFrom, ContextRule};
    let defaults = engine::Budgets::default();
    let page_size = ceiling.page_size.unwrap_or(defaults.page_size);
    let stated = max_context.filter(|&len| len > 0);
    // Unstated: the context the model declares, where the engine fits it to
    // the device; else the default length.
    let declared = declared.filter(|_| ceiling.context == ContextRule::Fits);
    let (context, context_from) = match (stated, declared) {
        (Some(len), _) => (len, ContextFrom::Stated),
        (None, Some(len)) => (len, ContextFrom::Declared),
        (None, None) => (defaults.max_context, ContextFrom::Default),
    };
    engine::Budgets {
        max_lanes: ceiling.lanes,
        max_tokens: ceiling.tokens,
        buckets: Vec::new(),
        max_adapters: 0,
        page_size,
        max_context: context.max(page_size),
        context_from,
        slots: 0,
        max_patches: None,
        max_images: None,
        max_voxels: None,
        max_clips: None,
    }
}

#[cfg(any(feature = "backend-cuda", test))]
use engine::load::{CUDA_FIRE_LANES, CUDA_PAGE_SIZE};

#[cfg(any(feature = "backend-cuda", test))]
fn cuda_budgets(max_context: Option<u32>, declared: Option<u32>) -> engine::Budgets {
    let page_size = CUDA_PAGE_SIZE;
    let stated = max_context.filter(|&len| len > 0);
    // Unstated: the context the model declares (the engine shortens it to
    // what the card holds), 4096 where it declares none.
    let context_from = match (stated, declared) {
        (Some(_), _) => engine::load::ContextFrom::Stated,
        (None, Some(_)) => engine::load::ContextFrom::Declared,
        (None, None) => engine::load::ContextFrom::Default,
    };
    let max_context = stated
        .or(declared)
        .unwrap_or_else(|| engine::Budgets::default().max_context)
        .max(page_size);
    engine::Budgets {
        max_lanes: CUDA_FIRE_LANES,
        // 0: the engine lays its rungs to the model's fire top on this card
        // and weighs its top rung among them.
        max_tokens: 0,
        buckets: Vec::new(),
        max_adapters: 0,
        page_size,
        max_context,
        context_from,
        // Unstated, 0: the engine seats a slot a lane (`max_lanes`).
        slots: 0,
        max_patches: None,
        max_images: None,
        max_voxels: None,
        max_clips: None,
    }
}

#[cfg(feature = "backend-cuda")]
fn device_boot(
    opts: &CudaEngineOptions,
    profiles_path: &Path,
    cache_dir: &Path,
    measure: bool,
) -> Result<DeviceBoot> {
    let mut knobs = Knobs {
        profiles: Some(profiles_path.to_path_buf()),
        measuring: engine::rates::Measuring::of(measure),
        ..Knobs::default()
    };
    if let Some(words) = opts.diagnostics.as_deref() {
        knobs.diagnostics = words
            .parse::<Diagnostics>()
            .map_err(|error| anyhow!("[engine] diagnostics: {error}"))?;
    }
    knobs.expert_rebalance_steps = opts.expert_rebalance_steps;
    knobs.expert_load_window = opts.expert_load_window;
    knobs.expert_rebalance_moves = opts.expert_rebalance_moves;
    knobs.expert_rebalance_gain = opts.expert_rebalance_gain;
    // The count CUDA read once, at its first call, from the environment the
    // binary started it with: the shell reads no environment of its own.
    knobs.work_queues = std::env::var("CUDA_DEVICE_MAX_CONNECTIONS")
        .ok()
        .and_then(|word| word.trim().parse::<u32>().ok());
    // ROCm's queue masks, as the process started HIP with them: a sampler's
    // blocks are laid over the units its queues run on.
    let var = |name: &str| std::env::var(name).ok();
    knobs.queue_masks = QueueMasks {
        visible_devices: var("HIP_VISIBLE_DEVICES").or_else(|| var("CUDA_VISIBLE_DEVICES")),
        hsa_cu_mask: var("HSA_CU_MASK"),
        global_cu_mask: var("ROC_GLOBAL_CU_MASK"),
    };
    if let Some(word) = opts.nccl_transport.as_deref() {
        knobs.nccl_transport = word
            .parse::<Transport>()
            .map_err(|error| anyhow!("[engine] nccl_transport: {error}"))?;
    }
    Ok(DeviceBoot {
        ordinal: ordinal_of(&opts.device),
        world: World::default(),
        comm: None,
        knobs,
        cache_dir: Some(cache_dir.to_path_buf()),
    })
}

#[cfg(feature = "backend-cuda")]
fn dump_device_boot(cache_dir: &Path, boot: &DeviceBoot, group_id: usize, rank: Option<usize>) {
    let dir = cache_dir.join("logs");
    let name = match rank {
        Some(rank) => format!("engine-boot-g{group_id}-r{rank}.txt"),
        None => format!("engine-boot-g{group_id}.txt"),
    };
    if let Err(error) = std::fs::create_dir_all(&dir)
        .and_then(|()| std::fs::write(dir.join(&name), format!("{boot:#?}\n")))
    {
        tracing::warn!(%error, name, "could not write the engine boot dump");
    }
}

/// The request a boot loads the model at `snapshot_dir` with.
fn load_request(
    snapshot_dir: &Path,
    cache_dir: &Path,
    budgets: engine::Budgets,
    residency: engine::Residency,
    platform: poem_ir::Platform,
    frames_in_flight: u8,
    overrides: &runtime::engine::load::Overrides,
) -> Result<engine::LoadRequest> {
    let _ = cache_dir;
    runtime::engine::load::request(
        overrides,
        snapshot_dir,
        platform,
        budgets,
        residency,
        -1,
        frames_in_flight,
    )
}

/// Like [`load_request`], returning the pre-TP/pre-tile canonical [`Trace`]
/// (`Split::Inferred` intact) for PP / heterogeneous-TP projection.
#[cfg(feature = "net")]
fn load_request_unlowered(
    snapshot_dir: &Path,
    cache_dir: &Path,
    budgets: engine::Budgets,
    residency: engine::Residency,
    platform: poem_ir::Platform,
    frames_in_flight: u8,
    overrides: &runtime::engine::load::Overrides,
) -> Result<engine::LoadRequest> {
    let _ = cache_dir;
    runtime::engine::load::request_unlowered(
        overrides,
        snapshot_dir,
        platform,
        budgets,
        residency,
        -1,
        frames_in_flight,
    )
}

#[allow(clippy::too_many_arguments)]
fn land(
    backend: &mut runtime::engine::EngineBox,
    snapshot_dir: &Path,
    cache_dir: &Path,
    budgets: engine::Budgets,
    residency: engine::Residency,
    platform: poem_ir::Platform,
    frames_in_flight: u8,
    overrides: &runtime::engine::load::Overrides,
) -> Result<(engine::Loaded, String, Option<PathBuf>)> {
    let mut request = load_request(
        snapshot_dir,
        cache_dir,
        budgets,
        residency,
        platform,
        frames_in_flight,
        overrides,
    )?;
    // A disk tier unless its budget is a stated 0, where the engine keeps
    // one; unstated, the engine derives its size within the free space of
    // this dir. Each rank of an expert-parallel group keeps its own
    // requests' kv.
    let ep_rank = overrides.ep.map(|_| overrides.rank.unwrap_or(0));
    let persistent = request.residency.disk_kv_persistent;
    default_disk_kv_dir(
        &mut request.residency,
        backend.disk_kv_tier(),
        ep_rank,
        || crate::disk::kv_dir(cache_dir, snapshot_dir, persistent),
    )?;
    let deployment = request.trace.name.clone();
    let disk_kv_dir = request.residency.disk_kv_dir.clone();
    let wide = request.trace.nodes.iter().any(|node| {
        matches!(
            node.op,
            poem_ir::Operation::Attn(poem_ir::Attn::Paged { causal: false, .. })
        )
    });
    let loaded = backend.load(request).map_err(anyhow::Error::from)?;
    if wide && !loaded.caps.bidirectional_attention {
        return Err(anyhow!(
            "{deployment} attends both ways (a prefill that is not causal), and this \
             engine's attention applies its own causal bound and cannot lift it"
        ));
    }
    Ok((loaded, deployment, disk_kv_dir))
}

/// States the disk tier's default directory where the config states none and
/// the engine keeps the tier: each rank of an expert-parallel group its own.
fn default_disk_kv_dir(
    residency: &mut engine::Residency,
    engine_keeps_tier: bool,
    ep_rank: Option<u32>,
    dir: impl FnOnce() -> Result<PathBuf>,
) -> Result<()> {
    if engine_keeps_tier && residency.disk_kv_budget != Some(0) && residency.disk_kv_dir.is_none() {
        let dir = dir()?;
        residency.disk_kv_dir = Some(match ep_rank {
            Some(rank) => dir.join(format!("rank{rank}")),
            None => dir,
        });
    }
    Ok(())
}

/// The context the model at `snapshot_dir` declares, stretched by the yarn
/// factor a deployment turns at past the config.
#[cfg_attr(
    not(any(feature = "backend-cuda", feature = "net")),
    allow(
        dead_code,
        reason = "with no engine and no remote stages nothing loads a model"
    )
)]
fn declared_context(
    snapshot_dir: &Path,
    overrides: &runtime::engine::load::Overrides,
) -> Option<u32> {
    let config = crate::weights::config_of(snapshot_dir).ok()?;
    let stretch = overrides
        .yarn
        .map(|factor| (f64::from(factor), overrides.yarn_original.map(f64::from)));
    crate::weights::declared_context(&config, stretch)
}

fn validate_snapshot_dir(snapshot_dir: &Path) -> Result<()> {
    if snapshot_dir.is_dir()
        || (crate::weights::is_file(snapshot_dir) && crate::weights::is_artifact_path(snapshot_dir))
    {
        return Ok(());
    }
    Err(anyhow!(
        "model {snapshot_dir:?} is neither a .zt artifact nor a snapshot directory; \
         `ztensor import` writes the former"
    ))
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
pub(crate) fn metal_boot_doc(
    diagnostics: Option<&str>,
    min_context: u32,
    profiles_path: &Path,
    cache_dir: &Path,
    measure: bool,
) -> String {
    let mut boot_doc = "[metal]\n".to_string();
    if let Some(words) = diagnostics {
        boot_doc.push_str(&format!(
            "diagnostics = {}\n",
            toml::Value::String(words.to_string())
        ));
    }
    boot_doc.push_str(&format!(
        "profiles = {}\ncache = {}\nmeasure = {measure}\nmin_context = {min_context}\n",
        toml::Value::String(profiles_path.display().to_string()),
        toml::Value::String(cache_dir.display().to_string()),
    ));
    boot_doc
}

#[cfg(feature = "vulkan")]
pub(crate) fn vulkan_boot_doc(
    device_index: u32,
    validation: bool,
    pipeline_cache: Option<&Path>,
    profiles_path: &Path,
    cache_dir: &Path,
    measure: bool,
) -> String {
    let cache = pipeline_cache
        .map(Path::to_path_buf)
        .unwrap_or_else(|| cache_dir.join("vulkan-pipelines.bin"));
    format!(
        "[vulkan]\ndevice_index = {device_index}\nvalidation = {validation}\npipeline_cache = {}\nprofiles = {}\nmeasure = {measure}\n",
        toml::Value::String(cache.display().to_string()),
        toml::Value::String(profiles_path.display().to_string()),
    )
}

#[cfg(feature = "wgpu")]
pub(crate) fn wgpu_boot_doc(
    adapter_index: u32,
    power_preference: &str,
    backends: Option<&str>,
    profiles_path: &Path,
    measure: bool,
) -> String {
    let mut boot_doc = format!(
        "[wgpu]\nadapter_index = {adapter_index}\npower_preference = {}\n",
        toml::Value::String(power_preference.to_string()),
    );
    if let Some(backends) = backends {
        boot_doc.push_str(&format!(
            "backends = {}\n",
            toml::Value::String(backends.to_string())
        ));
    }
    boot_doc.push_str(&format!(
        "profiles = {}\nmeasure = {measure}\n",
        toml::Value::String(profiles_path.display().to_string()),
    ));
    boot_doc
}

/// Opens a local non-CPU engine from [`EngineOptions`] and returns its
/// `(EngineBox, Budgets, Platform, kind)`.
#[cfg_attr(
    not(feature = "backend-cuda"),
    allow(
        unused_variables,
        unreachable_code,
        reason = "with no `engine-*` feature `EngineOptions` has no non-CPU variants"
    )
)]
#[allow(clippy::too_many_arguments)]
fn open_local_engine(
    options: &EngineOptions,
    snapshot_dir: &Path,
    profiles_path: &Path,
    cache_dir: &Path,
    group_id: usize,
    max_context: Option<u32>,
    measure: bool,
    overrides: &runtime::engine::load::Overrides,
    opened: Option<DriverBox>,
) -> Result<(DriverBox, engine::Budgets, poem_ir::Platform, &'static str)> {
    let _ = (
        group_id,
        &opened,
        snapshot_dir,
        profiles_path,
        cache_dir,
        max_context,
        measure,
        overrides,
    );
    match options {
        #[cfg(not(any(
            feature = "backend-cuda",
            feature = "vulkan",
            feature = "wgpu",
            feature = "xla",
            feature = "cerebras",
            feature = "net",
            all(feature = "metal", target_vendor = "apple")
        )))]
        _ => unreachable!("`EngineOptions` has no variants in this build"),
        #[cfg(feature = "backend-cuda")]
        EngineOptions::Cuda(opts) => {
            #[cfg(feature = "cuda")]
            ensure_nvenc_registered();
            let boot = device_boot(opts, profiles_path, cache_dir, measure)?;
            if opts.verbose {
                dump_device_boot(cache_dir, &boot, group_id, None);
            }
            let backend = backend_cuda::open(boot, runtime::engine::load::contract_for)
                .map(|engine| Box::new(engine) as DriverBox)
                .map_err(::anyhow::Error::msg)?;
            Ok((
                backend,
                cuda_budgets(max_context, declared_context(snapshot_dir, overrides)),
                poem_ir::Platform::Cuda,
                "cuda",
            ))
        }
        #[cfg(all(feature = "metal", target_vendor = "apple"))]
        EngineOptions::Metal(opts) => {
            if let Some(max) = max_context.filter(|&max| max > 0 && max < opts.min_context) {
                anyhow::bail!(
                    "`[engine] max_context` of {max} tokens is below `[engine] min_context` of {} tokens",
                    opts.min_context
                );
            }
            let boot_doc = metal_boot_doc(
                opts.diagnostics.as_deref(),
                opts.min_context,
                profiles_path,
                cache_dir,
                measure,
            );
            let backend = opened.map_or_else(
                || {
                    backend_metal::open(boot_doc.as_bytes(), runtime::engine::load::contract_for)
                        .map(|engine| Box::new(engine) as DriverBox)
                        .map_err(::anyhow::Error::msg)
                },
                Ok,
            )?;
            let budgets = ceiling_budgets(
                backend.as_ref(),
                max_context,
                declared_context(snapshot_dir, overrides),
            )?;
            Ok((backend, budgets, poem_ir::Platform::Metal, "metal"))
        }
        #[cfg(feature = "vulkan")]
        EngineOptions::Vulkan(opts) => {
            // Pipelines build in seconds on a phone; they persist under
            // the engine cache unless the config names another file.
            let boot_doc = vulkan_boot_doc(
                opts.device_index,
                opts.validation,
                opts.pipeline_cache.as_deref(),
                profiles_path,
                cache_dir,
                measure,
            );
            let backend = opened.map_or_else(
                || {
                    backend_vulkan::open(boot_doc.as_bytes(), runtime::engine::load::contract_for)
                        .map(|engine| Box::new(engine) as DriverBox)
                        .map_err(::anyhow::Error::msg)
                },
                Ok,
            )?;
            let budgets = ceiling_budgets(
                backend.as_ref(),
                max_context,
                declared_context(snapshot_dir, overrides),
            )?;
            Ok((backend, budgets, poem_ir::Platform::Vulkan, "vulkan"))
        }
        #[cfg(feature = "wgpu")]
        EngineOptions::Wgpu(opts) => {
            let boot_doc = wgpu_boot_doc(
                opts.adapter_index,
                &opts.power_preference,
                opts.backends.as_deref(),
                profiles_path,
                measure,
            );
            let backend = opened.map_or_else(
                || {
                    backend_wgpu::open(boot_doc.as_bytes(), runtime::engine::load::contract_for)
                        .map(|engine| Box::new(engine) as DriverBox)
                        .map_err(::anyhow::Error::msg)
                },
                Ok,
            )?;
            let budgets = ceiling_budgets(
                backend.as_ref(),
                max_context,
                declared_context(snapshot_dir, overrides),
            )?;
            Ok((backend, budgets, poem_ir::Platform::Wgpu, "wgpu"))
        }
        #[cfg(feature = "xla")]
        EngineOptions::Xla(opts) => {
            let mut boot_doc = format!(
                "[xla]\ndevice = {}\nprofiles = {}\nmeasure = {measure}\n",
                opts.device_index,
                toml::Value::String(profiles_path.display().to_string()),
            );
            if let Some(plugin) = &opts.plugin {
                boot_doc.push_str(&format!(
                    "plugin = {}\n",
                    toml::Value::String(plugin.display().to_string())
                ));
            }
            if let Some(headroom) = opts.device_headroom {
                boot_doc.push_str(&format!("headroom = {}\n", headroom.as_bytes()));
            }
            if let Some(tokens) = opts.seat_tokens {
                boot_doc.push_str(&format!("seat_tokens = {tokens}\n"));
            }
            let backend = opened.map_or_else(
                || {
                    backend_xla::open(boot_doc.as_bytes(), runtime::engine::load::contract_for)
                        .map(|engine| Box::new(engine) as DriverBox)
                        .map_err(::anyhow::Error::msg)
                },
                Ok,
            )?;
            let budgets = ceiling_budgets(
                backend.as_ref(),
                max_context,
                declared_context(snapshot_dir, overrides),
            )?;
            Ok((backend, budgets, poem_ir::Platform::Xla, "xla"))
        }
        #[cfg(feature = "cerebras")]
        EngineOptions::Cerebras(opts) => {
            let mut cerebras = toml::Table::new();
            cerebras.insert("target".into(), opts.target.clone().into());
            if let Some(n) = opts.num_threads {
                cerebras.insert("num_threads".into(), i64::from(n).into());
            }
            cerebras.insert(
                "cache_dir".into(),
                cache_dir.join("cerebras").display().to_string().into(),
            );
            if let Some(cmaddr) = &opts.cmaddr {
                cerebras.insert("cmaddr".into(), cmaddr.clone().into());
            }
            if let Some(lookahead) = opts.lookahead {
                cerebras.insert("lookahead".into(), i64::from(lookahead).into());
            }
            if let Some(asynchronous) = opts.asynchronous {
                cerebras.insert("async".into(), asynchronous.into());
            }
            for (key, table) in [
                ("wafer", &opts.wafer),
                ("toolchain", &opts.toolchain),
                ("debug", &opts.debug),
            ] {
                if let Some(t) = table {
                    cerebras.insert(key.into(), toml::Value::Table(t.clone()));
                }
            }
            let mut doc = toml::Table::new();
            doc.insert("cerebras".into(), toml::Value::Table(cerebras));
            let boot_doc = toml::to_string(&doc)?;
            let backend =
                backend_cerebras::open(boot_doc.as_bytes(), runtime::engine::load::contract_for)
                    .map_err(::anyhow::Error::msg)?;
            let budgets = ceiling_budgets(
                backend.as_ref(),
                max_context,
                declared_context(snapshot_dir, overrides),
            )?;
            Ok((backend, budgets, poem_ir::Platform::Cerebras, "cerebras"))
        }
        #[cfg(feature = "net")]
        EngineOptions::Cpu(_) => {
            anyhow::bail!("CPU engine must be opened via create_cpu_shard_group")
        }
    }
}

#[cfg_attr(
    not(feature = "backend-cuda"),
    allow(
        unused_variables,
        unreachable_code,
        reason = "with no `engine-*` feature `EngineOptions` is uninhabited, so \
                  every path that takes one diverges"
    )
)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn create_engine_backend(
    options: &EngineOptions,
    snapshot_dir: &Path,
    cache_dir: &Path,
    profiles_path: &Path,
    shard_snapshot_dir: Option<&Path>,
    group_id: usize,
    frames_in_flight: u8,
    residency: engine::Residency,
    max_context: Option<u32>,
    measure: bool,
    overrides: &runtime::engine::load::Overrides,
    opened: Option<DriverBox>,
) -> Result<GroupEngine> {
    validate_snapshot_dir(snapshot_dir)?;

    #[cfg(feature = "net")]
    #[allow(irrefutable_let_patterns)]
    if let EngineOptions::Cpu(opts) = options {
        return create_cpu_shard_group(
            opts,
            1,
            1,
            ShardGroupContext {
                snapshot_dir,
                cache_dir,
                profiles_path,
                shard_snapshot_dir,
                group_id,
                auth_token_file: None,
                frames_in_flight,
                residency,
                max_context,
                measure,
                overrides,
            },
            &mut PreparedMesh::default(),
        );
    }

    let (raw_backend, budgets, platform, _kind) = open_local_engine(
        options,
        snapshot_dir,
        profiles_path,
        cache_dir,
        group_id,
        max_context,
        measure,
        overrides,
        opened,
    )?;
    #[cfg_attr(
        not(feature = "backend-cuda"),
        allow(
            unreachable_code,
            reason = "`EngineOptions` has no variants in this build"
        )
    )]
    // A wafer program serves the language model alone: a checkpoint carrying a vision tower
    // is served as its text deployment.
    #[cfg(feature = "cerebras")]
    let text_only;
    #[cfg(feature = "cerebras")]
    let overrides = if platform == poem_ir::Platform::Cerebras {
        text_only = without_vision(snapshot_dir, overrides);
        &text_only
    } else {
        overrides
    };
    let mut core = shard::ShardCore::new(raw_backend).with_blob_cache_dir(cache_dir.join("blobs"));
    if let Some(snap) = shard_snapshot_dir {
        core = core.with_snapshot_dir(snap.to_path_buf())?;
    }
    let mut backend: runtime::engine::EngineBox = Box::new(shard::group::ShardGroup::solo(
        shard::Shard::local(Box::new(core)),
    ));
    let (loaded, deployment, disk_kv_dir) = land(
        &mut backend,
        snapshot_dir,
        cache_dir,
        budgets,
        residency,
        platform,
        frames_in_flight,
        overrides,
    )?;

    Ok(GroupEngine {
        deployment,
        caps: loaded.caps,
        facts: loaded.facts,
        snapshot_dir: snapshot_dir.to_path_buf(),
        disk_kv_dir,
        backend,
    })
}

#[cfg(feature = "net")]
pub(crate) type PrejoinedMap = std::collections::BTreeMap<String, crate::rendezvous::JoinedShard>;

#[cfg(feature = "net")]
pub(crate) struct EpShardWire {
    pub ep_rank: u32,
    pub ep_size: u32,
    pub wire_channel: Option<comm::CommChannelConfig>,
    pub coordinators: Vec<comm::HostCoordinator>,
}

#[cfg(feature = "net")]
impl Default for EpShardWire {
    fn default() -> Self {
        Self {
            ep_rank: 0,
            ep_size: 1,
            wire_channel: None,
            coordinators: Vec::new(),
        }
    }
}

/// Synthesized rendezvous topology, pre-joined follower shards, peer/local socket
/// maps, and optional `COMM_EP` wiring ready for shard-group construction.
#[cfg(feature = "net")]
pub(crate) struct PreparedMesh {
    pub topo: Option<crate::topology::ClusterTopology>,
    pub prejoined: PrejoinedMap,
    pub local_ips: std::collections::BTreeMap<String, std::net::IpAddr>,
    pub peer_ips: std::collections::BTreeMap<String, std::net::IpAddr>,
    pub p2p_ports_by_node: std::collections::BTreeMap<String, [u16; 2]>,
    pub all_same_host: bool,
    pub ep_wire: EpShardWire,
}

#[cfg(feature = "net")]
impl Default for PreparedMesh {
    fn default() -> Self {
        Self {
            topo: None,
            prejoined: PrejoinedMap::new(),
            local_ips: std::collections::BTreeMap::new(),
            peer_ips: std::collections::BTreeMap::new(),
            p2p_ports_by_node: std::collections::BTreeMap::new(),
            all_same_host: true,
            ep_wire: EpShardWire::default(),
        }
    }
}

#[cfg(feature = "net")]
impl PreparedMesh {
    pub(crate) fn from_rendezvous(
        mesh: Option<crate::rendezvous::RendezvousMesh>,
        user_cfg: &crate::config::Config,
        flavor_name: &str,
        pp_degree: usize,
        tp_degree: usize,
    ) -> Result<(Self, Option<crate::rendezvous::EpWatchGuard>)> {
        use std::collections::BTreeMap;

        let e = &user_cfg.engine;
        let mut ep_watch_guard = None;
        let (joined_shards, ep_group, ep_wire_channel, ep_coordinators) = match mesh {
            Some(m) => {
                ep_watch_guard = m.ep_watch_guard;
                (
                    m.joined_shards,
                    m.ep_group,
                    m.ep_wire_channel,
                    m.ep_coordinators,
                )
            }
            None => (Vec::new(), None, None, Vec::new()),
        };
        let (ep_rank, ep_size) = match ep_group.or(user_cfg.cluster.ep_group) {
            Some(g) => (g.ep_rank, g.ep_size.max(1)),
            None => (0u32, e.expert_parallel_size.max(1)),
        };

        let mut prejoined = BTreeMap::new();
        let mut local_ips = BTreeMap::new();
        let mut peer_ips = BTreeMap::new();
        let mut p2p_ports_by_node = BTreeMap::new();

        let (topo, all_same_host) = if !joined_shards.is_empty() {
            let leader_facts = crate::rendezvous::probe_node_facts(
                flavor_name,
                e.device.first().map(String::as_str),
                e.memory.residency().device.budget,
            )?;
            p2p_ports_by_node.insert("m0".to_string(), leader_facts.p2p_ports);
            let mut members = Vec::with_capacity(1 + joined_shards.len());
            members.push(crate::topology::AutoMemberFacts {
                node_name: "m0".to_string(),
                shard_key: "local".to_string(),
                peer_ip: None,
                facts: leader_facts,
            });
            for (idx, js) in joined_shards.into_iter().enumerate() {
                let node_name = format!("m{}", idx + 1);
                let shard_key = format!("joined:{idx}");
                p2p_ports_by_node.insert(node_name.clone(), js.facts.p2p_ports);
                local_ips.insert(shard_key.clone(), js.local_ip_for_peer);
                peer_ips.insert(shard_key.clone(), js.peer_ip);
                members.push(crate::topology::AutoMemberFacts {
                    node_name,
                    shard_key: shard_key.clone(),
                    peer_ip: Some(js.peer_ip),
                    facts: js.facts.clone(),
                });
                prejoined.insert(shard_key, js);
            }
            let all_same = members[1..].iter().all(|m| {
                m.facts.host_id == members[0].facts.host_id
                    && m.peer_ip.is_none_or(|ip| ip.is_loopback())
            });
            let topo =
                crate::topology::ClusterTopology::synthesize(&members, pp_degree, tp_degree)?;
            (Some(topo), all_same)
        } else {
            (None, true)
        };

        let prepared = Self {
            topo,
            prejoined,
            local_ips,
            peer_ips,
            p2p_ports_by_node,
            all_same_host,
            ep_wire: EpShardWire {
                ep_rank,
                ep_size,
                wire_channel: ep_wire_channel,
                coordinators: ep_coordinators,
            },
        };
        Ok((prepared, ep_watch_guard))
    }

    pub(crate) fn has_synthesized_mesh(&self) -> bool {
        self.topo.is_some()
    }

    pub(crate) fn has_distributed_gpu_mesh(&self) -> bool {
        self.topo.is_some() || self.ep_wire.ep_size > 1
    }
}

/// Shared per-load parameters passed to CPU and GPU shard-group builders.
#[cfg(feature = "net")]
pub(crate) struct ShardGroupContext<'a> {
    pub snapshot_dir: &'a Path,
    pub cache_dir: &'a Path,
    pub profiles_path: &'a Path,
    pub shard_snapshot_dir: Option<&'a Path>,
    pub group_id: usize,
    pub auth_token_file: Option<&'a Path>,
    pub frames_in_flight: u8,
    pub residency: engine::Residency,
    pub max_context: Option<u32>,
    pub measure: bool,
    pub overrides: &'a runtime::engine::load::Overrides,
}

#[cfg(feature = "net")]
fn load_optional_auth_token(auth_token_file: Option<&Path>) -> Result<Option<String>> {
    match auth_token_file {
        Some(path) => Ok(Some(
            shard::remote::load_auth_token_file(path).map_err(anyhow::Error::from)?,
        )),
        None => Ok(None),
    }
}

#[cfg(feature = "net")]
fn comm_auth(auth_token: Option<&String>) -> comm::CommAuth {
    if auth_token.is_some() {
        comm::CommAuth::SharedSecret {
            token_id: "shard-auth".into(),
        }
    } else {
        comm::CommAuth::None
    }
}

#[cfg(any(feature = "net", test))]
fn format_host_port(host: &str, port: u16) -> String {
    if let Ok(ip) = host.parse::<std::net::IpAddr>() {
        std::net::SocketAddr::new(ip, port).to_string()
    } else {
        format!("{host}:{port}")
    }
}

#[cfg(feature = "net")]
fn resolve_comm_addrs_from_join_sockets(
    local_ips: &std::collections::BTreeMap<String, std::net::IpAddr>,
    all_same_host: bool,
) -> (Option<std::net::SocketAddr>, Option<std::net::SocketAddr>) {
    use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
    if all_same_host {
        return (None, None);
    }
    let Some(&adv_ip) = local_ips
        .values()
        .find(|ip| !ip.is_loopback() && !ip.is_unspecified())
    else {
        return (None, None);
    };
    let bind_ip: IpAddr = match adv_ip {
        IpAddr::V4(_) => Ipv4Addr::UNSPECIFIED.into(),
        IpAddr::V6(_) => Ipv6Addr::UNSPECIFIED.into(),
    };
    (
        Some(SocketAddr::new(bind_ip, 0)),
        Some(SocketAddr::new(adv_ip, 0)),
    )
}

#[cfg(feature = "net")]
fn maybe_wrap_remote_checkpoint(
    endpoint: &str,
    checkpoint: &mut engine::load::Checkpoint,
    servers: &mut std::collections::HashMap<
        std::path::PathBuf,
        checkpoint::stream::SliceStreamServer,
    >,
    all_same_host: bool,
    local_ip_for_endpoint: Option<std::net::IpAddr>,
    auth_token: Option<&String>,
    model_tag: &str,
) -> Result<()> {
    if endpoint == "local" || all_same_host {
        return Ok(());
    }
    let engine::load::Checkpoint::Path(local_path) = checkpoint else {
        return Ok(());
    };
    if !local_path.is_file() {
        return Ok(());
    }
    let adv_ip = local_ip_for_endpoint
        .filter(|ip| !ip.is_unspecified())
        .unwrap_or(std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST));
    let srv = match servers.entry(local_path.clone()) {
        std::collections::hash_map::Entry::Occupied(o) => o.into_mut(),
        std::collections::hash_map::Entry::Vacant(v) => {
            let bind_ip: std::net::IpAddr = if adv_ip.is_loopback() {
                std::net::Ipv4Addr::LOCALHOST.into()
            } else if adv_ip.is_ipv6() {
                std::net::Ipv6Addr::UNSPECIFIED.into()
            } else {
                std::net::Ipv4Addr::UNSPECIFIED.into()
            };
            let s = checkpoint::stream::SliceStreamServer::bind(
                std::net::SocketAddr::from((bind_ip, 0)),
                local_path.clone(),
                auth_token.cloned(),
            )
            .map_err(|e| anyhow!("bind remote weight slice stream server: {e}"))?;
            v.insert(s)
        }
    };
    let stream_addr = format_host_port(&adv_ip.to_string(), srv.addr().port());
    *checkpoint = engine::load::Checkpoint::Remote {
        local_path: local_path.clone(),
        stream_addr,
        model_tag: model_tag.to_string(),
    };
    Ok(())
}

/// Ranks sharing one device on loopback each take a share of it where no
/// budget is stated ([`loopback_rank_default_budget`]). A Metal rank's
/// share is its whole bound: its pool fills what the share leaves.
#[cfg(feature = "net")]
fn cap_loopback_vram(
    residency: &mut engine::Residency,
    all_loopback: bool,
    shard_count: u32,
    max_context: Option<u32>,
    platform: poem_ir::Platform,
    default_bytes: Option<u64>,
) {
    if !all_loopback || shard_count <= 1 {
        return;
    }
    if residency.device.budget.is_none()
        && residency.device_kv_budget.is_none()
        && residency.device_kv_tokens.is_none()
    {
        residency.device.budget = default_bytes;
    }
    if platform == poem_ir::Platform::Metal {
        return;
    }
    // `backend-cuda` enforces `device.budget` against card-wide `total - free`;
    // when multiple OS shard processes share one GPU on loopback, partition the
    // per-process KV ceiling (`ceiling / (3 * N)`) so each rank reserves room
    // for sibling weights, CUDA contexts, and concurrent arming peaks instead
    // of letting the first rank in `back_whole()` consume 100% of the card cap.
    if residency.device_kv_budget.is_none()
        && residency.device_kv_tokens.is_none()
        && max_context.is_some_and(|ctx| ctx > 0 && ctx <= 8192)
        && let Some(ceiling) = residency.device.budget
    {
        let fair_kv = ceiling / u64::from(shard_count).saturating_mul(3);
        if fair_kv > 0 {
            residency.device_kv_budget = Some(fair_kv);
        }
    }
}

/// The per-rank device budget loopback ranks take when none is stated.
/// CUDA ranks share a discrete card, so each keeps the fixed 8 GiB. Metal
/// ranks share one unified pool, so each takes its share of the capacity the
/// device states; none where it states none (each rank measures its own).
#[cfg(feature = "net")]
fn loopback_rank_default_budget(
    platform: poem_ir::Platform,
    local_ranks: u32,
    unified: Option<u64>,
) -> Option<u64> {
    const DISCRETE_SHARE: u64 = 8u64 << 30;
    match platform {
        poem_ir::Platform::Metal => unified
            .filter(|&capacity| capacity > 0)
            .map(|capacity| capacity / u64::from(local_ranks.max(1))),
        _ => Some(DISCRETE_SHARE),
    }
}

/// The platform a loopback group's ranks share a device of: Metal where
/// every rank is a metal engine.
#[cfg(feature = "net")]
fn loopback_platform(kinds: &[String]) -> poem_ir::Platform {
    if !kinds.is_empty() && kinds.iter().all(|kind| kind == "metal") {
        poem_ir::Platform::Metal
    } else {
        poem_ir::Platform::Cuda
    }
}

/// The unified memory the GPU states it can hold: the operator's wired
/// limit if set, else Metal's recommended working set. `None` off Metal.
#[cfg(feature = "net")]
pub(crate) fn unified_device_capacity(platform: poem_ir::Platform) -> Option<u64> {
    if platform != poem_ir::Platform::Metal {
        return None;
    }
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    {
        let ctx = backend_metal::device::Context::bind().ok()?;
        Some(
            backend_metal::device::ctx::wired_limit()
                .unwrap_or_else(|| ctx.recommended_working_set()),
        )
    }
    #[cfg(not(all(feature = "metal", target_vendor = "apple")))]
    None
}

#[cfg(feature = "net")]
fn peer_endpoint(rank: u32, address: &str) -> comm::PeerEndpoint {
    comm::PeerEndpoint {
        rank,
        node_id: "coord".into(),
        address: address.to_string(),
        device_ordinal: None,
        trunks: Vec::new(),
    }
}

#[cfg(feature = "net")]
fn bind_tcp_coord(
    bind_base: Option<std::net::SocketAddr>,
    adv_base: Option<std::net::SocketAddr>,
    port_offset: u16,
    comm_id: engine::wire::CommId,
    world_size: u32,
    auth_token: Option<&String>,
    label: &str,
) -> Result<(comm::HostCoordinator, String)> {
    use std::net::{Ipv4Addr, SocketAddr};
    let mut policy = comm::HandshakePolicy::open_loopback(comm_id, world_size);
    if let Some(tok) = auth_token {
        policy = policy.with_shared_secret("shard-auth", tok.clone());
    }
    let bind_addr = match bind_base {
        Some(base) if base.port() != 0 => {
            SocketAddr::new(base.ip(), base.port().saturating_add(port_offset))
        }
        Some(base) => base,
        None => SocketAddr::from((Ipv4Addr::LOCALHOST, 0)),
    };
    let coord = comm::HostCoordinator::bind_tcp(bind_addr, policy, None)
        .map_err(|e| anyhow!("bind {label} comm coordinator on {bind_addr}: {e}"))?;
    #[cfg_attr(not(unix), allow(irrefutable_let_patterns))]
    let comm::TransportAddr::Tcp(bound) = coord.addr() else {
        unreachable!("bind_tcp always returns TransportAddr::Tcp");
    };
    let advertised = match adv_base {
        Some(base) if base.port() != 0 => {
            SocketAddr::new(base.ip(), base.port().saturating_add(port_offset))
        }
        Some(base) => SocketAddr::new(base.ip(), bound.port()),
        None => *bound,
    };
    if advertised.ip().is_unspecified() {
        anyhow::bail!("{label} comm coordinator bound {bound} with unspecified advertise IP");
    }
    Ok((coord, advertised.to_string()))
}

#[cfg(feature = "net")]
fn to_compiler_stage_cut(cut: &crate::config::PpStageCut) -> poem_compiler::project::StageCut {
    match cut {
        crate::config::PpStageCut::Balanced => poem_compiler::project::StageCut::Balanced,
        crate::config::PpStageCut::Weighted(w) => {
            poem_compiler::project::StageCut::Weighted(w.clone())
        }
    }
}

#[cfg(feature = "net")]
fn stage_view_of(
    addr: &str,
    endpoint: &str,
    local_ips: &std::collections::BTreeMap<String, std::net::IpAddr>,
) -> String {
    if endpoint == "local" {
        return addr.to_string();
    }
    let Ok(sa) = addr.parse::<std::net::SocketAddr>() else {
        return addr.to_string();
    };
    match local_ips.get(endpoint) {
        Some(&ip) if !ip.is_unspecified() => std::net::SocketAddr::new(ip, sa.port()).to_string(),
        _ => addr.to_string(),
    }
}

#[cfg(feature = "net")]
#[allow(clippy::too_many_arguments)]
fn push_pp_edge_channels(
    channels: &mut Vec<comm::CommChannelConfig>,
    s: u32,
    pp: u32,
    tp_rank: u32,
    tp_per_stage: &[u32],
    edge_addrs: &[String],
    transport: comm::CommTransportKind,
    auth: &comm::CommAuth,
) {
    let gpu_device_transport = matches!(
        transport,
        comm::CommTransportKind::CudaIpc
            | comm::CommTransportKind::HipIpc
            | comm::CommTransportKind::Nccl
            | comm::CommTransportKind::Rccl
    );
    if s > 0 {
        let idx = s - 1;
        let tp_src = tp_per_stage[idx as usize];
        let tp_dst = tp_per_stage[s as usize];
        let is_1to1 = tp_src == 1 && tp_dst == 1;
        channels.push(comm::CommChannelConfig {
            id: engine::wire::CommId(100 + idx),
            kind: comm::CommGroupKind::PpEdge {
                src_stage: idx,
                dst_stage: s,
            },
            transport: if is_1to1 || gpu_device_transport {
                transport
            } else {
                comm::CommTransportKind::Tcp
            },
            world_size: 1 + tp_dst,
            local_rank: 1 + tp_rank,
            peers: vec![peer_endpoint(0, &edge_addrs[idx as usize])],
            auth: auth.clone(),
            topology: comm::CommTopology::Star,
            listen_addr: None,
        });
    }
    if s + 1 < pp {
        let idx = s;
        let tp_src = tp_per_stage[s as usize];
        let tp_dst = tp_per_stage[(s + 1) as usize];
        let is_1to1 = tp_src == 1 && tp_dst == 1;
        let edge_transport = if is_1to1 || gpu_device_transport {
            transport
        } else {
            comm::CommTransportKind::Tcp
        };
        if is_1to1 {
            channels.push(comm::CommChannelConfig {
                id: engine::wire::CommId(100 + idx),
                kind: comm::CommGroupKind::PpEdge {
                    src_stage: s,
                    dst_stage: s + 1,
                },
                transport: edge_transport,
                world_size: 2,
                local_rank: 0,
                peers: vec![peer_endpoint(1, &edge_addrs[idx as usize])],
                auth: auth.clone(),
                topology: comm::CommTopology::Star,
                listen_addr: None,
            });
        } else if tp_rank == 0 {
            let peers = (1..=tp_dst)
                .map(|dst_r| peer_endpoint(dst_r, &edge_addrs[idx as usize]))
                .collect();
            channels.push(comm::CommChannelConfig {
                id: engine::wire::CommId(100 + idx),
                kind: comm::CommGroupKind::PpEdge {
                    src_stage: s,
                    dst_stage: s + 1,
                },
                transport: edge_transport,
                world_size: 1 + tp_dst,
                local_rank: 0,
                peers,
                auth: auth.clone(),
                topology: comm::CommTopology::Star,
                listen_addr: None,
            });
        } else {
            // Passive non-zero TP sender rank: rank 0 already sends the replicated
            // boundary tensor to every rank of Stage s+1.
            channels.push(comm::CommChannelConfig {
                id: engine::wire::CommId(100 + idx),
                kind: comm::CommGroupKind::PpEdge {
                    src_stage: s,
                    dst_stage: s + 1,
                },
                transport: edge_transport,
                world_size: 0,
                local_rank: 0,
                peers: Vec::new(),
                auth: auth.clone(),
                topology: comm::CommTopology::Star,
                listen_addr: None,
            });
        }
    }
}

#[cfg(feature = "net")]
fn all_other_peers(world_size: u32, local_rank: u32, addr: &str) -> Vec<comm::PeerEndpoint> {
    (0..world_size)
        .filter(|&r| r != local_rank)
        .map(|r| peer_endpoint(r, addr))
        .collect()
}

#[cfg(feature = "net")]
fn push_overlay_channel(
    channels: &mut Vec<comm::CommChannelConfig>,
    world_size: u32,
    local_rank: u32,
    peers: Vec<comm::PeerEndpoint>,
    transport: comm::CommTransportKind,
    auth: &comm::CommAuth,
) {
    channels.push(comm::CommChannelConfig {
        id: engine::wire::CommId(200),
        kind: comm::CommGroupKind::OverlayFeedback,
        transport,
        world_size,
        local_rank,
        peers,
        auth: auth.clone(),
        topology: comm::CommTopology::Star,
        listen_addr: None,
    });
}

#[cfg(feature = "net")]
struct OpenedEndpoints {
    shards: std::collections::BTreeMap<u32, shard::Shard>,
    kinds: Vec<String>,
    budgets: Vec<engine::Budgets>,
}

#[cfg(feature = "net")]
fn open_gpu_endpoints(
    endpoints: &[String],
    flag: &str,
    options: &EngineOptions,
    ctx: &ShardGroupContext<'_>,
    auth_token: Option<&String>,
    pp_stages: u32,
    prejoined: &mut PrejoinedMap,
) -> Result<OpenedEndpoints> {
    let cache_dir = ctx.cache_dir;
    let tp_local = pp_stages == 1 && endpoints.len() > 1;
    let mut shards = std::collections::BTreeMap::new();
    let mut kinds = Vec::with_capacity(endpoints.len());
    let mut budgets = Vec::with_capacity(endpoints.len());

    for (idx, endpoint) in endpoints.iter().enumerate() {
        let shard_id = idx as u32;
        if endpoint == "local" {
            let (eng, b, platform, kind) = open_local_engine(
                options,
                ctx.snapshot_dir,
                ctx.profiles_path,
                cache_dir,
                ctx.group_id,
                ctx.max_context,
                ctx.measure,
                ctx.overrides,
                None,
            )?;
            if !local_gpu_rank_allowed(platform, tp_local) {
                anyhow::bail!(
                    "{flag} local GPU stage requires {}",
                    if tp_local {
                        "cuda or metal"
                    } else {
                        "cuda, metal, vulkan, or wgpu"
                    }
                );
            }
            let mut core =
                shard::ShardCore::new(eng).with_blob_cache_dir(ctx.cache_dir.join("blobs"));
            if let Some(snap) = ctx.shard_snapshot_dir {
                core = core.with_snapshot_dir(snap.to_path_buf())?;
            }
            if let Some(tok) = auth_token {
                core = core.with_auth_token(tok.clone());
            }
            let shard = if endpoints.len() > 1 {
                shard::Shard::loopback(Box::new(core))
            } else {
                shard::Shard::local(Box::new(core))
            };
            shards.insert(shard_id, shard);
            kinds.push(kind.to_string());
            budgets.push(b);
        } else {
            let joined = prejoined.remove(endpoint).ok_or_else(|| {
                anyhow!("missing joined follower shard `{endpoint}` for {flag} index {idx}")
            })?;
            let shard = joined.shard;
            let kind = shard.kind().to_string();
            let b = match (kind.as_str(), shard.fire_ceiling()) {
                #[cfg(feature = "backend-cuda")]
                ("cuda", _) => cuda_budgets(
                    ctx.max_context,
                    declared_context(ctx.snapshot_dir, ctx.overrides),
                ),
                (_, Some(ceiling)) => budgets_of_ceiling(
                    ceiling,
                    ctx.max_context,
                    declared_context(ctx.snapshot_dir, ctx.overrides),
                ),
                _ if pp_stages > 1 => {
                    let defaults = engine::Budgets::default();
                    let page_size = engine::load::CUDA_PAGE_SIZE;
                    engine::Budgets {
                        max_lanes: 64,
                        max_tokens: 512,
                        buckets: Vec::new(),
                        max_adapters: 0,
                        page_size,
                        max_context: ctx
                            .max_context
                            .filter(|&len| len > 0)
                            .unwrap_or(defaults.max_context)
                            .max(page_size),
                        context_from: Default::default(),
                        slots: 0,
                        max_patches: None,
                        max_images: None,
                        max_voxels: None,
                        max_clips: None,
                    }
                }
                _ => engine::Budgets::default(),
            };
            shards.insert(shard_id, shard);
            kinds.push(kind);
            budgets.push(b);
        }
    }
    Ok(OpenedEndpoints {
        shards,
        kinds,
        budgets,
    })
}

/// Whether a local engine on `platform` may serve a stage of a GPU group:
/// a tensor-parallel rank (`tp_local`) needs a backend with a TP collective
/// (cuda, metal); a pipeline stage takes any GPU backend.
#[cfg(feature = "net")]
fn local_gpu_rank_allowed(platform: poem_ir::Platform, tp_local: bool) -> bool {
    use poem_ir::Platform;
    if tp_local {
        matches!(platform, Platform::Cuda | Platform::Metal)
    } else {
        matches!(
            platform,
            Platform::Cuda | Platform::Metal | Platform::Vulkan | Platform::Wgpu
        )
    }
}

/// The one platform a tensor-parallel group's ranks share: its ranks walk
/// one sharded trace and reduce over one collective, so a group whose ranks
/// state different backends is refused by name.
#[cfg(feature = "net")]
fn tp_group_platform(kinds: &[String]) -> Result<poem_ir::Platform> {
    let first = kinds.first().map(String::as_str).unwrap_or("cuda");
    if let Some(other) = kinds.iter().find(|k| k.as_str() != first) {
        anyhow::bail!("tensor-parallel ranks must share one backend: {first} and {other}");
    }
    match first {
        "cuda" => Ok(poem_ir::Platform::Cuda),
        "metal" => Ok(poem_ir::Platform::Metal),
        other => {
            anyhow::bail!("tensor-parallel rank backend {other} has no tensor-parallel collective")
        }
    }
}

/// Same-node Metal TP: every rank metal, one process each, on the UDS
/// coordinator (`Shm`), so one shared-memory slab serves the group's
/// collectives on the GPU ([`CommTransportKind::MetalShm`]).
#[cfg(feature = "net")]
fn same_node_metal_shm(
    endpoints: &[String],
    transport: comm::CommTransportKind,
    kinds: &[String],
) -> bool {
    let distinct_procs = endpoints.iter().filter(|s| *s == "local").count() <= 1;
    transport == comm::CommTransportKind::Shm
        && distinct_procs
        && kinds.iter().all(|k| k == "metal")
}

/// The same-node GPU IPC transport of this build: HIP's under ROCm (whose
/// `comm` carries no CUDA IPC), CUDA's otherwise. A `cuda` shard is the
/// `cuda` engine over either runtime, and its peers on one node map one
/// another's memory through the runtime the build links.
#[cfg(all(feature = "net", feature = "rocm", not(feature = "cuda")))]
const GPU_IPC: comm::CommTransportKind = comm::CommTransportKind::HipIpc;
#[cfg(all(feature = "net", not(all(feature = "rocm", not(feature = "cuda")))))]
const GPU_IPC: comm::CommTransportKind = comm::CommTransportKind::CudaIpc;

#[cfg(feature = "net")]
fn same_node_cuda_ipc(endpoints: &[String], all_loopback: bool, kinds: &[String]) -> bool {
    let distinct_procs = endpoints.iter().filter(|s| *s == "local").count() <= 1;
    all_loopback && distinct_procs && kinds.iter().all(|k| k == "cuda")
}

#[cfg(feature = "net")]
#[allow(clippy::too_many_arguments)]
fn open_group_engine(
    label: &str,
    ep: u32,
    pp: u32,
    tp: u32,
    stages: Vec<engine::wire::StageAssignment>,
    shard_plans: std::collections::BTreeMap<u32, engine::wire::ShardLoadPlan>,
    shards: std::collections::BTreeMap<u32, shard::Shard>,
    coords: Vec<comm::HostCoordinator>,
    deployment: String,
    whole_facts: Option<poem_ir::Facts>,
    snapshot_dir: &Path,
    disk_kv_dir: Option<PathBuf>,
    clamp_stages: bool,
    customize: impl FnOnce(&mut engine::Loaded),
) -> Result<GroupEngine> {
    let plan = engine::wire::ShardGroupPlan {
        replica_id: 0,
        mesh: engine::wire::MeshDims {
            dp: 1,
            ep: ep.max(1),
            pp,
            tp,
        },
        stages,
        wave_depth: pp,
        comm: Default::default(),
    };
    // The coordinators go in before the shards open: one whose load fails
    // aborts them, answering a peer waiting in its transport's rendezvous.
    #[cfg(not(target_arch = "wasm32"))]
    let group =
        shard::group::ShardGroup::open_with_coordinators(&plan, shard_plans, shards, coords)
            .map_err(|e| anyhow::Error::from(e).context(format!("ShardGroup::open({label})")))?;
    #[cfg(target_arch = "wasm32")]
    let group = {
        let mut group = shard::group::ShardGroup::open(&plan, shard_plans, shards)
            .map_err(|e| anyhow::Error::from(e).context(format!("ShardGroup::open({label})")))?;
        if !coords.is_empty() {
            group.attach_comm_coordinators(coords);
        }
        group
    };
    let mut loaded = group
        .loaded()
        .ok_or_else(|| anyhow!("ShardGroup::open({label}) produced no Loaded facts"))?;
    if clamp_stages {
        for st in &plan.stages {
            for &sid in &st.shard_ids {
                if let Some(f) = group.facts(sid) {
                    let lim = &f.loaded.caps.limits;
                    loaded.caps.limits.max_lanes = loaded.caps.limits.max_lanes.min(lim.max_lanes);
                    loaded.caps.limits.max_tokens =
                        loaded.caps.limits.max_tokens.min(lim.max_tokens);
                    loaded.caps.limits.max_context =
                        loaded.caps.limits.max_context.min(lim.max_context);
                    if lim.max_page_refs > 0 {
                        loaded.caps.limits.max_page_refs =
                            loaded.caps.limits.max_page_refs.min(lim.max_page_refs);
                    }
                }
            }
        }
    }
    loaded.facts.trace_name = deployment.clone();
    if let Some(facts) = whole_facts {
        loaded.caps.facts = facts;
    }
    customize(&mut loaded);
    Ok(GroupEngine {
        deployment,
        caps: loaded.caps,
        facts: loaded.facts,
        snapshot_dir: snapshot_dir.to_path_buf(),
        disk_kv_dir,
        backend: Box::new(group),
    })
}

/// Opens a `PP x TP_s` (and optional `EP`) CPU [`shard::group::ShardGroup`] over
/// `backend-cpu` loopback and/or pre-joined TLS 1.3 [`shard::Shard`] followers.
#[cfg(feature = "net")]
pub(crate) fn create_cpu_shard_group(
    opts: &CpuEngineOptions,
    pp_degree: usize,
    tp_degree: usize,
    ctx: ShardGroupContext<'_>,
    mesh: &mut PreparedMesh,
) -> Result<GroupEngine> {
    use std::collections::BTreeMap;

    use backend_cpu::exchange::MeshComm;
    use comm::{CommChannelConfig, CommConfig, CommGroupKind, CommTransportKind};
    use engine::wire::{CommId, ShardCoord, ShardHandshake, ShardLoadPlan, StageAssignment};
    use poem_compiler::project::{MeshPlan, project_all_stages};

    let cache_dir = ctx.cache_dir;
    validate_snapshot_dir(ctx.snapshot_dir)?;

    let (stage_endpoints_in, stage_cut) = match &mesh.topo {
        Some(topo) => (topo.stage_endpoints(), topo.stage_cut()),
        None => (Vec::new(), crate::config::PpStageCut::Balanced),
    };
    let ep_wire = std::mem::take(&mut mesh.ep_wire);
    let EpShardWire {
        ep_rank,
        ep_size,
        wire_channel: ep_wire_channel,
        coordinators: ep_coordinators,
    } = ep_wire;
    let ep_size = ep_size.max(1);

    let pp = u32::try_from(pp_degree.max(1)).context("pp_degree fits u32")?;
    let tp_per_stage =
        vec![u32::try_from(tp_degree.max(1)).context("tp_degree fits u32")?; pp as usize];
    let stage_endpoints: Vec<Vec<String>> = if stage_endpoints_in.is_empty() {
        tp_per_stage
            .iter()
            .map(|&t| vec!["local".to_string(); t as usize])
            .collect()
    } else {
        if stage_endpoints_in.len() != pp as usize {
            anyhow::bail!(
                "synthesized CPU stage endpoints list {} stages, expected {pp}",
                stage_endpoints_in.len()
            );
        }
        stage_endpoints_in
    };
    let flat_endpoints: Vec<String> = stage_endpoints
        .iter()
        .flat_map(|stage| stage.iter().cloned())
        .collect();
    let has_remote = flat_endpoints.iter().any(|s| s != "local");
    let auth_token = load_optional_auth_token(ctx.auth_token_file)?;

    let max_tp = tp_per_stage.iter().copied().max().unwrap_or(1);
    let total_shards: u32 = tp_per_stage.iter().sum();
    let mut stage_shard_ids: Vec<Vec<u32>> = Vec::with_capacity(pp as usize);
    let mut next_sid = 0u32;
    for &tp_s in &tp_per_stage {
        stage_shard_ids.push((next_sid..next_sid + tp_s).collect());
        next_sid += tp_s;
    }

    let page_size = engine::Budgets::default().page_size;
    let budgets = engine::Budgets {
        max_lanes: 16,
        max_tokens: 512,
        buckets: vec![1, 16, 64, 256, 512],
        max_adapters: 0,
        page_size,
        max_context: ctx
            .max_context
            .filter(|&len| len > 0)
            .unwrap_or(2048)
            .max(page_size),
        context_from: Default::default(),
        slots: 16,
        max_patches: None,
        max_images: None,
        max_voxels: None,
        max_clips: None,
    };

    let base_request = if pp == 1 && max_tp == 1 {
        load_request(
            ctx.snapshot_dir,
            cache_dir,
            budgets,
            ctx.residency,
            poem_ir::Platform::Cuda,
            ctx.frames_in_flight
                .max(u8::try_from(pp).unwrap_or(u8::MAX)),
            ctx.overrides,
        )?
    } else {
        load_request_unlowered(
            ctx.snapshot_dir,
            cache_dir,
            budgets,
            ctx.residency,
            poem_ir::Platform::Cuda,
            ctx.frames_in_flight
                .max(u8::try_from(pp).unwrap_or(u8::MAX)),
            ctx.overrides,
        )?
    };
    let deployment = base_request.trace.name.clone();
    let global_analysis = poem_ir::GlobalAnalysis::from_trace(&base_request.trace).ok();
    let (whole_classes, whole_inputs) =
        backend_cpu::compile_trace_metadata(&base_request.trace, &base_request.budgets);
    let whole_facts = base_request.trace.facts.clone();

    let (stage_traces, stages_plan) = if pp == 1 && max_tp == 1 {
        (
            BTreeMap::from([((0u32, 0u32), base_request.trace.clone())]),
            vec![StageAssignment {
                pp_stage: 0,
                tp_size: 1,
                layer_start: 0,
                layer_end: 1,
                shard_ids: vec![0],
                backend_kind: "cpu".into(),
            }],
        )
    } else {
        let mut mesh_plan = MeshPlan::new(pp, tp_per_stage[0], ep_size)
            .with_stage_cuts(to_compiler_stage_cut(&stage_cut))
            .with_tp_per_stage(tp_per_stage.clone());
        mesh_plan.extra_experts = ctx.overrides.expert_replicas.unwrap_or(0);
        if let Some(n) =
            runtime::engine::load::expected_layers(ctx.snapshot_dir, &base_request.trace.name)
        {
            mesh_plan = mesh_plan.with_expected_layers(n);
        }
        let projected = project_all_stages(&base_request.trace, &mesh_plan)
            .map_err(|e| anyhow!("project_all_stages(pp={pp}, tp={tp_per_stage:?}): {e}"))?;
        let mut traces = BTreeMap::new();
        let mut stages = Vec::with_capacity(pp as usize);
        for s in 0..pp {
            let tp_s = tp_per_stage[s as usize];
            let ps = projected
                .iter()
                .find(|p| p.stage.pp_stage == s)
                .ok_or_else(|| anyhow!("missing projected trace for stage {s}"))?;
            for t in 0..tp_s {
                traces.insert((s, t), ps.trace.clone());
            }
            stages.push(StageAssignment {
                pp_stage: s,
                tp_size: tp_s,
                layer_start: ps.stage.layer_start,
                layer_end: ps.stage.layer_end,
                shard_ids: stage_shard_ids[s as usize].clone(),
                backend_kind: "cpu".into(),
            });
        }
        (traces, stages)
    };

    let mut edge_coords = ep_coordinators;
    let mut edge_addrs = Vec::new();
    let mut stage_tp_addrs: Vec<Option<String>> = vec![None; pp as usize];
    let mut overlay_addr = None;
    if has_remote && (pp > 1 || max_tp > 1) {
        let (pp_bind, pp_adv) =
            resolve_comm_addrs_from_join_sockets(&mesh.local_ips, mesh.all_same_host);
        let mut port_offset = 0u16;
        for edge_idx in 0..pp.saturating_sub(1) {
            let edge_world = 1 + tp_per_stage[(edge_idx + 1) as usize];
            let (coord, addr) = bind_tcp_coord(
                pp_bind,
                pp_adv,
                port_offset,
                CommId(100 + edge_idx),
                edge_world,
                auth_token.as_ref(),
                "PP edge",
            )?;
            port_offset += 1;
            edge_addrs.push(addr);
            edge_coords.push(coord);
        }
        for (s, &tp_s) in tp_per_stage.iter().enumerate() {
            if tp_s > 1 {
                let (coord, addr) = bind_tcp_coord(
                    pp_bind,
                    pp_adv,
                    port_offset,
                    CommId::DEFAULT_TP,
                    tp_s,
                    auth_token.as_ref(),
                    "CPU stage TP",
                )?;
                port_offset += 1;
                stage_tp_addrs[s] = Some(addr);
                edge_coords.push(coord);
            }
        }
        let (ov_coord, ov_addr) = bind_tcp_coord(
            pp_bind,
            pp_adv,
            port_offset,
            CommId(200),
            total_shards,
            auth_token.as_ref(),
            "PP overlay",
        )?;
        overlay_addr = Some(ov_addr);
        edge_coords.push(ov_coord);
    }

    let tp_per_stage_usize: Vec<usize> = tp_per_stage.iter().map(|&t| t as usize).collect();
    let grid = (!has_remote && (pp > 1 || max_tp > 1))
        .then(|| MeshComm::build_hetero_grid(&tp_per_stage_usize, 1));
    let auth = comm_auth(auth_token.as_ref());
    let mut shards = BTreeMap::new();
    let mut shard_plans = BTreeMap::new();
    let eta_rank = stage_shard_ids[(pp - 1) as usize][0];

    for s in 0..pp {
        let tp_s = tp_per_stage[s as usize];
        for t in 0..tp_s {
            let shard_id = stage_shard_ids[s as usize][t as usize];
            let endpoint = stage_endpoints[s as usize][t as usize].as_str();
            let coord = ShardCoord {
                dp_rank: 0,
                ep_rank,
                ep_size,
                pp_stage: s,
                pp_size: pp,
                tp_rank: t,
                tp_size: tp_s,
            };
            let mut comm_cfg = CommConfig::default();
            if let Some(ep_ch) = &ep_wire_channel {
                comm_cfg.channels.push(ep_ch.clone());
            }
            if has_remote && (pp > 1 || max_tp > 1) {
                let view = |addr: &str| stage_view_of(addr, endpoint, &mesh.local_ips);
                if let Some(tp_addr) = &stage_tp_addrs[s as usize] {
                    comm_cfg.channels.push(CommChannelConfig {
                        id: CommId::DEFAULT_TP,
                        kind: CommGroupKind::Tp,
                        transport: CommTransportKind::Tcp,
                        world_size: tp_s,
                        local_rank: t,
                        peers: all_other_peers(tp_s, t, &view(tp_addr)),
                        auth: auth.clone(),
                        topology: comm::CommTopology::Star,
                        listen_addr: None,
                    });
                }
                if pp > 1 {
                    let stage_edge_addrs: Vec<String> =
                        edge_addrs.iter().map(|a| view(a)).collect();
                    push_pp_edge_channels(
                        &mut comm_cfg.channels,
                        s,
                        pp,
                        t,
                        &tp_per_stage,
                        &stage_edge_addrs,
                        CommTransportKind::Tcp,
                        &auth,
                    );
                }
                if let Some(ov_addr) = &overlay_addr {
                    let ov_view = view(ov_addr);
                    let ov_peers = if coord.owns_eta() {
                        all_other_peers(total_shards, eta_rank, &ov_view)
                    } else {
                        vec![peer_endpoint(eta_rank, &ov_view)]
                    };
                    push_overlay_channel(
                        &mut comm_cfg.channels,
                        total_shards,
                        shard_id,
                        ov_peers,
                        CommTransportKind::Tcp,
                        &auth,
                    );
                }
            }
            let mut req = base_request.clone();
            req.trace = stage_traces[&(s, t)].clone();
            shard_plans.insert(
                shard_id,
                ShardLoadPlan {
                    handshake: ShardHandshake::default(),
                    coord,
                    request: req,
                    comm: comm_cfg,
                    global_analysis: global_analysis.clone(),
                },
            );
            let shard = if endpoint == "local" {
                let mut cpu = match (&opts.seed, &grid) {
                    (Some(seed), Some(g)) => backend_cpu::CpuBackend::with_mesh(
                        backend_cpu::deterministic_weights(*seed),
                        g[&(s as usize, t as usize, 0)].clone(),
                    ),
                    (Some(seed), None) => backend_cpu::CpuBackend::deterministic(*seed),
                    (None, Some(g)) => backend_cpu::CpuBackend::from_checkpoint_with_mesh(
                        g[&(s as usize, t as usize, 0)].clone(),
                    ),
                    (None, None) => backend_cpu::CpuBackend::from_checkpoint(),
                };
                if let Some(tok) = &auth_token {
                    cpu = cpu.with_auth_token(tok.clone());
                }
                shard::Shard::loopback(Box::new(cpu))
            } else {
                mesh.prejoined
                    .remove(endpoint)
                    .ok_or_else(|| {
                        anyhow!("missing joined CPU shard `{endpoint}` for stage {s} rank {t}")
                    })?
                    .shard
            };
            shards.insert(shard_id, shard);
        }
    }

    let base_steps = base_request.steps;
    open_group_engine(
        &format!("cpu ep={ep_size} pp={pp} tp={tp_per_stage:?}"),
        ep_size,
        pp,
        max_tp,
        stages_plan,
        shard_plans,
        shards,
        edge_coords,
        deployment,
        Some(whole_facts),
        ctx.snapshot_dir,
        None,
        false,
        move |loaded| {
            loaded.caps.classes = whole_classes;
            loaded.caps.inputs = whole_inputs;
            let step_facts = engine::StepFacts::of(
                &loaded.caps.chunks,
                loaded.caps.limits.max_lanes,
                loaded.caps.limits.max_tokens,
                0,
                engine::Attachments::served(false, !loaded.caps.inputs.is_empty(), false),
            );
            loaded.caps.steps = engine::StatedSteps {
                shapes: engine::StepShapes::of(&base_steps, &step_facts),
                eager: Vec::new(),
            };
        },
    )
}

/// Whether same-host TP ranks should bind a local Unix UDS+SHM comm coordinator.
/// Cross-host TP endpoints MUST use TCP / direct P2P instead.
#[cfg(any(feature = "net", test))]
fn tp_uses_uds_shm(all_same_host: bool) -> bool {
    cfg!(unix) && all_same_host
}

#[cfg(feature = "net")]
struct P2pPlan {
    topo: crate::topology::ClusterTopology,
    node_ports: std::collections::BTreeMap<String, u16>,
    edge_ports: Vec<u16>,
    default_ips: std::collections::BTreeMap<String, String>,
}

#[cfg(feature = "net")]
impl P2pPlan {
    fn build(
        topo: crate::topology::ClusterTopology,
        local_ips: &std::collections::BTreeMap<String, std::net::IpAddr>,
        peer_ips: &std::collections::BTreeMap<String, std::net::IpAddr>,
        p2p_ports_by_node: &std::collections::BTreeMap<String, [u16; 2]>,
        all_same_host: bool,
    ) -> Result<Self> {
        use std::collections::BTreeMap;
        use std::net::TcpListener;

        let mut held_listeners: Vec<TcpListener> = Vec::new();
        let mut probe_unique_loopback_port = || -> Result<u16> {
            let l =
                TcpListener::bind("127.0.0.1:0").context("probe free loopback P2P data port")?;
            let port = l.local_addr()?.port();
            held_listeners.push(l);
            Ok(port)
        };

        let leader_default_ip = local_ips
            .values()
            .find(|ip| !ip.is_loopback() && !ip.is_unspecified())
            .map_or_else(|| "127.0.0.1".to_string(), ToString::to_string);

        let mut node_ports = BTreeMap::new();
        let mut default_ips = BTreeMap::new();
        for st in &topo.stages {
            for name in &st.members {
                let port = if all_same_host {
                    probe_unique_loopback_port()?
                } else if let Some(&ports) = p2p_ports_by_node.get(name) {
                    ports[0]
                } else if let Some(p) = topo.nodes[name].data_port {
                    p
                } else {
                    topo.node_base_data_port(name, None)
                };
                node_ports.insert(name.clone(), port);

                let shard_key = topo.nodes[name].shard.as_str();
                let ip = if all_same_host {
                    "127.0.0.1".to_string()
                } else if shard_key == "local" {
                    leader_default_ip.clone()
                } else if let Some(ip) = peer_ips.get(shard_key) {
                    ip.to_string()
                } else {
                    "127.0.0.1".to_string()
                };
                default_ips.insert(name.clone(), ip);
            }
        }

        let mut edge_ports = Vec::with_capacity(topo.stages.len().saturating_sub(1));
        for edge_idx in 0..topo.stages.len().saturating_sub(1) {
            let dst_name = &topo.stages[edge_idx + 1].members[0];
            let port = if all_same_host {
                probe_unique_loopback_port()?
            } else if let Some(&ports) = p2p_ports_by_node.get(dst_name) {
                ports[1]
            } else {
                node_ports[dst_name].saturating_add(1 + edge_idx as u16)
            };
            edge_ports.push(port);
        }
        drop(held_listeners);

        Ok(Self {
            topo,
            node_ports,
            edge_ports,
            default_ips,
        })
    }

    fn default_ip(&self, node: &str) -> String {
        self.default_ips
            .get(node)
            .cloned()
            .unwrap_or_else(|| "127.0.0.1".to_string())
    }
}

#[cfg(feature = "net")]
struct SameHostBind<'a> {
    bind: Option<std::net::SocketAddr>,
    adv: Option<std::net::SocketAddr>,
    port_offset: u16,
    all_same_host: bool,
    auth_token: Option<&'a String>,
}

#[cfg(feature = "net")]
fn bind_same_host_stage_tp_coord(
    group_id: usize,
    stage: u32,
    stage_eps: &[String],
    stage_kinds: &[String],
    bind: &mut SameHostBind<'_>,
) -> Result<(comm::HostCoordinator, comm::CommTransportKind, String)> {
    use comm::CommTransportKind;
    use engine::wire::CommId;

    let tp_s = u32::try_from(stage_eps.len()).context("stage TP fits u32")?;
    if same_node_cuda_ipc(stage_eps, bind.all_same_host, stage_kinds) {
        let (coord, addr) = bind_tcp_coord(
            bind.bind,
            bind.adv,
            bind.port_offset,
            CommId::DEFAULT_TP,
            tp_s,
            bind.auth_token,
            "GPU stage TP (GPU IPC)",
        )?;
        bind.port_offset += 1;
        return Ok((coord, GPU_IPC, addr));
    }
    if tp_uses_uds_shm(bind.all_same_host) {
        #[cfg(unix)]
        {
            let mut policy = comm::HandshakePolicy::open_loopback(CommId::DEFAULT_TP, tp_s);
            if let Some(tok) = bind.auth_token {
                policy = policy.with_shared_secret("shard-auth", tok.clone());
            }
            let base_dir = std::env::temp_dir().join(format!(
                "pie-tp-shm-{}-{group_id}-s{stage}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |d| d.as_nanos())
            ));
            let coord = comm::HostCoordinator::bind_uds(base_dir.join("tp.sock"), policy, None)
                .map_err(|e| anyhow!("bind GPU stage {stage} TP UDS coordinator: {e}"))?;
            let addr_str = comm::format_transport_addr(coord.addr());
            let kind = if same_node_metal_shm(stage_eps, CommTransportKind::Shm, stage_kinds) {
                CommTransportKind::MetalShm
            } else {
                CommTransportKind::Shm
            };
            return Ok((coord, kind, addr_str));
        }
        #[cfg(not(unix))]
        unreachable!("tp_uses_uds_shm is false on non-unix")
    }
    let (coord, addr) = bind_tcp_coord(
        bind.bind,
        bind.adv,
        bind.port_offset,
        CommId::DEFAULT_TP,
        tp_s,
        bind.auth_token,
        "GPU stage TP (TCP)",
    )?;
    bind.port_offset += 1;
    Ok((coord, CommTransportKind::Tcp, addr))
}

/// Opens a unified GPU/mixed `EP x PP x TP` [`shard::group::ShardGroup`] over
/// the leader's local GPU and any pre-joined TLS 1.3 follower shards.
///
/// Handles all distributed GPU shapes in one place:
/// - `pp > 1` (with or without intra-stage `tp > 1` and/or `ep > 1`)
/// - `pp == 1 && tp > 1` (with or without `ep > 1`)
/// - `pp == 1 && tp == 1 && ep > 1` (1-GPU replica participating in `COMM_EP`)
#[cfg(feature = "net")]
pub(crate) fn create_gpu_shard_group(
    options: &EngineOptions,
    mut ctx: ShardGroupContext<'_>,
    mesh: &mut PreparedMesh,
) -> Result<GroupEngine> {
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    if let EngineOptions::Metal(opts) = options
        && opts.min_context > 0
    {
        anyhow::bail!("`[engine] min_context` requires a local Metal load without sharding");
    }

    use std::collections::{BTreeMap, HashMap};

    use comm::{CommChannelConfig, CommConfig, CommGroupKind, CommTransportKind};
    use engine::wire::{CommId, ShardCoord, ShardHandshake, ShardLoadPlan, StageAssignment};
    use poem_compiler::project::{MeshPlan, project_all_stages};

    let cache_dir = ctx.cache_dir;
    validate_snapshot_dir(ctx.snapshot_dir)?;

    let ep_wire = std::mem::take(&mut mesh.ep_wire);
    let EpShardWire {
        ep_rank,
        ep_size,
        wire_channel: ep_wire_channel,
        coordinators: mut coords,
    } = ep_wire;
    let ep_size = ep_size.max(1);

    let (stage_endpoints, stage_cut) = match &mesh.topo {
        Some(topo) => (topo.stage_endpoints(), topo.stage_cut()),
        None => (
            vec![vec!["local".to_string()]],
            crate::config::PpStageCut::Balanced,
        ),
    };
    let pp = u32::try_from(stage_endpoints.len()).context("pp stages fit u32")?;
    let tp_per_stage: Vec<u32> = stage_endpoints
        .iter()
        .map(|s| u32::try_from(s.len()).context("stage TP fits u32"))
        .collect::<Result<_>>()?;
    let max_tp = tp_per_stage.iter().copied().max().unwrap_or(1);
    anyhow::ensure!(
        pp > 1 || max_tp > 1 || ep_size > 1,
        "distributed GPU shard group requires pp > 1, tp > 1, or ep > 1"
    );

    let flat_endpoints: Vec<String> = stage_endpoints
        .iter()
        .flat_map(|stage| stage.iter().cloned())
        .collect();
    let total_shards = u32::try_from(flat_endpoints.len()).context("total shards fits u32")?;
    let mut stage_shard_ids: Vec<Vec<u32>> = Vec::with_capacity(pp as usize);
    let mut next_sid = 0u32;
    for &tp_s in &tp_per_stage {
        stage_shard_ids.push((next_sid..next_sid + tp_s).collect());
        next_sid += tp_s;
    }

    let auth_token = load_optional_auth_token(ctx.auth_token_file)?;
    let flag_label = if pp > 1 {
        "rendezvous PP mesh"
    } else if max_tp > 1 {
        "rendezvous TP mesh"
    } else {
        "rendezvous EP replica"
    };
    let OpenedEndpoints {
        shards,
        kinds: flat_kinds,
        budgets: flat_budgets,
    } = open_gpu_endpoints(
        &flat_endpoints,
        flag_label,
        options,
        &ctx,
        auth_token.as_ref(),
        pp,
        &mut mesh.prejoined,
    )?;

    if total_shards > 1 {
        let cap_platform = if pp == 1 {
            tp_group_platform(&flat_kinds)?
        } else {
            loopback_platform(&flat_kinds)
        };
        cap_loopback_vram(
            &mut ctx.residency,
            mesh.all_same_host,
            total_shards,
            ctx.max_context,
            cap_platform,
            loopback_rank_default_budget(
                cap_platform,
                total_shards,
                unified_device_capacity(cap_platform),
            ),
        );
    }

    // Same-host ranks take zero-copy device IPC (`CudaIpc`/`HipIpc` or `MetalShm`);
    // cross-host meshes take direct 1-hop P2P (`TbRdma` / multi-trunk TCP `BridgeBroadcast`).
    let use_p2p = total_shards > 1 && !mesh.all_same_host && mesh.topo.is_some();
    let mut edge_addrs = Vec::new();
    let mut stage_tp_comms: Vec<Option<(CommTransportKind, String)>> = vec![None; pp as usize];

    let p2p_plan = if use_p2p {
        for s in 0..pp {
            if tp_per_stage[s as usize] > 1 {
                let s_kinds: Vec<String> = stage_shard_ids[s as usize]
                    .iter()
                    .map(|&id| flat_kinds[id as usize].clone())
                    .collect();
                let _ = tp_group_platform(&s_kinds)?;
            }
        }
        let topo = mesh.topo.as_ref().expect("checked is_some above").clone();
        let plan = P2pPlan::build(
            topo,
            &mesh.local_ips,
            &mesh.peer_ips,
            &mesh.p2p_ports_by_node,
            mesh.all_same_host,
        )?;
        tracing::info!(
            pp,
            tp_per_stage = ?tp_per_stage,
            stage0_topology = %plan.topo.stages[0].tp_topology,
            links = plan.topo.links.len(),
            star_hubs = 0usize,
            "configured direct P2P GPU fabric"
        );
        Some(plan)
    } else if total_shards > 1 {
        let (bind_base, adv_base) =
            resolve_comm_addrs_from_join_sockets(&mesh.local_ips, mesh.all_same_host);
        let mut bind = SameHostBind {
            bind: bind_base,
            adv: adv_base,
            port_offset: 0,
            all_same_host: mesh.all_same_host,
            auth_token: auth_token.as_ref(),
        };
        for edge_idx in 0..pp.saturating_sub(1) {
            let edge_world = 1 + tp_per_stage[(edge_idx + 1) as usize];
            let (coord, addr) = bind_tcp_coord(
                bind.bind,
                bind.adv,
                bind.port_offset,
                CommId(100 + edge_idx),
                edge_world,
                bind.auth_token,
                "GPU PP edge",
            )?;
            bind.port_offset += 1;
            edge_addrs.push(addr);
            coords.push(coord);
        }
        for s in 0..pp {
            if tp_per_stage[s as usize] <= 1 {
                continue;
            }
            let s_kinds: Vec<String> = stage_shard_ids[s as usize]
                .iter()
                .map(|&id| flat_kinds[id as usize].clone())
                .collect();
            let _ = tp_group_platform(&s_kinds)?;
            let (tp_coord, tp_transport, tp_addr) = bind_same_host_stage_tp_coord(
                ctx.group_id,
                s,
                &stage_endpoints[s as usize],
                &s_kinds,
                &mut bind,
            )?;
            coords.push(tp_coord);
            stage_tp_comms[s as usize] = Some((tp_transport, tp_addr));
        }
        None
    } else {
        None
    };

    let same_node_gpu_ipc = total_shards > 1
        && !use_p2p
        && same_node_cuda_ipc(&flat_endpoints, mesh.all_same_host, &flat_kinds);
    let pp_transport = if same_node_gpu_ipc {
        GPU_IPC
    } else {
        CommTransportKind::Tcp
    };
    let overlay_transport = if same_node_gpu_ipc {
        Some(GPU_IPC)
    } else if pp == 1 && matches!(stage_tp_comms[0], Some((CommTransportKind::MetalShm, _))) {
        Some(CommTransportKind::Tcp)
    } else {
        None
    };
    let overlay_addr = if overlay_transport.is_some() {
        let (ov_coord, addr) = bind_tcp_coord(
            None,
            None,
            0,
            CommId(200),
            total_shards,
            auth_token.as_ref(),
            "GPU overlay",
        )?;
        coords.push(ov_coord);
        Some(addr)
    } else {
        None
    };

    let eta_rank = stage_shard_ids[(pp - 1) as usize][0];
    let auth = comm_auth(auth_token.as_ref());
    let mut _weight_streams = HashMap::new();

    // Build per-stage traces and `StageAssignment`s (multi-stage PP projection vs single-stage).
    let (stages_plan, stage_reqs, deployment, whole_facts) = if pp > 1 {
        let mut mesh_plan = MeshPlan::new(pp, 1, ep_size)
            .with_stage_cuts(to_compiler_stage_cut(&stage_cut))
            .with_tp_per_stage(tp_per_stage.clone());
        mesh_plan.extra_experts = ctx.overrides.expert_replicas.unwrap_or(0);
        let mut projected_by_platform = HashMap::new();
        let mut stages_plan = Vec::with_capacity(pp as usize);
        let mut stage_reqs = Vec::with_capacity(pp as usize);
        let mut deployment = String::new();
        let mut whole_facts = None;

        for s in 0..pp {
            let tp_s = tp_per_stage[s as usize];
            let first_sid = stage_shard_ids[s as usize][0];
            let kind = &flat_kinds[first_sid as usize];
            let platform = platform_of_kind(kind);
            let mut stage_res = ctx.residency.clone();
            stage_res.disk_kv_budget = Some(0);
            if kind == "metal" {
                stage_res.host_kv_budget = None;
            }
            if let std::collections::hash_map::Entry::Vacant(entry) =
                projected_by_platform.entry(platform)
            {
                let base_req = load_request_unlowered(
                    ctx.snapshot_dir,
                    cache_dir,
                    flat_budgets[first_sid as usize].clone(),
                    stage_res.clone(),
                    platform,
                    ctx.frames_in_flight
                        .max(u8::try_from(pp).unwrap_or(u8::MAX)),
                    ctx.overrides,
                )?;
                let global_analysis = poem_ir::GlobalAnalysis::from_trace(&base_req.trace).ok();
                let mut stage_mesh_plan = mesh_plan.clone();
                if let Some(n) =
                    runtime::engine::load::expected_layers(ctx.snapshot_dir, &base_req.trace.name)
                {
                    stage_mesh_plan = stage_mesh_plan.with_expected_layers(n);
                }
                let projected = project_all_stages(&base_req.trace, &stage_mesh_plan).map_err(|e| {
                    anyhow!(
                        "project_all_stages(pp={pp}, tp={tp_per_stage:?}, stage={s}, {kind}): {e}"
                    )
                })?;
                entry.insert((base_req, global_analysis, projected));
            }
            let (base_req, global_analysis, projected) = &projected_by_platform[&platform];
            if s + 1 == pp {
                deployment = base_req.trace.name.clone();
                whole_facts = Some(base_req.trace.facts.clone());
            }
            let ps = projected
                .iter()
                .find(|p| p.stage.pp_stage == s)
                .ok_or_else(|| anyhow!("missing projected trace for stage {s}"))?;
            stages_plan.push(StageAssignment {
                pp_stage: s,
                tp_size: tp_s,
                layer_start: ps.stage.layer_start,
                layer_end: ps.stage.layer_end,
                shard_ids: stage_shard_ids[s as usize].clone(),
                backend_kind: kind.clone(),
            });
            let mut req = base_req.clone();
            req.residency = stage_res;
            req.trace = ps.trace.clone();
            stage_reqs.push((req, global_analysis.clone()));
        }
        (stages_plan, stage_reqs, deployment, whole_facts)
    } else {
        let platform = platform_of_kind(&flat_kinds[0]);
        let mut stage_res = ctx.residency.clone();
        if max_tp > 1 {
            stage_res.disk_kv_budget = Some(0);
            if platform == poem_ir::Platform::Metal {
                stage_res.host_kv_budget = None;
            }
        } else {
            let persistent = stage_res.disk_kv_persistent;
            default_disk_kv_dir(
                &mut stage_res,
                shards.get(&0).is_some_and(shard::Shard::disk_kv_tier),
                (ep_size > 1).then_some(ep_rank),
                || crate::disk::kv_dir(cache_dir, ctx.snapshot_dir, persistent),
            )?;
        }
        let mut stage_overrides = ctx.overrides.clone();
        if max_tp > 1 {
            stage_overrides.tp = Some(max_tp);
        }
        let base_req = load_request(
            ctx.snapshot_dir,
            cache_dir,
            flat_budgets[0].clone(),
            stage_res,
            platform,
            ctx.frames_in_flight,
            &stage_overrides,
        )?;
        let deployment = base_req.trace.name.clone();
        let whole_facts = Some(base_req.trace.facts.clone());
        let global_analysis = poem_ir::GlobalAnalysis::from_trace(&base_req.trace).ok();
        let layer_count = global_analysis
            .as_ref()
            .map_or(if max_tp == 1 { 1 } else { 0 }, |ga| {
                if max_tp == 1 {
                    ga.decoder_layers.max(1)
                } else {
                    ga.decoder_layers
                }
            });
        let stages_plan = vec![StageAssignment {
            pp_stage: 0,
            tp_size: max_tp,
            layer_start: 0,
            layer_end: layer_count,
            shard_ids: (0..max_tp).collect(),
            backend_kind: flat_kinds[0].clone(),
        }];
        (
            stages_plan,
            vec![(base_req, global_analysis)],
            deployment,
            whole_facts,
        )
    };

    let mut shard_plans = BTreeMap::new();
    for s in 0..pp {
        let tp_s = tp_per_stage[s as usize];
        let (stage_req, global_analysis) = &stage_reqs[s as usize];
        for t in 0..tp_s {
            let sid = stage_shard_ids[s as usize][t as usize];
            let endpoint = &stage_endpoints[s as usize][t as usize];
            let mut comm_cfg = CommConfig::default();
            if let Some(ep_ch) = &ep_wire_channel {
                comm_cfg.channels.push(ep_ch.clone());
            }
            if let Some(plan) = &p2p_plan {
                let default_ip = |node: &str| plan.default_ip(node);
                if tp_s > 1 {
                    let s_kinds: Vec<String> = stage_shard_ids[s as usize]
                        .iter()
                        .map(|&id| flat_kinds[id as usize].clone())
                        .collect();
                    let tp_transport = plan.topo.stage_transport(s as usize, &s_kinds);
                    comm_cfg.channels.push(plan.topo.build_stage_tp_channel(
                        s as usize,
                        t as usize,
                        &plan.node_ports,
                        &default_ip,
                        tp_transport,
                        &auth,
                    )?);
                }
                if s > 0 {
                    let prev_sid = stage_shard_ids[(s - 1) as usize][0];
                    let cur_sid = stage_shard_ids[s as usize][0];
                    let bridge_transport = plan.topo.bridge_transport(
                        (s - 1) as usize,
                        s as usize,
                        &flat_kinds[prev_sid as usize],
                        &flat_kinds[cur_sid as usize],
                    );
                    comm_cfg.channels.push(plan.topo.build_pp_bridge_channel(
                        s - 1,
                        s,
                        false,
                        t,
                        plan.edge_ports[(s - 1) as usize],
                        &default_ip,
                        bridge_transport,
                        &auth,
                    ));
                }
                if s + 1 < pp {
                    let cur_sid = stage_shard_ids[s as usize][0];
                    let next_sid = stage_shard_ids[(s + 1) as usize][0];
                    let bridge_transport = plan.topo.bridge_transport(
                        s as usize,
                        (s + 1) as usize,
                        &flat_kinds[cur_sid as usize],
                        &flat_kinds[next_sid as usize],
                    );
                    comm_cfg.channels.push(plan.topo.build_pp_bridge_channel(
                        s,
                        s + 1,
                        true,
                        t,
                        plan.edge_ports[s as usize],
                        &default_ip,
                        bridge_transport,
                        &auth,
                    ));
                }
            } else if total_shards > 1 {
                let view = |addr: &str| stage_view_of(addr, endpoint, &mesh.local_ips);
                if let Some((tp_transport, tp_addr)) = &stage_tp_comms[s as usize] {
                    comm_cfg.channels.push(CommChannelConfig {
                        id: CommId::DEFAULT_TP,
                        kind: CommGroupKind::Tp,
                        transport: *tp_transport,
                        world_size: tp_s,
                        local_rank: t,
                        peers: all_other_peers(tp_s, t, &view(tp_addr)),
                        auth: auth.clone(),
                        topology: comm::CommTopology::Star,
                        listen_addr: None,
                    });
                }
                if pp > 1 {
                    let stage_edge_addrs: Vec<String> =
                        edge_addrs.iter().map(|a| view(a)).collect();
                    push_pp_edge_channels(
                        &mut comm_cfg.channels,
                        s,
                        pp,
                        t,
                        &tp_per_stage,
                        &stage_edge_addrs,
                        pp_transport,
                        &auth,
                    );
                }
                if let (Some(ov_addr), Some(ov_transport)) = (&overlay_addr, overlay_transport) {
                    if pp > 1 {
                        comm_cfg.overlay_root = Some(eta_rank);
                    }
                    push_overlay_channel(
                        &mut comm_cfg.channels,
                        total_shards,
                        sid,
                        all_other_peers(total_shards, sid, &view(ov_addr)),
                        ov_transport,
                        &auth,
                    );
                }
            }

            let mut req = stage_req.clone();
            if pp == 1 {
                req.budgets = flat_budgets[sid as usize].clone();
            }
            if total_shards > 1 {
                let trace_label = if pp > 1 {
                    req.trace.name.clone()
                } else {
                    deployment.clone()
                };
                maybe_wrap_remote_checkpoint(
                    endpoint,
                    &mut req.checkpoint,
                    &mut _weight_streams,
                    mesh.all_same_host,
                    mesh.local_ips.get(endpoint).copied(),
                    auth_token.as_ref(),
                    &trace_label,
                )?;
            }
            shard_plans.insert(
                sid,
                ShardLoadPlan {
                    handshake: ShardHandshake::default(),
                    coord: ShardCoord {
                        dp_rank: 0,
                        ep_rank,
                        ep_size,
                        pp_stage: s,
                        pp_size: pp,
                        tp_rank: t,
                        tp_size: tp_s,
                    },
                    request: req,
                    comm: comm_cfg,
                    global_analysis: global_analysis.clone(),
                },
            );
        }
    }

    let group_disk_kv_dir = (pp == 1 && max_tp == 1)
        .then(|| {
            stage_reqs
                .first()
                .and_then(|(req, _)| req.residency.disk_kv_dir.clone())
        })
        .flatten();

    open_group_engine(
        &format!("gpu ep={ep_size} pp={pp} tp={tp_per_stage:?}"),
        ep_size,
        pp,
        max_tp,
        stages_plan,
        shard_plans,
        shards,
        coords,
        deployment,
        whole_facts,
        ctx.snapshot_dir,
        group_disk_kv_dir,
        pp > 1,
        |_| {},
    )
}

#[cfg(feature = "net")]
fn platform_of_kind(kind: &str) -> poem_ir::Platform {
    match kind {
        "vulkan" => poem_ir::Platform::Vulkan,
        "wgpu" => poem_ir::Platform::Wgpu,
        "metal" => poem_ir::Platform::Metal,
        _ => poem_ir::Platform::Cuda,
    }
}

/// `overrides` with the checkpoint's vision part left off, where its deployment carries one and
/// the config does not already leave it off; else `overrides` as they are.
#[cfg(feature = "cerebras")]
fn without_vision(
    snapshot_dir: &Path,
    overrides: &runtime::engine::load::Overrides,
) -> runtime::engine::load::Overrides {
    use runtime::engine::load::{Platform, compose, identify};
    if overrides.off.iter().any(|part| part == "vision") {
        return overrides.clone();
    }
    let mut text = overrides.clone();
    text.off.push("vision".into());
    match identify(snapshot_dir, Platform::Cerebras)
        .and_then(|base| compose(&base, &text, Platform::Cerebras))
    {
        Ok(name) => {
            tracing::info!(deployment = name, "cerebras: the vision part left off");
            text
        }
        Err(_) => overrides.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    #[test]
    fn metal_checks_the_stated_context_limits_before_rounding() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path();
        let open = |max| {
            let cfg: config::EngineConfig = toml::from_str(&format!(
                "type = \"metal\"\ndevice = \"metal:0\"\nmin_context = 32\nmax_context = {max}"
            ))?;
            let opts = build_options(&cfg, Flavor::Metal)?;
            let overrides = Default::default();
            open_local_engine(&opts, p, p, p, 0, cfg.max_context, false, &overrides, None)
                .map(|(_, budgets, _, _)| budgets.max_context)
        };
        assert_eq!(open(32).unwrap(), 32);
        let error = open(31).expect_err("31/32 must be refused").to_string();
        assert!(error.contains("max_context` of 31 tokens"), "{error}");
        assert!(error.contains("min_context` of 32 tokens"), "{error}");
    }

    #[test]
    fn backend_every_case() {
        the_rungs_and_ladders_are_the_engines_to_derive();
        the_pool_budget_seats_by_state_slots_not_pages();
        an_engine_takes_an_artifact_or_a_snapshot_and_nothing_else();
        an_engine_without_a_disk_tier_is_handed_no_default_dir();
    }

    fn an_engine_without_a_disk_tier_is_handed_no_default_dir() {
        let dir = || Ok(PathBuf::from("/kv"));
        let open = engine::Residency {
            disk_kv_budget: None,
            ..engine::Residency::default()
        };
        let mut none = open.clone();
        default_disk_kv_dir(&mut none, false, None, dir).unwrap();
        assert_eq!(none.disk_kv_dir, None);

        let mut kept = open.clone();
        default_disk_kv_dir(&mut kept, true, Some(2), dir).unwrap();
        assert_eq!(kept.disk_kv_dir, Some(PathBuf::from("/kv/rank2")));

        let mut stated = engine::Residency {
            disk_kv_dir: Some(PathBuf::from("/mine")),
            ..open
        };
        default_disk_kv_dir(&mut stated, false, None, dir).unwrap();
        assert_eq!(stated.disk_kv_dir, Some(PathBuf::from("/mine")));
    }

    fn the_rungs_and_ladders_are_the_engines_to_derive() {
        let derived = cuda_budgets(None, None);
        assert_eq!(derived.max_tokens, 0, "the card's largest rung");
        assert_eq!(
            (derived.max_patches, derived.max_images),
            (None, None),
            "the patch ladder is derived"
        );
        assert_eq!((derived.max_voxels, derived.max_clips), (None, None));
    }

    fn the_pool_budget_seats_by_state_slots_not_pages() {
        let budgets = cuda_budgets(None, None);
        assert_eq!(budgets.page_size, 16);
        assert_eq!(budgets.max_context, 4096);
        assert_eq!(budgets.slots, 0, "the engine's chip sizes the slab");
        let capped = cuda_budgets(Some(2048), Some(32_768));
        assert_eq!(capped.max_context, 2048, "`[engine] max_context` caps it");
        assert_eq!(capped.context_from, engine::load::ContextFrom::Stated);
    }

    fn an_engine_takes_an_artifact_or_a_snapshot_and_nothing_else() {
        let tmp = tempfile::tempdir().unwrap();

        let artifact = tmp.path().join("model.zt");
        std::fs::write(&artifact, b"stand-in").unwrap();
        validate_snapshot_dir(&artifact).unwrap();

        let snapshot = tmp.path().join("snap");
        std::fs::create_dir(&snapshot).unwrap();
        validate_snapshot_dir(&snapshot).unwrap();

        let gguf = tmp.path().join("model.gguf");
        std::fs::write(&gguf, b"GGUF").unwrap();
        let error = validate_snapshot_dir(&gguf).unwrap_err().to_string();
        assert!(error.contains("ztensor import"), "{error}");

        let error = validate_snapshot_dir(&tmp.path().join("nope"))
            .unwrap_err()
            .to_string();
        assert!(error.contains("neither a .zt artifact"), "{error}");
    }
}

pub struct GroupEngine {
    pub deployment: String,
    pub caps: EngineCapabilities,
    pub facts: engine::LoadFacts,
    pub snapshot_dir: PathBuf,
    /// Where the disk tier's slot files are, when it has one.
    pub disk_kv_dir: Option<PathBuf>,
    pub backend: runtime::engine::EngineBox,
}

pub struct ModelEngines {
    pub groups: Vec<GroupEngine>,
}

/// The devices the worker's single model replica (`ShardGroup`) runs on.
/// Independent replicas and coupled `--ep E` ranks run as separate OS processes
/// rather than stacking multiple engines inside one worker.
pub fn calculate_topology(world_size: usize, tp_degree: usize) -> Result<Vec<Vec<usize>>> {
    if tp_degree == 0 {
        anyhow::bail!("tensor_parallel_size must be > 0");
    }
    if !world_size.is_multiple_of(tp_degree) {
        anyhow::bail!(
            "world_size ({world_size}) must be divisible by \
             tensor_parallel_size ({tp_degree})"
        );
    }
    let num_groups = world_size / tp_degree;
    if num_groups > 1 {
        anyhow::bail!(
            "[engine] device lists {world_size} devices with \
             tensor_parallel_size = {tp_degree}, which asks for \
             {num_groups} data-parallel replicas in one engine. A worker \
             serves one replica: run {num_groups} workers, \
             each with {tp_degree} device(s), and let pie-gateway spread requests \
             over them."
        );
    }
    Ok((0..num_groups)
        .map(|g| (g * tp_degree..(g + 1) * tp_degree).collect())
        .collect())
}

#[cfg_attr(
    not(feature = "backend-cuda"),
    allow(
        unused_variables,
        unreachable_code,
        reason = "with no `engine-*` feature `EngineOptions` is uninhabited, so \
                  every path that produces one diverges"
    )
)]
pub(crate) fn build_options(e: &config::EngineConfig, flavor: Flavor) -> Result<EngineOptions> {
    match flavor {
        #[cfg(feature = "backend-cuda")]
        Flavor::Cuda => {
            let mut c: CudaEngineOptions = e.options_as()?;
            let device = e
                .device
                .first()
                .ok_or_else(|| anyhow!("[engine] cuda requires at least one device"))?;
            c.device = device.clone();
            Ok(EngineOptions::Cuda(c))
        }
        #[cfg(all(feature = "metal", target_vendor = "apple"))]
        Flavor::Metal => {
            let p: MetalEngineOptions = e.options_as()?;
            Ok(EngineOptions::Metal(p))
        }
        #[cfg(feature = "vulkan")]
        Flavor::Vulkan => {
            let mut v: VulkanEngineOptions = e.options_as()?;
            v.device_index = device_index(&e.device, &["vulkan"])?;
            Ok(EngineOptions::Vulkan(v))
        }
        #[cfg(feature = "wgpu")]
        Flavor::Wgpu => {
            let mut w: WgpuEngineOptions = e.options_as()?;
            w.adapter_index = device_index(&e.device, &["wgpu"])?;
            Ok(EngineOptions::Wgpu(w))
        }
        #[cfg(feature = "xla")]
        Flavor::Xla => {
            let mut x: XlaEngineOptions = e.options_as()?;
            x.device_index = device_index(&e.device, &["tpu", "xla"])?;
            Ok(EngineOptions::Xla(x))
        }
        #[cfg(feature = "cerebras")]
        Flavor::Cerebras => {
            let c: CerebrasEngineOptions = e.options_as()?;
            Ok(EngineOptions::Cerebras(c))
        }
        #[cfg(feature = "net")]
        Flavor::Cpu => {
            let c: CpuEngineOptions = e.options_as()?;
            Ok(EngineOptions::Cpu(c))
        }
    }
}

#[cfg(test)]
mod topology_tests {
    use super::*;

    #[test]
    fn backend_1_every_case() {
        topology_rejects_dp_two();
        topology_rejects_indivisible();
        topology_rejects_zero_tp();
    }

    fn topology_rejects_dp_two() {
        let err = calculate_topology(2, 1).unwrap_err().to_string();
        assert!(err.contains("run 2 workers"), "got: {err}");
    }

    fn topology_rejects_indivisible() {
        let err = calculate_topology(3, 2).unwrap_err().to_string();
        assert!(err.contains("must be divisible"), "got: {err}");
    }

    fn topology_rejects_zero_tp() {
        let err = calculate_topology(4, 0).unwrap_err().to_string();
        assert!(err.contains("must be > 0"), "got: {err}");
    }

    /// A Metal rank serves a tensor-parallel group, once refused as "requires
    /// cuda"; a backend with no TP collective, and a group mixing backends,
    /// stay refused by name.
    #[cfg(feature = "net")]
    #[test]
    fn a_metal_rank_serves_a_tensor_parallel_group() {
        use poem_ir::Platform;
        assert!(local_gpu_rank_allowed(Platform::Metal, true));
        assert!(local_gpu_rank_allowed(Platform::Cuda, true));
        assert!(!local_gpu_rank_allowed(Platform::Vulkan, true));
        assert!(local_gpu_rank_allowed(Platform::Vulkan, false));

        let kinds = |ks: &[&str]| ks.iter().map(|k| (*k).to_string()).collect::<Vec<_>>();
        let platform = |ks: &[&str]| tp_group_platform(&kinds(ks));
        assert_eq!(platform(&["metal", "metal"]).unwrap(), Platform::Metal);
        assert_eq!(platform(&["cuda", "cuda"]).unwrap(), Platform::Cuda);
        let mixed = platform(&["metal", "cuda"]).unwrap_err().to_string();
        assert!(mixed.contains("share one backend"), "{mixed}");
        assert!(platform(&["vulkan", "vulkan"]).is_err());
    }

    /// Metal ranks on one host take the GPU collective (`MetalShm`) on the UDS
    /// coordinator; across hosts, or with a rank of another backend, they don't.
    #[cfg(feature = "net")]
    #[test]
    fn same_node_metal_ranks_take_the_metal_shm_collective() {
        use comm::CommTransportKind::{Shm, Tcp};
        let eps = |e: &[&str]| e.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
        let local = eps(&["local", "127.0.0.1:9100"]);
        assert!(same_node_metal_shm(&local, Shm, &eps(&["metal", "metal"])));
        assert!(!same_node_metal_shm(&local, Tcp, &eps(&["metal", "metal"])));
        assert!(!same_node_metal_shm(&local, Shm, &eps(&["metal", "cuda"])));
        assert!(!same_node_metal_shm(
            &eps(&["local", "local"]),
            Shm,
            &eps(&["metal", "metal"])
        ));
    }

    #[test]
    fn cross_host_tp_shards_do_not_use_local_uds_shm() {
        assert!(!tp_uses_uds_shm(false));
        assert_eq!(tp_uses_uds_shm(true), cfg!(unix));
    }

    /// Metal loopback ranks with no stated budget split the device's unified
    /// capacity; CUDA ranks keep the 8 GiB share of a discrete card. An 8B
    /// Metal rank's 8.9 GB of weights fits the share on a 48 GiB device.
    #[cfg(feature = "net")]
    #[test]
    fn metal_loopback_ranks_split_the_unified_capacity_cuda_keeps_8_gib() {
        use poem_ir::Platform::{Cuda, Metal};
        let gib = 1u64 << 30;
        assert_eq!(
            loopback_rank_default_budget(Metal, 2, Some(48 * gib)),
            Some(24 * gib)
        );
        assert_eq!(
            loopback_rank_default_budget(Cuda, 2, Some(48 * gib)),
            Some(8 * gib)
        );
        assert_eq!(loopback_rank_default_budget(Cuda, 2, None), Some(8 * gib));
        assert_eq!(loopback_rank_default_budget(Metal, 2, None), None);

        // An explicit --budget-device stands.
        let mut explicit = engine::Residency::default();
        explicit.device.budget = Some(10 * gib);
        cap_loopback_vram(
            &mut explicit,
            true,
            2,
            None,
            Metal,
            loopback_rank_default_budget(Metal, 2, Some(48 * gib)),
        );
        assert_eq!(explicit.device.budget, Some(10 * gib));
        let mut unstated = engine::Residency::default();
        cap_loopback_vram(
            &mut unstated,
            true,
            2,
            None,
            Metal,
            loopback_rank_default_budget(Metal, 2, Some(48 * gib)),
        );
        assert_eq!(unstated.device.budget, Some(24 * gib));
    }

    #[cfg(feature = "net")]
    #[test]
    fn cap_loopback_vram_partitions_shared_gpu_kv_without_starving_siblings() {
        use poem_ir::Platform::{Cuda, Metal};
        let eight = Some(8u64 << 30);
        let mut unbudgeted = engine::Residency::default();
        cap_loopback_vram(&mut unbudgeted, true, 2, Some(4096), Cuda, eight);
        assert_eq!(unbudgeted.device.budget, Some(8u64 << 30));
        assert_eq!(unbudgeted.device_kv_budget, Some((8u64 << 30) / 6));

        let mut explicit = engine::Residency::default();
        explicit.device.budget = Some(10u64 << 30);
        cap_loopback_vram(&mut explicit, true, 2, Some(4096), Cuda, eight);
        assert_eq!(explicit.device.budget, Some(10u64 << 30));
        assert_eq!(explicit.device_kv_budget, Some((10u64 << 30) / 6));

        // Unbounded context or cross-host (`all_loopback == false`) leaves kv budget unset.
        let mut wide = engine::Residency::default();
        wide.device.budget = Some(10u64 << 30);
        cap_loopback_vram(&mut wide, true, 2, None, Cuda, eight);
        assert_eq!(wide.device_kv_budget, None);

        let mut remote = engine::Residency::default();
        remote.device.budget = Some(10u64 << 30);
        cap_loopback_vram(&mut remote, false, 2, Some(4096), Cuda, eight);
        assert_eq!(remote.device_kv_budget, None);

        // A Metal rank's share is its whole bound: no kv budget beside it.
        let mut metal = engine::Residency::default();
        cap_loopback_vram(&mut metal, true, 2, Some(4096), Metal, Some(24u64 << 30));
        assert_eq!(metal.device.budget, Some(24u64 << 30));
        assert_eq!(metal.device_kv_budget, None);
    }

    #[test]
    fn ipv6_format_host_port_brackets_literals() {
        use std::net::{IpAddr, Ipv4Addr};
        assert_eq!(
            format_host_port(&IpAddr::V4(Ipv4Addr::new(192, 0, 2, 1)).to_string(), 9100),
            "192.0.2.1:9100"
        );
        assert_eq!(
            format_host_port(
                &IpAddr::V6("2001:db8::1".parse().unwrap()).to_string(),
                9100
            ),
            "[2001:db8::1]:9100"
        );
    }
}
