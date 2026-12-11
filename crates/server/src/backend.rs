pub mod flavor;

use std::path::Path;
use std::path::PathBuf;

#[cfg(any(feature = "backend-cuda", feature = "net", test))]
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
    home: &Path,
    cache_dir: &Path,
    measure: bool,
) -> Result<DeviceBoot> {
    let mut knobs = Knobs {
        profiles: Some(home.join("profiles")),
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
fn dump_device_boot(home: &Path, boot: &DeviceBoot, group_id: usize, rank: Option<usize>) {
    let dir = home.join("logs");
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
         `pie model import` writes the former"
    ))
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
pub(crate) fn metal_boot_doc(
    diagnostics: Option<&str>,
    home: &Path,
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
        "profiles = {}\ncache = {}\nmeasure = {measure}\n",
        toml::Value::String(home.join("profiles").display().to_string()),
        toml::Value::String(cache_dir.display().to_string()),
    ));
    boot_doc
}

#[cfg(feature = "vulkan")]
pub(crate) fn vulkan_boot_doc(
    device_index: u32,
    validation: bool,
    pipeline_cache: Option<&Path>,
    home: &Path,
    cache_dir: &Path,
    measure: bool,
) -> String {
    let cache = pipeline_cache
        .map(Path::to_path_buf)
        .unwrap_or_else(|| cache_dir.join("vulkan-pipelines.bin"));
    format!(
        "[vulkan]\ndevice_index = {device_index}\nvalidation = {validation}\npipeline_cache = {}\nprofiles = {}\nmeasure = {measure}\n",
        toml::Value::String(cache.display().to_string()),
        toml::Value::String(home.join("profiles").display().to_string()),
    )
}

#[cfg(feature = "wgpu")]
pub(crate) fn wgpu_boot_doc(
    adapter_index: u32,
    power_preference: &str,
    backends: Option<&str>,
    home: &Path,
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
        toml::Value::String(home.join("profiles").display().to_string()),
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
    home: &Path,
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
        home,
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
            let boot = device_boot(opts, home, cache_dir, measure)?;
            if opts.verbose {
                dump_device_boot(home, &boot, group_id, None);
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
            let boot_doc = metal_boot_doc(opts.diagnostics.as_deref(), home, cache_dir, measure);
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
                home,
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
                home,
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
                toml::Value::String(home.join("profiles").display().to_string()),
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
    home: &Path,
    group_id: usize,
    frames_in_flight: u8,
    residency: engine::Residency,
    max_context: Option<u32>,
    measure: bool,
    overrides: &runtime::engine::load::Overrides,
    opened: Option<DriverBox>,
) -> Result<GroupEngine> {
    let cache_dir = &crate::disk::engine_cache_dir(home);
    validate_snapshot_dir(snapshot_dir)?;

    #[cfg(feature = "net")]
    #[allow(irrefutable_let_patterns)]
    if let EngineOptions::Cpu(opts) = options {
        return create_cpu_shard_group(
            opts,
            snapshot_dir,
            home,
            1,
            &[1],
            &crate::config::PpStageCut::Balanced,
            &[],
            None,
            frames_in_flight,
            residency,
            max_context,
            overrides,
        );
    }

    let (raw_backend, budgets, platform, _kind) = open_local_engine(
        options,
        snapshot_dir,
        home,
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
    let mut backend: runtime::engine::EngineBox = Box::new(shard::group::ShardGroup::solo(
        shard::Shard::local(Box::new(
            shard::ShardCore::new(raw_backend)
                .with_snapshot_dir(crate::disk::shard_snapshot_dir(home))?,
        )),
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
fn load_optional_auth_token(
    endpoints: &[String],
    flag: &str,
    auth_token_file: Option<&Path>,
) -> Result<(bool, Option<String>)> {
    let has_remote = endpoints.iter().any(|s| s != "local");
    let token = if has_remote {
        let path = auth_token_file.ok_or_else(|| {
            anyhow!("--auth-token-file is required when {flag} names remote endpoints")
        })?;
        Some(shard::remote::load_auth_token_file(path).map_err(anyhow::Error::from)?)
    } else {
        None
    };
    Ok((has_remote, token))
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
fn is_loopback_endpoint(endpoint: &str) -> bool {
    endpoint == "local"
        || endpoint.starts_with("127.0.0.1:")
        || endpoint.starts_with("[::1]:")
        || endpoint.starts_with("localhost:")
}

#[cfg(any(feature = "net", test))]
fn derive_outbound_ip_for(endpoint: &str) -> Result<std::net::IpAddr> {
    use std::net::{Ipv4Addr, Ipv6Addr, SocketAddr, ToSocketAddrs, UdpSocket};
    let remote = endpoint
        .to_socket_addrs()
        .with_context(|| format!("resolve remote shard endpoint `{endpoint}`"))?
        .find(|addr| !addr.ip().is_loopback() && !addr.ip().is_unspecified())
        .ok_or_else(|| {
            anyhow!("remote shard endpoint `{endpoint}` resolved only to loopback or unspecified")
        })?;
    let unspecified = match remote {
        SocketAddr::V4(_) => SocketAddr::from((Ipv4Addr::UNSPECIFIED, 0)),
        SocketAddr::V6(_) => SocketAddr::from((Ipv6Addr::UNSPECIFIED, 0)),
    };
    let sock = UdpSocket::bind(unspecified)
        .map_err(|e| anyhow!("bind UDP route probe for `{endpoint}`: {e}"))?;
    sock.connect(remote)
        .map_err(|e| anyhow!("probe outbound route to `{endpoint}` ({remote}): {e}"))?;
    let local_ip = sock
        .local_addr()
        .map_err(|e| anyhow!("read local route address for `{endpoint}`: {e}"))?
        .ip();
    if local_ip.is_loopback() || local_ip.is_unspecified() {
        anyhow::bail!(
            "outbound route to remote endpoint `{endpoint}` resolved to non-routable local IP {local_ip}"
        );
    }
    Ok(local_ip)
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
fn env_nonempty(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

#[cfg(any(feature = "net", test))]
fn resolve_weight_stream_advertise_host(
    endpoint: &str,
    all_loopback: bool,
    weight_host_env: Option<&str>,
    comm_host_env: Option<&str>,
) -> Result<Option<String>> {
    if all_loopback {
        return Ok(None);
    }
    if let Some(host) = weight_host_env.filter(|s| !s.is_empty()) {
        return Ok(Some(host.to_string()));
    }
    if let Some(host) = comm_host_env.filter(|s| !s.is_empty()) {
        return Ok(Some(host.to_string()));
    }
    let ip = derive_outbound_ip_for(endpoint).map_err(|e| {
        anyhow!(
            "cannot auto-derive local advertise IP for remote weight stream to `{endpoint}` ({e}); \
             set PIE_WEIGHT_STREAM_ADVERTISE_HOST or PIE_COMM_ADVERTISE_HOST to a host/IP reachable from remote shards"
        )
    })?;
    Ok(Some(ip.to_string()))
}

#[cfg(any(feature = "net", test))]
fn resolve_comm_bind_and_advertise(
    endpoints: &[String],
    all_loopback: bool,
    bind_env: Option<std::net::SocketAddr>,
    adv_env: Option<std::net::SocketAddr>,
    host_env: Option<&str>,
    bind_env_name: &str,
    adv_env_name: &str,
) -> Result<(Option<std::net::SocketAddr>, Option<std::net::SocketAddr>)> {
    use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, ToSocketAddrs};
    if all_loopback {
        return Ok((bind_env, adv_env));
    }
    let adv_base = if let Some(sa) = adv_env {
        sa
    } else if let Some(host) = host_env.filter(|s| !s.is_empty()) {
        let ip = if let Ok(ip) = host.parse::<IpAddr>() {
            ip
        } else {
            (host, 0u16)
                .to_socket_addrs()
                .with_context(|| format!("resolve PIE_COMM_ADVERTISE_HOST `{host}`"))?
                .next()
                .map(|sa| sa.ip())
                .ok_or_else(|| anyhow!("PIE_COMM_ADVERTISE_HOST `{host}` resolved to no IP"))?
        };
        if ip.is_loopback() || ip.is_unspecified() {
            anyhow::bail!(
                "PIE_COMM_ADVERTISE_HOST `{host}` resolved to non-routable IP {ip}; \
                 set PIE_COMM_ADVERTISE_HOST or {adv_env_name} to an IP reachable from remote shards"
            );
        }
        SocketAddr::new(ip, 0)
    } else if let Some(sa) = bind_env
        && !sa.ip().is_unspecified()
        && !sa.ip().is_loopback()
    {
        sa
    } else {
        let remote_ep = endpoints
            .iter()
            .find(|ep| !is_loopback_endpoint(ep))
            .ok_or_else(|| {
                anyhow!(
                    "cross-host comm has no non-loopback peer; set {bind_env_name}, {adv_env_name}, or PIE_COMM_ADVERTISE_HOST"
                )
            })?;
        let ip = derive_outbound_ip_for(remote_ep).map_err(|e| {
            anyhow!(
                "cannot auto-derive local comm advertise IP for remote shard `{remote_ep}` ({e}); \
                 set PIE_COMM_ADVERTISE_HOST, {adv_env_name}, or {bind_env_name} to an address reachable from remote shards"
            )
        })?;
        SocketAddr::new(ip, 0)
    };

    let bind_base = bind_env.unwrap_or_else(|| match adv_base.ip() {
        IpAddr::V4(_) => SocketAddr::from((Ipv4Addr::UNSPECIFIED, 0)),
        IpAddr::V6(_) => SocketAddr::from((Ipv6Addr::UNSPECIFIED, 0)),
    });
    Ok((Some(bind_base), Some(adv_base)))
}

#[cfg(feature = "net")]
fn maybe_wrap_remote_checkpoint(
    endpoint: &str,
    checkpoint: &mut engine::load::Checkpoint,
    servers: &mut std::collections::HashMap<
        std::path::PathBuf,
        checkpoint::stream::SliceStreamServer,
    >,
    all_loopback: bool,
    auth_token: Option<&String>,
    model_tag: &str,
) -> Result<()> {
    if endpoint == "local" {
        return Ok(());
    }
    let engine::load::Checkpoint::Path(local_path) = checkpoint else {
        return Ok(());
    };
    if !local_path.is_file() {
        return Ok(());
    }
    let adv_host = resolve_weight_stream_advertise_host(
        endpoint,
        all_loopback,
        env_nonempty("PIE_WEIGHT_STREAM_ADVERTISE_HOST").as_deref(),
        env_nonempty("PIE_COMM_ADVERTISE_HOST").as_deref(),
    )?;
    let srv = match servers.entry(local_path.clone()) {
        std::collections::hash_map::Entry::Occupied(o) => o.into_mut(),
        std::collections::hash_map::Entry::Vacant(v) => {
            let bind_ip: std::net::IpAddr = if all_loopback {
                std::net::Ipv4Addr::LOCALHOST.into()
            } else if adv_host
                .as_deref()
                .and_then(|h| h.parse::<std::net::IpAddr>().ok())
                .is_some_and(|ip| ip.is_ipv6())
            {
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
    let stream_addr = match adv_host {
        Some(host) => format_host_port(&host, srv.addr().port()),
        None => srv.addr().to_string(),
    };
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
fn unified_device_capacity(platform: poem_ir::Platform) -> Option<u64> {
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
fn env_socket_addr(name: &str) -> Option<std::net::SocketAddr> {
    std::env::var(name).ok().and_then(|s| s.trim().parse().ok())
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
    // `TransportAddr` is TCP-only without Unix sockets (Windows).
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
        anyhow::bail!(
            "{label} comm coordinator bound {bound} with unspecified advertise IP {advertised}; \
             set PIE_COMM_ADVERTISE_HOST, PIE_PP_COMM_ADVERTISE, or PIE_TP_COMM_ADVERTISE"
        );
    }
    Ok((coord, advertised.to_string()))
}

/// Each stage's cut of its routed experts as `topo` states them: one a
/// stage, or none where every stage cuts them as products.
#[cfg(feature = "net")]
fn experts_per_stage(
    topo: Option<&crate::topology::ClusterTopology>,
    stages: u32,
) -> Result<Vec<poem_compiler::shard::infer::Experts>> {
    use crate::topology::StageExperts;
    use poem_compiler::shard::infer::Experts;
    let Some(topo) = topo else {
        return Ok(Vec::new());
    };
    let stated = topo.stage_experts();
    if stated.iter().all(|e| *e == StageExperts::Contract) {
        return Ok(Vec::new());
    }
    anyhow::ensure!(
        stated.len() == stages as usize,
        "the topology states the experts of {} stages, and the pipeline runs {stages}",
        stated.len()
    );
    Ok(stated
        .into_iter()
        .map(|e| match e {
            StageExperts::Contract => Experts::Contract,
            StageExperts::Cut => Experts::Cut,
        })
        .collect())
}

#[cfg(feature = "net")]
fn to_compiler_stage_cut(cut: &crate::config::PpStageCut) -> poem_compiler::project::StageCut {
    match cut {
        crate::config::PpStageCut::Balanced => poem_compiler::project::StageCut::Balanced,
        crate::config::PpStageCut::Weighted(w) => {
            poem_compiler::project::StageCut::Weighted(w.clone())
        }
        crate::config::PpStageCut::Explicit(c) => {
            poem_compiler::project::StageCut::Explicit(c.clone())
        }
    }
}

#[cfg(feature = "net")]
/// The coordinator address a stage at `endpoint` dials: `addr` (the one
/// address the coordinator advertises) with its host replaced by this host's
/// address on the route to that stage, where the address was derived rather
/// than set (`auto`). Hosts joined by point-to-point links (a Thunderbolt
/// ring: one subnet a cable) reach the coordinator only at the address on
/// their own link, so one advertised address cannot serve every stage; the
/// coordinator binds the unspecified address and each stage is handed the
/// address it routes to.
fn stage_view_of(addr: &str, endpoint: &str, auto: bool) -> String {
    if !auto || endpoint == "local" || is_loopback_endpoint(endpoint) {
        return addr.to_string();
    }
    let Ok(sa) = addr.parse::<std::net::SocketAddr>() else {
        return addr.to_string();
    };
    match derive_outbound_ip_for(endpoint) {
        Ok(ip) => std::net::SocketAddr::new(ip, sa.port()).to_string(),
        Err(_) => addr.to_string(),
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
#[allow(clippy::too_many_arguments)]
fn open_gpu_endpoints(
    endpoints: &[String],
    flag: &str,
    options: &EngineOptions,
    snapshot_dir: &Path,
    home: &Path,
    cache_dir: &Path,
    group_id: usize,
    max_context: Option<u32>,
    measure: bool,
    overrides: &runtime::engine::load::Overrides,
    auth_token: Option<&String>,
    tp_local: bool,
    remote_fallback_budgets: impl Fn() -> engine::Budgets,
) -> Result<OpenedEndpoints> {
    use shard::remote::RemoteConnectConfig;

    let mut shards = std::collections::BTreeMap::new();
    let mut kinds = Vec::with_capacity(endpoints.len());
    let mut budgets = Vec::with_capacity(endpoints.len());

    for (idx, endpoint) in endpoints.iter().enumerate() {
        let shard_id = idx as u32;
        if endpoint == "local" {
            let (eng, b, platform, kind) = open_local_engine(
                options,
                snapshot_dir,
                home,
                cache_dir,
                group_id,
                max_context,
                measure,
                overrides,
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
            let mut core = shard::ShardCore::new(eng)
                .with_snapshot_dir(crate::disk::shard_snapshot_dir(home))?;
            if let Some(tok) = auth_token {
                core = core.with_auth_token(tok.clone());
            }
            // A stage among others runs on a worker of its own, so the group
            // posts it waves (`ShardGroup::pipelined`) and its fire does not
            // hold the caller while the stages after it run.
            let shard = if endpoints.len() > 1 {
                shard::Shard::loopback(Box::new(core))
            } else {
                shard::Shard::local(Box::new(core))
            };
            shards.insert(shard_id, shard);
            kinds.push(kind.to_string());
            budgets.push(b);
        } else {
            let tok = auth_token.expect("validated auth token");
            let shard = shard::Shard::connect(endpoint, RemoteConnectConfig::new(tok.clone()))
                .map_err(|e| anyhow!("Shard::connect({endpoint}) for {flag} index {idx}: {e}"))?;
            let kind = shard.kind().to_string();
            // A remote stage loads at the ceiling its own engine states (a
            // metal shard's page and fire top), as a local stage of that
            // engine does: the stage trace is lowered with those budgets.
            let b = match (kind.as_str(), shard.fire_ceiling()) {
                #[cfg(feature = "backend-cuda")]
                ("cuda", _) => cuda_budgets(max_context, declared_context(snapshot_dir, overrides)),
                (_, Some(ceiling)) => budgets_of_ceiling(
                    ceiling,
                    max_context,
                    declared_context(snapshot_dir, overrides),
                ),
                _ => remote_fallback_budgets(),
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
        anyhow::bail!("--tp-shards ranks must share one backend: {first} and {other}");
    }
    match first {
        "cuda" => Ok(poem_ir::Platform::Cuda),
        "metal" => Ok(poem_ir::Platform::Metal),
        other => {
            anyhow::bail!("--tp-shards rank backend {other} has no tensor-parallel collective")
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
    pp: u32,
    tp: u32,
    stages: Vec<engine::wire::StageAssignment>,
    shard_plans: std::collections::BTreeMap<u32, engine::wire::ShardLoadPlan>,
    shards: std::collections::BTreeMap<u32, shard::Shard>,
    coords: Vec<comm::HostCoordinator>,
    deployment: String,
    whole_facts: Option<poem_ir::Facts>,
    snapshot_dir: &Path,
    clamp_stages: bool,
    customize: impl FnOnce(&mut engine::Loaded),
) -> Result<GroupEngine> {
    let plan = engine::wire::ShardGroupPlan {
        replica_id: 0,
        mesh: engine::wire::MeshDims {
            dp: 1,
            ep: 1,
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
        disk_kv_dir: None,
        backend: Box::new(group),
    })
}

/// Opens a `PP x TP_s` CPU [`shard::group::ShardGroup`] over `backend-cpu` loopback
/// and/or remote TLS 1.3 [`shard::Shard::connect`] shards for real end-to-end serving.
/// Supports both uneven PP (`stage_cut`) and non-uniform per-stage TP (`tp_per_stage`).
#[cfg(feature = "net")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn create_cpu_shard_group(
    opts: &CpuEngineOptions,
    snapshot_dir: &Path,
    home: &Path,
    pp_degree: usize,
    tp_per_stage: &[u32],
    stage_cut: &crate::config::PpStageCut,
    pp_shards: &[String],
    auth_token_file: Option<&Path>,
    frames_in_flight: u8,
    residency: engine::Residency,
    max_context: Option<u32>,
    overrides: &runtime::engine::load::Overrides,
) -> Result<GroupEngine> {
    use std::collections::BTreeMap;

    use backend_cpu::exchange::MeshComm;
    use comm::{CommChannelConfig, CommConfig, CommGroupKind, CommTransportKind};
    use engine::wire::{CommId, ShardCoord, ShardHandshake, ShardLoadPlan, StageAssignment};
    use poem_compiler::project::{MeshPlan, project_all_stages};
    use shard::remote::RemoteConnectConfig;

    let cache_dir = &crate::disk::engine_cache_dir(home);
    validate_snapshot_dir(snapshot_dir)?;

    let pp = u32::try_from(pp_degree.max(1)).context("pp_degree fits u32")?;
    let tp_per_stage: Vec<u32> = if tp_per_stage.is_empty() {
        vec![1u32; pp as usize]
    } else {
        if tp_per_stage.len() != pp as usize {
            anyhow::bail!(
                "tp_per_stage lists {} stages, expected {pp}",
                tp_per_stage.len()
            );
        }
        tp_per_stage.to_vec()
    };
    let stage_endpoints: Vec<Vec<String>> = if pp_shards.is_empty() {
        tp_per_stage
            .iter()
            .map(|&t| vec!["local".to_string(); t as usize])
            .collect()
    } else {
        let parsed = crate::config::parse_pp_stage_shards(pp_shards)?;
        if parsed.len() != pp as usize {
            anyhow::bail!("--pp-shards lists {} stages, expected {pp}", parsed.len());
        }
        parsed
    };
    let flat_endpoints: Vec<String> = stage_endpoints
        .iter()
        .flat_map(|stage| stage.iter().cloned())
        .collect();
    let (has_remote, auth_token) =
        load_optional_auth_token(&flat_endpoints, "--pp-shards", auth_token_file)?;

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
        max_context: max_context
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
            snapshot_dir,
            cache_dir,
            budgets,
            residency,
            poem_ir::Platform::Cuda,
            frames_in_flight.max(u8::try_from(pp).unwrap_or(u8::MAX)),
            overrides,
        )?
    } else {
        load_request_unlowered(
            snapshot_dir,
            cache_dir,
            budgets,
            residency,
            poem_ir::Platform::Cuda,
            frames_in_flight.max(u8::try_from(pp).unwrap_or(u8::MAX)),
            overrides,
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
        let mut mesh_plan = MeshPlan::new(pp, tp_per_stage[0], 1)
            .with_stage_cuts(to_compiler_stage_cut(stage_cut))
            .with_tp_per_stage(tp_per_stage.clone());
        if let Some(n) =
            runtime::engine::load::expected_layers(snapshot_dir, &base_request.trace.name)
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

    let mut edge_coords = Vec::new();
    let mut edge_addrs = Vec::new();
    let mut stage_tp_addrs: Vec<Option<String>> = vec![None; pp as usize];
    let mut overlay_addr = None;
    if has_remote && (pp > 1 || max_tp > 1) {
        let all_loopback = all_loopback_endpoints(&flat_endpoints);
        let (pp_bind, pp_adv) = resolve_comm_bind_and_advertise(
            &flat_endpoints,
            all_loopback,
            env_socket_addr("PIE_PP_COMM_BIND"),
            env_socket_addr("PIE_PP_COMM_ADVERTISE"),
            env_nonempty("PIE_COMM_ADVERTISE_HOST").as_deref(),
            "PIE_PP_COMM_BIND",
            "PIE_PP_COMM_ADVERTISE",
        )?;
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
                ep_rank: 0,
                ep_size: 1,
                pp_stage: s,
                pp_size: pp,
                tp_rank: t,
                tp_size: tp_s,
            };
            let mut comm_cfg = CommConfig::default();
            if has_remote && (pp > 1 || max_tp > 1) {
                if let Some(tp_addr) = &stage_tp_addrs[s as usize] {
                    comm_cfg.channels.push(CommChannelConfig {
                        id: CommId::DEFAULT_TP,
                        kind: CommGroupKind::Tp,
                        transport: CommTransportKind::Tcp,
                        world_size: tp_s,
                        local_rank: t,
                        peers: all_other_peers(tp_s, t, tp_addr),
                        auth: auth.clone(),
                        topology: comm::CommTopology::Star,
                        listen_addr: None,
                    });
                }
                if pp > 1 {
                    push_pp_edge_channels(
                        &mut comm_cfg.channels,
                        s,
                        pp,
                        t,
                        &tp_per_stage,
                        &edge_addrs,
                        CommTransportKind::Tcp,
                        &auth,
                    );
                }
                if let Some(ov_addr) = &overlay_addr {
                    let ov_peers = if coord.owns_eta() {
                        all_other_peers(total_shards, eta_rank, ov_addr)
                    } else {
                        vec![peer_endpoint(eta_rank, ov_addr)]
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
                let tok = auth_token.as_ref().expect("validated auth token");
                shard::Shard::connect(endpoint, RemoteConnectConfig::new(tok.clone())).map_err(
                    |e| anyhow!("Shard::connect({endpoint}) for stage {s} rank {t}: {e}"),
                )?
            };
            shards.insert(shard_id, shard);
        }
    }

    let base_steps = base_request.steps;
    open_group_engine(
        &format!("cpu pp={pp} tp={tp_per_stage:?}"),
        pp,
        max_tp,
        stages_plan,
        shard_plans,
        shards,
        edge_coords,
        deployment,
        Some(whole_facts),
        snapshot_dir,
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

#[cfg(any(feature = "net", test))]
fn all_loopback_endpoints(endpoints: &[String]) -> bool {
    endpoints.iter().all(|s| is_loopback_endpoint(s))
}

/// Whether `--tp-shards` should bind a local Unix UDS+SHM comm coordinator.
/// Cross-host TP endpoints MUST bind TCP so remote ranks can reach the coordinator.
#[cfg(any(feature = "net", test))]
fn tp_uses_uds_shm(all_loopback: bool) -> bool {
    cfg!(unix) && all_loopback
}

#[cfg(feature = "net")]
fn extract_endpoint_host(endpoint: &str) -> String {
    if let Some(rest) = endpoint.strip_prefix('[')
        && let Some((host, _)) = rest.split_once(']')
    {
        return host.to_string();
    }
    if endpoint.matches(':').count() == 1 {
        endpoint
            .split_once(':')
            .map_or_else(|| endpoint.to_string(), |(h, _)| h.to_string())
    } else {
        endpoint.to_string()
    }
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
        cluster_topo: Option<&crate::topology::ClusterTopology>,
        stage_endpoints: &[Vec<String>],
        stage_shard_ids: &[Vec<u32>],
        shards: &std::collections::BTreeMap<u32, shard::Shard>,
        pp_topology: crate::topology::PpTopologyKind,
        all_loopback: bool,
    ) -> Result<Self> {
        use std::collections::BTreeMap;
        use std::net::TcpListener;

        let topo = match cluster_topo {
            Some(t) => t.clone(),
            None => crate::topology::ClusterTopology::from_stage_endpoints(
                stage_endpoints,
                pp_topology,
                all_loopback,
            ),
        };
        if topo.stages.len() != stage_endpoints.len() {
            anyhow::bail!(
                "cluster topology has {} stages, expected {}",
                topo.stages.len(),
                stage_endpoints.len()
            );
        }

        // Hold bound ephemeral listeners until all loopback ports are probed so
        // no two nodes or PP bridge edges can ever receive the same port.
        let mut held_listeners: Vec<TcpListener> = Vec::new();
        let mut probe_unique_loopback_port = || -> Result<u16> {
            let l =
                TcpListener::bind("127.0.0.1:0").context("probe free loopback P2P data port")?;
            let port = l.local_addr()?.port();
            held_listeners.push(l);
            Ok(port)
        };

        let first_remote_ep = stage_endpoints
            .iter()
            .flat_map(|s| s.iter())
            .find(|ep| ep.as_str() != "local")
            .cloned();

        let mut node_ports = BTreeMap::new();
        let mut default_ips = BTreeMap::new();
        for (s_idx, st) in topo.stages.iter().enumerate() {
            for (t_idx, name) in st.members.iter().enumerate() {
                let sid = stage_shard_ids[s_idx][t_idx];
                let sh = &shards[&sid];
                let port = if let Some(p) = topo.nodes[name].data_port {
                    p
                } else if let Some(p) = sh.data_port() {
                    p
                } else if all_loopback {
                    probe_unique_loopback_port()?
                } else {
                    topo.node_base_data_port(name, None)
                };
                node_ports.insert(name.clone(), port);

                let ip = if let Some(adv) = sh.comm_advertise().first() {
                    adv.clone()
                } else if topo.nodes[name].shard != "local" {
                    extract_endpoint_host(&topo.nodes[name].shard)
                } else if all_loopback {
                    "127.0.0.1".to_string()
                } else if let Some(env_host) = env_nonempty("PIE_COMM_ADVERTISE_HOST") {
                    env_host
                } else if let Some(ref remote_ep) = first_remote_ep {
                    derive_outbound_ip_for(remote_ep)?.to_string()
                } else {
                    "127.0.0.1".to_string()
                };
                default_ips.insert(name.clone(), ip);
            }
        }

        let mut edge_ports = Vec::with_capacity(topo.stages.len().saturating_sub(1));
        for edge_idx in 0..topo.stages.len().saturating_sub(1) {
            let dst_name = &topo.stages[edge_idx + 1].members[0];
            let dst_sid = stage_shard_ids[edge_idx + 1][0];
            let has_explicit_port =
                topo.nodes[dst_name].data_port.is_some() || shards[&dst_sid].data_port().is_some();
            let port = if has_explicit_port || !all_loopback {
                node_ports[dst_name].saturating_add(1 + edge_idx as u16)
            } else {
                probe_unique_loopback_port()?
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

/// Opens a heterogeneous GPU/mixed `PP` (and optional per-stage `TP x PP`)
/// [`shard::group::ShardGroup`] over local and/or remote TLS 1.3
/// [`shard::Shard::connect`] shards (`--pp-shards`).
#[cfg(feature = "net")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn create_gpu_pp_shard_group(
    options: &EngineOptions,
    snapshot_dir: &Path,
    home: &Path,
    group_id: usize,
    pp_shards: &[String],
    stage_cut: &crate::config::PpStageCut,
    pp_topology: crate::topology::PpTopologyKind,
    cluster_topo: Option<&crate::topology::ClusterTopology>,
    auth_token_file: Option<&Path>,
    frames_in_flight: u8,
    mut residency: engine::Residency,
    max_context: Option<u32>,
    measure: bool,
    overrides: &runtime::engine::load::Overrides,
) -> Result<GroupEngine> {
    use std::collections::{BTreeMap, HashMap};

    use comm::{CommChannelConfig, CommConfig, CommGroupKind, CommTransportKind};
    #[cfg(unix)]
    use comm::{HandshakePolicy, HostCoordinator};
    use engine::wire::{CommId, ShardCoord, ShardHandshake, ShardLoadPlan, StageAssignment};
    use poem_compiler::project::{MeshPlan, project_all_stages};

    let cache_dir = &crate::disk::engine_cache_dir(home);
    validate_snapshot_dir(snapshot_dir)?;
    let stage_endpoints = crate::config::parse_pp_stage_shards(pp_shards)?;
    let pp = u32::try_from(stage_endpoints.len()).context("pp_shards fits u32")?;
    let tp_per_stage: Vec<u32> = stage_endpoints
        .iter()
        .map(|s| u32::try_from(s.len()).context("stage TP fits u32"))
        .collect::<Result<_>>()?;
    // One stage is a pipeline only as a group of ranks the projection
    // lowers (a topology's lone stage cutting its experts).
    if pp < 2 && tp_per_stage.iter().all(|&tp| tp < 2) {
        anyhow::bail!("--pp-shards requires at least 2 stages, or a stage of 2 ranks, got {pp}");
    }
    let max_tp = tp_per_stage.iter().copied().max().unwrap_or(1);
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

    let (_has_remote, auth_token) =
        load_optional_auth_token(&flat_endpoints, "--pp-shards", auth_token_file)?;
    let all_loopback = all_loopback_endpoints(&flat_endpoints);

    let use_p2p = cluster_topo.is_some()
        || matches!(
            pp_topology,
            crate::topology::PpTopologyKind::FullMesh | crate::topology::PpTopologyKind::Ring
        );

    let mut edge_coords = Vec::new();
    let mut edge_addrs = Vec::new();
    let mut port_offset = 0u16;
    // The advertised host was derived (no advertise or bind address set):
    // each remote stage is handed this host's address on its own route.
    let per_stage_advertise = !use_p2p
        && !all_loopback
        && env_socket_addr("PIE_PP_COMM_ADVERTISE").is_none()
        && env_nonempty("PIE_COMM_ADVERTISE_HOST").is_none()
        && env_socket_addr("PIE_PP_COMM_BIND")
            .is_none_or(|sa| sa.ip().is_unspecified() || sa.ip().is_loopback());
    let (pp_bind, pp_adv) = if use_p2p {
        (None, None)
    } else {
        let (bind, adv) = resolve_comm_bind_and_advertise(
            &flat_endpoints,
            all_loopback,
            env_socket_addr("PIE_PP_COMM_BIND"),
            env_socket_addr("PIE_PP_COMM_ADVERTISE"),
            env_nonempty("PIE_COMM_ADVERTISE_HOST").as_deref(),
            "PIE_PP_COMM_BIND",
            "PIE_PP_COMM_ADVERTISE",
        )?;
        for edge_idx in 0..(pp - 1) {
            let edge_world = 1 + tp_per_stage[(edge_idx + 1) as usize];
            let (coord, addr) = bind_tcp_coord(
                bind,
                adv,
                port_offset,
                CommId(100 + edge_idx),
                edge_world,
                auth_token.as_ref(),
                "GPU PP edge",
            )?;
            port_offset += 1;
            edge_addrs.push(addr);
            edge_coords.push(coord);
        }
        (bind, adv)
    };

    let OpenedEndpoints {
        shards,
        kinds: flat_kinds,
        budgets: flat_budgets,
    } = open_gpu_endpoints(
        &flat_endpoints,
        "--pp-shards",
        options,
        snapshot_dir,
        home,
        cache_dir,
        group_id,
        max_context,
        measure,
        overrides,
        auth_token.as_ref(),
        false,
        || {
            let defaults = engine::Budgets::default();
            let page_size = engine::load::CUDA_PAGE_SIZE;
            engine::Budgets {
                max_lanes: 64,
                max_tokens: 512,
                buckets: Vec::new(),
                max_adapters: 0,
                page_size,
                max_context: max_context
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
        },
    )?;
    let platform = loopback_platform(&flat_kinds);
    cap_loopback_vram(
        &mut residency,
        all_loopback,
        total_shards,
        max_context,
        platform,
        loopback_rank_default_budget(platform, total_shards, unified_device_capacity(platform)),
    );

    // Build either direct P2P channels (no central star hub) or legacy star/IPC coordinators.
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
        let plan = P2pPlan::build(
            cluster_topo,
            &stage_endpoints,
            &stage_shard_ids,
            &shards,
            pp_topology,
            all_loopback,
        )?;
        tracing::info!(
            pp,
            tp_per_stage = ?tp_per_stage,
            links = plan.topo.links.len(),
            star_hubs = 0usize,
            "configured direct P2P GPU PP fabric (BridgeBroadcast + decentralized stage TP)"
        );
        Some(plan)
    } else {
        for s in 0..pp {
            let tp_s = tp_per_stage[s as usize];
            if tp_s <= 1 {
                continue;
            }
            let s_ids = &stage_shard_ids[s as usize];
            let s_kinds: Vec<String> = s_ids
                .iter()
                .map(|&id| flat_kinds[id as usize].clone())
                .collect();
            let _ = tp_group_platform(&s_kinds)?;
            let s_eps = &stage_endpoints[s as usize];
            let s_loopback = all_loopback_endpoints(s_eps);
            let (tp_coord, tp_transport, tp_addr) =
                if same_node_cuda_ipc(s_eps, s_loopback, &s_kinds) {
                    let (coord, addr) = bind_tcp_coord(
                        pp_bind,
                        pp_adv,
                        port_offset,
                        CommId::DEFAULT_TP,
                        tp_s,
                        auth_token.as_ref(),
                        "GPU PP stage TP (GPU IPC)",
                    )?;
                    port_offset += 1;
                    (coord, GPU_IPC, addr)
                } else if tp_uses_uds_shm(s_loopback) {
                    #[cfg(unix)]
                    {
                        let mut policy = HandshakePolicy::open_loopback(CommId::DEFAULT_TP, tp_s);
                        if let Some(tok) = &auth_token {
                            policy = policy.with_shared_secret("shard-auth", tok.clone());
                        }
                        let base_dir = std::env::temp_dir().join(format!(
                            "pie-pptp-shm-{}-{group_id}-s{s}-{}",
                            std::process::id(),
                            std::time::SystemTime::now()
                                .duration_since(std::time::UNIX_EPOCH)
                                .map_or(0, |d| d.as_nanos())
                        ));
                        let coord =
                            HostCoordinator::bind_uds(base_dir.join("tp.sock"), policy, None)
                                .map_err(|e| {
                                    anyhow!("bind GPU PP stage {s} TP UDS coordinator: {e}")
                                })?;
                        let addr_str = comm::format_transport_addr(coord.addr());
                        let kind = if same_node_metal_shm(s_eps, CommTransportKind::Shm, &s_kinds) {
                            CommTransportKind::MetalShm
                        } else {
                            CommTransportKind::Shm
                        };
                        (coord, kind, addr_str)
                    }
                    #[cfg(not(unix))]
                    unreachable!("tp_uses_uds_shm is false on non-unix")
                } else {
                    let (tp_bind, tp_adv) = resolve_comm_bind_and_advertise(
                        s_eps,
                        s_loopback,
                        env_socket_addr("PIE_TP_COMM_BIND").or(pp_bind),
                        env_socket_addr("PIE_TP_COMM_ADVERTISE").or(pp_adv),
                        env_nonempty("PIE_COMM_ADVERTISE_HOST").as_deref(),
                        "PIE_TP_COMM_BIND",
                        "PIE_TP_COMM_ADVERTISE",
                    )?;
                    let (coord, addr) = bind_tcp_coord(
                        tp_bind,
                        tp_adv,
                        port_offset,
                        CommId::DEFAULT_TP,
                        tp_s,
                        auth_token.as_ref(),
                        "GPU PP stage TP (TCP)",
                    )?;
                    port_offset += 1;
                    (coord, CommTransportKind::Tcp, addr)
                };
            edge_coords.push(tp_coord);
            stage_tp_comms[s as usize] = Some((tp_transport, tp_addr));
        }
        None
    };

    let same_node_gpu_ipc =
        !use_p2p && same_node_cuda_ipc(&flat_endpoints, all_loopback, &flat_kinds);
    let pp_transport = if same_node_gpu_ipc {
        GPU_IPC
    } else {
        CommTransportKind::Tcp
    };
    let overlay_addr = if same_node_gpu_ipc {
        let (ov_coord, addr) = bind_tcp_coord(
            None,
            None,
            0,
            CommId(200),
            total_shards,
            auth_token.as_ref(),
            "GPU PP overlay",
        )?;
        edge_coords.push(ov_coord);
        Some(addr)
    } else {
        None
    };
    let eta_rank = stage_shard_ids[(pp - 1) as usize][0];

    let experts_per_stage = experts_per_stage(cluster_topo, pp)?;
    let mesh_plan = MeshPlan::new(pp, 1, 1)
        .with_stage_cuts(to_compiler_stage_cut(stage_cut))
        .with_tp_per_stage(tp_per_stage.clone())
        .with_experts_per_stage(experts_per_stage.clone());
    let mut projected_by_platform = HashMap::new();
    let mut stages_plan = Vec::with_capacity(pp as usize);
    let mut shard_plans = BTreeMap::new();
    let mut deployment = String::new();
    let mut whole_facts = None;
    let auth = comm_auth(auth_token.as_ref());
    let mut _weight_streams = std::collections::HashMap::new();

    for s in 0..pp {
        let tp_s = tp_per_stage[s as usize];
        let first_sid = stage_shard_ids[s as usize][0];
        let kind = &flat_kinds[first_sid as usize];
        let platform = match kind.as_str() {
            "vulkan" => poem_ir::Platform::Vulkan,
            "wgpu" => poem_ir::Platform::Wgpu,
            "metal" => poem_ir::Platform::Metal,
            _ => poem_ir::Platform::Cuda,
        };
        let mut stage_res = residency.clone();
        stage_res.disk_kv_budget = Some(0);
        if kind == "metal" {
            stage_res.host_kv_budget = None;
        }
        if let std::collections::hash_map::Entry::Vacant(entry) =
            projected_by_platform.entry(platform)
        {
            // `project_all_stages` lowers (joins, shards, tiles) the whole
            // trace itself: hand it the unlowered one, else its legs join twice
            // (Inkling's `qkv` joined again with `r_proj`, a plane no import
            // stores).
            let base_req = load_request_unlowered(
                snapshot_dir,
                cache_dir,
                flat_budgets[first_sid as usize].clone(),
                stage_res.clone(),
                platform,
                frames_in_flight.max(u8::try_from(pp).unwrap_or(u8::MAX)),
                overrides,
            )?;
            let global_analysis = poem_ir::GlobalAnalysis::from_trace(&base_req.trace).ok();
            let mut stage_mesh_plan = mesh_plan.clone();
            if let Some(n) =
                runtime::engine::load::expected_layers(snapshot_dir, &base_req.trace.name)
            {
                stage_mesh_plan = stage_mesh_plan.with_expected_layers(n);
            }
            let projected = project_all_stages(&base_req.trace, &stage_mesh_plan).map_err(|e| {
                anyhow!("project_all_stages(pp={pp}, tp={tp_per_stage:?}, stage={s}, {kind}): {e}")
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
        if experts_per_stage.get(s as usize) == Some(&poem_compiler::shard::infer::Experts::Cut) {
            let uncut = poem_compiler::shard::infer::uncut_banks(&ps.trace);
            if !uncut.is_empty() {
                tracing::warn!(
                    stage = s,
                    tp = tp_s,
                    banks = ?uncut,
                    "the stage cuts its experts, and its ranks cannot split these banks' \
                     experts evenly: they are cut as products"
                );
            }
        }
        stages_plan.push(StageAssignment {
            pp_stage: s,
            tp_size: tp_s,
            layer_start: ps.stage.layer_start,
            layer_end: ps.stage.layer_end,
            shard_ids: stage_shard_ids[s as usize].clone(),
            backend_kind: kind.clone(),
        });

        for t in 0..tp_s {
            let sid = stage_shard_ids[s as usize][t as usize];
            let mut comm_cfg = CommConfig::default();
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
            } else {
                let endpoint = &stage_endpoints[s as usize][t as usize];
                let view = |addr: &str| stage_view_of(addr, endpoint, per_stage_advertise);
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
                let stage_edge_addrs: Vec<String> = edge_addrs.iter().map(|a| view(a)).collect();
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
                if let Some(ov_addr) = &overlay_addr {
                    comm_cfg.overlay_root = Some(eta_rank);
                    push_overlay_channel(
                        &mut comm_cfg.channels,
                        total_shards,
                        sid,
                        all_other_peers(total_shards, sid, &view(ov_addr)),
                        GPU_IPC,
                        &auth,
                    );
                }
            }
            // A stage loads at the budgets its platform's base trace was
            // lowered with (the first stage of that platform's), not its
            // endpoint's own: a remote shard states no ceiling before it
            // opens, so its endpoint budgets are a fallback that would not
            // match the trace (page size, fire top).
            let mut req = base_req.clone();
            req.residency = stage_res.clone();
            req.trace = ps.trace.clone();
            maybe_wrap_remote_checkpoint(
                &stage_endpoints[s as usize][t as usize],
                &mut req.checkpoint,
                &mut _weight_streams,
                all_loopback,
                auth_token.as_ref(),
                &ps.trace.name,
            )?;
            shard_plans.insert(
                sid,
                ShardLoadPlan {
                    handshake: ShardHandshake::default(),
                    coord: ShardCoord {
                        dp_rank: 0,
                        ep_rank: 0,
                        ep_size: 1,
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

    open_group_engine(
        &format!("gpu pp={pp} tp={tp_per_stage:?}"),
        pp,
        max_tp,
        stages_plan,
        shard_plans,
        shards,
        edge_coords,
        deployment,
        whole_facts,
        snapshot_dir,
        true,
        |_| {},
    )
}

/// Opens a multi-process GPU `TP` [`shard::group::ShardGroup`] over local and/or
/// remote TLS 1.3 [`shard::Shard::connect`] shards (`--tp-shards`).
#[cfg(feature = "net")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn create_gpu_tp_shard_group(
    options: &EngineOptions,
    snapshot_dir: &Path,
    home: &Path,
    group_id: usize,
    tp_shards: &[String],
    pp_topology: crate::topology::PpTopologyKind,
    cluster_topo: Option<&crate::topology::ClusterTopology>,
    auth_token_file: Option<&Path>,
    frames_in_flight: u8,
    mut residency: engine::Residency,
    max_context: Option<u32>,
    measure: bool,
    overrides: &runtime::engine::load::Overrides,
) -> Result<GroupEngine> {
    use std::collections::BTreeMap;

    use comm::{CommChannelConfig, CommConfig, CommGroupKind, CommTransportKind};
    #[cfg(unix)]
    use comm::{HandshakePolicy, HostCoordinator};
    use engine::wire::{CommId, ShardCoord, ShardHandshake, ShardLoadPlan, StageAssignment};

    let cache_dir = &crate::disk::engine_cache_dir(home);
    validate_snapshot_dir(snapshot_dir)?;
    let tp = u32::try_from(tp_shards.len()).context("tp_shards fits u32")?;
    if tp < 2 {
        anyhow::bail!("--tp-shards requires at least 2 ranks, got {tp}");
    }
    // A lone group serves the trace its deployment lowers, which cuts the
    // experts as products: a stage's `experts = "cut"` is a pipeline's.
    anyhow::ensure!(
        experts_per_stage(cluster_topo, 1)?.is_empty(),
        "the topology cuts a stage's experts (`experts = \"cut\"`), which a pipeline's \
         stages read (two or more `[[stages]]`); a lone tensor-parallel group cuts them \
         as products"
    );
    let (_has_remote, auth_token) =
        load_optional_auth_token(tp_shards, "--tp-shards", auth_token_file)?;
    let all_loopback = all_loopback_endpoints(tp_shards);
    let use_p2p = cluster_topo.is_some()
        || matches!(
            pp_topology,
            crate::topology::PpTopologyKind::FullMesh | crate::topology::PpTopologyKind::Ring
        );

    let mut tp_coords = Vec::new();
    let (tp_transport, tp_addr_str) = if use_p2p {
        (CommTransportKind::Tcp, String::new())
    } else if tp_uses_uds_shm(all_loopback) {
        #[cfg(unix)]
        {
            let mut policy = HandshakePolicy::open_loopback(CommId::DEFAULT_TP, tp);
            if let Some(tok) = &auth_token {
                policy = policy.with_shared_secret("shard-auth", tok.clone());
            }
            let base_dir = std::env::temp_dir().join(format!(
                "pie-tp-shm-{}-{group_id}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |d| d.as_nanos())
            ));
            let coord = HostCoordinator::bind_uds(base_dir.join("tp.sock"), policy, None)
                .map_err(|e| anyhow!("bind GPU TP UDS comm coordinator: {e}"))?;
            let addr_str = comm::format_transport_addr(coord.addr());
            tp_coords.push(coord);
            (CommTransportKind::Shm, addr_str)
        }
        #[cfg(not(unix))]
        unreachable!("tp_uses_uds_shm is false on non-unix")
    } else {
        let (bind_base, adv_base) = resolve_comm_bind_and_advertise(
            tp_shards,
            all_loopback,
            env_socket_addr("PIE_TP_COMM_BIND"),
            env_socket_addr("PIE_TP_COMM_ADVERTISE"),
            env_nonempty("PIE_COMM_ADVERTISE_HOST").as_deref(),
            "PIE_TP_COMM_BIND",
            "PIE_TP_COMM_ADVERTISE",
        )?;
        let (coord, addr) = bind_tcp_coord(
            bind_base,
            adv_base,
            0,
            CommId::DEFAULT_TP,
            tp,
            auth_token.as_ref(),
            "GPU TP TCP",
        )?;
        tp_coords.push(coord);
        (CommTransportKind::Tcp, addr)
    };

    let OpenedEndpoints {
        shards,
        kinds: rank_kinds,
        budgets: rank_budgets,
    } = open_gpu_endpoints(
        tp_shards,
        "--tp-shards",
        options,
        snapshot_dir,
        home,
        cache_dir,
        group_id,
        max_context,
        measure,
        overrides,
        auth_token.as_ref(),
        true,
        engine::Budgets::default,
    )?;

    let platform = tp_group_platform(&rank_kinds)?;
    let default_cap = loopback_rank_default_budget(platform, tp, unified_device_capacity(platform));
    cap_loopback_vram(
        &mut residency,
        all_loopback,
        tp,
        max_context,
        platform,
        default_cap,
    );
    let mut stage_res = residency;
    stage_res.disk_kv_budget = Some(0);
    if platform == poem_ir::Platform::Metal {
        stage_res.host_kv_budget = None;
    }
    let mut tp_overrides = overrides.clone();
    tp_overrides.tp = Some(tp);
    let base_req = load_request(
        snapshot_dir,
        cache_dir,
        rank_budgets[0].clone(),
        stage_res,
        platform,
        frames_in_flight,
        &tp_overrides,
    )?;
    let deployment = base_req.trace.name.clone();
    let whole_facts = base_req.trace.facts.clone();
    let global_analysis = poem_ir::GlobalAnalysis::from_trace(&base_req.trace).ok();
    let layer_count = global_analysis.as_ref().map_or(0, |ga| ga.decoder_layers);

    let auth = comm_auth(auth_token.as_ref());
    let p2p_plan = if use_p2p {
        let stage_eps = vec![tp_shards.to_vec()];
        let stage_sids = vec![(0..tp).collect()];
        let plan = P2pPlan::build(
            cluster_topo,
            &stage_eps,
            &stage_sids,
            &shards,
            pp_topology,
            all_loopback,
        )?;
        tracing::info!(
            tp,
            stage_topology = %plan.topo.effective_stage_tp_topology(0),
            links = plan.topo.links.len(),
            star_hubs = 0usize,
            "configured direct P2P GPU TP fabric"
        );
        Some(plan)
    } else {
        None
    };

    let effective_tp_transport = if use_p2p {
        CommTransportKind::Tcp
    } else if same_node_cuda_ipc(tp_shards, all_loopback, &rank_kinds) {
        GPU_IPC
    } else if same_node_metal_shm(tp_shards, tp_transport, &rank_kinds) {
        CommTransportKind::MetalShm
    } else {
        tp_transport
    };
    // A GPU collective takes the TP channel; host overlay feedback rides its
    // own channel: CUDA IPC's in its slab, Metal's over the host bridge.
    let overlay_transport = match effective_tp_transport {
        GPU_IPC => Some(GPU_IPC),
        CommTransportKind::MetalShm => Some(CommTransportKind::Tcp),
        _ => None,
    };

    let tp_overlay_addr = if overlay_transport.is_some() {
        let (ov_coord, addr) = bind_tcp_coord(
            None,
            None,
            0,
            CommId(200),
            tp,
            auth_token.as_ref(),
            "GPU TP overlay",
        )?;
        tp_coords.push(ov_coord);
        Some(addr)
    } else {
        None
    };

    let mut shard_plans = BTreeMap::new();
    let mut _weight_streams = std::collections::HashMap::new();
    for t in 0..tp {
        let mut comm_cfg = CommConfig::default();
        if let Some(plan) = &p2p_plan {
            let default_ip = |node: &str| plan.default_ip(node);
            let tp_transport = plan.topo.stage_transport(0, &rank_kinds);
            comm_cfg.channels.push(plan.topo.build_stage_tp_channel(
                0,
                t as usize,
                &plan.node_ports,
                &default_ip,
                tp_transport,
                &auth,
            )?);
        } else {
            comm_cfg.channels.push(CommChannelConfig {
                id: CommId::DEFAULT_TP,
                kind: CommGroupKind::Tp,
                transport: effective_tp_transport,
                world_size: tp,
                local_rank: t,
                peers: all_other_peers(tp, t, &tp_addr_str),
                auth: auth.clone(),
                topology: comm::CommTopology::Star,
                listen_addr: None,
            });
            if let (Some(ov_addr), Some(ov_transport)) = (&tp_overlay_addr, overlay_transport) {
                push_overlay_channel(
                    &mut comm_cfg.channels,
                    tp,
                    t,
                    all_other_peers(tp, t, ov_addr),
                    ov_transport,
                    &auth,
                );
            }
        }
        let mut req = base_req.clone();
        req.budgets = rank_budgets[t as usize].clone();
        maybe_wrap_remote_checkpoint(
            &tp_shards[t as usize],
            &mut req.checkpoint,
            &mut _weight_streams,
            all_loopback,
            auth_token.as_ref(),
            &deployment,
        )?;
        shard_plans.insert(
            t,
            ShardLoadPlan {
                handshake: ShardHandshake::default(),
                coord: ShardCoord {
                    dp_rank: 0,
                    ep_rank: 0,
                    ep_size: 1,
                    pp_stage: 0,
                    pp_size: 1,
                    tp_rank: t,
                    tp_size: tp,
                },
                request: req,
                comm: comm_cfg,
                global_analysis: global_analysis.clone(),
            },
        );
    }

    open_group_engine(
        &format!("gpu tp={tp}"),
        1,
        tp,
        vec![StageAssignment {
            pp_stage: 0,
            tp_size: tp,
            layer_start: 0,
            layer_end: layer_count,
            shard_ids: (0..tp).collect(),
            backend_kind: rank_kinds[0].clone(),
        }],
        shard_plans,
        shards,
        tp_coords,
        deployment,
        Some(whole_facts),
        snapshot_dir,
        false,
        |_| {},
    )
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
        assert!(error.contains("pie model import"), "{error}");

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
/// Multi-replica `--dp G` and coupled `--ep E` groups spawn separate Runtime
/// OS processes rather than stacking multiple engines inside one worker.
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
             serves one replica: run {num_groups} workers (`--dp {num_groups}`), \
             each with {tp_degree} device(s), and let the gateway spread requests \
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

    /// A Metal rank serves a tensor-parallel group (`--tp-shards local,...`),
    /// once refused as "requires cuda"; a backend with no TP collective, and a
    /// group mixing backends, stay refused by name.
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
        let local = vec!["local".to_string(), "127.0.0.1:9100".to_string()];
        let remote = vec!["local".to_string(), "10.0.0.2:9100".to_string()];
        assert!(all_loopback_endpoints(&local));
        assert!(!all_loopback_endpoints(&remote));
        assert!(!tp_uses_uds_shm(all_loopback_endpoints(&remote)));
        assert_eq!(tp_uses_uds_shm(all_loopback_endpoints(&local)), cfg!(unix));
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
    fn cross_host_comm_and_weight_stream_bind_advertise_defaults() {
        use std::net::{IpAddr, Ipv4Addr, SocketAddr};

        // 1. Loopback endpoints keep default loopback bind/advertise (`None`).
        let local_eps = vec!["local".to_string(), "127.0.0.1:9100".to_string()];
        let (bind, adv) = resolve_comm_bind_and_advertise(
            &local_eps,
            true,
            None,
            None,
            None,
            "PIE_PP_COMM_BIND",
            "PIE_PP_COMM_ADVERTISE",
        )
        .unwrap();
        assert_eq!((bind, adv), (None, None));
        assert_eq!(
            resolve_weight_stream_advertise_host("127.0.0.1:9100", true, None, None).unwrap(),
            None
        );

        // 2. Explicit env overrides win for cross-host endpoints.
        let remote_eps = vec!["local".to_string(), "192.0.2.10:9100".to_string()];
        let explicit_adv = SocketAddr::from(([198, 51, 100, 7], 9500));
        let (bind, adv) = resolve_comm_bind_and_advertise(
            &remote_eps,
            false,
            None,
            Some(explicit_adv),
            None,
            "PIE_PP_COMM_BIND",
            "PIE_PP_COMM_ADVERTISE",
        )
        .unwrap();
        assert_eq!(bind, Some(SocketAddr::from((Ipv4Addr::UNSPECIFIED, 0))));
        assert_eq!(adv, Some(explicit_adv));

        let (bind, adv) = resolve_comm_bind_and_advertise(
            &remote_eps,
            false,
            None,
            None,
            Some("198.51.100.8"),
            "PIE_PP_COMM_BIND",
            "PIE_PP_COMM_ADVERTISE",
        )
        .unwrap();
        assert_eq!(bind, Some(SocketAddr::from((Ipv4Addr::UNSPECIFIED, 0))));
        assert_eq!(adv, Some(SocketAddr::from(([198, 51, 100, 8], 0))));

        assert_eq!(
            resolve_weight_stream_advertise_host(
                "192.0.2.10:9100",
                false,
                Some("198.51.100.9"),
                Some("198.51.100.8"),
            )
            .unwrap(),
            Some("198.51.100.9".to_string())
        );

        // 3. Cross-host without env overrides either auto-derives a routable
        //    non-loopback IP (binding 0.0.0.0:0 / [::]:0) or fails early naming
        //    the exact env vars — never silently falling back to 127.0.0.1.
        match resolve_comm_bind_and_advertise(
            &remote_eps,
            false,
            None,
            None,
            None,
            "PIE_PP_COMM_BIND",
            "PIE_PP_COMM_ADVERTISE",
        ) {
            Ok((Some(b), Some(a))) => {
                assert!(
                    b.ip().is_unspecified(),
                    "expected unspecified bind, got {b}"
                );
                assert!(
                    !a.ip().is_loopback() && !a.ip().is_unspecified(),
                    "expected routable advertise IP, got {a}"
                );
            }
            Ok(other) => panic!("unexpected loopback/empty cross-host result: {other:?}"),
            Err(e) => {
                let msg = e.to_string();
                assert!(msg.contains("PIE_COMM_ADVERTISE_HOST"), "{msg}");
                assert!(msg.contains("PIE_PP_COMM_ADVERTISE"), "{msg}");
                assert!(msg.contains("PIE_PP_COMM_BIND"), "{msg}");
            }
        }

        // 4. Unroutable/unresolvable cross-host endpoint fails early naming env vars.
        let bad_eps = vec!["local".to_string(), "nonexistent.invalid:9100".to_string()];
        let comm_err = resolve_comm_bind_and_advertise(
            &bad_eps,
            false,
            None,
            None,
            None,
            "PIE_PP_COMM_BIND",
            "PIE_PP_COMM_ADVERTISE",
        )
        .unwrap_err()
        .to_string();
        assert!(comm_err.contains("PIE_COMM_ADVERTISE_HOST"), "{comm_err}");
        assert!(comm_err.contains("PIE_PP_COMM_BIND"), "{comm_err}");
        assert!(comm_err.contains("PIE_PP_COMM_ADVERTISE"), "{comm_err}");

        let stream_err =
            resolve_weight_stream_advertise_host("nonexistent.invalid:9100", false, None, None)
                .unwrap_err()
                .to_string();
        assert!(
            stream_err.contains("PIE_WEIGHT_STREAM_ADVERTISE_HOST"),
            "{stream_err}"
        );
        assert!(
            stream_err.contains("PIE_COMM_ADVERTISE_HOST"),
            "{stream_err}"
        );

        // 5. Loopback PIE_COMM_ADVERTISE_HOST is refused for cross-host endpoints.
        let lo_err = resolve_comm_bind_and_advertise(
            &remote_eps,
            false,
            None,
            None,
            Some("127.0.0.1"),
            "PIE_PP_COMM_BIND",
            "PIE_PP_COMM_ADVERTISE",
        )
        .unwrap_err()
        .to_string();
        assert!(lo_err.contains("PIE_COMM_ADVERTISE_HOST"), "{lo_err}");

        // 6. IPv6 formatting brackets literal addresses.
        assert_eq!(
            format_host_port(
                &IpAddr::V6("2001:db8::1".parse().unwrap()).to_string(),
                9100
            ),
            "[2001:db8::1]:9100"
        );
    }
}
