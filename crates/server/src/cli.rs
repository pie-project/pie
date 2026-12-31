//! Shared CLI startup, metrics, and config-synthesis helpers for `pie-server`
//! and `pie-worker`.

use std::net::{Ipv4Addr, SocketAddr};
use std::path::Path;
use std::process::ExitCode;

use anyhow::{Context, Result, bail};

use crate::Config;

// Every work queue a CUDA context may have, set before CUDA's first call
// reads the count and before any thread (the runtime's) runs: an
// expert-parallel group of four or eight ranks on one device needs more
// than the default eight, and refuses to wire without them.
#[cfg(all(target_os = "linux", feature = "backend-cuda"))]
#[used]
#[allow(unsafe_code)]
#[unsafe(link_section = ".init_array")]
static CUDA_WORK_QUEUES: extern "C" fn() = {
    extern "C" fn queues() {
        if std::env::var_os("CUDA_DEVICE_MAX_CONNECTIONS").is_none() {
            // SAFETY: a constructor, before main and before any thread.
            unsafe { std::env::set_var("CUDA_DEVICE_MAX_CONNECTIONS", "32") };
        }
    }
    queues
};

/// What the memory cgroup this process runs in has counted, as the host
/// reads its cgroups ([`engine::host_memory::counted`]): what a process's
/// watch ([`daemon::watch`]) reads at its start and its child's end.
#[must_use]
pub fn watched_memory() -> daemon::watch::Memory {
    let counted = engine::host_memory::counted();
    daemon::watch::Memory {
        oom_kills: counted.oom_kills,
        limit: counted.limit,
        peak: counted.peak,
    }
}

/// Installs process-wide startup globals (the `rustls` crypto provider and
/// linker retention for the Linux CUDA `.init_array` work-queue constructor).
pub fn install_process_globals() {
    #[cfg(all(target_os = "linux", feature = "backend-cuda"))]
    std::hint::black_box(&CUDA_WORK_QUEUES);
    let _ = rustls::crypto::ring::default_provider().install_default();
}

/// Builds the worker daemon Tokio multi-thread runtime with an 8 MiB worker
/// stack (matching embedded `Server::start`) and `worker_threads` workers.
pub fn build_tokio_runtime(worker_threads: usize) -> Result<tokio::runtime::Runtime> {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(worker_threads.max(1))
        .thread_stack_size(8 << 20)
        .enable_all()
        .build()
        .context("build tokio multi-thread runtime")
}

/// Enables the Reference-Floor (`PIE_NO_KERNELS=1`) mode before worker threads spawn.
pub fn enable_no_kernels() {
    #[allow(unsafe_code)]
    // SAFETY: called once at CLI startup before spawning any worker threads.
    unsafe {
        std::env::set_var("PIE_NO_KERNELS", "1");
    }
}

/// The bytes a size flag states: a size as the config writes one (`6GiB`), or
/// a bare count of bytes.
pub fn byte_size(text: &str) -> std::result::Result<u64, String> {
    match text.parse() {
        Ok(bytes) => Ok(bytes),
        Err(_) => text.parse::<crate::ByteSize>().map(|size| size.as_bytes()),
    }
}

/// Validates `--yield` and installs the fail-closed static CLI memory floor.
pub fn set_static_memory_floor(budget_device: Option<u64>, yield_ratio: Option<f32>) -> Result<()> {
    let floor_yield = yield_ratio.unwrap_or(runtime::policy::budgets::DEFAULT_STATIC_YIELD_RATIO);
    if !floor_yield.is_finite() || !(0.0..=1.0).contains(&floor_yield) {
        bail!("`--yield` must be a finite value in 0.0..=1.0, got {floor_yield}");
    }
    runtime::policy::budgets::set_static_floor(budget_device, floor_yield);
    Ok(())
}

/// Prometheus metrics callback for worker daemons.
pub fn worker_metrics() -> String {
    let load = |c: &std::sync::atomic::AtomicU64| c.load(std::sync::atomic::Ordering::Relaxed);
    let mut rows = String::from(
        "# HELP pie_plex_rows_enacted_total Worker policy rows the port enacted (set or cleared), by column.\n\
         # TYPE pie_plex_rows_enacted_total counter\n",
    );
    for (column, count) in runtime::policy::COLUMNS
        .iter()
        .zip(&runtime::policy::ROWS_ENACTED)
    {
        rows += &format!(
            "pie_plex_rows_enacted_total{{column=\"{column}\"}} {}\n",
            load(count)
        );
    }
    rows += "# HELP pie_plex_rows_passed_over_total Worker policy rows whose key named no process this worker could hold, by column.\n\
            # TYPE pie_plex_rows_passed_over_total counter\n";
    for (column, count) in runtime::policy::COLUMNS
        .iter()
        .zip(&runtime::policy::ROWS_PASSED_OVER)
    {
        rows += &format!(
            "pie_plex_rows_passed_over_total{{column=\"{column}\"}} {}\n",
            load(count)
        );
    }
    format!(
        "# HELP pie_kv_cached_from_below_tokens_total Prompt tokens served from cached KV brought back up from the host or disk tier.\n\
         # TYPE pie_kv_cached_from_below_tokens_total counter\n\
         pie_kv_cached_from_below_tokens_total {below}\n{rows}{waiting}",
        below = runtime::store::CACHED_FROM_BELOW_TOKENS.load(std::sync::atomic::Ordering::Relaxed),
        waiting = runtime::store::waiting::metrics(),
    )
}

/// [`exit_code`], as `main` answers it.
pub fn exit_status(error: &anyhow::Error) -> ExitCode {
    ExitCode::from(exit_code(error))
}

/// Exit status for a failed worker daemon: `3` when the device budget does not
/// hold the model (`engine::Error::DoesNotFit`), else `1`.
#[must_use]
pub fn exit_code(error: &anyhow::Error) -> u8 {
    let does_not_fit = error.chain().any(|cause| {
        matches!(
            cause.downcast_ref::<engine::Error>(),
            Some(engine::Error::DoesNotFit { .. })
        )
    });
    if does_not_fit { 3 } else { 1 }
}

/// Default engine kind compiled into this binary.
#[must_use]
pub fn default_engine_name() -> &'static str {
    if cfg!(feature = "cuda") || cfg!(feature = "rocm") {
        "cuda"
    } else if cfg!(all(feature = "metal", target_vendor = "apple")) {
        "metal"
    } else if cfg!(feature = "vulkan") {
        "vulkan"
    } else if cfg!(feature = "wgpu") {
        "wgpu"
    } else if cfg!(feature = "xla") {
        "xla"
    } else if cfg!(feature = "cerebras") {
        "cerebras"
    } else {
        "cpu"
    }
}

/// Common CLI engine/model overrides shared by `pie-server` and `pie-worker`.
#[derive(Debug, Clone, Default)]
pub struct CommonOverrides {
    /// The `.zt` artifact served (`--weights`).
    pub weights: Option<String>,
    /// The architecture serving it (`--arch qwen35.poem`).
    pub arch: Option<String>,
    /// Its arguments, each `KEY=VAL` (`-a size=4b`).
    pub args: Vec<String>,
    /// The driver mounted at `/` (`--driver chatml.wasm`): a file name or a
    /// path.
    pub driver: Option<String>,
    pub listen: Option<SocketAddr>,
    pub engine: Option<String>,
    pub devices: Vec<String>,
    pub max_context: Option<u32>,
    pub no_measure: bool,
    pub diag: Option<String>,
    pub budget_device: Option<u64>,
    pub budget_host: Option<u64>,
    pub yield_ratio: Option<f32>,
}

/// The model's name where nothing states one: the architecture's stem, else
/// the artifact's.
fn default_name(common: &CommonOverrides, weights: &str) -> String {
    let stem = |path: &str| {
        Path::new(path)
            .file_stem()
            .map_or_else(|| path.to_string(), |s| s.to_string_lossy().into_owned())
    };
    common.arch.as_deref().map_or_else(|| stem(weights), stem)
}

/// Synthesizes a minimal valid TOML configuration string when `-c / --config`
/// was not provided on the CLI.
pub fn synthesize_toml(common: &CommonOverrides, weights: &str) -> Result<String> {
    let engine = common.engine.as_deref().unwrap_or(default_engine_name());
    let devices: Vec<toml::Value> = if common.devices.is_empty() {
        vec![toml::Value::String(format!("{engine}:0"))]
    } else {
        common
            .devices
            .iter()
            .cloned()
            .map(toml::Value::String)
            .collect()
    };
    let listen = common
        .listen
        .unwrap_or_else(|| SocketAddr::from((Ipv4Addr::LOCALHOST, 8080)));

    let mut server = toml::Table::new();
    server.insert("listen".into(), toml::Value::String(listen.to_string()));

    let mut model = toml::Table::new();
    model.insert(
        "name".into(),
        toml::Value::String(default_name(common, weights)),
    );
    model.insert("weights".into(), toml::Value::String(weights.to_string()));

    let mut eng = toml::Table::new();
    eng.insert("type".into(), toml::Value::String(engine.to_string()));
    eng.insert("device".into(), toml::Value::Array(devices));
    if let Some(max_ctx) = common.max_context {
        eng.insert(
            "max_context".into(),
            toml::Value::Integer(i64::from(max_ctx)),
        );
    }
    if common.budget_device.is_some() || common.budget_host.is_some() {
        let mut mem = toml::Table::new();
        if let Some(bytes) = common.budget_device {
            mem.insert(
                "budget_device".into(),
                toml::Value::String(format!("{bytes}B")),
            );
        }
        if let Some(bytes) = common.budget_host {
            mem.insert(
                "budget_host".into(),
                toml::Value::String(format!("{bytes}B")),
            );
        }
        eng.insert("memory".into(), toml::Value::Table(mem));
    }

    let mut doc = toml::Table::new();
    doc.insert("server".into(), toml::Value::Table(server));
    doc.insert("model".into(), toml::Value::Table(model));
    doc.insert("engine".into(), toml::Value::Table(eng));
    toml::to_string(&doc).context("serialize synthesized CLI config")
}

/// Resolves the TOML configuration string for `pie-server` / `pie-worker`:
/// - When `--config` was omitted (`raw_config` empty), synthesizes a minimal
///   TOML document from `common` (requiring `--weights`).
/// - When `--config` was provided, leaves complete documents untouched (so
///   `serde` error line numbers remain exact), and backfills only missing
///   required `[server]`, `[model]`, or `[engine]` fields so partial configs
///   (e.g. `[runtime] cache_dir`, `[engine.memory]`, or `[model] weights` with
///   CLI `--engine`) compose cleanly with CLI flags.
pub fn prepare_toml(
    raw_config: &str,
    common: &CommonOverrides,
    missing_hint: &str,
) -> Result<String> {
    if raw_config.trim().is_empty() {
        let weights = common
            .weights
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("{missing_hint}"))?;
        return synthesize_toml(common, weights);
    }

    let Ok(mut doc) = toml::from_str::<toml::Table>(raw_config) else {
        return Ok(raw_config.to_string());
    };

    let has_str_key = |table_name: &str, key: &str, doc: &toml::Table| -> bool {
        doc.get(table_name)
            .and_then(toml::Value::as_table)
            .is_some_and(|t| t.contains_key(key))
    };

    let model_weights = common.weights.clone().or_else(|| {
        let tbl = doc.get("model")?.as_table()?;
        tbl.get("weights")
            .and_then(toml::Value::as_str)
            .map(str::to_string)
    });

    let engine_name = common
        .engine
        .clone()
        .or_else(|| {
            doc.get("engine")?
                .as_table()?
                .get("type")?
                .as_str()
                .map(str::to_string)
        })
        .unwrap_or_else(|| default_engine_name().to_string());

    let mut changed = false;

    if !has_str_key("server", "listen", &doc) {
        let listen = common
            .listen
            .unwrap_or_else(|| SocketAddr::from((Ipv4Addr::LOCALHOST, 8080)));
        if let Some(tbl) = doc
            .entry("server")
            .or_insert_with(|| toml::Value::Table(toml::Table::new()))
            .as_table_mut()
        {
            tbl.insert("listen".into(), toml::Value::String(listen.to_string()));
            changed = true;
        }
    }

    if let Some(weights) = model_weights
        && (!has_str_key("model", "weights", &doc) || !has_str_key("model", "name", &doc))
        && let Some(tbl) = doc
            .entry("model")
            .or_insert_with(|| toml::Value::Table(toml::Table::new()))
            .as_table_mut()
    {
        if !tbl.contains_key("weights") {
            tbl.insert("weights".into(), toml::Value::String(weights.clone()));
            changed = true;
        }
        if !tbl.contains_key("name") {
            let stated = tbl
                .get("arch")
                .and_then(toml::Value::as_str)
                .map(str::to_string);
            let common = CommonOverrides {
                arch: common.arch.clone().or(stated),
                ..CommonOverrides::default()
            };
            tbl.insert(
                "name".into(),
                toml::Value::String(default_name(&common, &weights)),
            );
            changed = true;
        }
    }

    if (!has_str_key("engine", "type", &doc) || !has_str_key("engine", "device", &doc))
        && let Some(tbl) = doc
            .entry("engine")
            .or_insert_with(|| toml::Value::Table(toml::Table::new()))
            .as_table_mut()
    {
        if !tbl.contains_key("type") {
            tbl.insert("type".into(), toml::Value::String(engine_name.clone()));
            changed = true;
        }
        if !tbl.contains_key("device") {
            let devices: Vec<toml::Value> = if common.devices.is_empty() {
                vec![toml::Value::String(format!("{engine_name}:0"))]
            } else {
                common
                    .devices
                    .iter()
                    .cloned()
                    .map(toml::Value::String)
                    .collect()
            };
            tbl.insert("device".into(), toml::Value::Array(devices));
            changed = true;
        }
    }

    if changed {
        toml::to_string(&doc).context("serialize merged CLI config")
    } else {
        Ok(raw_config.to_string())
    }
}

/// Parses `raw_config` (synthesizing or backfilling missing required fields via
/// [`prepare_toml`]) and applies [`CommonOverrides`] on top (`CLI > config`).
pub fn build_base_config(
    raw_config: &str,
    config_path: Option<&Path>,
    common: &CommonOverrides,
    missing_hint: &str,
) -> Result<Config> {
    let toml_str = prepare_toml(raw_config, common, missing_hint)?;
    let mut cfg = Config::parse_file(&toml_str, config_path)?;
    apply_common_overrides(&mut cfg, common)?;
    Ok(cfg)
}

/// Applies common CLI flags on top of a parsed [`Config`] (`CLI > config`).
pub fn apply_common_overrides(cfg: &mut Config, common: &CommonOverrides) -> Result<()> {
    if let Some(listen) = common.listen {
        cfg.server.listen = listen;
    }
    if let Some(weights) = &common.weights {
        cfg.model.weights = weights.clone();
        if cfg.model.name.is_empty() {
            cfg.model.name = default_name(common, weights);
        }
    }
    if let Some(arch) = &common.arch {
        cfg.model.arch = Some(arch.clone());
    }
    let args = runtime::arch::parse_args(&common.args).map_err(|why| anyhow::anyhow!(why))?;
    cfg.model.set_args(&args);
    // `--driver x.wasm` is the route `/`.
    if let Some(driver) = &common.driver {
        cfg.routes.insert(
            "/".to_string(),
            crate::config::RouteConfig::Driver(driver.clone()),
        );
    }
    if let Some(engine) = &common.engine {
        cfg.engine.kind = toml::Value::String(engine.clone())
            .try_into()
            .with_context(|| format!("invalid `--engine {engine}`"))?;
    }
    if !common.devices.is_empty() {
        cfg.engine.device = common.devices.clone();
    }
    if let Some(words) = common.diag.as_deref() {
        cfg.state_diagnostics(words)?;
    }
    if common.no_measure {
        cfg.skip_measuring()?;
    }
    if let Some(max_ctx) = common.max_context {
        cfg.engine.max_context = Some(max_ctx);
    }
    if let Some(bytes) = common.budget_device {
        cfg.engine.memory.set_budget_device_bytes(bytes);
    }
    if let Some(bytes) = common.budget_host {
        cfg.engine.memory.set_budget_host_bytes(bytes);
    }
    if let Some(y) = common.yield_ratio {
        cfg.engine.memory.yield_share = Some(f64::from(y));
    }
    Ok(())
}
