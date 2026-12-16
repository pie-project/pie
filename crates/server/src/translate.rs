use std::path::Path;

use anyhow::Result;
use runtime::inferlet::driver::Driver;

use crate::backend::ModelEngines;
use crate::config;

/// The page size the runtime keys on when no engine reports one.
pub const ENGINELESS_PAGE_SIZE: u32 = 16;

pub fn build(
    user: &config::Config,
    builtins: Vec<runtime::bootstrap::BuiltinProgram>,
    engines: ModelEngines,
    metadata: runtime::model::ModelMetadata,
    driver: Option<Driver>,
) -> Result<runtime::bootstrap::Config> {
    if engines.groups.is_empty() {
        anyhow::bail!(
            "internal: model {:?} has zero native engines; \
             expected at least one engine per model",
            user.model.name,
        );
    }
    let model = build_model(user, engines, metadata)?;
    runtime_config(user, builtins, model, driver)
}

/// A runtime with no engine over `artifact`, keyed by its stamped `deployment`.
pub fn build_without_engine(
    user: &config::Config,
    builtins: Vec<runtime::bootstrap::BuiltinProgram>,
    artifact: &Path,
    deployment: &str,
    metadata: runtime::model::ModelMetadata,
    driver: Option<Driver>,
) -> Result<runtime::bootstrap::Config> {
    let model = runtime::bootstrap::ModelConfig {
        memory_yield: user.engine.memory.yields()?,
        name: user.model.name.clone(),
        model_id: deployment.to_string(),
        kv_page_size: ENGINELESS_PAGE_SIZE as usize,
        tokenizer_path: artifact.to_path_buf(),
        metadata,
        engines: Vec::new(),
        scheduler: scheduler(&user.runtime, 0),
        media_device: media_device(&user.engine),
    };
    runtime_config(user, builtins, model, driver)
}

/// The driver `[model] driver` binds, where it names one.
///
/// # Errors
///
/// There is no such driver, or what it names is no component; or
/// `driver_args` is stated with no driver to read it, but in the browser,
/// whose page installs the program they are for.
pub fn configured_driver(model: &config::ModelConfig) -> Result<Option<Driver>> {
    let Some(name) = &model.driver else {
        anyhow::ensure!(
            cfg!(target_arch = "wasm32") || model.driver_args.is_none(),
            "model.driver_args: knobs of no driver; name it by `[model] driver` or `--driver`"
        );
        return Ok(None);
    };
    driver(name, model.driver_args_json()?).map(Some)
}

/// The driver `spec` names with `args` as its knobs: a path's component, or a
/// name's, from where pie's drivers lie ([`daemon::paths::driver_component`]).
#[cfg(not(target_arch = "wasm32"))]
fn driver(spec: &str, args: serde_json::Value) -> Result<Driver> {
    let (path, component) = daemon::paths::driver_component(spec)?;
    let (component, source) = held(spec, component, &path.display())?;
    tracing::info!(driver = spec, path = %path.display(), "the driver of the HTTP API routes");
    Ok(Driver {
        name: spec.to_string(),
        component,
        source,
        args,
    })
}

/// `component`, read from `from` for the driver `spec`, held for the process
/// with its digest: a process binds one driver.
fn held(
    spec: &str,
    component: Vec<u8>,
    from: &dyn std::fmt::Display,
) -> Result<(&'static [u8], &'static str)> {
    anyhow::ensure!(
        component.starts_with(b"\0asm\x0d\0\x01\0"),
        "driver `{spec}`: {from} is not a WebAssembly component"
    );
    let source = blake3::hash(&component).to_hex().to_string();
    Ok((component.leak(), source.leak()))
}

/// The drivers a browser's bundle ships as files beside it, by name, and
/// what fetches one of them for a boot that binds it.
#[cfg(target_arch = "wasm32")]
type Shipped = (Vec<String>, fn(&str) -> Result<Vec<u8>, String>);

#[cfg(target_arch = "wasm32")]
static SHIPPED: std::sync::Mutex<Option<Shipped>> = std::sync::Mutex::new(None);

/// The browser's drivers: `names`, each fetched by `fetch` once a boot binds
/// it, and only then.
#[cfg(target_arch = "wasm32")]
pub fn ship_drivers(names: Vec<String>, fetch: fn(&str) -> Result<Vec<u8>, String>) {
    *SHIPPED.lock().expect("the drivers' lock is poisoned") = Some((names, fetch));
}

/// The driver the bundle ships by the name `spec`, fetched the first time a
/// boot binds it.
#[cfg(target_arch = "wasm32")]
fn driver(spec: &str, args: serde_json::Value) -> Result<Driver> {
    type Fetched = std::collections::BTreeMap<String, (&'static [u8], &'static str)>;
    static FETCHED: std::sync::Mutex<Fetched> = std::sync::Mutex::new(Fetched::new());
    let (names, fetch) = SHIPPED
        .lock()
        .expect("the drivers' lock is poisoned")
        .clone()
        .ok_or_else(|| anyhow::anyhow!("driver `{spec}`: the page ships no drivers"))?;
    anyhow::ensure!(
        names.iter().any(|name| name == spec),
        "driver `{spec}`: no such driver; the page ships {}",
        names.join(", ")
    );
    let known = FETCHED
        .lock()
        .expect("the drivers' lock is poisoned")
        .get(spec)
        .copied();
    let (component, source) = match known {
        Some(held) => held,
        None => {
            let component = fetch(spec).map_err(|why| anyhow::anyhow!("driver `{spec}`: {why}"))?;
            let fetched = held(spec, component, &format_args!("{spec}.wasm"))?;
            FETCHED
                .lock()
                .expect("the drivers' lock is poisoned")
                .insert(spec.to_string(), fetched);
            fetched
        }
    };
    tracing::info!(driver = spec, "the driver of the API routes");
    Ok(Driver {
        name: spec.to_string(),
        component,
        source,
        args,
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn program_of(builtin: &builtins::Builtin) -> runtime::bootstrap::BuiltinProgram {
    runtime::bootstrap::BuiltinProgram {
        name: builtin.name,
        component: builtin.component,
        source: builtin.source,
    }
}

/// Every built-in inferlet, as `pie serve` registers them. The browser
/// registers none, so a wasm32 build carries none.
#[cfg(not(target_arch = "wasm32"))]
pub fn builtins() -> Vec<runtime::bootstrap::BuiltinProgram> {
    builtins::all().iter().map(program_of).collect()
}

fn runtime_config(
    user: &config::Config,
    builtin_programs: Vec<runtime::bootstrap::BuiltinProgram>,
    model: runtime::bootstrap::ModelConfig,
    driver: Option<Driver>,
) -> Result<runtime::bootstrap::Config> {
    #[cfg(not(target_arch = "wasm32"))]
    let policy = {
        let spec = &user.runtime.worker_policy;
        Some((spec.clone(), daemon::paths::policy_component(spec)?.into()))
    };
    // The browser runs no policy.
    #[cfg(target_arch = "wasm32")]
    let policy = None;

    // The API routes run the driver configured, and nothing else.
    let served = runtime::catalog::served_program();
    let mut driver_hint = None;
    if let Some(served) = served.as_ref().filter(|_| driver.is_none()) {
        let entry = Path::new(served.origin_name()).file_stem().map_or_else(
            || served.origin_name().into(),
            |stem| stem.to_string_lossy(),
        );
        let (hint, readme) = unbound_hint(&entry);
        let readme = readme.map(|path| path.display().to_string());
        tracing::warn!(
            readme,
            "{}: the HTTP API routes answer 404. {hint}",
            client::NO_DRIVER
        );
        driver_hint = Some(hint);
    } else if driver.is_none() {
        tracing::warn!(
            "{}: the HTTP API routes answer 404; drivers/README.md lists each model's",
            client::NO_DRIVER
        );
    }
    let builtin_programs = runtime::inferlet::driver::route(builtin_programs, driver.as_ref());
    let driver_args = match driver {
        Some(driver) => Some(driver.args),
        None if user.model.driver_args.is_some() => Some(user.model.driver_args_json()?),
        None => None,
    };

    let cache_dir = user.effective_cache_dir();
    #[cfg(not(target_arch = "wasm32"))]
    let compile_cache_dir = Some(cache_dir.join("wasmtime"));
    #[cfg(target_arch = "wasm32")]
    let compile_cache_dir = {
        let _ = cache_dir;
        None
    };

    Ok(runtime::bootstrap::Config {
        host: user.server.listen.ip().to_string(),
        port: user.server.listen.port(),
        inferlets_dir: user.runtime.inferlets_dir.clone(),
        snapshots: user
            .runtime
            .snapshot_dir
            .as_ref()
            .map(|dir| (dir.clone(), user.runtime.snapshot_budget.as_bytes())),
        builtin_programs,
        driver_args,
        driver_hint,
        verbose: user.server.verbose,
        log_dir: None,
        telemetry: runtime::bootstrap::TelemetryConfig {
            enabled: user.telemetry.endpoint.is_some(),
            endpoint: user.telemetry.endpoint.clone().unwrap_or_default(),
            service_name: user.telemetry.service_name.clone(),
        },
        runtime: runtime::bootstrap::RuntimeConfig {
            worker_threads: user.server.worker_threads,
            wasm_max_instances: user.sandbox.max_instances,
            wasm_max_memory_mb: user.sandbox.max_memory.as_mib() as usize,
            wasm_warm_memory_mb: user.sandbox.warm_memory.as_mib() as usize,
            wasm_warm_slots: user.sandbox.warm_slots,
            allow_fs: user.sandbox.allow_fs,
            fs_scratch_dir: user.sandbox.scratch_dir.clone(),
            allow_network: user.sandbox.allow_network,
            network_allowed_hosts: user.sandbox.network_allowed_hosts.clone(),
            max_upload_mb: user.server.max_upload.as_mib() as usize,
            allow_upload: user.server.allow_upload,
            allow_weight_reload: user.server.allow_weight_reload,
            prefix_caching: user.runtime.prefix_caching,
            languages_dir: user.runtime.languages_dir.clone(),
            compile_cache_dir,
        },
        model,
        skip_tracing: true,
        max_concurrent_processes: user.runtime.max_concurrent_processes,
        policy,
    })
}

/// What a server with no driver says of the one model entry `entry` takes,
/// and the drivers' README it read that from: the README's table is read as
/// data ([`listed`]), so a model is named nowhere here.
#[cfg(not(target_arch = "wasm32"))]
fn unbound_hint(entry: &str) -> (String, Option<std::path::PathBuf>) {
    let readme = daemon::paths::drivers_readme();
    let text = readme
        .as_ref()
        .and_then(|path| std::fs::read_to_string(path).ok());
    (hint(entry, text.as_deref()), readme)
}

/// The browser's page installs its driver: it has no README to read.
#[cfg(target_arch = "wasm32")]
fn unbound_hint(entry: &str) -> (String, Option<std::path::PathBuf>) {
    (hint(entry, None), None)
}

/// What the drivers' README (`readme`, where there is one) lists for
/// `entry`, said as the configuration states it.
fn hint(entry: &str, readme: Option<&str>) -> String {
    match readme.map(|text| listed(text, entry)) {
        Some(Some(lines)) => format!(
            "drivers/README.md lists {} under `[model]` for `{entry}`",
            lines
                .iter()
                .map(|line| format!("`{line}`"))
                .collect::<Vec<_>>()
                .join(" and ")
        ),
        Some(None) => {
            format!("drivers/README.md lists no driver for `{entry}`; its table names each model's")
        }
        None => "drivers/README.md lists each model's".into(),
    }
}

/// The lines `readme`'s table gives `entry` (`driver = "…"`, and
/// `driver_args = { … }` where it takes any), where it has a row.
fn listed(readme: &str, entry: &str) -> Option<Vec<String>> {
    let head = format!("| `{entry}` |");
    let row = readme.lines().find(|line| line.starts_with(&head))?;
    let lines: Vec<String> = row
        .trim()
        .trim_matches('|')
        .split(" | ")
        .skip(1)
        .map(|cell| cell.trim().trim_matches('`').replace("\\|", "|"))
        .filter(|cell| !cell.is_empty())
        .collect();
    (!lines.is_empty()).then_some(lines)
}

/// The runtime's scheduler knobs; `engine_depth`: the engine's preferred dispatch depth (0: none).
fn scheduler(
    runtime: &config::RuntimeConfig,
    engine_depth: u32,
) -> runtime::bootstrap::SchedulerConfig {
    let c = runtime::bootstrap::SchedulerConfig {
        frame_size: runtime.frame_size,
        frame_dispatch_depth: runtime.dispatch_depth(engine_depth),
    };
    tracing::info!(
        frame_size = c.frame_size,
        frame_dispatch_depth = c.frame_dispatch_depth,
        "runtime frames"
    );
    c
}

fn build_model(
    user: &config::Config,
    engines: ModelEngines,
    metadata: runtime::model::ModelMetadata,
) -> Result<runtime::bootstrap::ModelConfig> {
    let (m, runtime) = (&user.model, &user.runtime);
    let group0_caps = engines.groups[0].caps.clone();
    let snapshot_dir = engines.groups[0].snapshot_dir.clone();
    let engines_facts = engines.groups[0].facts.trace_name.clone();
    // Where its tokenizer is read from, unless the artifact carries it.
    let tokenizer_path = snapshot_dir.clone();

    let engines = engines
        .groups
        .into_iter()
        .enumerate()
        .map(|(group, g)| {
            let disk_kept = kept_disk(&user.engine.memory, group, &g);
            runtime::bootstrap::EngineConfig {
                chunks: g.caps.chunks.clone(),
                windowed_state: g.caps.windowed_state,
                disk_kept,
                draft_block: g.caps.draft_block,
                draft_mask_token: g.caps.draft_mask_token,
                draft_proposals_from: g.caps.draft_proposals_from,
                has_attn_page_mask: g.caps.has_attn_page_mask,
                pages_per_lane: g.caps.pages_per_lane,
                hold_for_arrivals: g.caps.hold_for_arrivals,
                has_lora: g.caps.has_lora,
                adapter_attachments: g.caps.adapter_attachments,
                rs_snapshots: g.caps.rs_snapshots,
                guest_cost: g.caps.guest_cost,
                frames_in_flight: g.caps.frames_in_flight,
                device_geometry_port_mask: g.caps.ports,
                host_ops: g.caps.host_ops,
                facts: g.caps.facts.clone(),
                inputs: g.caps.inputs.clone(),
                classes: g.caps.classes.clone(),
                limits: runtime::engine::SchedulerLimits {
                    max_forward_requests: g.caps.limits.max_lanes as usize,
                    max_forward_tokens: g.caps.limits.max_tokens as usize,
                    max_page_refs: g.caps.limits.max_page_refs as usize,
                    max_context: g.caps.limits.max_context as usize,
                    prefill_rows: g.caps.limits.prefill_rows as usize,
                    prefill_lanes: g.caps.limits.prefill_lanes as usize,
                    max_readouts: g.caps.limits.max_readouts as usize,
                    max_replayed_rows: g.caps.limits.replayed_rows as usize,
                    max_images: g.caps.limits.max_images as usize,
                    max_patch_rows: g.caps.limits.max_patch_rows as usize,
                    max_clips: g.caps.limits.max_clips as usize,
                    max_voxel_rows: g.caps.limits.max_voxel_rows as usize,
                    max_mask_bits: usize::try_from(g.caps.limits.mask_bits).unwrap_or(usize::MAX),
                    shapes: None,
                    readout_store: 0,
                },
                steps: g.caps.steps.clone(),
                mixed_lanes: g.caps.mixed_lanes.clone(),
                engine_backend: g.backend,
            }
        })
        .collect();

    Ok(runtime::bootstrap::ModelConfig {
        memory_yield: user.engine.memory.yields()?,
        name: m.name.clone(),
        model_id: engines_facts,
        kv_page_size: group0_caps.chunks.page_tokens() as usize,
        tokenizer_path,
        metadata,
        engines,
        scheduler: scheduler(runtime, group0_caps.limits.dispatch_depth),
        media_device: media_device(&user.engine),
    })
}

/// The CUDA device a media encode runs on: the cuda engine's first device
/// (`cuda:<n>`), else device 0.
fn media_device(engine: &config::EngineConfig) -> u32 {
    if engine.kind != config::EngineKind::Cuda {
        return 0;
    }
    engine
        .device
        .first()
        .and_then(|device| device.strip_prefix("cuda:"))
        .and_then(|index| index.parse().ok())
        .unwrap_or(0)
}

/// The disk tier `g` keeps for the next run, its journal beside its slot
/// files, when `[engine.memory] disk_persistent` asked for one and the
/// engine kept it.
fn kept_disk(
    memory: &config::MemoryConfig,
    group: usize,
    g: &crate::backend::GroupEngine,
) -> Option<runtime::bootstrap::KeptDisk> {
    let chunks = &g.caps.chunks;
    match (&g.disk_kv_dir, chunks.disk_persistent) {
        (Some(dir), true) => Some(runtime::bootstrap::KeptDisk {
            journal: dir.join(format!("g{group}.journal")),
            kept: chunks.disk_kept,
        }),
        _ => {
            if memory.disk_persistent {
                tracing::warn!(
                    engine = %g.backend.kind(),
                    disk_pages = chunks.kv_disk_pages(),
                    "disk_persistent: this engine keeps no disk tier across runs; it is scratch"
                );
            }
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(model: &str) -> config::Config {
        config::Config::parse(&format!(
            "[model]\nname = \"m\"\nsource = \"/no/such/weights.zt\"\n{model}\n\
             [engine]\ntype = \"cpu\"\ndevice = [\"cpu:0\"]\n"
        ))
        .unwrap_or_else(|e| panic!("{e:#}"))
    }

    fn bound(model: &str) -> Result<Option<Driver>> {
        configured_driver(&config(model).model)
    }

    #[test]
    fn a_server_with_no_driver_names_the_one_the_readme_lists() {
        let readme = "| Model | | |\n|---|---|---|\n\
            | `big` | `driver = \"invoke\"` | `driver_args = { format = \"gigachat\" }` |\n\
            | `base` | `driver = \"turns\"` | `driver_args = { stop = \"<\\|end\\|>\" }` |\n\
            | `plain` | `driver = \"embed\"` | |\n";
        assert_eq!(
            hint("big", Some(readme)),
            "drivers/README.md lists `driver = \"invoke\"` and \
             `driver_args = { format = \"gigachat\" }` under `[model]` for `big`"
        );
        assert_eq!(
            listed(readme, "base").unwrap()[1],
            "driver_args = { stop = \"<|end|>\" }"
        );
        assert_eq!(listed(readme, "plain").unwrap(), ["driver = \"embed\""]);
        // A prefix of a model's name is no row of it.
        assert!(listed(readme, "bi").is_none());
        assert!(hint("other", Some(readme)).contains("lists no driver for `other`"));
        assert!(hint("other", None).contains("lists each model's"));
    }

    #[test]
    fn the_shipped_readme_s_rows_read_as_configuration() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../drivers/README.md");
        let readme = std::fs::read_to_string(path).unwrap();
        let entries: Vec<&str> = readme
            .lines()
            .filter_map(|line| line.strip_prefix("| `")?.split('`').next())
            .collect();
        assert!(!entries.is_empty());
        for entry in entries {
            let lines = listed(&readme, entry).expect("a row lists its lines");
            assert!(lines[0].starts_with("driver = \""), "{entry}: {lines:?}");
            assert!(
                lines[1..].iter().all(|l| l.starts_with("driver_args = {")),
                "{entry}"
            );
        }
    }

    #[test]
    fn a_driver_is_bound_by_name_or_by_path_with_its_args_as_stated() {
        assert!(bound("").unwrap().is_none());
        let named = bound("driver = \"chatml\"").unwrap().expect("bound");
        assert!(named.component.starts_with(b"\0asm"));
        assert_eq!(named.args, serde_json::json!({}));

        let dir = tempfile::tempdir().unwrap();
        let mine = dir.path().join("mine.wasm");
        std::fs::write(&mine, b"\0asm\x0d\0\x01\0").unwrap();
        let args = "driver_args = { thinks = false, tools = \"xml\", depth = { of = [1, 2.5] } }";
        let own = bound(&format!("driver = {mine:?}\n{args}"))
            .unwrap()
            .expect("bound");
        assert_eq!(own.component, b"\0asm\x0d\0\x01\0");
        assert_eq!(
            own.args,
            serde_json::json!({"thinks": false, "tools": "xml", "depth": {"of": [1, 2.5]}})
        );
        // What is no component is refused, as are knobs with no driver.
        std::fs::write(&mine, b"(module)").unwrap();
        let why = bound(&format!("driver = {mine:?}")).unwrap_err();
        assert!(
            why.to_string().contains("not a WebAssembly component"),
            "{why}"
        );
        let why = bound(args).unwrap_err().to_string();
        assert!(why.contains("knobs of no driver"), "{why}");
    }

    #[test]
    fn a_missing_driver_is_refused_before_the_weights_are_looked_for() {
        for (driver, looked) in [
            ("no_such", "share/pie/drivers/no_such.wasm"),
            (
                "no_such",
                "drivers/target/wasm32-wasip3/release/no_such.wasm",
            ),
            ("no_such", "scripts/build-drivers.sh"),
            ("/no/such.wasm", "/no/such.wasm"),
        ] {
            let why = crate::boot::Embedded::load(
                &config(&format!("driver = {driver:?}")),
                crate::boot::Engine::None,
                Vec::new(),
            )
            .err()
            .expect("refused");
            let why = format!("{why:#}");
            assert!(
                why.contains(&format!("no driver `{driver}`")) && why.contains(looked),
                "{why}"
            );
        }
    }
}
