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
/// `driver_args` is stated with no driver to read it.
pub fn configured_driver(model: &config::ModelConfig) -> Result<Option<Driver>> {
    let Some(name) = &model.driver else {
        anyhow::ensure!(
            model.driver_args.is_none(),
            "model.driver_args: knobs of no driver; name it by `[model] driver` or `--driver`"
        );
        return Ok(None);
    };
    driver(name, model.driver_args_json()?).map(Some)
}

/// The driver the entry `program` states (`model(..., driver = ...)`), where
/// it states one: what serves with none configured.
///
/// # Errors
///
/// As [`configured_driver`]. A build that embeds no driver and finds none of
/// the name serves with none.
pub fn stated_driver(program: &poem::star::Program) -> Result<Option<Driver>> {
    let Some((name, args)) = program.driver() else {
        return Ok(None);
    };
    match driver(&name, args) {
        Ok(driver) => Ok(Some(driver)),
        Err(why) if embeds_drivers() => {
            Err(why.context(format!("`{}` states the driver `{name}`", program.entry())))
        }
        Err(_) => Ok(None),
    }
}

/// The driver that serves: the one `configured`, else the one `program`
/// states.
fn resolved(
    configured: Option<Driver>,
    program: Option<&poem::star::Program>,
) -> Result<Option<Driver>> {
    match (configured, program) {
        (None, Some(program)) => stated_driver(program),
        (configured, _) => Ok(configured),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn embeds_drivers() -> bool {
    !builtins::drivers().is_empty()
}

/// The driver `spec` names with `args` as its knobs: a path's component, or a
/// name's, from an install, the checkout, or (until drivers are packaged)
/// this binary.
#[cfg(not(target_arch = "wasm32"))]
fn driver(spec: &str, args: serde_json::Value) -> Result<Driver> {
    let embedded = builtins::drivers()
        .iter()
        .find(|driver| driver.name == spec);
    let (component, source, from): (&'static [u8], &'static str, String) =
        match daemon::paths::driver_component(spec) {
            Ok((path, bytes)) => {
                anyhow::ensure!(
                    bytes.starts_with(b"\0asm\x0d\0\x01\0"),
                    "driver `{spec}`: {} is not a WebAssembly component",
                    path.display()
                );
                match embedded.filter(|driver| driver.component == bytes) {
                    Some(same) => (same.component, same.source, path.display().to_string()),
                    // Both held for the process, which binds one driver.
                    None => {
                        let source = blake3::hash(&bytes).to_hex().to_string();
                        (
                            Box::leak(bytes.into_boxed_slice()),
                            Box::leak(source.into_boxed_str()),
                            path.display().to_string(),
                        )
                    }
                }
            }
            Err(why) if why.kind() == std::io::ErrorKind::NotFound => {
                let Some(embedded) = embedded else {
                    let names: Vec<&str> = builtins::drivers().iter().map(|d| d.name).collect();
                    anyhow::bail!("{why}; this pie embeds {names:?}");
                };
                (embedded.component, embedded.source, "this binary".into())
            }
            Err(why) => return Err(why.into()),
        };
    tracing::info!(driver = spec, %from, "the driver of the HTTP API routes");
    Ok(Driver {
        name: spec.to_string(),
        component,
        source,
        args,
    })
}

/// The browser serves no HTTP route and embeds no driver.
#[cfg(target_arch = "wasm32")]
fn driver(spec: &str, _args: serde_json::Value) -> Result<Driver> {
    anyhow::bail!("driver `{spec}`: the browser's build has no HTTP route to serve by one")
}

#[cfg(target_arch = "wasm32")]
fn embeds_drivers() -> bool {
    false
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

    // The API routes run the driver configured, else the one the served
    // entry states.
    let served = runtime::catalog::served_program();
    let program = served.as_ref().and_then(|d| Some(&*d.program()?.program));
    let driver = resolved(driver, program)?;
    if driver.is_none() && program.is_some() {
        tracing::info!("no `[model] driver` is configured: the HTTP API routes answer 404");
    }
    let builtin_programs =
        runtime::inferlet::driver::route(builtin_programs, driver.as_ref(), program.is_some());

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
        driver_args: driver.map(|driver| driver.args),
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
    // A program names its tokenizers' files in the checkpoint itself.
    let states_tokenizers = runtime::catalog::served_program()
        .filter(|served| served.name == engines_facts)
        .and_then(|served| Some(!served.program()?.program.tokenizers().is_empty()))
        .unwrap_or(false);
    let tokenizer_path =
        if metadata.tokenizer.is_some() || snapshot_dir.is_file() || states_tokenizers {
            snapshot_dir.clone()
        } else {
            let tokenizer_json = snapshot_dir.join("tokenizer.json");
            if tokenizer_json.exists() {
                tokenizer_json
            } else {
                snapshot_dir.join("tiktoken.model")
            }
        };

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
            ("no_such", "this pie embeds"),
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

    #[test]
    fn the_configured_driver_and_args_win_over_an_entrys() {
        let entry = "MODEL = model(struct(), lambda s, inputs: None, driver = \"latent\", \
                     driver_args = {\"steps\": 4})\n";
        let source = poem::star::Source::files([("entry.poem", entry)]).unwrap();
        let program = poem::star::Program::open(&source, "entry.poem").unwrap();
        let stated = resolved(None, Some(&program)).unwrap().expect("stated");
        assert_eq!(
            (stated.name.as_str(), stated.args),
            ("latent", serde_json::json!({"steps": 4}))
        );
        let configured = bound("driver = \"chatml\"").unwrap();
        let won = resolved(configured, Some(&program))
            .unwrap()
            .expect("bound");
        assert_eq!(
            (won.name.as_str(), won.args),
            ("chatml", serde_json::json!({}))
        );
    }
}
