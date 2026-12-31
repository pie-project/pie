use std::path::Path;

use anyhow::Result;
use runtime::inferlet::routes::Routed;
use runtime::inferlet::shared::Files;

use crate::backend::ModelEngines;
use crate::config;

/// The page size the runtime keys on when no engine reports one.
pub const ENGINELESS_PAGE_SIZE: u32 = 16;

pub fn build(
    user: &config::Config,
    builtins: Vec<runtime::bootstrap::BuiltinProgram>,
    engines: ModelEngines,
    metadata: runtime::model::ModelMetadata,
    routes: Vec<Routed>,
    policy: Option<Policy>,
) -> Result<runtime::bootstrap::Config> {
    if engines.groups.is_empty() {
        anyhow::bail!(
            "internal: model {:?} has zero native engines; \
             expected at least one engine per model",
            user.model.name,
        );
    }
    let model = build_model(user, engines, metadata)?;
    runtime_config(user, builtins, model, routes, policy)
}

/// A runtime with no engine over `artifact`, keyed by the `deployment` its spec serves it as.
pub fn build_without_engine(
    user: &config::Config,
    builtins: Vec<runtime::bootstrap::BuiltinProgram>,
    artifact: &Path,
    deployment: &str,
    metadata: runtime::model::ModelMetadata,
    routes: Vec<Routed>,
    policy: Option<Policy>,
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
    runtime_config(user, builtins, model, routes, policy)
}

/// The worker policy, as `[runtime] worker_policy` names it, and its component.
pub type Policy = (String, std::borrow::Cow<'static, [u8]>);

/// The worker policy the configuration names, read. The browser runs none.
///
/// # Errors
///
/// No policy is there, naming the places looked.
#[cfg_attr(target_arch = "wasm32", allow(clippy::unnecessary_wraps))]
pub fn configured_policy(user: &config::Config) -> Result<Option<Policy>> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let spec = &user.runtime.worker_policy;
        Ok(Some((
            spec.clone(),
            daemon::paths::policy_component(spec)?.into(),
        )))
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = user;
        Ok(None)
    }
}

/// The drivers the configuration's `[routes]` mount, each read once
/// however many routes name it.
///
/// # Errors
///
/// A route names no driver there is, or what it names is no component, or
/// its args have no JSON spelling.
pub fn configured_routes(user: &config::Config) -> Result<Vec<Routed>> {
    let mut read: Vec<(String, Held)> = Vec::new();
    let mut routes = Vec::new();
    // The artifact's driver, whose arguments a route mounting it states over:
    // the same file, by its name or by a path to it.
    let own = own_driver(user);
    let is_own = |own: &&runtime::arch::Driver, spec: &str| {
        std::path::Path::new(spec).file_name() == Some(own.file.as_ref())
    };
    for (prefix, route) in &user.routes {
        let spec = route.driver().trim();
        let held = match read.iter().find(|(named, _)| named == spec) {
            Some((_, held)) => held.clone(),
            None => {
                let held = driver(spec)?;
                tracing::info!(driver = spec, route = %prefix, "a driver is mounted");
                read.push((spec.to_string(), held.clone()));
                held
            }
        };
        routes.push(Routed {
            prefix: prefix.clone(),
            driver: spec.to_string(),
            component: held.0,
            source: held.1,
            shared: held.2,
            args: {
                let stated = route.args_json(&format!("routes.{prefix:?}.args"))?;
                match own.as_ref().filter(|own| is_own(own, spec)) {
                    Some(own) => own.args_under(&stated),
                    None => stated,
                }
            },
        });
    }
    if routes.is_empty() {
        routes.extend(own.and_then(mounted));
    }
    if routes.is_empty() {
        tracing::info!(
            "no `[routes]` mounts a driver: the HTTP API answers 404 but for `/_pie/*` \
             (`--driver <file>.wasm` mounts one at `/`)"
        );
    }
    Ok(routes)
}

/// The driver the model's artifact names, where it reads and names one.
fn own_driver(user: &config::Config) -> Option<runtime::arch::Driver> {
    let model = crate::weights::resolve(&user.model.weights, None).ok()?;
    runtime::arch::Arch::of_artifact(model.path()).ok()?.1
}

/// `own`, the artifact's driver, at `/`: what a configuration mounting none
/// serves. Where it is not here, that is said, and none is mounted.
fn mounted(own: runtime::arch::Driver) -> Option<Routed> {
    match driver(&own.file) {
        Ok((component, source, shared)) => {
            tracing::info!(
                driver = own.file,
                "the artifact's own driver is mounted at `/`"
            );
            Some(Routed {
                prefix: "/".to_string(),
                driver: own.file,
                component,
                source,
                shared,
                args: own.args,
            })
        }
        Err(why) => {
            tracing::warn!("the artifact's own driver is not mounted: {why:#}");
            None
        }
    }
}

/// Has the load to come ask each driver `routes` mount what passes it makes
/// of the model.
///
/// # Errors
///
/// The sandbox does not start.
pub fn ask_drivers(user: &config::Config, routes: &[Routed]) -> Result<()> {
    let drivers = (routes.iter())
        .map(|route| runtime::inferlet::passes::Asked {
            driver: route.driver.clone(),
            component: route.component,
            args: route.args.clone(),
        })
        .collect();
    runtime::bootstrap::ask_drivers(drivers, &sandbox(user))
}

/// A driver's component, held for the process, its digest, and the files it
/// ships beside it.
type Held = (&'static [u8], &'static str, Files);

/// The driver `spec` names: a path's component, or a stock driver's, from
/// where pie's drivers lie ([`daemon::paths::driver_component`]).
#[cfg(not(target_arch = "wasm32"))]
fn driver(spec: &str) -> Result<Held> {
    let (path, component) = daemon::paths::driver_component(spec)?;
    held(spec, component, &path.display(), Files::beside(&path))
}

/// `component`, read from `from` for the driver `spec`, held for the process
/// with its digest and its `files`.
fn held(
    spec: &str,
    component: Vec<u8>,
    from: &dyn std::fmt::Display,
    files: Files,
) -> Result<Held> {
    anyhow::ensure!(
        component.starts_with(b"\0asm\x0d\0\x01\0"),
        "driver `{spec}`: {from} is not a WebAssembly component"
    );
    let source = blake3::hash(&component).to_hex().to_string();
    Ok((component.leak(), source.leak(), files))
}

/// The drivers a browser's bundle ships as files beside it, by name, and
/// what fetches one of them for a boot that binds it, and one of its files for
/// a request that asks it.
#[cfg(target_arch = "wasm32")]
type Shipped = (
    Vec<String>,
    fn(&str) -> Result<Vec<u8>, String>,
    runtime::inferlet::shared::Fetch,
);

#[cfg(target_arch = "wasm32")]
static SHIPPED: std::sync::Mutex<Option<Shipped>> = std::sync::Mutex::new(None);

/// The browser's drivers: `names`, each fetched by `fetch` once a boot binds
/// it, and only then; and `shared`, what fetches a file one ships beside it.
#[cfg(target_arch = "wasm32")]
pub fn ship_drivers(
    names: Vec<String>,
    fetch: fn(&str) -> Result<Vec<u8>, String>,
    shared: runtime::inferlet::shared::Fetch,
) {
    *SHIPPED.lock().expect("the drivers' lock is poisoned") = Some((names, fetch, shared));
}

/// The driver the bundle ships as the file `spec`, fetched the first time a
/// boot mounts it.
#[cfg(target_arch = "wasm32")]
fn driver(spec: &str) -> Result<Held> {
    type Fetched = std::collections::BTreeMap<String, Held>;
    static FETCHED: std::sync::Mutex<Fetched> = std::sync::Mutex::new(Fetched::new());
    // The page ships stock drivers alone, each named by its file.
    let name = spec.strip_suffix(".wasm").ok_or_else(|| {
        anyhow::anyhow!("driver `{spec}`: a driver is named by its file, `{spec}.wasm`")
    })?;
    let (names, fetch, shared) = SHIPPED
        .lock()
        .expect("the drivers' lock is poisoned")
        .clone()
        .ok_or_else(|| anyhow::anyhow!("driver `{spec}`: the page ships no drivers"))?;
    anyhow::ensure!(
        names.iter().any(|shipped| shipped == name),
        "driver `{spec}`: no such driver; the page ships {}",
        names
            .iter()
            .map(|name| format!("{name}.wasm"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    let known = FETCHED
        .lock()
        .expect("the drivers' lock is poisoned")
        .get(name)
        .cloned();
    match known {
        Some(held) => Ok(held),
        None => {
            let component = fetch(name).map_err(|why| anyhow::anyhow!("driver `{spec}`: {why}"))?;
            let files = Files::Fetched {
                module: name.to_string(),
                fetch: shared,
            };
            let fetched = held(spec, component, &format_args!("{spec}"), files)?;
            FETCHED
                .lock()
                .expect("the drivers' lock is poisoned")
                .insert(name.to_string(), fetched.clone());
            Ok(fetched)
        }
    }
}

/// The runtime's own inferlets (`crates/server/inferlets/<name>`), built
/// into this binary by its build script, each under the name the runtime
/// launches it by: `prefill`, which runs a pass another worker offloads, and
/// `warm`, which times the host cover before ready.
#[cfg(not(target_arch = "wasm32"))]
pub const RUNTIME_INFERLETS: [(&str, &[u8]); 2] = [
    (
        runtime::offload::prefill::PROGRAM,
        include_bytes!(concat!(env!("OUT_DIR"), "/prefill.wasm")),
    ),
    (
        runtime::bootstrap::WARM_PROGRAM,
        include_bytes!(concat!(env!("OUT_DIR"), "/warm.wasm")),
    ),
];

/// Every built-in inferlet, as `pie-server` registers them: the runtime's own
/// ([`RUNTIME_INFERLETS`]), each digested once a process. The browser
/// registers none, so a wasm32 build carries none.
#[cfg(not(target_arch = "wasm32"))]
pub fn builtins() -> Vec<runtime::bootstrap::BuiltinProgram> {
    static BUILTINS: std::sync::OnceLock<Vec<runtime::bootstrap::BuiltinProgram>> =
        std::sync::OnceLock::new();
    BUILTINS
        .get_or_init(|| {
            RUNTIME_INFERLETS
                .iter()
                .map(|&(name, component)| runtime::bootstrap::BuiltinProgram {
                    name,
                    component,
                    source: blake3::hash(component).to_hex().to_string().leak(),
                })
                .collect()
        })
        .clone()
}

fn runtime_config(
    user: &config::Config,
    builtin_programs: Vec<runtime::bootstrap::BuiltinProgram>,
    model: runtime::bootstrap::ModelConfig,
    routes: Vec<Routed>,
    policy: Option<Policy>,
) -> Result<runtime::bootstrap::Config> {
    let (builtin_programs, routes) = runtime::inferlet::routes::install(builtin_programs, &routes);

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
        routes,
        verbose: user.server.verbose,
        log_dir: None,
        telemetry: runtime::bootstrap::TelemetryConfig {
            enabled: user.telemetry.endpoint.is_some(),
            endpoint: user.telemetry.endpoint.clone().unwrap_or_default(),
            service_name: user.telemetry.service_name.clone(),
        },
        runtime: sandbox(user),
        model,
        skip_tracing: true,
        max_concurrent_processes: user.runtime.max_concurrent_processes,
        policy,
    })
}

/// The sandbox inferlets run in, as `user` configures it.
fn sandbox(user: &config::Config) -> runtime::bootstrap::RuntimeConfig {
    let cache_dir = user.effective_cache_dir();
    #[cfg(not(target_arch = "wasm32"))]
    let compile_cache_dir = Some(cache_dir.join("wasmtime"));
    #[cfg(target_arch = "wasm32")]
    let compile_cache_dir = {
        let _ = cache_dir;
        None
    };

    runtime::bootstrap::RuntimeConfig {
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
    }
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
        .map(|g| runtime::bootstrap::EngineConfig {
            chunks: g.caps.chunks.clone(),
            windowed_state: g.caps.windowed_state,
            has_attn_page_mask: g.caps.has_attn_page_mask,
            pages_per_lane: g.caps.pages_per_lane,
            hold_for_arrivals: g.caps.hold_for_arrivals,
            has_lora: g.caps.has_lora,
            adapter_attachments: g.caps.adapter_attachments,
            rs_snapshots: g.caps.rs_snapshots,
            picture_row_cuts: g.caps.picture_row_cuts,
            picture_ceilings: g.caps.picture_ceilings,
            guest_cost: g.caps.guest_cost,
            frames_in_flight: g.caps.frames_in_flight,
            ring_cells: g.caps.ring_cells,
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
                beside_rows: g.caps.limits.beside_rows as usize,
                prefill_lanes: g.caps.limits.prefill_lanes as usize,
                max_readouts: g.caps.limits.max_readouts as usize,
                max_plane_readouts: g.caps.limits.max_plane_readouts as usize,
                max_replayed_rows: g.caps.limits.replayed_rows as usize,
                max_images: g.caps.limits.max_images as usize,
                max_patch_rows: g.caps.limits.max_patch_rows as usize,
                max_clips: g.caps.limits.max_clips as usize,
                max_mask_bits: usize::try_from(g.caps.limits.mask_bits).unwrap_or(usize::MAX),
                shapes: None,
                readout_store: 0,
            },
            steps: g.caps.steps.clone(),
            mixed_lanes: g.caps.mixed_lanes.clone(),
            engine_backend: g.backend,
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

#[cfg(test)]
mod tests {
    use super::*;

    fn config(routes: &str) -> config::Config {
        config::Config::parse(&format!(
            "[model]\nname = \"m\"\nweights = \"/no/such/weights.zt\"\n\
             [engine]\ntype = \"cpu\"\ndevice = [\"cpu:0\"]\n[routes]\n{routes}\n"
        ))
        .unwrap_or_else(|e| panic!("{e:#}"))
    }

    fn mounted(routes: &str) -> Result<Vec<Routed>> {
        configured_routes(&config(routes))
    }

    #[test]
    fn a_route_mounts_a_driver_by_its_file_or_its_path_with_its_args() {
        assert!(mounted("").unwrap().is_empty());
        let named = mounted("\"/\" = \"chatml.wasm\"").unwrap();
        assert_eq!(named[0].prefix, "/");
        assert!(named[0].component.starts_with(b"\0asm"));
        assert_eq!(named[0].args, serde_json::json!({}));

        let dir = tempfile::tempdir().unwrap();
        let mine = dir.path().join("mine.wasm");
        std::fs::write(&mine, b"\0asm\x0d\0\x01\0").unwrap();
        let routes = format!(
            "\"/custom/rerank\" = {{ driver = {mine:?}, args = {{ thinks = false, depth = {{ of = [1, 2.5] }} }} }}\n\
             \"/v1/rerank\" = {mine:?}"
        );
        let own = mounted(&routes).unwrap();
        assert_eq!(own.len(), 2);
        assert_eq!(own[0].component, b"\0asm\x0d\0\x01\0");
        // One file, read once, whatever routes mount it.
        assert_eq!(own[0].component.as_ptr(), own[1].component.as_ptr());
        assert_eq!(
            own[0].args,
            serde_json::json!({"thinks": false, "depth": {"of": [1, 2.5]}})
        );
        // What is no component is refused.
        std::fs::write(&mine, b"(module)").unwrap();
        let why = mounted(&format!("\"/\" = {mine:?}")).unwrap_err();
        assert!(
            why.to_string().contains("not a WebAssembly component"),
            "{why}"
        );
    }

    /// An artifact says how its driver reads it (a VAE's tiles): a route or a
    /// `--driver` naming that driver by hand keeps what it does not state
    /// itself, and another driver takes none of it.
    #[test]
    fn a_route_naming_the_artifact_s_own_driver_keeps_its_args() {
        use checkpoint::file::serve::Pointers;
        use runtime::arch::{Arch, Driver};
        let dir = tempfile::tempdir().unwrap();
        let file = |name: &str| dir.path().join(name);
        let tiles = serde_json::json!({"tile": 256, "always": true});
        let own = Driver {
            file: "latent.wasm".into(),
            args: serde_json::json!({"decode": tiles, "encode": tiles}),
        };
        let pointers = Pointers {
            poem: Some(Arch::new("qwen3.poem", Default::default()).pointer()),
            driver: Some(own.pointer()),
        };
        let records = checkpoint::layout::Records::canonical();
        (checkpoint::file::write::Writer::create_serving(&file("m.zt"), &pointers, records))
            .and_then(|writer| writer.finish())
            .unwrap();
        for name in ["latent.wasm", "other.wasm"] {
            std::fs::write(file(name), b"\0asm\x0d\0\x01\0").unwrap();
        }
        let (latent, other) = (file("latent.wasm"), file("other.wasm"));
        let mut config = config(&format!(
            "\"/\" = {latent:?}\n\"/none\" = {{ driver = {latent:?}, args = {{}} }}\n\
             \"/one\" = {{ driver = {latent:?}, args = {{ encode = 1 }} }}\n\"/other\" = {other:?}"
        ));
        config.model.weights = file("m.zt").display().to_string();
        let args: std::collections::BTreeMap<_, _> = (configured_routes(&config).unwrap())
            .into_iter()
            .map(|route| (route.prefix, route.args))
            .collect();
        assert_eq!(args["/"], own.args);
        assert_eq!(args["/none"], own.args);
        assert_eq!(
            args["/one"],
            serde_json::json!({"decode": tiles, "encode": 1})
        );
        assert_eq!(args["/other"], serde_json::json!({}));
    }

    #[test]
    fn a_stock_driver_is_named_by_its_file_alone() {
        let why = mounted("\"/\" = \"chatml\"").unwrap_err();
        assert!(format!("{why:#}").contains("`chatml.wasm`"), "{why:#}");
    }

    #[test]
    fn a_missing_policy_is_refused_before_the_weights_are_looked_for() {
        let mut config = config("");
        config.runtime.worker_policy = "/no/such.wasm".into();
        let why = crate::boot::Embedded::load(&config, crate::boot::Engine::None, Vec::new())
            .err()
            .expect("refused");
        let why = format!("{why:#}");
        assert!(why.contains("no policy `/no/such.wasm`"), "{why}");
    }

    #[test]
    fn a_missing_driver_is_refused_before_the_weights_are_looked_for() {
        let stock = std::path::Path::new("share")
            .join("pie")
            .join("drivers")
            .join("no_such.wasm")
            .display()
            .to_string();
        let own = std::path::PathBuf::from("/no/such.wasm")
            .display()
            .to_string();
        for (driver, looked) in [
            ("no_such.wasm", stock.as_str()),
            ("no_such.wasm", "scripts/build-drivers.sh"),
            ("/no/such.wasm", own.as_str()),
        ] {
            let why = crate::boot::Embedded::load(
                &config(&format!("\"/\" = {driver:?}")),
                crate::boot::Engine::None,
                Vec::new(),
            )
            .err()
            .expect("refused");
            let why = format!("{why:#}");
            assert!(why.contains(looked), "{why}");
        }
    }
}
