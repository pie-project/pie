//! Unified in-process Pie embedding crate for C/Swift, Kotlin, Python, Node.js,
//! and Browser (`wasm32`) SDKs (Rev 7 §3.2 — replaces `runtime-sys` and
//! `worker::embedded`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Result, anyhow};
use serde::Deserialize;

pub use runtime::sys;
#[cfg(not(target_arch = "wasm32"))]
mod server;
pub use crate::boot::{Embedded, Engine, Loaded, Summary};
pub use crate::config::{ByteSize, Config, EngineKind, Runahead};
#[cfg(not(target_arch = "wasm32"))]
pub use server::Server;

/// The knobs an app sets (`PieServer.Configuration` in Swift and Kotlin, the
/// browser's boot config), laid onto a worker [`Config`] sized for a phone or
/// a tab by [`Settings::config`].
#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Settings {
    /// False boots the runtime with no engine, for programs that never run a
    /// forward pass.
    pub engine: bool,
    /// See [`crate::config::EngineConfig::max_context`]. Unstated: 4096, or
    /// the model's own where that is shorter.
    pub max_context: Option<u32>,
    /// See [`crate::config::EngineConfig::max_lanes`].
    pub max_lanes: Option<u32>,
    /// See [`crate::config::MemoryConfig::budget_device`]: on a phone, what
    /// the app leaves the model of the memory it may wire.
    pub budget_device: Option<ByteSize>,
    /// See [`crate::config::MemoryConfig::yield_share`]: `yield`.
    #[serde(rename = "yield")]
    pub yield_share: Option<f64>,
    pub sandbox_memory_mb: u64,
    pub max_concurrent_processes: Option<usize>,
    /// See [`crate::config::RuntimeConfig::frame_size`]. An app serves few
    /// lanes, so it defaults to the most waves a frame takes
    /// ([`Runahead::STEPS_MAX`]), the bound the worker config checks it by.
    pub frame_size: u32,
    /// See [`crate::config::RuntimeConfig::frame_dispatch_depth`].
    pub frame_dispatch_depth: u32,
    /// See [`crate::config::EngineConfig::measure`]: `false` times nothing
    /// at load, each rate served by the estimate, named in the log.
    pub measure: bool,
    pub verbose: bool,
    /// Optional derived-cache directory override (essential on sandboxed hosts
    /// such as Android where OS cache detection has no `$HOME`).
    pub cache_dir: Option<PathBuf>,
    /// See [`crate::config::ModelConfig::arch`]: the architecture serving the
    /// artifact (`qwen35.poem`).
    pub arch: Option<String>,
    /// See [`crate::config::ModelConfig::args`]: its arguments
    /// (`{"size": "d0p8b"}`).
    #[serde(deserialize_with = "knobs")]
    pub args: Option<toml::Table>,
    /// The app's `share/pie` directory (`policies/default.wasm` in it), which
    /// its package ships and no search beside the host's executable finds
    /// ([`crate::set_share_dir`]).
    pub share_dir: Option<PathBuf>,
    /// The drivers that answer the HTTP API, each at a path prefix, as
    /// [`crate::config::Config::routes`] mounts them (`{"/": {"driver":
    /// "chatml.wasm"}}`). None mounts nothing:
    /// only `/_pie/*` answers.
    pub routes: BTreeMap<String, Route>,
}

/// A route's driver, by its file among those the app ships (`chatml.wasm`)
/// or a path, and the options it is handed with each request.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Route {
    pub driver: String,
    #[serde(default, deserialize_with = "knobs")]
    pub args: Option<toml::Table>,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            engine: true,
            max_context: None,
            max_lanes: None,
            budget_device: None,
            yield_share: None,
            sandbox_memory_mb: 512,
            max_concurrent_processes: None,
            frame_size: u32::from(Runahead::STEPS_MAX),
            frame_dispatch_depth: 2,
            measure: true,
            verbose: false,
            cache_dir: None,
            arch: None,
            args: None,
            share_dir: None,
            routes: BTreeMap::new(),
        }
    }
}

impl Settings {
    /// TOML, or the same document as JSON.
    pub fn parse(text: &str) -> Result<Self> {
        let parsed = if text.trim_start().starts_with('{') {
            serde_json::from_str(text).map_err(|e| e.to_string())
        } else {
            toml::from_str(text).map_err(|e: toml::de::Error| e.message().to_string())
        };
        parsed.map_err(|e| anyhow!("parse the settings: {e}"))
    }

    /// The worker config that serves `artifact`: this build's engine with
    /// these budgets, and a sandbox with no network or files.
    pub fn config(&self, artifact: &Path) -> Result<Config> {
        let kind = native_kind();
        let mut document = toml::Table::new();
        let mut model = toml::Table::new();
        model.insert("name".into(), "default".into());
        model.insert(
            "weights".into(),
            artifact
                .to_str()
                .ok_or_else(|| anyhow!("{} is not UTF-8", artifact.display()))?
                .into(),
        );
        if let Some(arch) = &self.arch {
            model.insert("arch".into(), arch.as_str().into());
        }
        if let Some(args) = &self.args {
            model.insert("args".into(), args.clone().into());
        }
        if !self.routes.is_empty() {
            let mut routes = toml::Table::new();
            for (prefix, Route { driver, args }) in &self.routes {
                let mut route = toml::Table::new();
                route.insert("driver".into(), driver.as_str().into());
                if let Some(args) = args {
                    route.insert("args".into(), args.clone().into());
                }
                routes.insert(prefix.clone(), route.into());
            }
            document.insert("routes".into(), routes.into());
        }
        let mut engine = toml::Table::new();
        engine.insert("type".into(), kind.as_str().into());
        let device = match kind {
            EngineKind::Cuda => "cuda:0".to_string(),
            kind => format!("{}:0", kind.as_str()),
        };
        engine.insert("device".into(), device.into());
        document.insert("model".into(), model.into());
        document.insert("engine".into(), engine.into());
        let mut config = Config::parse(&document.to_string())?;

        config.runtime.cache_dir = self.cache_dir.clone();
        let cache_dir = config.effective_cache_dir();
        config.engine.options = self.engine_options(kind, &cache_dir);
        config.engine.max_context = self.max_context;
        config.engine.max_lanes = self.max_lanes;
        config.engine.context_at_most = Some(4096);
        config.engine.measure = self.measure;
        config.engine.memory.budget_device = self.budget_device;
        config.engine.memory.yield_share = self.yield_share;
        config.engine.memory.yields()?;
        config.server.worker_threads = 2;
        config.server.verbose = self.verbose;
        config.server.max_upload = ByteSize::from_mib(256);
        config.runtime.frame_size = self.frame_size;
        config.runtime.frame_dispatch_depth = Some(self.frame_dispatch_depth);
        config.runtime.max_concurrent_processes = self.max_concurrent_processes;
        let sandbox = &mut config.sandbox;
        sandbox.max_instances = Some(16);
        sandbox.max_memory = ByteSize::from_mib(self.sandbox_memory_mb);
        sandbox.warm_memory = ByteSize::default();
        sandbox.warm_slots = 0;
        sandbox.allow_fs = false;
        sandbox.scratch_dir = cache_dir.join("scratch");
        sandbox.allow_network = false;
        sandbox.network_allowed_hosts.clear();
        config.validate()?;
        Ok(config)
    }

    fn engine_options(&self, kind: EngineKind, cache_dir: &Path) -> toml::Table {
        let mut options = toml::Table::new();
        let mut set = |key: &str, value: toml::Value| {
            options.insert(key.into(), value);
        };
        if kind == EngineKind::Vulkan {
            let cache = cache_dir.join("vulkan-pipelines.bin");
            set(
                "pipeline_cache",
                cache.to_string_lossy().into_owned().into(),
            );
        }
        options
    }
}

/// The engine this build serves on: Metal on Apple, else CUDA, else Vulkan,
/// else WebGPU.
fn native_kind() -> EngineKind {
    if cfg!(all(feature = "metal", target_vendor = "apple")) {
        EngineKind::Metal
    } else if cfg!(feature = "backend-cuda") {
        EngineKind::Cuda
    } else if cfg!(feature = "vulkan") {
        EngineKind::Vulkan
    } else {
        EngineKind::Wgpu
    }
}

/// Hands `session` one MessagePack `ClientMessage`.
pub fn send_frame(session: u32, frame: &[u8]) -> Result<()> {
    let message: client::ClientMessage =
        rmp_serde::from_slice(frame).map_err(|e| anyhow!("client frame: {e}"))?;
    runtime::server::send_client_message(session, message)
}

/// Up to `max` server frames, waiting at most `max_wait_ms` for the first.
pub async fn recv_frames(session: u32, max_wait_ms: u64, max: usize) -> Result<Vec<Vec<u8>>> {
    let messages = runtime::server::recv_messages(session, max_wait_ms, max).await?;
    for message in &messages {
        if let client::ServerMessage::ServeChunk { corr_id, data, .. } = message {
            runtime::server::unsent::took(session, *corr_id, data.len());
        }
    }
    messages
        .iter()
        .map(|message| rmp_serde::to_vec_named(message).map_err(anyhow::Error::from))
        .collect()
}

/// `args` and a route's `args` from JSON as from TOML. Read straight into TOML, a JSON
/// number with a fraction would come out as serde_json's private marker of
/// one (`arbitrary_precision`), so they are read as JSON and turned here.
fn knobs<'de, D: serde::Deserializer<'de>>(from: D) -> Result<Option<toml::Table>, D::Error> {
    use serde::de::Error;
    match Option::<serde_json::Value>::deserialize(from)? {
        None => Ok(None),
        Some(serde_json::Value::Object(knobs)) => knobs
            .into_iter()
            .map(|(name, value)| Ok((name.clone(), knob(&format!("args.{name}"), value)?)))
            .collect::<Result<toml::Table, String>>()
            .map(Some)
            .map_err(D::Error::custom),
        Some(_) => Err(D::Error::custom("args are a table of knobs")),
    }
}

fn knob(at: &str, value: serde_json::Value) -> Result<toml::Value, String> {
    use serde_json::Value as J;
    Ok(match value {
        J::Null => return Err(format!("{at}: null is no knob")),
        J::Bool(b) => toml::Value::Boolean(b),
        J::Number(n) => match (n.as_i64(), n.as_f64()) {
            (Some(i), _) => toml::Value::Integer(i),
            (None, Some(f)) => toml::Value::Float(f),
            (None, None) => return Err(format!("{at}: {n} is out of range")),
        },
        J::String(text) => toml::Value::String(text),
        J::Array(items) => toml::Value::Array(
            items
                .into_iter()
                .enumerate()
                .map(|(i, item)| knob(&format!("{at}[{i}]"), item))
                .collect::<Result<_, _>>()?,
        ),
        J::Object(table) => toml::Value::Table(
            table
                .into_iter()
                .map(|(name, item)| Ok((name.clone(), knob(&format!("{at}.{name}"), item)?)))
                .collect::<Result<_, String>>()?,
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What an app that states nothing boots with is a config the worker
    /// takes: each default sits inside the bound `Config::validate` holds it to.
    #[test]
    fn the_default_settings_lay_a_valid_config() {
        let config = Settings::default()
            .config(Path::new("model.zt"))
            .expect("the default settings validate");
        assert_eq!(config.runtime.frame_size, u32::from(Runahead::STEPS_MAX));
        assert_eq!(
            (config.engine.max_context, config.engine.context_at_most),
            (None, Some(4096))
        );
    }

    /// Each route, with its driver's knobs, is a route of the config.
    #[test]
    fn the_routes_and_their_knobs_are_the_config_s() {
        let settings = Settings::parse(
            r#"{"arch": "qwen35.poem", "args": {"size": "d0p8b"},
                "routes": {"/": {"driver": "chatml.wasm", "args": {"thinks": false, "depth": [1, 2.5]}},
                           "/v1/embeddings": {"driver": "embed.wasm"}}}"#,
        )
        .unwrap();
        let config = settings.config(Path::new("model.zt")).unwrap();
        let root = &config.routes["/"];
        assert_eq!(root.driver(), "chatml.wasm");
        let args = serde_json::json!({"thinks": false, "depth": [1, 2.5]});
        assert_eq!(root.args_json("args").unwrap(), args);
        assert_eq!(config.routes["/v1/embeddings"].driver(), "embed.wasm");
        assert_eq!(config.model.arch.as_deref(), Some("qwen35.poem"));
        assert_eq!(config.model.args["size"].as_str(), Some("d0p8b"));
        assert_eq!(config.model.weights, "model.zt");
        // TOML states the same knobs.
        let settings = Settings::parse(
            "[routes]\n\"/\" = { driver = \"chatml.wasm\", args = { thinks = false, depth = [1, 2.5] } }",
        )
        .unwrap();
        let config = settings.config(Path::new("model.zt")).unwrap();
        assert_eq!(config.routes["/"].args_json("args").unwrap(), args);
        let why = Settings::parse(
            r#"{"routes": {"/": {"driver": "chatml.wasm", "args": {"of": [null]}}}}"#,
        )
        .unwrap_err();
        assert!(format!("{why:#}").contains("args.of[0]"), "{why:#}");
        for gone in [r#"{"driver": "chatml"}"#, r#"{"driver_args": {}}"#] {
            assert!(Settings::parse(gone).is_err(), "{gone}");
        }
    }
}
