//! Headless remote `Shard` daemon host (`pie shard --listen --auth-token-file`).
//!
//! Exposes a single backend (`cpu`, `cuda`, `metal`, `vulkan`, `wgpu`) over authenticated
//! TLS 1.3 via [`shard::remote::ShardServer`], enforcing bearer token + ABI/IR
//! schema handshakes and bounded `ABORT_GRACE` (`_exit(2)`) teardown on fatal
//! coordinator loss.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Result, bail};
use engine::wire::Backend;
use shard::remote::{
    BackendFactory, RemoteServerConfig, ShardServer, load_auth_token_file,
};

/// Configuration for running a headless remote shard daemon.
#[derive(Debug, Clone)]
pub struct ShardHostConfig {
    pub listen: SocketAddr,
    pub auth_token_file: PathBuf,
    pub engine: String,
    pub device: Option<String>,
    pub seed: Option<u64>,
    pub checkpoint: Option<PathBuf>,
    pub abort_grace: Duration,
    pub exit_on_fatal_disconnect: bool,
    pub home: PathBuf,
}

/// Starts a [`ShardServer`] serving the requested backend over authenticated TLS 1.3.
pub fn start(cfg: ShardHostConfig) -> Result<ShardServer> {
    let auth_token = load_auth_token_file(&cfg.auth_token_file).map_err(anyhow::Error::from)?;
    let engine_kind = cfg.engine.to_lowercase();
    let token_for_backend = auth_token.clone();
    let seed = cfg.seed;
    let checkpoint_override = cfg.checkpoint.clone();
    let home = cfg.home.clone();
    let device = cfg.device.clone();

    // Validate backend availability eagerly before opening the TLS listener.
    match engine_kind.as_str() {
        "cpu" => {}
        #[cfg(feature = "engine-cuda")]
        "cuda" => {}
        #[cfg(all(feature = "metal", target_vendor = "apple"))]
        "metal" => {}
        #[cfg(feature = "vulkan")]
        "vulkan" => {}
        #[cfg(feature = "wgpu")]
        "wgpu" => {}
        other => bail!("unsupported or disabled shard engine `{other}` in this build"),
    }

    let factory: BackendFactory = Arc::new(move || -> engine::error::Result<Box<dyn Backend>> {
        let _ = (&home, &device, &checkpoint_override);
        match engine_kind.as_str() {
            "cpu" => {
                let mut cpu = match seed {
                    Some(s) => backend_cpu::CpuBackend::deterministic(s),
                    None => backend_cpu::CpuBackend::from_checkpoint(),
                };
                cpu = cpu.with_auth_token(token_for_backend.clone());
                Ok(Box::new(cpu))
            }
            #[cfg(feature = "engine-cuda")]
            "cuda" => {
                let cache_dir = crate::disk::engine_cache_dir(&home);
                let dev = device.as_deref().unwrap_or("cuda:0");
                let knobs = engine_cuda::Knobs {
                    profiles: Some(home.join("profiles")),
                    measuring: engine::rates::Measuring::of(false),
                    ..engine_cuda::Knobs::default()
                };
                let boot = engine_cuda::DeviceBoot {
                    ordinal: engine_cuda::ordinal_of(dev),
                    world: engine_cuda::World::default(),
                    comm: None,
                    knobs,
                    cache_dir: Some(cache_dir),
                };
                let eng = engine_cuda::open(boot, runtime::engine::load::contract_for)
                    .map_err(|e| engine::error::Error::Load(e.to_string()))?;
                let mut adapter = shard::EngineBackendAdapter::new(eng)
                    .with_auth_token(token_for_backend.clone());
                if let Some(ckpt) = &checkpoint_override {
                    adapter = adapter.with_checkpoint_override(ckpt.clone());
                }
                Ok(Box::new(adapter))
            }
            #[cfg(all(feature = "metal", target_vendor = "apple"))]
            "metal" => {
                let cache_dir = crate::disk::engine_cache_dir(&home);
                let boot_doc = format!(
                    "[metal]\nprofiles = {}\ncache = {}\nmeasure = false\n",
                    toml::Value::String(home.join("profiles").display().to_string()),
                    toml::Value::String(cache_dir.display().to_string()),
                );
                let eng =
                    engine_metal::open(boot_doc.as_bytes(), runtime::engine::load::contract_for)
                        .map_err(|e| engine::error::Error::Load(e.to_string()))?;
                let mut adapter = shard::EngineBackendAdapter::new(eng)
                    .with_auth_token(token_for_backend.clone());
                if let Some(ckpt) = &checkpoint_override {
                    adapter = adapter.with_checkpoint_override(ckpt.clone());
                }
                Ok(Box::new(adapter))
            }
            #[cfg(feature = "vulkan")]
            "vulkan" => {
                let cache_dir = crate::disk::engine_cache_dir(&home);
                let dev_idx: u32 = device
                    .as_deref()
                    .and_then(|d| d.split_once(':').map(|(_, i)| i))
                    .and_then(|i| i.parse().ok())
                    .unwrap_or(0);
                let cache = cache_dir.join("vulkan-pipelines.bin");
                let boot_doc = format!(
                    "[vulkan]\ndevice_index = {dev_idx}\nvalidation = false\npipeline_cache = {}\nprofiles = {}\nmeasure = false\n",
                    toml::Value::String(cache.display().to_string()),
                    toml::Value::String(home.join("profiles").display().to_string()),
                );
                let eng = engine_vulkan::open(
                    boot_doc.as_bytes(),
                    runtime::engine::load::contract_for,
                )
                .map_err(|e| engine::error::Error::Load(e.to_string()))?;
                let mut adapter = shard::EngineBackendAdapter::new(eng)
                    .with_auth_token(token_for_backend.clone());
                if let Some(ckpt) = &checkpoint_override {
                    adapter = adapter.with_checkpoint_override(ckpt.clone());
                }
                Ok(Box::new(adapter))
            }
            #[cfg(feature = "wgpu")]
            "wgpu" => {
                let adapter_idx: u32 = device
                    .as_deref()
                    .and_then(|d| d.split_once(':').map(|(_, i)| i))
                    .and_then(|i| i.parse().ok())
                    .unwrap_or(0);
                let boot_doc = format!(
                    "[wgpu]\nadapter_index = {adapter_idx}\npower_preference = \"high-performance\"\nprofiles = {}\nmeasure = false\n",
                    toml::Value::String(home.join("profiles").display().to_string()),
                );
                let eng =
                    engine_wgpu::open(boot_doc.as_bytes(), runtime::engine::load::contract_for)
                        .map_err(|e| engine::error::Error::Load(e.to_string()))?;
                let mut adapter = shard::EngineBackendAdapter::new(eng)
                    .with_auth_token(token_for_backend.clone());
                if let Some(ckpt) = &checkpoint_override {
                    adapter = adapter.with_checkpoint_override(ckpt.clone());
                }
                Ok(Box::new(adapter))
            }
            other => Err(engine::error::Error::Load(format!(
                "unsupported shard engine `{other}`"
            ))),
        }
    });

    let mut srv_cfg = RemoteServerConfig::new(auth_token);
    srv_cfg.abort_grace = cfg.abort_grace;
    srv_cfg.exit_on_fatal_disconnect = cfg.exit_on_fatal_disconnect;

    ShardServer::bind(cfg.listen, factory, srv_cfg).map_err(anyhow::Error::from)
}
