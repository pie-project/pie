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
use shard::remote::{BackendFactory, RemoteServerConfig, ShardServer, load_auth_token_file};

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
    /// Optional base TCP port advertised for direct P2P communicators (`--comm-port`).
    pub data_port: Option<u16>,
    /// Optional interface IPs advertised to peers (`--comm-advertise`, repeatable).
    pub comm_advertise: Vec<String>,
    /// The engine diagnostics word list (`pie --diag …`), stated into the
    /// engine's boot as `pie serve` states it; `None` states none.
    pub diagnostics: Option<String>,
    /// This machine's device memory budget (`pie shard --budget-device`):
    /// every load takes the lesser of it and the coordinator's.
    pub budget_device: Option<u64>,
    /// Where this machine keeps its shares of snapshots (`pie shard
    /// --snapshot-dir`); `None`, [`crate::disk::shard_snapshot_dir`] of
    /// `home`.
    pub snapshot_dir: Option<PathBuf>,
}

/// Starts a [`ShardServer`] serving the requested backend over authenticated TLS 1.3.
pub fn start(cfg: ShardHostConfig) -> Result<ShardServer> {
    let auth_token = load_auth_token_file(&cfg.auth_token_file).map_err(anyhow::Error::from)?;
    let engine_kind = cfg.engine.to_lowercase();
    let token_for_backend = auth_token.clone();
    let seed = cfg.seed;
    let checkpoint_override = cfg.checkpoint.clone();
    let home = cfg.home.clone();
    let diagnostics = cfg.diagnostics.clone();
    let device = cfg.device.clone();
    let budget_device = cfg.budget_device;
    let snapshot_dir = cfg
        .snapshot_dir
        .clone()
        .unwrap_or_else(|| crate::disk::shard_snapshot_dir(&cfg.home));

    // Validate backend availability eagerly before opening the TLS listener.
    match engine_kind.as_str() {
        "cpu" => {}
        #[cfg(feature = "backend-cuda")]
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
        let _ = (
            &home,
            &device,
            &checkpoint_override,
            &diagnostics,
            budget_device,
            &snapshot_dir,
        );
        #[cfg(any(
            feature = "backend-cuda",
            feature = "vulkan",
            feature = "wgpu",
            all(feature = "metal", target_vendor = "apple")
        ))]
        let wrap = |eng: crate::backend::DriverBox| -> engine::error::Result<Box<dyn Backend>> {
            let mut core = shard::ShardCore::new(eng)
                .with_auth_token(token_for_backend.clone())
                .with_blob_cache_dir(home.join("cache").join("blobs"))
                .with_snapshot_dir(snapshot_dir.clone())?;
            if let Some(ckpt) = &checkpoint_override {
                core = core.with_checkpoint_override(ckpt.clone());
            }
            if let Some(bytes) = budget_device {
                core = core.with_device_budget(bytes);
            }
            Ok(Box::new(core))
        };
        #[cfg(any(feature = "vulkan", feature = "wgpu"))]
        let dev_idx = || -> u32 {
            device
                .as_deref()
                .and_then(|d| d.split_once(':').map(|(_, i)| i))
                .and_then(|i| i.parse().ok())
                .unwrap_or(0)
        };
        match engine_kind.as_str() {
            "cpu" => {
                let cpu = match seed {
                    Some(s) => backend_cpu::CpuBackend::deterministic(s),
                    None => backend_cpu::CpuBackend::from_checkpoint(),
                }
                .with_auth_token(token_for_backend.clone());
                Ok(Box::new(cpu))
            }
            #[cfg(feature = "backend-cuda")]
            "cuda" => {
                let boot = backend_cuda::DeviceBoot {
                    ordinal: backend_cuda::ordinal_of(device.as_deref().unwrap_or("cuda:0")),
                    world: backend_cuda::World::default(),
                    comm: None,
                    knobs: backend_cuda::Knobs {
                        profiles: Some(home.join("profiles")),
                        measuring: engine::rates::Measuring::of(false),
                        ..backend_cuda::Knobs::default()
                    },
                    cache_dir: Some(crate::disk::engine_cache_dir(&home)),
                };
                let eng = backend_cuda::open(boot, runtime::engine::load::contract_for)
                    .map_err(|e| engine::error::Error::Load(e.to_string()))?;
                wrap(Box::new(eng))
            }
            #[cfg(all(feature = "metal", target_vendor = "apple"))]
            "metal" => {
                let cache_dir = crate::disk::engine_cache_dir(&home);
                let boot_doc = crate::backend::metal_boot_doc(
                    diagnostics.as_deref(),
                    &home,
                    &cache_dir,
                    false,
                );
                let eng =
                    backend_metal::open(boot_doc.as_bytes(), runtime::engine::load::contract_for)
                        .map_err(|e| engine::error::Error::Load(e.to_string()))?;
                wrap(Box::new(eng))
            }
            #[cfg(feature = "vulkan")]
            "vulkan" => {
                let cache_dir = crate::disk::engine_cache_dir(&home);
                let boot_doc = crate::backend::vulkan_boot_doc(
                    dev_idx(),
                    false,
                    None,
                    &home,
                    &cache_dir,
                    false,
                );
                let eng =
                    backend_vulkan::open(boot_doc.as_bytes(), runtime::engine::load::contract_for)
                        .map_err(|e| engine::error::Error::Load(e.to_string()))?;
                wrap(Box::new(eng))
            }
            #[cfg(feature = "wgpu")]
            "wgpu" => {
                let boot_doc = crate::backend::wgpu_boot_doc(
                    dev_idx(),
                    "high-performance",
                    None,
                    &home,
                    false,
                );
                let eng =
                    backend_wgpu::open(boot_doc.as_bytes(), runtime::engine::load::contract_for)
                        .map_err(|e| engine::error::Error::Load(e.to_string()))?;
                wrap(Box::new(eng))
            }
            other => Err(engine::error::Error::Load(format!(
                "unsupported shard engine `{other}`"
            ))),
        }
    });

    let mut srv_cfg = RemoteServerConfig::new(auth_token);
    srv_cfg.abort_grace = cfg.abort_grace;
    srv_cfg.exit_on_fatal_disconnect = cfg.exit_on_fatal_disconnect;
    srv_cfg.data_port = cfg.data_port;
    srv_cfg.comm_advertise = cfg.comm_advertise;

    ShardServer::bind(cfg.listen, factory, srv_cfg).map_err(anyhow::Error::from)
}
