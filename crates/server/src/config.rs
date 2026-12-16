use std::path::{Path, PathBuf};

use anyhow::{Result, ensure};
pub use engine::runahead::Runahead;
use fabric::control::Role;
use serde::{Deserialize, Serialize};

/// Backend-specific option structs (typed views over `EngineConfig::options`).
pub mod backend;
/// The dotted-path schema `pie config set`/`get` walk.
pub mod schema;

pub use backend::{
    CerebrasEngineOptions, CpuEngineOptions, CudaEngineOptions, MetalEngineOptions,
    VulkanEngineOptions, WgpuEngineOptions, XlaEngineOptions,
};
pub use units::{ByteSize, Duration};

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    /// Client-facing listener.
    #[serde(default)]
    pub server: ServerConfig,
    /// OpenTelemetry export. Off unless an endpoint is named.
    #[serde(default)]
    pub telemetry: TelemetryConfig,
    /// The single `[model]` table. Pie serves exactly one model.
    pub model: ModelConfig,
    /// Which backend runs the model, on what devices.
    pub engine: EngineConfig,
    /// Batching and timeout policy. Every field has a measured default; the
    /// frame knobs are part of the guest contract.
    #[serde(default)]
    pub runtime: RuntimeConfig,
    /// The box an inferlet runs in: what it may reach, and how big it may get.
    #[serde(default)]
    pub sandbox: SandboxConfig,
    /// The cluster plane this worker joins (controller + role + gateways).
    #[serde(default)]
    pub cluster: ClusterConfig,
    /// Other workers' part in this one's passes, and its in theirs.
    #[serde(default)]
    pub offload: OffloadConfig,
}

impl Config {
    /// Parse the operator's file into a validated [`Config`]. The file's
    /// shape is this struct's: a key is where it is written.
    ///
    /// Pure: no file IO, no env, no clap.
    pub fn parse(s: &str) -> Result<Self> {
        Self::parse_file(s, None)
    }

    /// [`Config::parse`] of the file at `path`: a key no section declares
    /// is refused by the file, line and dotted key, to be deleted.
    pub fn parse_file(s: &str, path: Option<&Path>) -> Result<Self> {
        let at = |line: Option<usize>| {
            let file = path.map_or_else(|| "config".to_string(), |p| p.display().to_string());
            line.map_or(file.clone(), |line| format!("{file}:{line}"))
        };
        let cfg: Config = toml::from_str(s).map_err(|e| match unknown_field(e.message()) {
            Some(field) => {
                let start = e.span().map(|span| span.start);
                let table = start.map(|start| table_at(s, start)).unwrap_or_default();
                let line = start.map(|start| s[..start].matches('\n').count() + 1);
                anyhow::anyhow!("{}: {}", at(line), unknown_key(&table, field))
            }
            None => anyhow::anyhow!("{}: {e}", at(None)),
        })?;
        cfg.validate()
            .map_err(|e| match e.downcast_ref::<UnknownKey>() {
                Some(UnknownKey { table, field }) => anyhow::anyhow!(
                    "{}: {}",
                    at(line_of(s, table, field)),
                    unknown_key(table, field)
                ),
                None => e,
            })?;
        Ok(cfg)
    }

    /// State a diagnostics word list into `[engine] diagnostics`
    /// — what `pie serve --diag …` / `pie run --diag …` does to the config it
    /// just read, so a person debugging never edits a file to turn a trace on.
    ///
    /// The words themselves are the shell's vocabulary and are parsed there
    /// (`backend_cuda::Diagnostics`, `backend_metal::Diagnostics`), at boot,
    /// where an unknown one refuses by name.
    ///
    /// # Errors
    ///
    /// An engine flavor with no diagnostics record. A flag that quietly did
    /// nothing would be the same silence the typed record exists to end.
    /// `pie serve --no-measure`: the load times nothing (`[engine] measure
    /// = false`), refused by name on an engine that does not skip yet.
    pub fn skip_measuring(&mut self) -> Result<()> {
        self.engine.measure = false;
        self.engine.validate()
    }

    pub fn state_diagnostics(&mut self, words: &str) -> Result<()> {
        match self.engine.kind {
            EngineKind::Cuda | EngineKind::Metal => {
                self.engine.options.insert(
                    "diagnostics".to_string(),
                    toml::Value::String(words.to_string()),
                );
                Ok(())
            }
            other => anyhow::bail!(
                "`--diag` names engine diagnostics and the {} engine has no \
                 diagnostics record; the cuda and metal shells do",
                other.as_str()
            ),
        }
    }

    /// The most `[runtime] frame_dispatch_depth` an engine kind takes: a
    /// staging ring's bound ([`Runahead::MAX_FRAMES`]), or for the cerebras
    /// engine, which posts frames to a host queue, [`Runahead::UNSTAGED_MAX_FRAMES`].
    fn max_frames(kind: EngineKind) -> u8 {
        match kind {
            EngineKind::Cerebras => Runahead::UNSTAGED_MAX_FRAMES,
            _ => Runahead::MAX_FRAMES,
        }
    }

    pub fn validate(&self) -> Result<()> {
        self.model.validate()?;
        self.engine.validate()?;
        self.server.validate()?;
        self.runtime.validate(Self::max_frames(self.engine.kind))?;
        self.sandbox.validate()?;
        self.cluster.validate()?;
        self.offload.validate()?;
        Ok(())
    }

    /// Default OS-standard cache directory (`~/Library/Caches/pie` on macOS,
    /// `~/.cache/pie` on Linux, `%LOCALAPPDATA%\pie` on Windows).
    #[must_use]
    pub fn default_os_cache_dir() -> PathBuf {
        #[cfg(not(target_arch = "wasm32"))]
        {
            dirs::cache_dir()
                .map(|dir| dir.join("pie"))
                .unwrap_or_else(|| std::env::temp_dir().join("pie"))
        }
        #[cfg(target_arch = "wasm32")]
        {
            PathBuf::from("/tmp/pie")
        }
    }

    /// Effective derived-cache directory (`[runtime] cache_dir` or OS cache).
    #[must_use]
    pub fn effective_cache_dir(&self) -> PathBuf {
        self.runtime
            .cache_dir
            .clone()
            .unwrap_or_else(Self::default_os_cache_dir)
    }

    /// Effective profile file or profiles shelf directory (`[engine] profile`
    /// or `<effective_cache_dir>/profiles`).
    #[must_use]
    pub fn effective_profiles_path(&self) -> PathBuf {
        self.engine
            .profile
            .clone()
            .unwrap_or_else(|| self.effective_cache_dir().join("profiles"))
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct OffloadConfig {
    /// Shortest uncached suffix worth a helper's prefill. Unset, this
    /// worker's passes stay home whatever helpers the cluster names
    /// (`placement/helpers`).
    #[serde(default)]
    pub prefill_min_suffix_tokens: Option<usize>,
    /// How KV pages cross between workers — see [`OffloadTransfer`].
    #[serde(default)]
    pub transfer: OffloadTransfer,
    /// Where this worker serves other workers' passes (`host:port`); omit to
    /// serve none. The cluster reads it as the worker's `pie/prefill-listen`:
    /// the default cluster policy names every such worker a helper. Which
    /// workers prefill this one's passes, and which pools keep its runs, are
    /// the cluster policy's (`placement/helpers`, `replication/workers`).
    #[serde(default)]
    pub listen: Option<String>,
}

impl Default for OffloadConfig {
    fn default() -> Self {
        Self {
            prefill_min_suffix_tokens: None,
            transfer: OffloadTransfer::Auto,
            listen: None,
        }
    }
}

impl OffloadConfig {
    fn validate(&self) -> Result<()> {
        ensure!(
            cfg!(feature = "nixl") || self.transfer != OffloadTransfer::Nixl,
            "[offload] transfer = \"nixl\" needs a build with the `nixl` feature; \"auto\" \
             takes the bulk link"
        );
        Ok(())
    }
}

/// How KV pages cross between workers.
///
/// `Nixl` reads a peer's kv in place, device to device, where both workers
/// export kv of one layout; a build without the `nixl` feature (built
/// against `NIXL_PREFIX`) refuses it. Otherwise the pages' bytes ride the
/// bulk link, a peer's prefill streamed back a layer at a time as it is
/// computed. `Auto` takes the bulk link: the stream overlaps the transfer
/// with the prefill, a read in place starts only once it is done, and only
/// the operator knows whether NIXL reaches the peer's device memory directly
/// (RDMA, NVLink) or copies it through host memory over TCP.
#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum OffloadTransfer {
    Inline,
    Nixl,
    #[default]
    Auto,
}

/// Cluster topology this worker joins (`pie-controller` + role + gateways).
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ClusterConfig {
    /// Controller endpoint (`tcp://host:port`, a bare `host:port`, or `unix:/path`).
    #[serde(default = "default_controller")]
    pub controller: String,
    /// This worker's role (`decode` or `prefill`).
    #[serde(default = "default_role")]
    pub role: Role,
    /// Pinned gateway endpoint(s) this worker dials into beyond controller discovery.
    #[serde(default)]
    pub gateways: Vec<String>,
    /// Coupled EP group membership (`--ep`, `None` for independent DP replicas).
    #[serde(skip)]
    pub ep_group: Option<fabric::control::EpGroupMember>,
}

fn default_controller() -> String {
    "127.0.0.1:7000".to_string()
}

fn default_role() -> Role {
    Role::Decode
}

impl Default for ClusterConfig {
    fn default() -> Self {
        Self {
            controller: default_controller(),
            role: default_role(),
            gateways: Vec::new(),
            ep_group: None,
        }
    }
}

impl ClusterConfig {
    pub(crate) fn validate(&self) -> Result<()> {
        ensure!(
            is_valid_endpoint(&self.controller),
            "[cluster] controller must be a valid `host:port`, `tcp://host:port`, or `unix:/path` endpoint (got {:?})",
            self.controller
        );
        for gw in &self.gateways {
            ensure!(
                is_valid_endpoint(gw),
                "[cluster] gateway endpoint must be a valid `host:port`, `tcp://host:port`, or `unix:/path` endpoint (got {gw:?})"
            );
        }
        ensure!(
            self.role != Role::Encode,
            "[cluster] role \"encode\" is not served: no worker computes a media encode for \
             another"
        );
        Ok(())
    }
}

fn is_valid_endpoint(addr: &str) -> bool {
    let addr = addr.trim();
    if addr.is_empty() {
        return false;
    }
    if let Some(path) = addr.strip_prefix("unix:") {
        return !path.trim().is_empty();
    }
    let host_port = addr.strip_prefix("tcp://").unwrap_or(addr);
    let Some((host, port)) = host_port.rsplit_once(':') else {
        return false;
    };
    !host.is_empty() && port.parse::<u16>().is_ok()
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ServerConfig {
    /// Address the client edge binds (`host:port`). Loopback by default -- a
    /// reachable port should be something an operator asks for; port 0 asks
    /// the OS for a free one.
    #[serde(default = "default_listen")]
    pub listen: std::net::SocketAddr,
    /// Verbose server logging, and passed down to the embedded engine.
    /// Independent of `--log-level`, which sets the tracing filter.
    #[serde(default)]
    pub verbose: bool,
    /// Tokio worker threads. Derived from the visible CPUs: half of them,
    /// capped at 64.
    #[serde(default = "default_worker_threads")]
    pub worker_threads: usize,
    /// Largest blob a client may upload in one request.
    #[serde(default = "default_max_upload")]
    pub max_upload: ByteSize,
    /// Whether clients may install their own programs, each tenant under
    /// its own names. Off, a client runs only the system's: the built-ins
    /// and what `pie inferlet install` put here.
    #[serde(default = "default_true")]
    pub allow_upload: bool,
    /// Whether a client may write new weights over the served model's (`reload_weights`).
    #[serde(default)]
    pub allow_weight_reload: bool,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            listen: default_listen(),
            verbose: false,
            worker_threads: default_worker_threads(),
            max_upload: default_max_upload(),
            allow_upload: true,
            allow_weight_reload: false,
        }
    }
}

impl ServerConfig {
    fn validate(&self) -> Result<()> {
        ensure!(self.worker_threads > 0, "server.worker_threads must be > 0");
        ensure!(
            self.max_upload.as_bytes() > 0,
            "server.max_upload must be > 0"
        );
        Ok(())
    }
}

fn default_listen() -> std::net::SocketAddr {
    std::net::SocketAddr::from(([127, 0, 0, 1], 8080))
}
fn default_true() -> bool {
    true
}
// Half the CPUs leave the rest to the engine's own threads (its serve loop,
// the tokenizer and lane pools); a box whose quota the workers alone fill
// (24 of an H100 node's, or 48 of a dual-socket B200 NUMA node's) settles a
// decode fleet into lockstep, its guests trailing every frame: 7.5k tok/s
// against 18.7k at 12 on DeepSeek-V4's miniature, 64 lanes.
fn default_worker_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| (n.get() / 2).clamp(1, 16))
        .unwrap_or(4)
}
fn default_max_upload() -> ByteSize {
    ByteSize::from_mib(256)
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TelemetryConfig {
    /// The OTLP collector to export traces to (`http://localhost:4317`);
    /// omit to export none.
    #[serde(default)]
    pub endpoint: Option<String>,
    /// `service.name` on exported spans.
    #[serde(default = "default_service_name")]
    pub service_name: String,
}

impl Default for TelemetryConfig {
    fn default() -> Self {
        Self {
            endpoint: None,
            service_name: default_service_name(),
        }
    }
}

fn default_service_name() -> String {
    "pie".to_string()
}

/// The box an inferlet runs in: its walls and its size.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SandboxConfig {
    /// Give each inferlet a private `/scratch` with read-write access.
    /// Off by default: nothing else in the sandbox reaches a filesystem.
    #[serde(default)]
    pub allow_fs: bool,
    /// Where the per-process `/scratch` directories are made. Ignored unless
    /// `allow_fs` is set.
    #[serde(default = "default_scratch_dir")]
    pub scratch_dir: PathBuf,
    /// Allow outbound network from inferlets at all. `false` is the tight
    /// setting -- it is the only one that also stops `wasi:http`.
    #[serde(default = "default_true")]
    pub allow_network: bool,
    /// Hosts an inferlet may reach, `["*"]` for any.
    ///
    /// Filters `wasi:sockets` only; `wasi:http` bypasses it, so use
    /// `allow_network = false` instead when that matters.
    #[serde(default = "default_network_allowed_hosts")]
    pub network_allowed_hosts: Vec<String>,
    /// Instances the wasmtime pooling allocator may hold. A ceiling on
    /// concurrent inferlets, its address space reserved up front; unset,
    /// what this process's address space fits. A count that does not fit
    /// is refused at boot.
    #[serde(default)]
    pub max_instances: Option<u32>,
    /// Linear memory one instance may address.
    #[serde(default = "default_max_memory")]
    pub max_memory: ByteSize,
    /// Linear memory kept resident when an instance is returned to the pool,
    /// rather than decommitted. Trades RSS for a cheaper next start; `0B`
    /// keeps none.
    #[serde(default = "default_warm_memory")]
    pub warm_memory: ByteSize,
    /// Unused pool slots kept warm rather than torn down.
    #[serde(default = "default_warm_slots")]
    pub warm_slots: u32,
}

impl Default for SandboxConfig {
    fn default() -> Self {
        Self {
            allow_fs: false,
            scratch_dir: default_scratch_dir(),
            allow_network: true,
            network_allowed_hosts: default_network_allowed_hosts(),
            max_instances: None,
            max_memory: default_max_memory(),
            warm_memory: default_warm_memory(),
            warm_slots: default_warm_slots(),
        }
    }
}

impl SandboxConfig {
    fn validate(&self) -> Result<()> {
        ensure!(
            self.max_instances != Some(0),
            "sandbox.max_instances must be > 0"
        );
        ensure!(
            self.max_memory.as_bytes() > 0,
            "sandbox.max_memory must be > 0"
        );
        Ok(())
    }
}

fn default_max_memory() -> ByteSize {
    ByteSize::from_mib(4096)
}
fn default_warm_memory() -> ByteSize {
    ByteSize::from_mib(16)
}
fn default_warm_slots() -> u32 {
    1024
}
fn default_scratch_dir() -> PathBuf {
    // wasm32 has no temp dir to ask for (`temp_dir` panics); the browser's
    // sandbox reads no files anyway.
    if cfg!(target_arch = "wasm32") {
        PathBuf::from("/tmp/pie")
    } else {
        std::env::temp_dir().join("pie")
    }
}
fn default_network_allowed_hosts() -> Vec<String> {
    vec!["*".to_string()]
}

/// A key no section of the config declares: in `table` (dotted, empty at
/// the top), named `field`.
#[derive(Debug)]
struct UnknownKey {
    table: String,
    field: String,
}

impl std::fmt::Display for UnknownKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&unknown_key(&self.table, &self.field))
    }
}

impl std::error::Error for UnknownKey {}

/// The refusal of an unknown key, whatever key it is.
fn unknown_key(table: &str, field: &str) -> String {
    let key = if table.is_empty() {
        field.to_string()
    } else {
        format!("{table}.{field}")
    };
    format!("unknown key `{key}`; delete it (it isn't a setting)")
}

/// The field a deserializer's "unknown field" error names.
fn unknown_field(message: &str) -> Option<&str> {
    message.strip_prefix("unknown field `")?.split('`').next()
}

/// The table (dotted) a TOML document's byte `at` lies in: the last header
/// before it.
fn table_at(text: &str, at: usize) -> String {
    let mut table = String::new();
    for line in text[..at.min(text.len())].lines() {
        if let Some(header) = header(line) {
            table = header;
        }
    }
    table
}

/// The table a header line opens, `[a.b]` or `[[a.b]]`.
fn header(line: &str) -> Option<String> {
    let line = line.trim();
    let inner = line
        .strip_prefix("[[")
        .and_then(|l| l.strip_suffix("]]"))
        .or_else(|| line.strip_prefix('[').and_then(|l| l.strip_suffix(']')))?;
    Some(
        inner
            .split('.')
            .map(str::trim)
            .collect::<Vec<_>>()
            .join("."),
    )
}

/// The line (from 1) where `field` is stated in `table`.
fn line_of(text: &str, table: &str, field: &str) -> Option<usize> {
    let mut current = String::new();
    for (at, line) in text.lines().enumerate() {
        if let Some(header) = header(line) {
            current = header;
            continue;
        }
        let stated = line.split('=').next().map(str::trim);
        if current == table && stated == Some(field) {
            return Some(at + 1);
        }
    }
    None
}

/// `[model] rope_scaling`: the YaRN a deployment stretches its model's
/// native context by.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RopeScalingConfig {
    pub rope_type: String,
    pub factor: f64,
    #[serde(default)]
    pub original_max_position_embeddings: Option<u32>,
}

impl RopeScalingConfig {
    /// The whole YaRN factor this states.
    ///
    /// # Errors
    ///
    /// A type other than YaRN, or a factor not a whole number past one.
    pub fn yarn(&self) -> Result<u32> {
        ensure!(
            self.rope_type == "yarn",
            "model.rope_scaling: pie stretches a served context by YaRN, not {:?}; other \
             scalings are what a model's own package states",
            self.rope_type
        );
        ensure!(
            self.factor > 1.0 && self.factor.fract() == 0.0 && self.factor < 1024.0,
            "model.rope_scaling.factor is a whole number past 1, not {}",
            self.factor
        );
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "checked whole and in range above"
        )]
        Ok(self.factor as u32)
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ModelConfig {
    /// What clients ask for this model by. Required, and free-form: it names
    /// the deployment, not the checkpoint.
    pub name: String,
    /// Path to a `.zt` serving artifact (packed with `ztensor import`) or a
    /// local checkpoint directory. See `weights::resolve`. `weights` names
    /// it too, as a program's config spells it.
    #[serde(alias = "weights")]
    pub source: String,
    /// The program that serves the checkpoint: an entry's stem
    /// (`qwen35_d0p8b`, a file of the installed models) or a path to one
    /// (`./my_model.poem`). It serves the checkpoint (a directory or a
    /// GGUF) as stored: of the keys below, `kv_dtype` alone applies.
    /// Unstated, the entry an artifact's stamp names serves it; a checkpoint
    /// is served by the one entry that reads it, told by its tensors' names
    /// and shapes, else by a package of the catalog.
    #[serde(default)]
    pub spec: Option<String>,
    /// The weight precision to serve (`bf16`, `u4g64`, or a mixed recipe's
    /// banks joined with `+`, as `u4g64+u2g64`). The checkpoint stores its own
    /// and is served at it; stating one picks between artifacts of one model
    /// and refuses a checkpoint stored at another. Omit to serve what is
    /// stored.
    #[serde(default)]
    pub weight_precision: Option<String>,
    /// The dtype the kv cache is kept at. Omit for the model's default.
    #[serde(default)]
    pub kv_dtype: Option<String>,
    /// Parts of the checkpoint to leave unloaded (`vision`, `selfcond`).
    #[serde(default)]
    pub skip_parts: Vec<String>,
    /// The drafter to serve with (`mtp`, `dflash`, `dflash2`, `dspark`,
    /// `eagle`), or `none` to serve without the checkpoint's. The artifact
    /// must carry it — `ztensor import <target-dir> --aux <head-dir> --deployment <name>`
    /// overlays an auxiliary head. Omit to serve with whatever the checkpoint
    /// carries.
    #[serde(default)]
    pub drafter: Option<String>,
    /// A rope scaling to serve the model past its native context, as
    /// config.json (or vLLM's `--hf-overrides`) spells one: `{ rope_type =
    /// "yarn", factor = 4 }`, the factor whole, its
    /// `original_max_position_embeddings` the package's native context.
    /// Unstated, a YaRN the checkpoint's config.json states is served where
    /// the model's package does not turn one on its own.
    #[serde(default)]
    pub rope_scaling: Option<RopeScalingConfig>,
    /// The driver that serves the HTTP API routes: its name (`chatml`, the
    /// `share/pie/drivers/chatml.wasm` of an install), or a path to a
    /// component of your own (one with a `/`, or ending `.wasm`);
    /// `drivers/README.md` gives each model's. Unbound, those routes answer
    /// 404, and `pie run` works as ever.
    #[serde(default)]
    pub driver: Option<String>,
    /// The driver's own knobs, carried to it with every request and read by
    /// nothing else: `{ format = "qwen3" }` names the release whose template
    /// it writes. In the browser they need no `driver`: they are for the
    /// program its page installs.
    #[serde(default)]
    pub driver_args: Option<toml::Table>,
    /// Dtype weights are materialized in.
    #[serde(default = "default_weight_dtype")]
    pub weight_dtype: String,
}

fn default_weight_dtype() -> String {
    "bfloat16".to_string()
}

impl ModelConfig {
    /// What this config changes about the deployment its checkpoint states.
    ///
    /// # Errors
    ///
    /// A precision or kv dtype word this build does not know; a part or
    /// drafter word is checked against the model when the deployment is
    /// composed.
    pub fn overrides(&self) -> Result<runtime::engine::load::Overrides> {
        let dtype = |word: &str, field: &str| {
            poem::star::dtype_of(word.trim())
                .ok_or_else(|| anyhow::anyhow!("model.{field} = {word:?} names no dtype"))
        };
        let precision = self
            .weight_precision
            .as_deref()
            .map(|words| {
                words
                    .split('+')
                    .map(|w| {
                        poem::star::precision_of(w.trim()).ok_or_else(|| {
                            anyhow::anyhow!("model.weight_precision = {w:?} names no dtype")
                        })
                    })
                    .collect()
            })
            .transpose()?;
        let kv = self
            .kv_dtype
            .as_deref()
            .map(|w| dtype(w, "kv_dtype"))
            .transpose()?;
        let off = self
            .skip_parts
            .iter()
            .map(|word| word.trim().to_string())
            .collect();
        let drafter = match self.drafter.as_deref().map(str::trim) {
            None => None,
            Some("none") => Some(None),
            Some(word) => Some(Some(word.to_string())),
        };
        Ok(runtime::engine::load::Overrides {
            precision,
            kv,
            off,
            drafter,
            tp: None,
            ep: None,
            rank: None,
            expert_replicas: None,
            yarn: self
                .rope_scaling
                .as_ref()
                .map(RopeScalingConfig::yarn)
                .transpose()?,
            yarn_original: self
                .rope_scaling
                .as_ref()
                .and_then(|r| r.original_max_position_embeddings),
        })
    }

    /// `driver_args` as a driver reads them, JSON: `{}` unstated.
    ///
    /// # Errors
    ///
    /// A value JSON has no spelling for, named by its key.
    pub fn driver_args_json(&self) -> Result<serde_json::Value> {
        fn json(at: &str, value: &toml::Value) -> Result<serde_json::Value> {
            Ok(match value {
                toml::Value::Datetime(_) => {
                    anyhow::bail!("{at}: JSON has no date or time; state it as a string")
                }
                toml::Value::Float(f) => serde_json::Number::from_f64(*f)
                    .ok_or_else(|| anyhow::anyhow!("{at}: JSON has no {f}"))?
                    .into(),
                toml::Value::String(s) => s.clone().into(),
                toml::Value::Integer(i) => (*i).into(),
                toml::Value::Boolean(b) => (*b).into(),
                toml::Value::Array(items) => items
                    .iter()
                    .enumerate()
                    .map(|(i, item)| json(&format!("{at}[{i}]"), item))
                    .collect::<Result<Vec<_>>>()?
                    .into(),
                toml::Value::Table(table) => object(at, table)?,
            })
        }
        fn object(at: &str, table: &toml::Table) -> Result<serde_json::Value> {
            Ok(table
                .iter()
                .map(|(key, value)| Ok((key.clone(), json(&format!("{at}.{key}"), value)?)))
                .collect::<Result<serde_json::Map<_, _>>>()?
                .into())
        }
        object(
            "model.driver_args",
            self.driver_args.as_ref().unwrap_or(&toml::Table::new()),
        )
    }

    fn validate(&self) -> Result<()> {
        ensure!(
            !self.name.is_empty(),
            "model.name must be a non-empty string"
        );
        ensure!(
            self.driver.as_ref().is_none_or(|d| !d.trim().is_empty()),
            "model.driver must name a driver or a path to one"
        );
        self.driver_args_json()?;
        ensure!(
            !self.source.trim().is_empty(),
            "model.source must be a path to a `.zt` artifact or checkpoint directory"
        );
        if let Some(spec) = &self.spec {
            ensure!(
                !spec.trim().is_empty(),
                "model.spec must name an entry or a path"
            );
            self.refuse_unserved_keys(spec)?;
        }
        self.overrides()?;
        Ok(())
    }

    /// Refuses the keys a program, `spec`, has no use for: it serves its
    /// checkpoint as stored, and what these pick, the checkpoint states.
    pub(crate) fn refuse_unserved_keys(&self, spec: &str) -> Result<()> {
        for (stated, key) in [
            (self.weight_precision.is_some(), "weight_precision"),
            (!self.skip_parts.is_empty(), "skip_parts"),
            (self.drafter.is_some(), "drafter"),
            (self.rope_scaling.is_some(), "rope_scaling"),
        ] {
            ensure!(
                !stated,
                "model.{key} does not apply to a program (`model.spec = {spec:?}`), which \
                 serves the checkpoint as it is stored: delete it"
            );
        }
        Ok(())
    }
}

/// `[runtime]`. `runtime.submit_deadline` and `runtime.silence_timeout` were
/// removed (no lane is dropped from a frame, and no process terminated, on
/// a timer any more): a config that still carries either is refused at load
/// as an unknown field. To migrate, delete the line.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RuntimeConfig {
    /// Waves per frame (*k*): how many token steps the wait-all quorum admits
    /// before it runs. A deployment constant, fixed at runtime start like the
    /// KV page size. Bounded above by the CUDA engine — see [`Self::validate`].
    #[serde(default = "default_frame_size")]
    pub frame_size: u32,
    /// Frames the runtime keeps posted to the engine but not yet retired: the
    /// dispatch loop's enqueue horizon, keeping the GPU from idling between
    /// frames. Bounded jointly with `frame_size` — see [`Self::validate`].
    /// Unstated: the engine's preference, else 2 ([`Self::dispatch_depth`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame_dispatch_depth: Option<u32>,
    /// Hard cap on inferlets admitted at once. Omit to derive it from the
    /// engine's fire lanes, which is what fills a batch.
    #[serde(default)]
    pub max_concurrent_processes: Option<usize>,
    /// The worker-plane PLEX 1.1 policy: a stock policy's name (`policies/`) or a
    /// component path. Omitted, `default`: idle cache a process left is kept
    /// on the device alone, decoded tail before prompt; `noop` writes no
    /// rows, so the columns' own defaults apply. The cluster plane's are
    /// `[cluster] cluster_policies`.
    #[serde(default = "default_worker_policy")]
    pub worker_policy: String,
    /// What handle snapshots may take on disk; past it a save is refused.
    #[serde(default = "default_snapshot_budget")]
    pub snapshot_budget: ByteSize,
    /// Whether a forward pass keeps the prompt checkpoints its program asks
    /// for (`ForwardPass::checkpoints`), so a later prompt sharing the prefix
    /// resumes from them. `false` keeps none: every prompt is computed whole,
    /// and no device room goes to cached prefixes (vLLM's
    /// `--no-enable-prefix-caching`). Default `true`.
    #[serde(default = "default_true")]
    pub prefix_caching: bool,
    /// Derived cache directory override; unset uses the OS cache directory (`~/.cache/pie` or `~/Library/Caches/pie`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_dir: Option<PathBuf>,
    /// Optional `.poem` model catalog overlay directory; unset uses built-in in-memory packages.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub models_dir: Option<PathBuf>,
    /// Optional `<language>.wasm` directory; unset searches `<exe_dir>/../share/pie/languages`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub languages_dir: Option<PathBuf>,
    /// Optional persistent directory for installed inferlets; unset keeps uploads purely in memory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inferlets_dir: Option<PathBuf>,
    /// Optional directory enabling persistent KV handle snapshots; unset keeps snapshots disabled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot_dir: Option<PathBuf>,
}

/// The worker policy a worker runs when its configuration names none:
/// `daemon::paths`' name, said here too because a wasm32 worker (the tab's)
/// links no `daemon`.
const DEFAULT_WORKER_POLICY: &str = "default";

fn default_worker_policy() -> String {
    DEFAULT_WORKER_POLICY.to_string()
}

fn default_snapshot_budget() -> ByteSize {
    ByteSize::from_mib(64 * 1024)
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            frame_size: default_frame_size(),
            frame_dispatch_depth: None,
            max_concurrent_processes: None,
            worker_policy: default_worker_policy(),
            snapshot_budget: default_snapshot_budget(),
            prefix_caching: true,
            cache_dir: None,
            models_dir: None,
            languages_dir: None,
            inferlets_dir: None,
            snapshot_dir: None,
        }
    }
}

impl RuntimeConfig {
    /// The frames the runtime keeps posted: the stated depth, else the engine's preference
    /// (`engine`, 0: none), else 2.
    #[must_use]
    pub fn dispatch_depth(&self, engine: u32) -> u32 {
        self.frame_dispatch_depth.unwrap_or(if engine > 0 {
            engine
        } else {
            DEFAULT_FRAME_DISPATCH_DEPTH
        })
    }

    fn validate(&self, max_frames: u8) -> Result<()> {
        ensure!(self.frame_size >= 1, "runtime.frame_size must be >= 1");
        let depth = self.dispatch_depth(0);
        ensure!(depth >= 1, "runtime.frame_dispatch_depth must be >= 1");
        ensure!(
            self.frame_size <= u32::from(Runahead::STEPS_MAX),
            "runtime.frame_size must be at most {} (got {}): it is `k` in the engine's \
             staging formula `frames_in_flight * k + 1`, and the frame scheduler was \
             built and measured around that bound \
             (`engine::runahead::Runahead::STEPS_MAX`)",
            Runahead::STEPS_MAX,
            self.frame_size
        );
        ensure!(
            depth <= u32::from(max_frames),
            "runtime.frame_dispatch_depth must be at most {} (got {}) on this engine: \
             an engine with a staging ring publishes its free set as one 64-bit \
             word, and `frames_in_flight * {} + 1` must fit in it \
             (`engine::runahead::Runahead::MAX_FRAMES`; the cerebras engine, \
             which has none, takes up to `Runahead::UNSTAGED_MAX_FRAMES`)",
            max_frames,
            depth,
            Runahead::STEPS_MAX
        );
        if let Some(n) = self.max_concurrent_processes {
            ensure!(n > 0, "runtime.max_concurrent_processes must be > 0 if set");
        }
        Ok(())
    }
}

fn default_frame_size() -> u32 {
    2
}

const DEFAULT_FRAME_DISPATCH_DEPTH: u32 = 2;

/// `[engine]`: the keys every engine reads, and beside them the named
/// engine's own, each checked against that engine's options struct.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct EngineConfig {
    /// Which engine hosts this model. Every kind parses; one this build does
    /// not host is refused by name at boot.
    #[serde(rename = "type")]
    pub kind: EngineKind,
    /// The devices it runs on, by name (`cuda:0`, `vulkan:1`, `tpu:0`): one
    /// string or a list.
    #[serde(deserialize_with = "deserialize_string_or_list")]
    pub device: Vec<String>,
    /// Ranks the model is sharded across within each pipeline stage (`T >= 1`).
    #[serde(default = "default_tp_size")]
    pub tensor_parallel_size: u32,
    /// Pipeline stages the model is partitioned across (`P >= 1`).
    #[serde(default = "default_pp_size")]
    pub pipeline_parallel_size: u32,
    /// Expert-parallel ranks across which MoE routed experts are partitioned (`E >= 1`).
    #[serde(default = "default_ep_size")]
    pub expert_parallel_size: u32,
    /// Bearer token file authenticating `--rendezvous` / `--join` and cross-process `comm` links.
    #[serde(default)]
    pub auth_token_file: Option<PathBuf>,
    /// Slots each expert-parallel rank holds past its share of a MoE layer's
    /// experts, which the busiest experts' replicas fill.
    #[serde(default)]
    pub expert_replicas: u32,
    /// The longest sequence (prompt + output) one lane holds, in tokens: a
    /// product limit, not a memory one. Omit for the model's own context,
    /// shortened to what the device holds where one sequence at it would
    /// not fit.
    #[serde(default)]
    pub max_context: Option<u32>,
    /// Whether a load times the device measurements no stored or committed
    /// profile states under a matching key (its rates, each dense kernel's
    /// curve at the model's planes, the dense settle), and keeps them for
    /// the next boot. `false` times nothing: each is served by the engine's
    /// estimate, named in the load log, and nothing is stored (`pie serve
    /// --no-measure`). Vulkan, wgpu, and a one-device cuda engine (CUDA or
    /// ROCm); xla, whose load times nothing on the device, states it to the
    /// runtime, which estimates the host cover rather than timing it.
    #[serde(default = "default_measure")]
    pub measure: bool,
    /// `[engine.memory]`: the optional caps for sharing a machine.
    #[serde(default)]
    pub memory: MemoryConfig,
    /// Optional explicit device tuning profile `.toml` file or profiles directory; unset uses `<cache_dir>/profiles`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<PathBuf>,
    /// Optional `.poem` kernel manifest overlay directory; unset uses built-in kernels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kernels_dir: Option<PathBuf>,
    /// Engine-specific knobs, written beside the common keys. Embedded
    /// engines parse this into typed option structs.
    #[serde(flatten)]
    pub options: toml::Table,
}

/// `[engine.memory]`: what a load may take of the machine. Memory sizing
/// reads none of these by default: the engine measures the device and
/// uses all of it, and how it is split between weights, state and fires
/// follows demand at run time. An empty table is the best configuration
/// for a dedicated machine; each key is a cap for sharing one.
#[derive(Debug, Clone, Default, PartialEq, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct MemoryConfig {
    /// The most device memory this load takes (`"20GiB"`), per device, for
    /// a device shared with another process. Omit to use the whole device.
    pub budget_device: Option<ByteSize>,
    /// The tokens of kv the device holds (`3248 * page size`), for a run
    /// that must compare at a fixed cache: the device pool holds exactly
    /// the pages they fill, beside the weights and the shapes it always
    /// holds, and the load is refused where `budget_device` (or the whole
    /// device) cannot hold that. Omit to size the cache by what the device
    /// has. cuda only.
    pub kv_device_tokens: Option<u64>,
    /// The most pinned host memory suspended kv pages and state slots may
    /// take (`"32GiB"`), shared by the tensor-parallel ranks. Omit for every
    /// seat at full context, within half of what the host has free (so
    /// workers sharing a host each find room). pie cannot compute kv again,
    /// so this is where memory contention goes: it cannot be turned off.
    pub budget_host: Option<ByteSize>,
    /// The disk tier: the most disk suspended kv may spill into once the
    /// host tier is full (`"200GiB"`), shared by the ranks, in slot files
    /// under `disk_path`. Omitted: the engine derives it from what can be
    /// parked (every seat's state and kv at the full context, and the guest
    /// state the device holds live), within the free space under
    /// `disk_path` less the OS's own low-storage reserve (Android's
    /// low-storage threshold; elsewhere what the filesystem keeps from an
    /// unprivileged process), named in the boot line. 0: no disk tier (the tiers are the device and, where
    /// there is one, the host), so kv pressure on a device with no host
    /// tier restarts processes.
    pub budget_disk: Option<ByteSize>,
    /// Where the disk tier's slot files go. Omit for
    /// `<cache_dir>/kv/<checkpoint digest>`.
    pub disk_path: Option<PathBuf>,
    /// Keeps the disk tier for the next run: its slot files stay under
    /// `disk_path` with a journal of the sealed pages they hold, and a
    /// restart takes those pages back as cache. Off by default; cuda only,
    /// and not for a model with recurrent state or a window.
    pub disk_persistent: bool,
    /// How much of the device budget this load gives back to the system's
    /// memory pressure, in `[0, 1]`: the device target is
    /// `floor + (budget - floor) * (1 - yield * pressure)`, with pressure
    /// the OS's own reading in `0..1` (Linux and Android PSI, macOS's
    /// available memory). `0` (a dedicated machine) holds the whole budget
    /// and reads nothing; above 0, a load on a system whose pressure cannot
    /// be read is refused by name. The floor is what the load promised: one
    /// lane at the full `max_context`, the reserved chunks, the activation
    /// span and the dense weights, so a long `max_context` raises the floor
    /// and with it lowers how far yield can press. Once pressure goes, the
    /// pool grows back only on demand, up to the target: nothing is
    /// allocated for nobody. At `1` the pool trims under moderate pressure
    /// too, by design; `0` never trims. Omitted, it is `0`: the pool holds
    /// the budget the deployment states, on unified memory too.
    ///
    /// What a lower target gives back is the pool's free segments, and
    /// segments whose chunks move into the room left in the rest. Short of
    /// that room, the weight cache is shed, then idle cache goes, in
    /// retention-priority, then least-recently-used, order: down a tier
    /// only where a `retention/tiers` row or the policy's tiers default
    /// names one, else dropped (idle cache no row keys, all of it under
    /// `noop`, and what an exited process left under `default`). The
    /// activation rung comes down last. Live, suspended and resting
    /// state is never given up for it: what they hold stays held.
    ///
    /// Idle cache is not timed out by the runtime: it stays until a demand,
    /// or a lower target, needs its room. How long it is kept past that is
    /// the policy's to state.
    #[serde(rename = "yield")]
    pub yield_share: Option<f64>,
}

impl MemoryConfig {
    /// Overrides `budget_device` with an exact byte count (e.g. from `--budget-device`).
    pub fn set_budget_device_bytes(&mut self, bytes: u64) {
        self.budget_device = Some(ByteSize::from_bytes(bytes));
    }

    /// Overrides `budget_host` with an exact byte count (e.g. from `--budget-host`).
    pub fn set_budget_host_bytes(&mut self, bytes: u64) {
        self.budget_host = Some(ByteSize::from_bytes(bytes));
    }

    /// What a load may take of the machine, in the form the engine's load
    /// contract states it. The weights start held (every streamable atom
    /// resident where the pool seats them all); live demand may take them
    /// off the device later.
    #[must_use]
    pub fn residency(&self) -> engine::Residency {
        engine::Residency {
            device: engine::Allowance {
                budget: self.budget_device.map(|b| b.as_bytes()),
            },
            device_kv_budget: None,
            device_kv_tokens: self.kv_device_tokens,
            host_kv_budget: self.budget_host.map(|b| b.as_bytes()),
            kv_seats: None,
            // Absent: the engine's derived tier; a stated 0: none.
            disk_kv_budget: self.budget_disk.map(|b| b.as_bytes()),
            disk_kv_dir: self.disk_path.clone(),
            disk_kv_persistent: self.disk_persistent,
            kv_export: false,
            host_programs: None,
            weights_held: true,
        }
    }

    /// How much of the device budget this load gives back to the system's
    /// memory pressure; `None` where the deployment states none, for the
    /// load to resolve by the engines' memory.
    ///
    /// # Errors
    ///
    /// `yield` is outside `[0, 1]`, refused by name.
    pub fn yields(&self) -> Result<Option<runtime::governor::Yield>> {
        Ok(self
            .yield_share
            .map(runtime::governor::Yield::new)
            .transpose()?)
    }

    fn validate(&self) -> Result<()> {
        self.yields()?;
        ensure!(
            self.kv_device_tokens != Some(0),
            "engine.memory.kv_device_tokens = 0 holds no kv; state the tokens the device \
             holds or omit the key"
        );
        let none = self.budget_disk.is_some_and(|b| b.as_bytes() == 0);
        ensure!(
            !none || (self.disk_path.is_none() && !self.disk_persistent),
            "engine.memory.disk_path or disk_persistent names a disk tier, but budget_disk \
             = 0 states none; omit budget_disk (a derived tier) or remove them"
        );
        for (key, budget) in [
            ("budget_device", self.budget_device),
            ("budget_host", self.budget_host),
        ] {
            ensure!(
                budget.is_none_or(|b| b.as_bytes() > 0),
                "engine.memory.{key} is zero, and a load needs some of every tier it \
                 has; state a real budget or omit the key"
            );
        }
        Ok(())
    }
}

/// Stage layer partitioning strategy across pipeline stages.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PpStageCut {
    Balanced,
    Weighted(Vec<u64>),
}

const fn default_ep_size() -> u32 {
    1
}

impl EngineConfig {
    /// The named engine's own keys as its options struct.
    ///
    /// # Errors
    ///
    /// A key the engine does not declare, or a value of the wrong type.
    pub fn options_as<T: serde::de::DeserializeOwned>(&self) -> Result<T> {
        toml::Value::Table(self.options.clone())
            .try_into()
            .map_err(|e: toml::de::Error| match unknown_field(e.message()) {
                Some(field) => anyhow::Error::new(UnknownKey {
                    table: "engine".to_string(),
                    field: field.to_string(),
                }),
                None => anyhow::anyhow!(
                    "invalid [engine] options for engine type {:?}: {e}",
                    self.kind,
                ),
            })
    }

    fn validate(&self) -> Result<()> {
        ensure!(!self.device.is_empty(), "engine.device must be non-empty");
        ensure!(
            self.max_context != Some(0),
            "engine.max_context = 0 holds no sequence; omit it for the model's own context"
        );
        ensure!(
            self.pipeline_parallel_size >= 1,
            "engine.pipeline_parallel_size must be >= 1"
        );
        ensure!(
            self.expert_parallel_size >= 1,
            "engine.expert_parallel_size must be >= 1"
        );
        self.memory.validate()?;
        ensure!(
            self.measure
                || matches!(
                    self.kind,
                    EngineKind::Vulkan
                        | EngineKind::Wgpu
                        | EngineKind::Metal
                        | EngineKind::Xla
                        | EngineKind::Cpu
                )
                || (self.kind == EngineKind::Cuda && self.device.len() == 1),
            "engine.measure = false skips the measurements a load takes on the vulkan, wgpu, \
             metal and xla engines and a one-device cuda engine; the {} engine{} still measures outside \
             that path, so omit the key",
            self.kind.as_str(),
            if self.kind == EngineKind::Cuda {
                " across devices"
            } else {
                ""
            }
        );
        ensure!(
            self.memory.kv_device_tokens.is_none() || self.kind == EngineKind::Cuda,
            "engine.memory.kv_device_tokens sizes the cuda engine's device pool; the {} engine \
             does not size its pool by tokens, so omit the key",
            self.kind.as_str()
        );
        match self.kind {
            EngineKind::Cuda => {
                self.options_as::<CudaEngineOptions>()?;
            }
            EngineKind::Metal => {
                self.options_as::<MetalEngineOptions>()?;
            }
            EngineKind::Vulkan => {
                self.options_as::<VulkanEngineOptions>()?;
            }
            EngineKind::Wgpu => self.options_as::<WgpuEngineOptions>()?.validate()?,
            EngineKind::Xla => {
                self.options_as::<XlaEngineOptions>()?;
            }
            EngineKind::Cerebras => self.options_as::<CerebrasEngineOptions>()?.validate()?,
            EngineKind::Cpu => {
                self.options_as::<CpuEngineOptions>()?;
            }
        }
        Ok(())
    }
}

/// Which engine `[engine] type` names.
///
/// Every name here is offered; each is one `--features` flag away.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EngineKind {
    /// Native CUDA engine — embedded as a static lib in `worker`
    /// (requires `--features cuda`).
    Cuda,
    /// Native MLX + Metal engine for Apple Silicon.
    Metal,
    /// Pure-Rust Vulkan engine: portable rather than vendor-specific, on
    /// whatever Vulkan 1.3 device the machine exposes.
    Vulkan,
    /// The WebGPU shell — one binary over Vulkan, Metal, D3D12 or WebGPU,
    /// whichever the machine has.
    Wgpu,
    /// The XLA shell: a PJRT plugin, libtpu on a TPU host.
    Xla,
    /// The Cerebras shell: the fabric simulator or a CS system reached by cmaddr.
    Cerebras,
    /// Reference CPU shard engine (`backend-cpu`) supporting `PP x TP` serving.
    Cpu,
}

impl EngineKind {
    pub fn as_str(self) -> &'static str {
        match self {
            EngineKind::Cuda => "cuda",
            EngineKind::Metal => "metal",
            EngineKind::Vulkan => "vulkan",
            EngineKind::Wgpu => "wgpu",
            EngineKind::Xla => "xla",
            EngineKind::Cerebras => "cerebras",
            EngineKind::Cpu => "cpu",
        }
    }
}

fn default_tp_size() -> u32 {
    1
}
fn default_pp_size() -> u32 {
    1
}
fn default_measure() -> bool {
    true
}
/// Accept either a single string or a list of strings.
fn deserialize_string_or_list<'de, D>(d: D) -> Result<Vec<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::de::{self, Visitor};
    use std::fmt;

    struct V;
    impl<'de> Visitor<'de> for V {
        type Value = Vec<String>;
        fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
            f.write_str("a string or list of strings")
        }
        fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
            Ok(vec![v.to_string()])
        }
        fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
            Ok(vec![v])
        }
        fn visit_seq<A: de::SeqAccess<'de>>(self, mut s: A) -> Result<Self::Value, A::Error> {
            let mut out = Vec::new();
            while let Some(v) = s.next_element::<String>()? {
                out.push(v);
            }
            Ok(out)
        }
    }
    d.deserialize_any(V)
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_driver_and_its_args_are_the_models_keys() {
        let with = |keys: &str| {
            Config::parse(&MINIMAL_METAL.replace("[model]\n", &format!("[model]\n{keys}\n")))
        };
        let cfg = with("driver = \"chatml\"\ndriver_args = { thinks = false }").unwrap();
        assert_eq!(cfg.model.driver.as_deref(), Some("chatml"));
        // It crosses to an expert-parallel peer whole.
        let sent = rmp_serde::to_vec_named(&cfg.model).unwrap();
        let model: ModelConfig = rmp_serde::from_slice(&sent).unwrap();
        assert_eq!(model.driver_args, cfg.model.driver_args);
        for (keys, said) in [
            ("driver = \"\"", "model.driver"),
            ("driver_args = { at = 2026-01-01 }", "model.driver_args.at"),
            ("driver_args = { of = [nan] }", "model.driver_args.of[0]"),
        ] {
            let why = format!("{:#}", with(keys).unwrap_err());
            assert!(why.contains(said), "{why}");
        }
    }

    /// The defaults said here are `daemon::paths`' own.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn the_default_policies_are_the_stock_ones() {
        assert_eq!(
            super::DEFAULT_WORKER_POLICY,
            daemon::paths::DEFAULT_WORKER_POLICY
        );
    }

    use super::*;

    const MINIMAL_METAL: &str = r#"
[model]
name = "default"
source = "Qwen/Qwen3-0.6B"

[engine]
type = "metal"
device = ["metal:0"]
"#;

    #[test]
    fn config_every_case() {
        an_unknown_key_is_refused();
        a_worker_states_no_cluster_policies();
        the_policies_default_to_the_built_in_defaults();
        the_diag_flag_states_the_engines_diagnostics_key();
        measuring_is_skipped_where_the_engine_skips_and_refused_elsewhere();
        an_engine_s_own_key_is_written_beside_the_common_ones();
        parses_minimal_metal_config();
        every_engine_kind_round_trips_through_its_config_string();
        the_operator_adapter_keys_are_unknown_fields();
        the_dispatch_depth_is_bounded_by_the_engine_kind();
    }

    /// A default home has a disk tier: `budget_disk` omitted leaves its size
    /// to the engine (derived from what can be parked, within the free
    /// disk), on unified and discrete devices alike, so kv pressure
    /// suspends to disk rather than restarting processes. A stated 0 is no
    /// disk tier, a positive budget is its size, and a disk path or
    /// persistence beside a stated 0 is refused by name.
    /// A program (`[model] spec`) serves `weights` as stored: of the keys
    /// that pick a deployment, `kv_dtype` alone applies.
    #[test]
    fn a_program_serves_its_weights_as_stored() {
        let program = MINIMAL_METAL.replace(
            "source = \"Qwen/Qwen3-0.6B\"",
            "spec = \"qwen35_d0p8b\"\nweights = \"./Qwen3.5-0.8B\"\nkv_dtype = \"e4m3\"",
        );
        let cfg = Config::parse_file(&program, None).expect("a program's config");
        assert_eq!(cfg.model.spec.as_deref(), Some("qwen35_d0p8b"));
        assert_eq!(cfg.model.source, "./Qwen3.5-0.8B");
        for key in [
            "weight_precision = \"bf16\"",
            "skip_parts = [\"vision\"]",
            "drafter = \"mtp\"",
            "rope_scaling = { rope_type = \"yarn\", factor = 4 }",
        ] {
            let stated = program.replace("kv_dtype = \"e4m3\"", key);
            let why = Config::parse_file(&stated, None).unwrap_err();
            assert!(
                format!("{why:#}").contains("does not apply to a program"),
                "{key}: {why:#}"
            );
        }
    }

    #[test]
    fn a_default_home_has_a_disk_tier_and_0_states_none() {
        let unset = Config::parse(MINIMAL_METAL).unwrap();
        assert_eq!(
            unset.engine.memory.residency().disk_kv_budget,
            None,
            "unstated: the engine derives the disk tier"
        );
        let zero = format!("{MINIMAL_METAL}\n[engine.memory]\nbudget_disk = \"0B\"\n");
        let cfg = Config::parse(&zero).expect("0 is no disk tier, not refused");
        assert_eq!(
            cfg.engine.memory.residency().disk_kv_budget,
            Some(0),
            "stated: none"
        );
        let sized = format!("{MINIMAL_METAL}\n[engine.memory]\nbudget_disk = \"2GiB\"\n");
        let cfg = Config::parse(&sized).unwrap();
        assert_eq!(cfg.engine.memory.residency().disk_kv_budget, Some(2 << 30));
        for stray in ["disk_path = \"/nvme/pie\"", "disk_persistent = true"] {
            let derived = format!("{MINIMAL_METAL}\n[engine.memory]\n{stray}\n");
            Config::parse(&derived).expect("a path or persistence for the derived tier");
            let toml = format!("{MINIMAL_METAL}\n[engine.memory]\nbudget_disk = \"0B\"\n{stray}\n");
            let refused = Config::parse(&toml).expect_err(stray);
            assert!(
                format!("{refused:#}").contains("budget_disk = 0 states none"),
                "{stray}: {refused:#}"
            );
        }
    }

    /// A staged engine keeps the 64-bit ring's 15 frames; only the cerebras
    /// shell, which posts frames to a host queue, takes more.
    fn the_dispatch_depth_is_bounded_by_the_engine_kind() {
        for (depth, ok) in [(15, true), (16, false)] {
            let toml = format!("{MINIMAL_METAL}\n[runtime]\nframe_dispatch_depth = {depth}\n");
            let cfg: Config = toml::from_str(&toml).unwrap();
            assert_eq!(cfg.validate().is_ok(), ok, "metal at depth {depth}");
        }
        assert_eq!(
            Config::max_frames(EngineKind::Cerebras),
            Runahead::UNSTAGED_MAX_FRAMES
        );
        for kind in [
            EngineKind::Cuda,
            EngineKind::Metal,
            EngineKind::Vulkan,
            EngineKind::Wgpu,
            EngineKind::Xla,
        ] {
            assert_eq!(Config::max_frames(kind), Runahead::MAX_FRAMES, "{kind:?}");
        }
    }

    /// A key no section declares is refused by name, rather than read as
    /// nothing.
    fn an_unknown_key_is_refused() {
        for (section, key) in [
            ("server", "host = \"127.0.0.1\""),
            ("model", "model = \"x\""),
            ("runtime", "policy = \"noop\""),
            ("cache", "dir = \"/tmp/x\""),
        ] {
            let toml = format!("{MINIMAL_METAL}\n[{section}]\n{key}\n");
            assert!(
                Config::parse(&toml).is_err(),
                "[{section}] {key} should not parse"
            );
        }
    }

    fn a_worker_states_no_cluster_policies() {
        let toml = format!("{MINIMAL_METAL}\n[cluster]\ncluster_policies = [\"my-policy\"]\n");
        assert!(
            Config::parse(&toml).is_err(),
            "cluster_policies belongs solely in pie-controller's config"
        );
    }

    /// Unstated, a worker runs `default` and joins `127.0.0.1:7000` as `decode`.
    fn the_policies_default_to_the_built_in_defaults() {
        let cfg = Config::parse(MINIMAL_METAL).unwrap();
        assert_eq!(cfg.runtime.worker_policy, "default");
        assert_eq!(cfg.cluster.controller, "127.0.0.1:7000");
        assert_eq!(cfg.cluster.role, Role::Decode);
        assert_eq!(
            cfg.offload.prefill_min_suffix_tokens, None,
            "passes stay home"
        );
        let none = format!("{MINIMAL_METAL}\n[runtime]\nworker_policy = \"noop\"\n");
        let cfg = Config::parse(&none).unwrap();
        assert_eq!(cfg.runtime.worker_policy, "noop");
        let distributed = format!(
            "{MINIMAL_METAL}\n[cluster]\ncontroller = \"10.0.0.1:7000\"\nrole = \"prefill\"\n"
        );
        let cfg = Config::parse(&distributed).expect("explicit cluster controller and role");
        assert_eq!(cfg.cluster.controller, "10.0.0.1:7000");
        assert_eq!(cfg.cluster.role, Role::Prefill);
    }

    /// `--diag` writes `[engine] diagnostics`, and a flavor with no
    /// diagnostics record says so instead of swallowing the flag. The word
    /// list is the shell's, so this side keeps it whole rather than parsing
    /// it: a config that states one is the string it stated.
    fn the_diag_flag_states_the_engines_diagnostics_key() {
        let mut cfg: Config = toml::from_str(MINIMAL_METAL).unwrap();
        cfg.state_diagnostics("tier-trace,kernel-profile=2")
            .expect("the metal shell has a diagnostics record");
        assert_eq!(
            cfg.engine
                .options
                .get("diagnostics")
                .and_then(toml::Value::as_str),
            Some("tier-trace,kernel-profile=2"),
            "the words reach the engine's own options table"
        );

        let vulkan = MINIMAL_METAL
            .replace("type = \"metal\"", "type = \"vulkan\"")
            .replace("metal:0", "vulkan:0");
        let mut cfg: Config = toml::from_str(&vulkan).unwrap();
        let why = cfg
            .state_diagnostics("tier-trace")
            .expect_err("the vulkan shell has none");
        assert!(
            why.to_string().contains("vulkan"),
            "and the refusal names the flavor: {why}"
        );
    }

    fn measuring_is_skipped_where_the_engine_skips_and_refused_elsewhere() {
        let mut cfg: Config = toml::from_str(MINIMAL_METAL).unwrap();
        cfg.skip_measuring().expect("metal skips");
        assert!(!cfg.engine.measure);
        let group = MINIMAL_METAL
            .replace("type = \"metal\"", "type = \"cuda\"")
            .replace("[\"metal:0\"]", "[\"cuda:0\", \"cuda:1\"]");
        let mut cfg: Config = toml::from_str(&group).unwrap();
        cfg.skip_measuring()
            .expect_err("a cuda group measures outside the skip path");
    }

    fn an_engine_s_own_key_is_written_beside_the_common_ones() {
        let toml = MINIMAL_METAL.replace(
            "device = [\"metal:0\"]",
            "device = [\"metal:0\"]\ndiagnostics = \"cut-trace\"",
        );
        let cfg = Config::parse(&toml).expect("an engine key beside the common ones");
        assert_eq!(
            cfg.engine
                .options
                .get("diagnostics")
                .and_then(toml::Value::as_str),
            Some("cut-trace"),
            "it lands in the engine-specific options"
        );
        assert!(!cfg.engine.options.contains_key("type"));
    }

    fn parses_minimal_metal_config() {
        let cfg: Config = toml::from_str(MINIMAL_METAL).unwrap();
        cfg.validate().unwrap();
        assert_eq!(cfg.engine.kind, EngineKind::Metal);
        assert_eq!(cfg.engine.device, vec!["metal:0".to_string()]);
        assert_eq!(cfg.server.listen.port(), 8080);
    }

    /// Every engine kind's `as_str` is the word a config file spells it with;
    /// `as_str` is a hand-written match and nothing ties it to serde's
    /// `rename_all` if they drift.
    fn every_engine_kind_round_trips_through_its_config_string() {
        const KINDS: &[(EngineKind, &str)] = &[
            (EngineKind::Cuda, "cuda"),
            (EngineKind::Metal, "metal"),
            (EngineKind::Vulkan, "vulkan"),
            (EngineKind::Wgpu, "wgpu"),
            (EngineKind::Xla, "xla"),
            (EngineKind::Cerebras, "cerebras"),
        ];
        for (kind, spelled) in KINDS {
            assert_eq!(kind.as_str(), *spelled, "{kind:?} names itself");
            let toml = format!(
                "[model]\nname = \"default\"\nsource = \"Qwen/Qwen3-0.6B\"\n\n\
                 [engine]\ntype = \"{spelled}\"\ndevice = [\"{spelled}:0\"]\n"
            );
            let cfg: Config = toml::from_str(&toml)
                .unwrap_or_else(|e| panic!("`type = \"{spelled}\"` does not parse: {e}"));
            assert_eq!(cfg.engine.kind, *kind);
            cfg.validate()
                .unwrap_or_else(|e| panic!("a minimal `{spelled}` config does not validate: {e}"));
            let round = toml::Value::try_from(*kind).expect("a kind serializes");
            assert_eq!(round.as_str(), Some(*spelled));
        }
        assert_eq!(
            KINDS.len(),
            6,
            "an engine kind was added without a line here, so nothing checks its \
             config spelling"
        );
    }

    /// An adapter comes through a program: `[model]` declares neither an
    /// adapter directory nor a roster.
    fn the_operator_adapter_keys_are_unknown_fields() {
        for (key, line) in [
            ("adapter_dir", "adapter_dir = \"/srv/adapters\""),
            ("adapters", "[model.adapters]\nseats = 1"),
        ] {
            let toml = MINIMAL_METAL.replace(
                "source = \"Qwen/Qwen3-0.6B\"",
                &format!("source = \"Qwen/Qwen3-0.6B\"\n{line}"),
            );
            let err = toml::from_str::<Config>(&toml).unwrap_err().to_string();
            assert!(err.contains(&format!("unknown field `{key}`")), "{err}");
        }
    }
}
