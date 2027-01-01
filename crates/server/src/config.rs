use std::path::{Path, PathBuf};

use anyhow::{Result, ensure};
pub use engine::runahead::Runahead;
use fabric::control::Role;
use serde::{Deserialize, Serialize};

/// Backend-specific option structs (typed views over `EngineConfig::options`).
pub mod backend;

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
    /// Adapters served beside the model (`[[adapters]]`), and places kept for
    /// those programs bring.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub adapters: Vec<AdapterConfig>,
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
    /// The drivers that answer the HTTP API, each at a path prefix: a
    /// request goes to the one at its path's longest prefix, `/` taking
    /// every path no longer one does. With none, only the gateway's own
    /// `/_pie/*` answers.
    #[serde(default)]
    pub routes: std::collections::BTreeMap<String, RouteConfig>,
}

/// One `[[adapters]]`: a LoRA adapter's folder as PEFT writes it, under the
/// name requests ask for it by (`name = "tldr"`, `path = "/adapters/tldr"`);
/// or a place for the adapters programs bring themselves, of rank `rank`, at
/// each linear layer whose path ends in one of `linears`
/// (`linears = ["attn.q", "attn.v"]`, `rank = 16`). Either is LoRA, or of the
/// `method` it names: a `.poem` that ships (`"ia3.poem"`), or a path.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AdapterConfig {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub path: Option<PathBuf>,
    #[serde(default)]
    pub linears: Vec<String>,
    #[serde(default)]
    pub rank: Option<u32>,
    #[serde(default)]
    pub method: Option<String>,
}

impl AdapterConfig {
    /// The name and folder of one served.
    #[must_use]
    pub fn served(&self) -> Option<(&str, &Path)> {
        Some((self.name.as_deref()?, self.path.as_deref()?))
    }

    /// The linear layers and the rank of a place kept.
    #[must_use]
    pub fn place(&self) -> Option<(&[String], u32)> {
        // (a method's banks may have no rank: they are asked at 1)
        let rank = self.rank.or(self.method.as_ref().map(|_| 1))?;
        (self.name.is_none()).then_some((&self.linears[..], rank))
    }

    fn validate(&self) -> Result<()> {
        let one = match (self.served(), self.place()) {
            (Some((name, _)), None) => {
                !name.trim().is_empty()
                    && self.linears.is_empty()
                    && (self.rank.is_none() || self.method.is_some())
                    && self.rank != Some(0)
            }
            (None, Some((linears, rank))) => !linears.is_empty() && rank > 0 && self.path.is_none(),
            _ => false,
        };
        ensure!(
            one,
            "[[adapters]] states a `name` and a `path`, or `linears` and a `rank`, and either a \
             `method` where it is not LoRA"
        );
        Ok(())
    }
}

/// A route's driver: its file (`"chatml.wasm"`, looked up among the
/// install's drivers, or a path, `"./rerank.wasm"`), with the options it
/// is handed with each request.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(untagged)]
pub enum RouteConfig {
    Driver(String),
    With(RouteWith),
}

/// A route's driver with its options: `{ driver = "...", args = { ... } }`.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RouteWith {
    pub driver: String,
    #[serde(default)]
    pub args: Option<toml::Table>,
}

impl RouteConfig {
    /// The driver's file, as the configuration names it.
    #[must_use]
    pub fn driver(&self) -> &str {
        match self {
            RouteConfig::Driver(driver) | RouteConfig::With(RouteWith { driver, .. }) => driver,
        }
    }

    /// The route's options as its driver reads them, JSON: `{}` unstated.
    ///
    /// # Errors
    ///
    /// A value JSON has no spelling for, named by its key under `at`.
    pub fn args_json(&self, at: &str) -> Result<serde_json::Value> {
        match self {
            RouteConfig::With(RouteWith {
                args: Some(args), ..
            }) => toml_json(at, args),
            _ => Ok(serde_json::json!({})),
        }
    }
}

/// `table` as JSON, each value named by its key under `at` where JSON has
/// no spelling for it.
fn toml_json(at: &str, table: &toml::Table) -> Result<serde_json::Value> {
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
            toml::Value::Table(table) => toml_json(at, table)?,
        })
    }
    Ok(table
        .iter()
        .map(|(key, value)| Ok((key.clone(), json(&format!("{at}.{key}"), value)?)))
        .collect::<Result<serde_json::Map<_, _>>>()?
        .into())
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
    /// — what `pie-server --diag …` does to the config it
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
    /// `pie-server --no-measure`: the load times nothing (`[engine] measure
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
        let mut names = std::collections::BTreeSet::from([self.model.name.as_str()]);
        for adapter in &self.adapters {
            adapter.validate()?;
            if let Some((name, _)) = adapter.served() {
                ensure!(
                    names.insert(name),
                    "[[adapters]] name = {name:?}: the model or another adapter is served by it"
                );
            }
        }
        let mut normals: std::collections::BTreeMap<String, &str> = Default::default();
        for (prefix, route) in &self.routes {
            ensure!(
                prefix.starts_with('/'),
                "routes.{prefix:?}: a route is a path prefix, starting `/`"
            );
            let normal = client::route::normal(prefix);
            ensure!(
                !client::route::is_reserved(&normal),
                "routes.{prefix:?}: `{}` and the paths under it are the gateway's own",
                client::route::RESERVED
            );
            if let Some(other) = normals.insert(normal.clone(), prefix) {
                anyhow::bail!("routes.{other:?} and routes.{prefix:?} are one prefix, `{normal}`");
            }
            ensure!(
                !route.driver().trim().is_empty(),
                "routes.{prefix:?}: the route must name a driver's file"
            );
            route.args_json(&format!("routes.{prefix:?}.args"))?;
        }
        self.engine.validate()?;
        self.server.validate()?;
        self.runtime.validate(Self::max_frames(self.engine.kind))?;
        self.sandbox.validate()?;
        self.cluster.validate()?;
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

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct OffloadConfig {
    /// Shortest uncached suffix worth a helper's prefill, its pages carried
    /// by the cluster's `pie-pool`: while the cluster has none, every pass
    /// runs at home, said once in the log. Unset, this worker's passes stay
    /// home whatever helpers the cluster names (`placement/helpers`).
    #[serde(default)]
    pub prefill_min_suffix_tokens: Option<usize>,
    /// Where this worker serves other workers' passes (`host:port`); omit to
    /// serve none. The cluster reads it as the worker's `pie/prefill-listen`:
    /// the default cluster policy names every such worker a helper. Which
    /// workers prefill this one's passes is the cluster policy's
    /// (`placement/helpers`).
    #[serde(default)]
    pub listen: Option<String>,
}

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
    /// Largest body or file a client may send in one request.
    #[serde(default = "default_max_upload")]
    pub max_upload: ByteSize,
    /// Whether clients may install their own programs, each tenant under
    /// its own names. Off, a client runs only the system's: the built-ins
    /// and what lies in `[runtime] inferlets_dir`.
    #[serde(default = "default_true")]
    pub allow_upload: bool,
    /// Whether a client may write new weights over the served model's (`reload_weights`).
    #[serde(default)]
    pub allow_weight_reload: bool,
    /// How long a stop waits for running requests; what still runs then is
    /// cut off. With the seconds the teardown takes after it
    /// (`daemon::stop::TEARDOWN`) and what the system takes to have a device's
    /// memory back it stays under what a supervisor allows:
    /// Docker kills after 10 s (`stop_grace_period`), systemd after 90
    /// (`TimeoutStopSec`), so a longer drain takes a longer one there.
    #[serde(default = "default_drain")]
    pub drain: Duration,
}

/// [`ServerConfig::drain`] where none is stated.
const DRAIN_SECS: u64 = 5;

fn default_drain() -> Duration {
    Duration::from_secs(DRAIN_SECS)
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
            drain: default_drain(),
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
    /// Allow outbound network from inferlets at all.
    #[serde(default = "default_true")]
    pub allow_network: bool,
    /// The addresses an inferlet's requests may reach (`10.0.0.0/8`,
    /// `127.0.0.1:8080`, `[::1]:80-90`), `["*"]` for any. No names: a
    /// request's host is resolved, and refused unless every address it has is
    /// among these.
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

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ModelConfig {
    /// What clients ask for this model by. Required, and free-form: it names
    /// the deployment, not the checkpoint.
    pub name: String,
    /// The architecture serving the weights: a model file with its extension
    /// (`qwen35.poem`, one of `share/pie/models`), or a path to one (it holds
    /// a `/`). Required to serve: here, or as `--arch` states it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arch: Option<String>,
    /// The architecture's arguments (`{ size = "4b", kv_dtype = "bf16" }`),
    /// as `-a size=4b` states each.
    #[serde(default, skip_serializing_if = "toml::Table::is_empty")]
    pub args: toml::Table,
    /// The `.zt` artifact served, as `ztensor import` wrote it.
    pub weights: String,
}

impl ModelConfig {
    /// What `arch` and `args` state; the file unnamed where no `arch` is.
    ///
    /// # Errors
    ///
    /// An argument that is no scalar.
    pub fn stated(&self) -> Result<runtime::arch::Arch> {
        runtime::arch::Arch::of_table(self.arch.as_deref().unwrap_or_default(), &self.args)
            .map_err(|why| anyhow::anyhow!(why.0))
    }

    /// The architecture serving `artifact`, the one it names as this config
    /// restates it; and the driver it names.
    ///
    /// # Errors
    ///
    /// An artifact that names no .poem.
    pub fn arch(
        &self,
        artifact: &Path,
    ) -> Result<(runtime::arch::Arch, Option<runtime::arch::Driver>)> {
        let (named, driver) = runtime::arch::Arch::of_artifact(artifact)
            .map_err(|why| anyhow::anyhow!("model {:?}: {}", self.name, why.0))?;
        Ok((named.restated(self.stated()?), driver))
    }

    /// Sets each of `args` over what `[model] args` states.
    pub fn set_args(&mut self, args: &poem::Args) {
        for (key, value) in args.iter() {
            let value = match value {
                poem::Arg::Bool(b) => toml::Value::Boolean(*b),
                poem::Arg::Int(i) => toml::Value::Integer(*i),
                poem::Arg::Float(f) => toml::Value::Float(*f),
                poem::Arg::Str(text) => toml::Value::String(text.clone()),
            };
            self.args.insert(key.to_string(), value);
        }
    }

    /// What this config changes about the deployment its checkpoint states:
    /// the kv dtype alone (`args.kv_dtype`).
    ///
    /// # Errors
    ///
    /// A kv dtype word this build does not know.
    pub fn overrides(&self) -> Result<runtime::engine::load::Overrides> {
        let kv = runtime::arch::Arch::of_table("", &self.args)
            .and_then(|arch| arch.kv())
            .map_err(|why| anyhow::anyhow!("model.args: {}", why.0))?;
        Ok(runtime::engine::load::Overrides {
            kv,
            ..Default::default()
        })
    }

    fn validate(&self) -> Result<()> {
        ensure!(
            !self.name.is_empty(),
            "model.name must be a non-empty string"
        );
        ensure!(
            !self.weights.trim().is_empty(),
            "model.weights must be a path to a `.zt` artifact"
        );
        if let Some(arch) = &self.arch {
            ensure!(
                !arch.trim().is_empty(),
                "model.arch must name a model file (`<family>.poem`) or a path to one"
            );
        }
        self.overrides()?;
        Ok(())
    }
}

/// `[runtime]`.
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
    /// The worker-plane PLEX 1.1 policy: a stock policy's file
    /// (`share/pie/policies/<name>.wasm`) or a component path. Omitted,
    /// `default.wasm`: idle cache a process left is kept on the device
    /// alone, decoded tail before prompt; `noop.wasm` writes no rows, so the
    /// columns' own defaults apply. The cluster plane's are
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
    /// Whether tokens may be taken back on a model of short convolutions
    /// alone (LFM2, LFM3, Inkling), as an inferlet that drafts, runs beams or
    /// retracts asks: its rows then wait in a buffer until they are folded,
    /// which takes memory and time a plain chat has no use for. A model with
    /// any other state takes them back regardless. Default `false`.
    #[serde(default)]
    pub retraction: bool,
    /// Derived cache directory override; unset uses the OS cache directory (`~/.cache/pie` or `~/Library/Caches/pie`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_dir: Option<PathBuf>,
    /// Optional directory of `.poem` model files overlaid on the ones the
    /// install ships (`share/pie/models`); unset serves those alone.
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

/// The worker policy a worker runs when its configuration names none.
const DEFAULT_WORKER_POLICY: &str = "default.wasm";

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
            retraction: false,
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
    /// The longest an app that states no `max_context` is served, or the
    /// model's own where that is shorter ([`crate::embed::Settings`]).
    #[serde(skip)]
    pub context_at_most: Option<u32>,
    /// The most patches of pictures one fire reads, so of one picture: a
    /// larger picture is scaled down to it. Omit for 4096 at most (about
    /// one megapixel at 16-pixel patches), or more where the model's
    /// program states more; a higher one takes more of the device's memory.
    #[serde(default)]
    pub max_patches: Option<u32>,
    /// The most lanes one fire carries, so the most sequences that step
    /// together: more wait their turn. Omit for the engine's own, which suits
    /// a server; one user's load at few lanes is ready sooner and keeps less,
    /// for it prepares no wider fire.
    #[serde(default)]
    pub max_lanes: Option<u32>,
    /// Whether a load times the device measurements no stored or committed
    /// profile states under a matching key (its rates, each dense kernel's
    /// curve at the model's planes, the dense settle), and keeps them for
    /// the next boot. `false` times nothing: each is served by the engine's
    /// estimate, named in the load log, and nothing is stored (`pie-server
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
    /// The cpu engine's device is the host: what a load may take of its
    /// memory, weights, sequences and fires.
    pub budget_device: Option<ByteSize>,
    /// The tokens of kv the device holds (`3248 * page size`), for a run
    /// that must compare at a fixed cache: the device pool holds exactly
    /// the pages they fill, beside the weights and the shapes it always
    /// holds, and the load is refused where `budget_device` (or the whole
    /// device) cannot hold that. Omit to size the cache by what the device
    /// has. cuda only.
    pub kv_device_tokens: Option<u64>,
    /// The host tier: the most host memory suspended kv pages and state slots
    /// may take (`"32GiB"`), shared by the tensor-parallel ranks. Omitted, it
    /// is the engine's to seat. cuda: every seat at the context served, within
    /// half of what the host has free (so workers sharing a host each find
    /// room) and four device pools. xla: what the device's pool holds. vulkan
    /// and webgpu: none, what is suspended goes to the disk (`budget_disk`).
    /// A device whose memory is the host's (metal, an integrated GPU, the cpu
    /// engine) has none, and refuses one stated.
    ///
    /// A running request pushed out of the device goes to the tiers below and
    /// is read back. A finished conversation's cached prompt is not kept on
    /// the disk by the `default` policy: with no host tier it is dropped when
    /// the device's room runs out, and the next turn reads its prompt again,
    /// the same answer with a slower first word. Stated on vulkan or webgpu,
    /// this keeps it.
    pub budget_host: Option<ByteSize>,
    /// The most host memory pinned for routed experts the device does not
    /// hold (`"16GiB"`), so that it reads one in place where a fire asks
    /// for it. `0` pins none: each is then copied from the model's file as a
    /// fire asks, which is several times slower. Omit to pin them where that
    /// leaves at least half of the host's free memory. vulkan only.
    pub pinned_experts: Option<ByteSize>,
    /// Whether weights the device has no room to hold may be streamed to it
    /// from host memory as fires ask for them (a mixture's experts), which
    /// answers, many times slower. `false`: the load is refused instead, with
    /// what it lacked. Omit to let it stream. cuda only.
    pub stream_weights: Option<bool>,
    /// The disk tier: the most disk suspended kv may spill into once the
    /// host tier is full (`"200GiB"`), shared by the ranks, in slot files
    /// under `disk_path`. Omitted: the engine derives it from what can be
    /// parked (every seat's state and kv at the full context, and the guest
    /// state the device holds live), within the free space under
    /// `disk_path` less what is left for everything else there (the smaller
    /// of a tenth of the disk and 20 GB; on Android its low-storage threshold)
    /// and what the filesystem keeps from an unprivileged process, named in
    /// the boot line. 0, or a disk with no more free than that: no disk tier
    /// (the tiers are the device and, where there is one, the host), so kv
    /// pressure on a device with no host tier restarts processes.
    pub budget_disk: Option<ByteSize>,
    /// Where the disk tier's slot files go. Omit for a directory of the
    /// checkpoint's own under `<cache_dir>/kv`.
    pub disk_path: Option<PathBuf>,
    /// How much of the device budget this load gives back to the system's
    /// memory pressure, in `[0, 1]`: the device target is
    /// `floor + (budget - floor) * (1 - yield * pressure)`, with pressure
    /// the OS's own reading in `0..1` (Linux and Android PSI, macOS's
    /// available memory). `0` (a dedicated machine) holds the whole budget
    /// and reads nothing; above 0, a load on a system whose pressure cannot
    /// be read is refused by name. The floor is what the load promised: one
    /// lane at the full `max_context`, the reserved chunks, the activation
    /// span and the dense weights, so a long `max_context` raises the floor
    /// and with it lowers how far yield can press: at the default context
    /// (the model's own, where the device holds one sequence of it) the floor
    /// may be most of the budget, and yield then does little. State a
    /// `max_context` no longer than the requests need for it to give back
    /// more. Nothing else that moves
    /// the budget (the room the host has, a policy's budget) goes below it
    /// either, for there no request is served; where the device refuses the
    /// pool even that, a request that finds no room is refused by name until
    /// the memory is let go.
    /// The pressure is read each second while nothing runs too, so an idle
    /// server gives back what it holds unused. Once pressure goes, the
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
            host_programs: None,
            weights_held: true,
            weights_stay: self.stream_weights == Some(false),
            pinned_experts: self.pinned_experts.map(|b| b.as_bytes()),
            // The runtime's to state, of the adapters it read.
            adapters: engine::Adapters::default(),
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
            !none || self.disk_path.is_none(),
            "engine.memory.disk_path names a disk tier, but budget_disk \
             = 0 states none; omit budget_disk (a derived tier) or remove it"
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
    /// The context a load of the served program states.
    pub(crate) fn context(&self) -> Option<u32> {
        let own = || crate::backend::declared_context().unwrap_or(u32::MAX);
        (self.max_context).or_else(|| self.context_at_most.map(|most| most.min(own())))
    }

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
            self.max_patches != Some(0),
            "engine.max_patches = 0 reads no picture; omit it for the engine's own ceiling"
        );
        ensure!(
            self.max_lanes != Some(0),
            "engine.max_lanes = 0 serves no sequence; omit it for the engine's own ceiling"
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
        ensure!(
            self.memory.stream_weights.is_none() || self.kind == EngineKind::Cuda,
            "engine.memory.stream_weights says whether the cuda engine may stream weights; the \
             {} engine is not told so, so omit the key",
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
    fn a_stop_s_drain_is_the_server_s_where_stated() {
        let with = |line: &str| {
            let toml: toml::Table = MINIMAL_METAL.parse().unwrap();
            let mut server = (toml.get("server").cloned())
                .unwrap_or_else(|| toml::Value::Table(toml::Table::new()));
            let stated: toml::Table = line.parse().unwrap();
            server.as_table_mut().unwrap().extend(stated);
            let mut toml = toml;
            toml.insert("server".into(), server);
            Config::parse(&toml.to_string()).unwrap().server.drain
        };
        assert_eq!(with("").as_secs(), DRAIN_SECS);
        assert_eq!(with("drain = \"40s\"").as_secs(), 40);
    }

    #[test]
    fn max_patches_is_the_engine_s_where_stated() {
        let with = |line: &str| Config::parse(&MINIMAL_METAL.replace("[engine]", line));
        assert_eq!(with("[engine]").unwrap().engine.max_patches, None);
        let stated = with("[engine]\nmax_patches = 8100").unwrap();
        assert_eq!(stated.engine.max_patches, Some(8100));
        let refused = with("[engine]\nmax_patches = 0").unwrap_err();
        assert!(refused.to_string().contains("engine.max_patches"));
    }

    #[test]
    fn a_route_names_a_driver_with_its_args() {
        let with = |routes: &str| Config::parse(&format!("{MINIMAL_METAL}\n[routes]\n{routes}\n"));
        let cfg = with(
            "\"/v1/embeddings\" = \"embed.wasm\"\n\"/\" = { driver = \"chatml.wasm\", args = { tools = \"xml\", think_cue = true } }",
        )
        .unwrap();
        assert_eq!(cfg.routes["/v1/embeddings"].driver(), "embed.wasm");
        assert_eq!(cfg.routes["/"].driver(), "chatml.wasm");
        assert_eq!(
            cfg.routes["/"].args_json("at").unwrap(),
            serde_json::json!({"tools": "xml", "think_cue": true})
        );
        assert_eq!(
            cfg.routes["/v1/embeddings"].args_json("at").unwrap(),
            serde_json::json!({})
        );
        for (routes, said) in [
            ("\"v1\" = \"embed.wasm\"", "path prefix"),
            ("\"/\" = \"\"", "name a driver"),
            (
                "\"/\" = { driver = \"chatml.wasm\", args = { at = 2026-01-01 } }",
                "args.at",
            ),
            ("\"/_pie\" = \"embed.wasm\"", "the gateway's own"),
            ("\"/_pie/x/\" = \"embed.wasm\"", "the gateway's own"),
            (
                "\"/v1\" = \"embed.wasm\"\n\"/v1/\" = \"chatml.wasm\"",
                "are one prefix",
            ),
        ] {
            let why = format!("{:#}", with(routes).unwrap_err());
            assert!(why.contains(said), "{why}");
        }
        // No route, no driver: none is mounted.
        assert!(Config::parse(MINIMAL_METAL).unwrap().routes.is_empty());
    }

    /// A cuda load may be told never to stream its weights, and may stream them
    /// where it is told nothing; no other engine is told.
    #[test]
    fn a_cuda_load_may_be_told_to_hold_its_weights() {
        let told = |text: &str| Config::parse(text).map(|cfg| cfg.engine.memory.residency());
        let cuda = MINIMAL_METAL
            .replace("type = \"metal\"", "type = \"cuda\"")
            .replace("[\"metal:0\"]", "[\"cuda:0\"]");
        assert!(!told(&cuda).expect("told nothing").weights_stay);
        let hold = "\n[engine.memory]\nstream_weights = false\n";
        assert!(told(&format!("{cuda}{hold}")).expect("told").weights_stay);
        let why = told(&format!("{MINIMAL_METAL}{hold}")).expect_err("metal is not told");
        assert!(
            format!("{why:#}").contains("engine.memory.stream_weights"),
            "{why:#}"
        );
    }

    /// `[model]` holds four keys: `name`, `arch`, `args`, `weights`; any
    /// other is an unknown key.
    #[test]
    fn the_model_is_named_by_its_arch_args_and_weights() {
        let cfg = Config::parse(&MINIMAL_METAL.replace(
            "weights = \"./qwen3-0.6b.zt\"",
            "arch = \"qwen3.poem\"\nargs = { size = \"0.6b\", kv_dtype = \"e4m3\" }\n\
             weights = \"./qwen3-0.6b.zt\"",
        ))
        .expect("the four keys");
        let arch = cfg.model.stated().unwrap();
        assert_eq!(arch.file, "qwen3.poem");
        assert_eq!(arch.args.get("size"), Some(&poem::Arg::Str("0.6b".into())));
        assert_eq!(cfg.model.overrides().unwrap().kv, Some(poem::Dtype::E4m3));
        let unstated = Config::parse(MINIMAL_METAL).unwrap();
        assert_eq!(unstated.model.stated().unwrap().file, "");
        let stated = MINIMAL_METAL.replace("[model]\n", "[model]\ndtype = \"bf16\"\n");
        let why = Config::parse_file(&stated, None).unwrap_err();
        assert!(
            format!("{why:#}").contains("unknown key `model.dtype`"),
            "{why:#}"
        );
        let kv = MINIMAL_METAL.replace("[model]\n", "[model]\nargs = { kv_dtype = \"q9\" }\n");
        assert!(Config::parse(&kv).is_err());
    }

    use super::*;

    const MINIMAL_METAL: &str = r#"
[model]
name = "default"
weights = "./qwen3-0.6b.zt"

[engine]
type = "metal"
device = ["metal:0"]
"#;

    #[test]
    fn config_every_case() {
        an_unknown_key_is_refused();
        the_diag_flag_states_the_engines_diagnostics_key();
        measuring_is_skipped_where_the_engine_skips_and_refused_elsewhere();
        the_dispatch_depth_is_bounded_by_the_engine_kind();
    }

    /// A default home has a disk tier: `budget_disk` omitted leaves its size
    /// to the engine (derived from what can be parked, within the free
    /// disk), on unified and discrete devices alike, so kv pressure
    /// suspends to disk rather than restarting processes. A stated 0 is no
    /// disk tier, a positive budget is its size, and a disk path beside a
    /// stated 0 is refused by name.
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
        let path = "disk_path = \"/nvme/pie\"";
        let derived = format!("{MINIMAL_METAL}\n[engine.memory]\n{path}\n");
        Config::parse(&derived).expect("a path for the derived tier");
        let toml = format!("{MINIMAL_METAL}\n[engine.memory]\nbudget_disk = \"0B\"\n{path}\n");
        let refused = Config::parse(&toml).expect_err(path);
        assert!(
            format!("{refused:#}").contains("budget_disk = 0 states none"),
            "{refused:#}"
        );
    }

    /// A staged engine keeps the 64-bit ring's 15 frames.
    fn the_dispatch_depth_is_bounded_by_the_engine_kind() {
        for (depth, ok) in [(15, true), (16, false)] {
            let toml = format!("{MINIMAL_METAL}\n[runtime]\nframe_dispatch_depth = {depth}\n");
            let cfg: Config = toml::from_str(&toml).unwrap();
            assert_eq!(cfg.validate().is_ok(), ok, "metal at depth {depth}");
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
}
