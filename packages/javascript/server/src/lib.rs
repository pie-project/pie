//! `@pie-project/server`: embedded Pie runtime inside a Node process.
//!
//! [`server::Server::start`] brings up the embedded runtime and engine from the
//! same config schema the CLI reads, speaking in-process sessions with zero
//! network sockets. Blocking calls run as napi async tasks on the libuv thread
//! pool and reach JavaScript as promises. A handle garbage-collected without
//! `shutdown()` still tears the engine down, on a thread of its own so the
//! collector is not held.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use napi::bindgen_prelude::*;
use napi_derive::napi;

type Live = Arc<server::Server>;

#[napi]
pub struct Server {
    live: Mutex<Option<Live>>,
}

#[napi]
impl Server {
    /// In-process engine URI (`pie://local`).
    #[napi(getter)]
    pub fn url(&self) -> String {
        "pie://local".to_string()
    }

    /// True until `shutdown()` resolves.
    #[napi(getter)]
    pub fn running(&self) -> bool {
        self.live.lock().unwrap().is_some()
    }

    /// Hand the runtime a language component (`python`, `javascript`) from
    /// bytes; a script inferlet in that language can run once this resolves.
    #[napi(ts_return_type = "Promise<string>")]
    pub fn install_language(
        &self,
        language: String,
        component: Buffer,
    ) -> Result<AsyncTask<InstallLanguage>> {
        Ok(AsyncTask::new(InstallLanguage {
            server: self.live("install language")?,
            language,
            component: component.to_vec(),
        }))
    }

    #[napi(ts_return_type = "Promise<string>")]
    pub fn install(&self, bytes: Buffer, file: String) -> Result<AsyncTask<Install>> {
        Ok(AsyncTask::new(Install {
            server: self.live("install")?,
            bytes: bytes.to_vec(),
            file,
        }))
    }

    #[napi]
    pub fn open_session(&self) -> Result<u32> {
        self.live("open session")?
            .open_session()
            .map_err(|e| failed("open session", format!("{e:#}")))
    }

    #[napi]
    pub fn close_session(&self, session: u32) {
        if let Ok(server) = self.live("close session") {
            server.close_session(session);
        }
    }

    #[napi]
    pub fn send_frame(&self, session: u32, frame: Buffer) -> Result<()> {
        self.live("send frame")?
            .send_frame(session, &frame)
            .map_err(|e| failed("send frame", format!("{e:#}")))
    }

    #[napi(ts_return_type = "Promise<Buffer[]>")]
    pub fn recv_frames(
        &self,
        session: u32,
        max_wait_ms: u32,
        max: u32,
    ) -> Result<AsyncTask<RecvFrames>> {
        Ok(AsyncTask::new(RecvFrames {
            server: self.live("recv frames")?,
            session,
            max_wait_ms: u64::from(max_wait_ms),
            max: max as usize,
        }))
    }

    /// Stop every engine, join them, and release the runtime. Idempotent.
    #[napi(ts_return_type = "Promise<void>")]
    pub fn shutdown(&self) -> AsyncTask<Shutdown> {
        AsyncTask::new(Shutdown {
            server: self.live.lock().unwrap().take(),
        })
    }

    fn live(&self, what: &str) -> Result<Live> {
        self.live
            .lock()
            .unwrap()
            .clone()
            .ok_or_else(|| failed(what, "the server is shut down"))
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        if let Some(server) = self.live.lock().unwrap().take() {
            std::thread::spawn(move || server.shutdown());
        }
    }
}

pub struct RecvFrames {
    server: Live,
    session: u32,
    max_wait_ms: u64,
    max: usize,
}

#[napi]
impl Task for RecvFrames {
    type Output = Vec<Vec<u8>>;
    type JsValue = Vec<Buffer>;

    fn compute(&mut self) -> Result<Vec<Vec<u8>>> {
        self.server
            .recv_frames(self.session, self.max_wait_ms, self.max)
            .map_err(|e| failed("recv frames", format!("{e:#}")))
    }

    fn resolve(&mut self, _env: Env, frames: Vec<Vec<u8>>) -> Result<Vec<Buffer>> {
        Ok(frames.into_iter().map(Buffer::from).collect())
    }
}

pub struct InstallLanguage {
    server: Live,
    language: String,
    component: Vec<u8>,
}

#[napi]
impl Task for InstallLanguage {
    type Output = String;
    type JsValue = String;

    fn compute(&mut self) -> Result<String> {
        let name = self
            .server
            .install_language(&self.language, std::mem::take(&mut self.component))
            .map_err(|e| failed("install language", format!("{e:#}")))?;
        Ok(name.to_string())
    }

    fn resolve(&mut self, _env: Env, name: String) -> Result<String> {
        Ok(name)
    }
}

pub struct Install {
    server: Live,
    bytes: Vec<u8>,
    file: String,
}

#[napi]
impl Task for Install {
    type Output = String;
    type JsValue = String;

    fn compute(&mut self) -> Result<String> {
        self.server
            .install(std::mem::take(&mut self.bytes), &self.file)
            .map_err(|e| failed("install", format!("{e:#}")))
    }

    fn resolve(&mut self, _env: Env, name: String) -> Result<String> {
        Ok(name)
    }
}

pub struct Shutdown {
    server: Option<Live>,
}

#[napi]
impl Task for Shutdown {
    type Output = ();
    type JsValue = ();

    fn compute(&mut self) -> Result<()> {
        if let Some(server) = self.server.take() {
            server.shutdown();
        }
        Ok(())
    }

    fn resolve(&mut self, _env: Env, _output: ()) -> Result<()> {
        Ok(())
    }
}

pub struct Boot {
    toml: String,
    share_dir: Option<PathBuf>,
}

#[napi]
impl Task for Boot {
    type Output = Server;
    type JsValue = Server;

    fn compute(&mut self) -> Result<Server> {
        boot(&self.toml, self.share_dir.take())
    }

    fn resolve(&mut self, _env: Env, server: Server) -> Result<Server> {
        Ok(server)
    }
}

/// Level from `RUST_LOG` (default warnings, and what a start waits on), stderr as the writer; a host
/// that already installed a subscriber keeps it.
fn init_tracing() {
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new(server::EMBEDDED_LOG));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .try_init();
}

fn invalid(what: &str, error: impl std::fmt::Display) -> Error {
    Error::new(Status::InvalidArg, format!("{what}: {error}"))
}

fn failed(what: &str, error: impl std::fmt::Display) -> Error {
    Error::new(Status::GenericFailure, format!("{what}: {error}"))
}

fn boot(toml_str: &str, share_dir: Option<PathBuf>) -> Result<Server> {
    init_tracing();
    if let Some(share) = share_dir {
        server::set_share_dir(share);
    }
    let config =
        server::Config::parse(toml_str).map_err(|e| invalid("config", format!("{e:#}")))?;
    let server = server::Server::start(config, server::Engine::Configured)
        .map_err(|e| failed("start", format!("{e:#}")))?;
    Ok(Server {
        live: Mutex::new(Some(Arc::new(server))),
    })
}

fn strip_nulls(value: serde_json::Value) -> serde_json::Value {
    match value {
        serde_json::Value::Object(map) => serde_json::Value::Object(
            map.into_iter()
                .filter(|(_, v)| !v.is_null())
                .map(|(k, v)| (k, strip_nulls(v)))
                .collect(),
        ),
        serde_json::Value::Array(items) => {
            serde_json::Value::Array(items.into_iter().map(strip_nulls).collect())
        }
        other => other,
    }
}

/// Boot from a config in the shape of `pie-server`'s config file. Resolves once
/// engines are up and weights are loaded. `share_dir` is the `share/pie` shipped
/// beside the addon.
#[napi(ts_return_type = "Promise<Server>")]
pub fn start(config: serde_json::Value, share_dir: Option<String>) -> Result<AsyncTask<Boot>> {
    if !config.is_object() {
        return Err(invalid("config", "must be an object (or use startToml)"));
    }
    let mut cleaned = strip_nulls(config);
    if let Some(obj) = cleaned.as_object_mut() {
        let default_kind = server::backend::flavor::compiled_embedded()
            .iter()
            .find(|(_, on)| *on)
            .map_or("cpu", |(name, _)| *name);
        let eng_entry = obj
            .entry("engine".to_string())
            .or_insert_with(|| serde_json::Value::Object(serde_json::Map::new()));
        if let Some(eng) = eng_entry.as_object_mut() {
            let kind = eng
                .entry("type".to_string())
                .or_insert_with(|| serde_json::Value::String(default_kind.to_string()))
                .as_str()
                .unwrap_or(default_kind)
                .to_string();
            eng.entry("device".to_string()).or_insert_with(|| {
                serde_json::Value::Array(vec![serde_json::Value::String(format!("{kind}:0"))])
            });
        }
    }
    let toml_val: toml::Value =
        serde_json::from_value(cleaned).map_err(|e| invalid("config", e))?;
    let toml = toml::to_string(&toml_val).map_err(|e| invalid("config", e))?;
    Ok(AsyncTask::new(Boot {
        toml,
        share_dir: share_dir.map(PathBuf::from),
    }))
}

/// Boot from the TOML text `pie-server --config` reads.
#[napi(ts_return_type = "Promise<Server>")]
pub fn start_toml(config: String, share_dir: Option<String>) -> AsyncTask<Boot> {
    AsyncTask::new(Boot {
        toml: config,
        share_dir: share_dir.map(PathBuf::from),
    })
}
