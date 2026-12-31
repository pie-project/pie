//! `pie._engine`: the embedded Pie engine inside a Python process — the
//! Python twin of `@pie-project/server`.
//!
//! [`server::Server::start`] brings up the embedded runtime and engine from the
//! same config schema the CLI reads, speaking in-process sessions with zero
//! network listeners. Its calls block with the GIL released; `pie.server.Server`
//! runs them off-thread. A handle dropped without `shutdown()` (GC,
//! interpreter exit) still tears the engine down, on a thread of its own so
//! the GIL is not held.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

type Live = Arc<server::Server>;

#[pyclass(name = "EngineHandle")]
struct PyEngineHandle {
    live: Mutex<Option<Live>>,
}

#[pymethods]
impl PyEngineHandle {
    /// In-process engine URI (`pie://local`).
    #[getter]
    fn url(&self) -> &'static str {
        "pie://local"
    }

    /// True until `shutdown()` returns.
    fn is_running(&self) -> bool {
        self.live.lock().unwrap().is_some()
    }

    /// Hand the runtime a language component (`python`, `javascript`) from
    /// bytes; a script inferlet in that language can run once this returns.
    /// Blocks with the GIL released.
    fn install_language(
        &self,
        py: Python<'_>,
        language: &str,
        component: &[u8],
    ) -> PyResult<String> {
        let server = self.live()?;
        let component = component.to_vec();
        let name = py
            .detach(|| server.install_language(language, component))
            .map_err(|e| PyRuntimeError::new_err(format!("install language: {e:#}")))?;
        Ok(name.to_string())
    }

    fn install(&self, py: Python<'_>, bytes: &[u8], file: &str) -> PyResult<String> {
        let server = self.live()?;
        let bytes = bytes.to_vec();
        py.detach(|| server.install(bytes, file))
            .map_err(|e| PyRuntimeError::new_err(format!("install: {e:#}")))
    }

    fn open_session(&self, py: Python<'_>) -> PyResult<u32> {
        let server = self.live()?;
        py.detach(|| server.open_session())
            .map_err(|e| PyRuntimeError::new_err(format!("open session: {e:#}")))
    }

    fn close_session(&self, py: Python<'_>, session: u32) {
        if let Ok(server) = self.live() {
            py.detach(|| server.close_session(session));
        }
    }

    fn send_frame(&self, py: Python<'_>, session: u32, frame: &[u8]) -> PyResult<()> {
        let server = self.live()?;
        let frame = frame.to_vec();
        py.detach(|| server.send_frame(session, &frame))
            .map_err(|e| PyRuntimeError::new_err(format!("send frame: {e:#}")))
    }

    fn recv_frames<'py>(
        &self,
        py: Python<'py>,
        session: u32,
        max_wait_ms: u64,
        max: usize,
    ) -> PyResult<Vec<Bound<'py, PyBytes>>> {
        let server = self.live()?;
        let frames = py
            .detach(|| server.recv_frames(session, max_wait_ms, max))
            .map_err(|e| PyRuntimeError::new_err(format!("recv frames: {e:#}")))?;
        Ok(frames
            .into_iter()
            .map(|frame| PyBytes::new(py, &frame))
            .collect())
    }

    /// Stop every engine, join them, and release the runtime. Idempotent;
    /// blocks with the GIL released.
    fn shutdown(&self, py: Python<'_>) {
        if let Some(server) = self.live.lock().unwrap().take() {
            py.detach(|| server.shutdown());
        }
    }
}

impl PyEngineHandle {
    fn live(&self) -> PyResult<Live> {
        self.live
            .lock()
            .unwrap()
            .clone()
            .ok_or_else(|| PyRuntimeError::new_err("the server is shut down"))
    }
}

impl Drop for PyEngineHandle {
    fn drop(&mut self) {
        if let Some(server) = self.live.lock().unwrap().take() {
            std::thread::spawn(move || server.shutdown());
        }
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

/// Boot from the TOML text `pie-server --config` reads. Blocks, with the GIL
/// released, until engines are up and weights are loaded. `share_dir` is the
/// `share/pie` the wheel ships.
#[pyfunction]
#[pyo3(signature = (toml_str, share_dir=None))]
fn bootstrap(
    py: Python<'_>,
    toml_str: &str,
    share_dir: Option<PathBuf>,
) -> PyResult<PyEngineHandle> {
    init_tracing();
    if let Some(share) = share_dir {
        server::set_share_dir(share);
    }
    let config = server::Config::parse(toml_str)
        .map_err(|e| PyValueError::new_err(format!("config: {e:#}")))?;
    let server = py
        .detach(|| server::Server::start(config, server::Engine::Configured))
        .map_err(|e| PyRuntimeError::new_err(format!("start: {e:#}")))?;
    Ok(PyEngineHandle {
        live: Mutex::new(Some(Arc::new(server))),
    })
}

/// `module-name = "pie._engine"` in pyproject.toml puts this beside the
/// package as `pie/_engine.so`.
#[pymodule]
fn _engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(bootstrap, m)?)?;
    m.add_class::<PyEngineHandle>()?;
    Ok(())
}
