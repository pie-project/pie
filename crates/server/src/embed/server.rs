//! [`Server`]: the embedded runtime in a native host's process (an app, a
//! Node or Python process), on a tokio runtime of its own, behind blocking
//! calls that are safe from any thread.

use std::path::Path;
use std::sync::RwLock;

use anyhow::{Result, anyhow};
use tokio::sync::watch;

use super::{Config, Embedded, Engine, Settings, Summary};

pub struct Server {
    summary: Summary,
    live: RwLock<Option<Live>>,
    stop: watch::Sender<bool>,
}

struct Live {
    embedded: Embedded,
    runtime: tokio::runtime::Runtime,
}

impl Server {
    /// Boots `config` on `engine`, with the built-in inferlets. One at a time
    /// per process: the next starts once this one is shut down.
    pub fn start(config: Config, engine: Engine) -> Result<Server> {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(config.server.worker_threads)
            .thread_stack_size(8 << 20)
            .enable_all()
            .build()?;
        let embedded = runtime
            .block_on(Embedded::load(&config, engine, crate::translate::builtins())?.start())?;
        let summary = embedded.summary.clone();
        Ok(Server {
            summary,
            live: RwLock::new(Some(Live { embedded, runtime })),
            stop: watch::channel(false).0,
        })
    }

    /// Boots `artifact` for an app: `settings` laid onto a stateless worker config.
    pub fn embed(artifact: &Path, settings: &Settings) -> Result<Server> {
        anyhow::ensure!(
            artifact.is_file(),
            "no artifact at {}: a `.zt` from `ztensor import` boots",
            artifact.display()
        );
        let engine = if settings.engine {
            Engine::Configured
        } else {
            Engine::None
        };
        if let Some(share) = &settings.share_dir {
            crate::set_share_dir(share);
        }
        Server::start(settings.config(artifact)?, engine)
    }

    /// True until [`Server::shutdown`].
    pub fn running(&self) -> bool {
        self.live.read().unwrap().is_some()
    }

    pub fn summary(&self) -> &Summary {
        &self.summary
    }

    /// Installs a program among the system's, which every session runs
    /// (`file` names it: `x.wasm`, `x.py`, ...); returns its
    /// `name@<hash>`.
    pub fn install(&self, program: Vec<u8>, file: &str) -> Result<String> {
        use runtime::inferlet::program::{self, Namespace};
        self.with(|live| {
            let program = live
                .runtime
                .block_on(program::add(Namespace::System, file, program))?;
            Ok(program.pinned())
        })
    }

    /// Installs the component that runs `language` (`python`, `javascript`);
    /// returns the language's name.
    pub fn install_language(&self, language: &str, component: Vec<u8>) -> Result<&'static str> {
        let language = runtime::inferlet::program::Language::parse(language)?;
        self.with(|live| {
            live.runtime
                .block_on(runtime::inferlet::program::add_language(
                    language, component,
                ))
        })?;
        Ok(language.name())
    }

    pub fn open_session(&self) -> Result<u32> {
        self.open_session_for(
            runtime::server::DEFAULT_TENANT.into(),
            runtime::server::DEFAULT_USER.into(),
        )
    }

    /// Opens a session on the embedded runtime with the caller's identity.
    pub fn open_session_for(&self, tenant: String, username: String) -> Result<u32> {
        self.with(|live| {
            let _entered = live.runtime.enter();
            runtime::server::open_session_for(tenant, username)
        })
    }

    pub fn close_session(&self, session: u32) {
        let _ = self.with(|live| {
            let _entered = live.runtime.enter();
            runtime::server::close_session(session);
            Ok(())
        });
    }

    pub fn send_frame(&self, session: u32, frame: &[u8]) -> Result<()> {
        self.with(|live| {
            let _entered = live.runtime.enter();
            crate::send_frame(session, frame)
        })
    }

    /// Up to `max` server frames, waiting at most `max_wait_ms` for the
    /// first, or less once the session closes or the server shuts down.
    pub fn recv_frames(&self, session: u32, max_wait_ms: u64, max: usize) -> Result<Vec<Vec<u8>>> {
        let mut stop = self.stop.subscribe();
        self.with(|live| {
            live.runtime.block_on(async {
                tokio::select! {
                    frames = crate::recv_frames(session, max_wait_ms, max.max(1)) => frames,
                    _ = stop.wait_for(|stopping| *stopping) => Ok(Vec::new()),
                }
            })
        })
    }

    /// Wakes every waiting receive, then stops the runtime once no call is
    /// using it. Idempotent; every other call fails from then on.
    pub fn shutdown(&self) {
        self.stop.send_replace(true);
        let Some(Live { embedded, runtime }) = self.live.write().unwrap().take() else {
            return;
        };
        runtime.block_on(async {
            if let Err(error) = embedded.shutdown().await {
                tracing::warn!("shutdown: {error:#}");
            }
        });
        // The boot's tasks end with its runtime; then what it set goes, and
        // the next boot in this process may start.
        drop(runtime);
        poem_compiler::kernels::set_kernel_overlay_dir(None);
        runtime::bootstrap::reset();
    }

    fn with<T>(&self, f: impl FnOnce(&Live) -> Result<T>) -> Result<T> {
        let live = self.live.read().unwrap();
        f(live
            .as_ref()
            .ok_or_else(|| anyhow!("the server is shut down"))?)
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.shutdown();
    }
}
