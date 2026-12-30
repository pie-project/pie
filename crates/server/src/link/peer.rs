//! The worker-to-worker link: this worker serves [`Peer`] on
//! `offload.listen`, and dials the workers the cluster names its helpers
//! (`placement/helpers`) to prefill passes on them.
//!
//! A peer is taken only when it serves the same model, in the same class and
//! page length. The pages' bytes go from its shards to the cluster's pool and
//! from there to this worker's shards.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use fabric::gateway::dispatch_codec;
use fabric::peer::{Hello, PEER_MAX_FRAME_BYTES, Pages, Peer, PeerClient, Prefill};
use futures::StreamExt;
use futures::future::BoxFuture;
use ids::WorkerId;
use tarpc::serde_transport::tcp;
use tarpc::server::{BaseChannel, Channel};

/// What this worker says of itself. Its class is the engine and the
/// deployment, which names the served variant; the page size rides in the
/// format.
pub fn hello(worker: WorkerId, engine: &str) -> Hello {
    let identity = runtime::model::identity();
    let page_tokens = runtime::offload::prefill::page_tokens();
    Hello {
        worker,
        build: env!("CARGO_PKG_VERSION").to_string(),
        class: identity.as_ref().map(|_| state::NumericsClass {
            engine: engine.to_string(),
            weights: untensored(runtime::model::model().name()),
            kv: String::new(),
            cover_fingerprint: runtime::model::cover_fingerprint(),
        }),
        format: page_tokens.map(|page_tokens| state::StateFormat {
            layers: 0,
            planes: state::Planes::KeyValue,
            kv_heads: 0,
            head_dim: 0,
            page_tokens,
            dtype: String::new(),
            dtype_bits: 0,
            head_major: false,
            rank: 0,
            ranks: 1,
        }),
        identity,
        shard_layouts: runtime::engine::backend::shard_layouts(),
    }
}

/// A deployment's name without its parallelism suffix (`-tp<N>`, `-pp<N>`, `-ep<N>`):
/// how a page is split across ranks/stages is a layout, which the landing side converts,
/// not a numerics class.
fn untensored(deployment: &str) -> String {
    let mut base = deployment;
    loop {
        let mut stripped = None;
        for tag in ["-tp", "-pp", "-ep"] {
            if let Some((prefix, ranks)) = base.rsplit_once(tag)
                && !ranks.is_empty()
                && ranks.bytes().all(|b| b.is_ascii_digit())
            {
                stripped = Some(prefix);
                break;
            }
        }
        match stripped {
            Some(next) => base = next,
            None => return base.to_string(),
        }
    }
}

#[derive(Clone)]
struct PeerServer {
    hello: Arc<Hello>,
}

static LINK: std::sync::OnceLock<String> = std::sync::OnceLock::new();

/// Where this worker's peer link listens, as it tells the directory.
pub fn set_link(addr: String) {
    let _ = LINK.set(addr);
}

pub fn link() -> Option<String> {
    LINK.get().cloned()
}

async fn connect(addr: &str) -> Result<PeerClient> {
    let addr = addr.strip_prefix("tcp://").unwrap_or(addr);
    let mut conn = tcp::connect(addr, dispatch_codec);
    conn.config_mut().max_frame_length(PEER_MAX_FRAME_BYTES);
    let transport = conn
        .await
        .with_context(|| format!("dialing the peer at {addr}"))?;
    let _ = transport.get_ref().set_nodelay(true);
    Ok(PeerClient::new(tarpc::client::Config::default(), transport).spawn())
}

/// Refreshes a cached [`Hello`] snapshot with the worker's latest live
/// `cover_fingerprint` so step-boundary `.piepack` hot-swaps propagate to
/// peer greetings and exported KV pages immediately.
fn with_live_cover_fingerprint(mut hello: Hello) -> Hello {
    if let Some(class) = hello.class.as_mut()
        && let Some(fp) = runtime::model::cover_fingerprint()
    {
        class.cover_fingerprint = Some(fp);
    }
    hello
}

impl Peer for PeerServer {
    async fn hello(self, _: tarpc::context::Context, caller: Hello) -> Result<Hello, String> {
        same_build(&caller, &self.hello)?;
        Ok(with_live_cover_fingerprint((*self.hello).clone()))
    }

    async fn prefill(self, _: tarpc::context::Context, request: Prefill) -> Result<Pages, String> {
        let started = Instant::now();
        let pages = runtime::offload::prefill::serve(
            request.domain,
            request.tokens,
            request.from_page,
            request.pool,
        )
        .await
        .map_err(|e| format!("{e:#}"))?;
        tracing::info!(
            target: "pie::offload",
            pages = pages.count,
            ms = started.elapsed().as_millis() as u64,
            "prefilled a peer's pass"
        );
        Ok(Pages {
            start: pages.start,
            count: pages.count as u32,
            page_tokens: pages.page_tokens,
            shard_layouts: pages.shard_layouts,
        })
    }
}

/// Serves [`Peer`] on `listen` for as long as the process lives.
pub async fn serve(listen: &str, hello: Hello) -> Result<std::net::SocketAddr> {
    let mut incoming = tcp::listen(listen, dispatch_codec)
        .await
        .with_context(|| format!("bind the peer listener at {listen}"))?;
    incoming.config_mut().max_frame_length(PEER_MAX_FRAME_BYTES);
    let bound = incoming.local_addr();
    let server = PeerServer {
        hello: Arc::new(hello),
    };
    tokio::spawn(async move {
        while let Some(conn) = incoming.next().await {
            let transport = match conn {
                Ok(t) => t,
                Err(e) => {
                    tracing::warn!(error = %e, "peer accept error");
                    continue;
                }
            };
            let _ = transport.get_ref().set_nodelay(true);
            let server = server.clone();
            tokio::spawn(
                BaseChannel::with_defaults(transport)
                    .execute(server.serve())
                    .for_each_concurrent(None, |req| async move {
                        tokio::spawn(req);
                    }),
            );
        }
    });
    tracing::info!(%bound, "serving peers");
    Ok(bound)
}

struct Dialed {
    client: PeerClient,
    /// The peer's worker id, as it greeted.
    worker: WorkerId,
    /// A call on the link failed: the peer is dialed afresh next time.
    broken: Arc<std::sync::atomic::AtomicBool>,
}

impl Dialed {
    fn broken(&self) -> bool {
        self.broken.load(std::sync::atomic::Ordering::Relaxed)
    }
}

impl runtime::offload::prefill::PrefillPeer for Dialed {
    fn prefill(
        &self,
        domain: [u8; 32],
        tokens: Vec<u32>,
        from_page: u32,
        pool: String,
    ) -> BoxFuture<'static, Result<runtime::offload::prefill::RemotePages>> {
        let client = self.client.clone();
        let broken = self.broken.clone();
        Box::pin(async move {
            // A prefill may wait on the peer's capacity: it fails only when
            // the link goes.
            let ctx = fabric::gateway::until_link_lost();
            let t0 = Instant::now();
            let pages = client
                .prefill(
                    ctx,
                    Prefill {
                        domain,
                        tokens,
                        from_page,
                        pool,
                    },
                )
                .await
                .inspect_err(|_| broken.store(true, std::sync::atomic::Ordering::Relaxed))
                .context("the peer link")?
                .map_err(|why| anyhow::anyhow!("the peer refused: {why}"))?;
            tracing::debug!(target: "pie::offload", ms = t0.elapsed().as_millis() as u64, "the peer answered");
            Ok(runtime::offload::prefill::RemotePages {
                start: pages.start,
                page_tokens: pages.page_tokens,
                count: pages.count as usize,
                shard_layouts: pages.shard_layouts,
            })
        })
    }
}

/// Whether `theirs` was built as `ours` was. Pages move between workers of
/// one build only, as shards join a leader of theirs only.
fn same_build(theirs: &Hello, ours: &Hello) -> Result<(), String> {
    if theirs.build == ours.build {
        return Ok(());
    }
    Err(format!(
        "is built as {:?} and this worker as {:?}; pages move only between workers of one build",
        theirs.build, ours.build
    ))
}

/// A link to the peer at `addr`, greeted: one of this worker's build, model,
/// class and page.
async fn greet(addr: &str, ours: &Hello) -> Result<Dialed> {
    let client = connect(addr).await?;
    let theirs = client
        .hello(tarpc::context::current(), ours.clone())
        .await
        .context("greeting the peer")?
        .map_err(|why| anyhow::anyhow!("the peer refused the greeting: {why}"))?;
    same_build(&theirs, ours).map_err(|why| anyhow::anyhow!("the peer at {addr} {why}"))?;
    if theirs.identity.is_none() || theirs.identity != ours.identity {
        bail!("the peer at {addr} serves another model");
    }
    let wire_ok = match (&theirs.class, &ours.class) {
        (Some(theirs_cls), Some(ours_cls)) => theirs_cls.wire_compatible(ours_cls),
        (None, None) => true,
        _ => false,
    };
    if !wire_ok {
        bail!(
            "the peer at {addr} computes in another class ({:?}); this build moves pages only between workers of one wire-compatible class",
            theirs.class
        );
    }
    let page = |hello: &Hello| hello.format.as_ref().map(|f| f.page_tokens);
    if page(&theirs) != page(ours) {
        bail!("the peer at {addr} pages its kv differently");
    }
    Ok(Dialed {
        client,
        worker: theirs.worker,
        broken: Arc::default(),
    })
}

static HELLO: std::sync::OnceLock<Hello> = std::sync::OnceLock::new();

/// What this worker greets its peers with.
pub fn set_hello(hello: Hello) {
    let _ = HELLO.set(hello);
}

/// Reaches the workers the cluster names by id: their links' addresses
/// from the controller's directory, each greeted once and kept while it
/// stays where it was and its calls succeed.
struct ControlDialer {
    control: fabric::control::ControllerLink,
    dialed: Arc<Mutex<Reached>>,
    /// This worker: a default that names every helper names it too, and a
    /// pass is not sent to where it already runs.
    own: WorkerId,
}

/// The workers reached so far, by id: where each was, and its link.
type Reached = HashMap<String, (String, Arc<Dialed>)>;

impl runtime::offload::executors::Dialer for ControlDialer {
    fn dial(
        &self,
        worker: String,
    ) -> BoxFuture<'static, Result<Arc<dyn runtime::offload::prefill::PrefillPeer>>> {
        let control = self.control.clone();
        let kept = self.dialed.lock().unwrap().get(&worker).cloned();
        let cache = self.dialed.clone();
        let own = self.own;
        Box::pin(async move {
            let id: u64 = worker.parse().context("a worker id")?;
            if id == own.0 {
                bail!("worker {worker} is this one");
            }
            let addr = control
                .call("link", move |c, ctx| async move {
                    c.link(ctx, WorkerId(id)).await
                })
                .await
                .context("asking the controller's directory")?
                .ok_or_else(|| anyhow::anyhow!("worker {worker} has no peer link"))?;
            if let Some((at, dialed)) = kept
                && at == addr
                && !dialed.broken()
            {
                return Ok(dialed as Arc<dyn runtime::offload::prefill::PrefillPeer>);
            }
            let hello = HELLO
                .get()
                .ok_or_else(|| anyhow::anyhow!("this worker greets no peer"))?;
            let live_hello = with_live_cover_fingerprint(hello.clone());
            let dialed = Arc::new(greet(&addr, &live_hello).await?);
            cache
                .lock()
                .unwrap()
                .insert(worker.clone(), (addr.clone(), dialed.clone()));
            tracing::info!(%worker, peer = %addr, greeted = %dialed.worker, "an executor reached");
            Ok(dialed as Arc<dyn runtime::offload::prefill::PrefillPeer>)
        })
    }
}

/// How often this worker tells the controller what it holds.
const REPORT_EVERY: Duration = Duration::from_secs(1);

/// Tells the controller's directory what sealed pages this worker holds,
/// all of it first and then what changed, for as long as the worker lives
/// (all of it again after a report that did not arrive).
pub async fn report_state(control: fabric::control::ControllerLink, worker: WorkerId) {
    runtime::offload::executors::set_dialer(Some(Arc::new(ControlDialer {
        control: control.clone(),
        dialed: Arc::default(),
        own: worker,
    })));
    let mut generation = control.generation();
    let mut said: std::collections::HashSet<[u8; 32]> = std::collections::HashSet::new();
    let mut said_runs: std::collections::HashMap<[u8; 32], Vec<[u8; 32]>> =
        std::collections::HashMap::new();
    let mut full = true;
    let mut said_published = Vec::new();
    let mut said_off: std::collections::HashMap<[u8; 32], bool> = Default::default();
    loop {
        // A controller dialed again has heard none of it.
        if control.generation() != generation {
            generation = control.generation();
            full = true;
        }
        let walk = std::time::Instant::now();
        let now = runtime::offload::directory::sealed_keys();
        let off = runtime::offload::directory::off_device_keys();
        let published: Vec<(String, String)> = runtime::policy::published()
            .into_iter()
            .map(|(name, value)| (name, value.to_string()))
            .collect();
        let runs: std::collections::HashMap<[u8; 32], Vec<[u8; 32]>> =
            runtime::offload::directory::cached_runs()
                .into_iter()
                .filter_map(|run| Some((*run.last()?, run)))
                .collect();
        let walk = walk.elapsed();
        let report = fabric::gateway::StateReport {
            peer: None,
            added: if full {
                now.iter().copied().collect()
            } else {
                now.difference(&said).copied().collect()
            },
            removed: if full {
                Vec::new()
            } else {
                said.difference(&now).copied().collect()
            },
            full,
            runs_added: runs
                .iter()
                .filter(|(last, _)| full || !said_runs.contains_key(*last))
                .map(|(_, run)| run.clone())
                .collect(),
            runs_removed: if full {
                Vec::new()
            } else {
                said_runs
                    .keys()
                    .filter(|last| !runs.contains_key(*last))
                    .copied()
                    .collect()
            },
            pool: false,
            published: (full || published != said_published).then(|| published.clone()),
            link: link(),
            page_tokens: full
                .then(runtime::offload::directory::page_tokens)
                .flatten(),
            off_device: (full || off != said_off).then(|| {
                off.iter()
                    .map(|(key, on_disk)| {
                        let tier = if *on_disk {
                            fabric::control::OffDevice::Disk
                        } else {
                            fabric::control::OffDevice::Host
                        };
                        (*key, tier)
                    })
                    .collect()
            }),
        };
        let rep = control
            .call("report_state", move |c, ctx| async move {
                c.report_state(ctx, worker, report).await
            })
            .await;
        match rep {
            Ok(()) => {
                said = now;
                said_runs = runs;
                said_published = published;
                said_off = off;
                full = false;
            }
            Err(error) => {
                tracing::debug!(error = %format!("{error:#}"), "state report not delivered; resending whole");
                full = true;
            }
        }
        // The walk reads every cache entry, so a full cache waits it out
        // fifty times over before the next: what this worker holds is told a
        // little later, and fires keep the kv lock.
        tokio::time::sleep(REPORT_EVERY.max(walk * 50)).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_class_is_named_without_its_parallel_suffixes() {
        assert_eq!(untensored("qwen3-pp2-tp4"), "qwen3");
        assert_eq!(untensored("qwen3-ep8"), "qwen3");
        assert_eq!(untensored("qwen3-fp8"), "qwen3-fp8");
    }

    #[test]
    fn a_peer_of_another_build_is_refused() {
        let ours = hello(WorkerId(1), "cuda");
        assert!(same_build(&hello(WorkerId(2), "cuda"), &ours).is_ok());
        let earlier = Hello {
            build: String::new(),
            ..ours.clone()
        };
        assert!(same_build(&earlier, &ours).is_err());
    }
}
