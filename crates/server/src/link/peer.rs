//! The worker-to-worker link: this worker serves [`Peer`] on
//! `offload.listen`, and dials the workers the cluster names its helpers
//! (`placement/helpers`) to prefill passes on them.
//!
//! A peer is taken only when it serves the same model, in the same class and
//! page layout: v1 moves a page's bytes as they are. The bytes ride the bulk
//! link (`transport::tcp`), one port above the peer link.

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
        kv: transport::agent::access().map(|a| fabric::peer::KvAccess {
            handle: a.handle,
            agent: a.agent,
        }),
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

/// This worker's way to other workers' pages: a bulk fetch from their
/// bulk-bytes address.
#[derive(Default)]
pub struct Clients;

impl runtime::offload::directory::Remote for Clients {
    fn fetch(
        &self,
        addr: String,
        keys: Vec<[u8; 32]>,
        from: u32,
    ) -> BoxFuture<'static, Result<runtime::offload::prefill::PageStream>> {
        Box::pin(async move {
            let stream = transport::tcp::fetch_stream(&addr, &keys, from)
                .await
                .and_then(transport::tcp::Stream::paged)
                .map_err(|why| anyhow::anyhow!("fetching pages: {why}"))?;
            let (tx, rx) = tokio::sync::mpsc::channel(4);
            let mut inner = stream.chunks;
            tokio::spawn(async move {
                while let Some(item) = inner.recv().await {
                    if let Ok(ref buf) = item {
                        runtime::offload::record_runtime_kv_proxied(buf.len() as u64);
                    }
                    if tx.send(item).await.is_err() {
                        return;
                    }
                }
            });
            Ok(runtime::offload::prefill::PageStream {
                count: stream.count,
                page_bytes: stream.page_bytes,
                layout: serde_json::from_slice(&stream.meta).ok(),
                slots: stream.slots,
                body: runtime::offload::prefill::Body::Pages(rx),
            })
        })
    }
}

/// Makes the bulk link the runtime's way to other workers' pages.
pub fn clients() {
    runtime::offload::directory::set_remote(Some(Arc::new(Clients)));
}

/// Serves this worker's sealed pages on the bulk link.
struct Source;

impl transport::tcp::Source for Source {
    fn read(&self, keys: Vec<[u8; 32]>, from: u32) -> transport::tcp::Answer {
        Box::pin(async move {
            let pages = runtime::offload::prefill::fetch(keys, from)
                .await
                .map_err(|e| format!("{e:#}"))?;
            Ok(wire(pages))
        })
    }
}

/// A runtime stream as the bulk link sends it: whole pages as they are, a
/// streamed run's parts as `transport::tcp::part`s.
fn wire(pages: runtime::offload::prefill::PageStream) -> transport::tcp::Stream {
    use runtime::offload::prefill::Body;
    let meta = pages
        .layout
        .as_ref()
        .and_then(|layout| serde_json::to_vec(layout).ok())
        .unwrap_or_default();
    let (groups, chunks) = match pages.body {
        Body::Pages(mut inner) => {
            let (tx, chunks) = tokio::sync::mpsc::channel(4);
            tokio::spawn(async move {
                while let Some(item) = inner.recv().await {
                    if let Ok(ref buf) = item {
                        runtime::offload::record_runtime_kv_proxied(buf.len() as u64);
                    }
                    if tx.send(item).await.is_err() {
                        return;
                    }
                }
            });
            (Vec::new(), chunks)
        }
        Body::Parts { groups, mut parts } => {
            let (tx, chunks) = tokio::sync::mpsc::channel(4);
            tokio::spawn(async move {
                while let Some(part) = parts.recv().await {
                    if let Ok(ref p) = part {
                        runtime::offload::record_runtime_kv_proxied(p.bytes.len() as u64);
                    }
                    let chunk = part.map(|part| {
                        transport::tcp::part(part.group, part.first, part.pages, &part.bytes)
                    });
                    if tx.send(chunk).await.is_err() {
                        return;
                    }
                }
            });
            (groups, chunks)
        }
    };
    transport::tcp::Stream {
        count: pages.count,
        page_bytes: pages.page_bytes,
        meta,
        slots: pages.slots,
        groups,
        chunks,
    }
}

/// The bulk link listens one port above the peer link.
pub fn bulk_addr(listen: &str) -> Result<String> {
    let addr: std::net::SocketAddr = listen
        .strip_prefix("tcp://")
        .unwrap_or(listen)
        .parse()
        .with_context(|| format!("`{listen}` is not an address and port"))?;
    let bulk_port = addr
        .port()
        .checked_add(1)
        .ok_or_else(|| anyhow::anyhow!("peer port {} overflows bulk port", addr.port()))?;
    Ok(std::net::SocketAddr::new(addr.ip(), bulk_port).to_string())
}

static LISTEN: std::sync::OnceLock<String> = std::sync::OnceLock::new();
static LINK: std::sync::OnceLock<String> = std::sync::OnceLock::new();

/// Where this worker's peer link listens, as it tells the directory.
pub fn set_link(addr: String) {
    let _ = LINK.set(addr);
}

pub fn link() -> Option<String> {
    LINK.get().cloned()
}

/// Where this worker serves its pages' bytes, as it tells the directory and
/// the peers it sends passes to.
pub fn set_listen(addr: String) {
    let _ = LISTEN.set(addr);
}

pub fn listen() -> Option<String> {
    LISTEN.get().cloned()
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
        let Some(class) = with_live_cover_fingerprint((*self.hello).clone()).class else {
            return Err("this worker serves no model".into());
        };
        let format = self
            .hello
            .format
            .clone()
            .ok_or("this worker has no kv store")?;
        let started = Instant::now();
        let bulk = listen().unwrap_or_default();
        let pages = runtime::offload::prefill::serve(
            request.domain,
            request.tokens,
            request.from_page,
            request.home,
            from_wire(request.delivery),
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
            class,
            format,
            bulk,
            held: pages.held.map(|held| fabric::peer::HeldPages {
                lease: held.lease,
                pages: held.pages,
            }),
            hybrid: pages.hybrid,
            pool: pages.pool,
            shard_layouts: pages.shard_layouts,
        })
    }

    async fn release(self, _: tarpc::context::Context, lease: u64) -> Result<(), String> {
        runtime::offload::prefill::release(lease);
        Ok(())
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
    let bulk = bulk_addr(&bound.to_string())?;
    let bulk_listener = tokio::net::TcpListener::bind(&bulk)
        .await
        .with_context(|| format!("bind the bulk listener at {bulk}"))?;
    tokio::spawn(transport::tcp::serve(bulk_listener, Arc::new(Source)));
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
    tracing::info!(%bound, %bulk, "serving peers");
    Ok(bound)
}

struct Dialed {
    client: PeerClient,
    /// The peer's worker id, as it greeted.
    worker: WorkerId,
    /// This worker's bulk-bytes address, for the peer to fetch prefixes from.
    home: Option<String>,
    /// The key this worker reads the peer's kv in place by, if it can.
    kv: Option<u64>,
    /// A call on the link failed: the peer is dialed afresh next time.
    broken: Arc<std::sync::atomic::AtomicBool>,
}

impl Dialed {
    fn broken(&self) -> bool {
        self.broken.load(std::sync::atomic::Ordering::Relaxed)
    }
}

/// The wire's name for how a pass's pages come back.
fn to_wire(delivery: runtime::offload::prefill::Delivery) -> fabric::peer::Delivery {
    use fabric::peer::Delivery as Wire;
    use runtime::offload::prefill::Delivery as Here;
    match delivery {
        Here::Fetched => Wire::Fetched,
        Here::InPlace => Wire::InPlace,
        Here::Streamed => Wire::Streamed,
    }
}

fn from_wire(delivery: fabric::peer::Delivery) -> runtime::offload::prefill::Delivery {
    use fabric::peer::Delivery as Wire;
    use runtime::offload::prefill::Delivery as Here;
    match delivery {
        Wire::Fetched => Here::Fetched,
        Wire::InPlace => Here::InPlace,
        Wire::Streamed => Here::Streamed,
    }
}

impl runtime::offload::prefill::PrefillPeer for Dialed {
    fn reads_in_place(&self) -> bool {
        self.kv.is_some()
    }

    fn read(&self, remote: Vec<u32>, local: Vec<u32>) -> BoxFuture<'static, Result<()>> {
        match self.kv {
            Some(peer) => transport::agent::read(peer, remote, local),
            None => Box::pin(async { bail!("this peer's kv is not read in place") }),
        }
    }

    fn release(&self, lease: u64) -> BoxFuture<'static, Result<()>> {
        let client = self.client.clone();
        let broken = self.broken.clone();
        Box::pin(async move {
            client
                .release(tarpc::context::current(), lease)
                .await
                .inspect_err(|_| broken.store(true, std::sync::atomic::Ordering::Relaxed))
                .context("the peer link")?
                .map_err(|why| anyhow::anyhow!("the peer refused the release: {why}"))
        })
    }

    fn prefill(
        &self,
        domain: [u8; 32],
        tokens: Vec<u32>,
        from_page: u32,
        delivery: runtime::offload::prefill::Delivery,
    ) -> BoxFuture<'static, Result<runtime::offload::prefill::RemotePages>> {
        let client = self.client.clone();
        let home = self.home.clone();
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
                        home,
                        delivery: to_wire(delivery),
                        pool: runtime::offload::pool_addr(),
                    },
                )
                .await
                .inspect_err(|_| broken.store(true, std::sync::atomic::Ordering::Relaxed))
                .context("the peer link")?
                .map_err(|why| anyhow::anyhow!("the peer refused: {why}"))?;
            tracing::debug!(target: "pie::offload", ms = t0.elapsed().as_millis() as u64, "the peer answered");
            Ok(runtime::offload::prefill::RemotePages {
                start: pages.start,
                page_tokens: pages.format.page_tokens,
                count: pages.count as usize,
                addr: pages.bulk,
                held: pages.held.map(|held| runtime::offload::prefill::Held {
                    lease: held.lease,
                    pages: held.pages,
                }),
                hybrid: pages.hybrid,
                pool: pages.pool,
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
async fn greet(addr: &str, ours: &Hello, listen: Option<String>) -> Result<Dialed> {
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
    // Its kv is read in place where both have an agent and one layout.
    let kv = match &theirs.kv {
        Some(access) => transport::agent::connect(&transport::agent::AgentAccess {
            handle: access.handle.clone(),
            agent: access.agent.clone(),
        })
        .unwrap_or_else(|error| {
            tracing::warn!(peer = %addr, %error, "the peer's kv is not readable in place");
            None
        }),
        None => None,
    };
    Ok(Dialed {
        client,
        worker: theirs.worker,
        home: listen,
        kv,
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
            let dialed = Arc::new(greet(&addr, &live_hello, listen()).await?);
            cache
                .lock()
                .unwrap()
                .insert(worker.clone(), (addr.clone(), dialed.clone()));
            tracing::info!(%worker, peer = %addr, greeted = %dialed.worker, "an executor reached");
            Ok(dialed as Arc<dyn runtime::offload::prefill::PrefillPeer>)
        })
    }
}

/// The controller's directory, asked by this worker.
struct ControlDirectory {
    control: fabric::control::ControllerLink,
    worker: WorkerId,
}

impl runtime::offload::directory::Directory for ControlDirectory {
    fn locate(
        &self,
        keys: Vec<[u8; 32]>,
    ) -> BoxFuture<'static, Result<Vec<runtime::offload::directory::Holder>>> {
        let (control, worker) = (self.control.clone(), self.worker);
        Box::pin(async move {
            let found = control
                .call("locate", move |c, ctx| async move {
                    c.locate(ctx, worker, keys).await
                })
                .await
                .context("asking the controller's directory")?;
            Ok(found
                .into_iter()
                .map(|(_, addr, pages)| runtime::offload::directory::Holder { addr, pages })
                .collect())
        })
    }
}

/// How often this worker tells the controller what it holds.
const REPORT_EVERY: Duration = Duration::from_secs(1);

/// Tells the controller's directory what sealed pages this worker holds,
/// all of it first and then what changed, for as long as the worker lives
/// (all of it again after a report that did not arrive); and makes that
/// directory the runtime's.
pub async fn report_state(control: fabric::control::ControllerLink, worker: WorkerId) {
    clients();
    runtime::offload::directory::set_directory(Some(Arc::new(ControlDirectory {
        control: control.clone(),
        worker,
    })));
    runtime::offload::executors::set_dialer(Some(Arc::new(ControlDialer {
        control: control.clone(),
        dialed: Arc::default(),
        own: worker,
    })));
    let peer = listen();
    let mut generation = control.generation();
    let mut said: std::collections::HashSet<[u8; 32]> = std::collections::HashSet::new();
    let mut said_runs: std::collections::HashMap<[u8; 32], Vec<[u8; 32]>> =
        std::collections::HashMap::new();
    let mut full = true;
    let mut said_published = Vec::new();
    let mut said_disk: std::collections::HashSet<[u8; 32]> = std::collections::HashSet::new();
    let mut said_off: std::collections::HashMap<[u8; 32], bool> = Default::default();
    loop {
        // A controller dialed again has heard none of it.
        if control.generation() != generation {
            generation = control.generation();
            full = true;
        }
        let walk = std::time::Instant::now();
        let now = runtime::offload::directory::sealed_keys();
        let disk = runtime::offload::directory::persisted_keys();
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
            peer: runtime::offload::pool_addr()
                .is_none()
                .then(|| peer.clone())
                .flatten(),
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
            disk_added: if full {
                disk.iter().copied().collect()
            } else {
                disk.difference(&said_disk).copied().collect()
            },
            disk_removed: if full {
                Vec::new()
            } else {
                said_disk.difference(&disk).copied().collect()
            },
            disk_tier: full.then(runtime::offload::directory::disk_tier).flatten(),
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
                said_disk = disk;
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
    fn bulk_addr_checks_overflow_and_untensored_strips_parallel_suffixes() {
        assert_eq!(bulk_addr("127.0.0.1:9000").unwrap(), "127.0.0.1:9001");
        assert!(bulk_addr("127.0.0.1:65535").is_err());
        assert_eq!(untensored("qwen3-pp2-tp4"), "qwen3");
        assert_eq!(untensored("qwen3-ep8"), "qwen3");
        assert_eq!(untensored("qwen3-fp8"), "qwen3-fp8");
    }

    #[tokio::test]
    async fn serve_ephemeral_port_zero_binds_bulk_above_bound_port() {
        let hello = Hello {
            worker: WorkerId(1),
            build: String::new(),
            class: None,
            format: None,
            identity: None,
            kv: None,
            shard_layouts: Vec::new(),
        };
        let bound = serve("127.0.0.1:0", hello)
            .await
            .expect("ephemeral peer listener must derive bulk port from bound port");
        assert!(bound.port() > 0);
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
