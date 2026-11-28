//! The collectives and point-to-point channels of an expert-, tensor-, or
//! pipeline-parallel group whose ranks are threads of one process.
//!
//! - [`Exchange`]: synchronous collective barrier (`AllReduce`, `AllGather`,
//!   `Dispatch`, `Combine`) meeting in rank order.
//! - [`P2pPipe`]: FIFO tag-keyed point-to-point channel (`Collective::Send` /
//!   `Collective::Recv`) connecting adjacent pipeline stages.
//! - [`MeshComm`]: per-rank communicator table keyed by [`poem_ir::CommId`]
//!   composing arbitrary `PP x TP x EP` meshes concurrently on CPU threads.

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Barrier, Condvar, Mutex};

use poem_ir::CommId;

/// What a rank brings to one collective.
#[derive(Clone, Debug)]
pub enum Post {
    /// A dispatch's tokens: `rows` of them, each token's logical routes
    /// and their weights (empty when the experts read none).
    Tokens {
        rows: usize,
        x: Vec<f32>,
        routes: Vec<i32>,
        weights: Vec<f32>,
    },
    /// A tensor-parallel collective's rows: a term of a sum, or a share of
    /// each row's last axis.
    Floats { rows: usize, v: Vec<f32> },
    /// Full-precision f64 partial sums for `Collective::AllReduce` so TP-sharded
    /// reductions match single-rank accumulation without cancellation drift.
    Floats64 { rows: usize, v: Vec<f64> },
    /// A combine's expert outputs, a row per landed route, with the
    /// landing's origins and local slots.
    Outputs {
        y: Vec<f32>,
        origin: Vec<i32>,
        local: Vec<i32>,
    },
}

/// The meeting point of `world` ranks.
pub struct Exchange {
    world: usize,
    meet: Barrier,
    posts: Mutex<Vec<Option<Arc<Post>>>>,
}

impl Exchange {
    #[must_use]
    pub fn new(world: usize) -> Arc<Exchange> {
        Arc::new(Exchange {
            world,
            meet: Barrier::new(world),
            posts: Mutex::new(vec![None; world]),
        })
    }

    #[must_use]
    pub fn world(&self) -> usize {
        self.world
    }

    /// Posts `post` as `rank`'s and returns every rank's, in rank order,
    /// once every rank has posted. Every rank calls it once a collective.
    pub fn all(&self, rank: usize, post: Post) -> Vec<Arc<Post>> {
        self.posts.lock().expect("the exchange is poisoned")[rank] = Some(Arc::new(post));
        self.meet.wait();
        let all = (self.posts.lock().expect("the exchange is poisoned").iter())
            .map(|p| p.clone().expect("every rank posted before the ranks met"))
            .collect();
        self.meet.wait();
        all
    }
}

/// Typed tensor payload carried across a pipeline [`P2pPipe`].
#[derive(Clone, Debug)]
pub enum P2pPayload {
    Floats {
        rows: usize,
        width: usize,
        v: Vec<f32>,
    },
    Ints {
        rows: usize,
        width: usize,
        v: Vec<i32>,
    },
}

#[derive(Default)]
struct P2pState {
    queues: BTreeMap<u32, VecDeque<P2pPayload>>,
    aborted: Option<String>,
}

/// Thread-safe FIFO tag-keyed point-to-point channel (`Collective::Send` -> `Collective::Recv`)
/// supporting abort propagation when an upstream pipeline stage faults.
#[derive(Default)]
pub struct P2pPipe {
    state: Mutex<P2pState>,
    ready: Condvar,
}

impl P2pPipe {
    #[must_use]
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Sends `payload` on `tag` (non-blocking), clearing any prior wave abort latch.
    pub fn send(&self, tag: u32, payload: P2pPayload) {
        let mut guard = self.state.lock().expect("P2pPipe poisoned");
        guard.aborted = None;
        guard.queues.entry(tag).or_default().push_back(payload);
        self.ready.notify_all();
    }

    /// Aborts this pipe on upstream stage fault, waking any blocked downstream `recv`.
    pub fn abort(&self, reason: impl Into<String>) {
        let mut guard = self.state.lock().expect("P2pPipe poisoned");
        guard.aborted = Some(reason.into());
        self.ready.notify_all();
    }

    /// Consumes and discards one stale activation from an upstream stage whose wave
    /// faulted on this stage before `recv`, preventing subsequent healthy waves from
    /// reading the faulted wave's payload.
    pub fn discard_one(&self) {
        let mut guard = self.state.lock().expect("P2pPipe poisoned");
        loop {
            for queue in guard.queues.values_mut() {
                if queue.pop_front().is_some() {
                    return;
                }
            }
            if guard.aborted.is_some() {
                guard.aborted = None;
                return;
            }
            guard = self.ready.wait(guard).expect("P2pPipe poisoned");
        }
    }

    /// Non-blocking discard of one queued item (if any) without waiting for a producer.
    pub fn try_discard_one(&self) {
        let mut guard = self.state.lock().expect("P2pPipe poisoned");
        for queue in guard.queues.values_mut() {
            if queue.pop_front().is_some() {
                return;
            }
        }
        guard.aborted = None;
    }

    /// Receives the next FIFO payload on `tag`, blocking until sent or aborted.
    pub fn recv(&self, tag: u32) -> Result<P2pPayload, String> {
        let mut guard = self.state.lock().expect("P2pPipe poisoned");
        loop {
            if let Some(queue) = guard.queues.get_mut(&tag)
                && let Some(item) = queue.pop_front()
            {
                return Ok(item);
            }
            if let Some(reason) = &guard.aborted {
                return Err(format!("upstream stage aborted P2P pipe: {reason}"));
            }
            guard = self.ready.wait(guard).expect("P2pPipe poisoned");
        }
    }
}

/// One communicator endpoint bound to a [`CommId`] in a [`MeshComm`].
#[derive(Clone)]
pub enum CommEndpoint {
    Collective {
        rank: usize,
        exchange: Arc<Exchange>,
    },
    P2pSend(Arc<P2pPipe>),
    P2pRecv(Arc<P2pPipe>),
}

/// Per-rank communicator table for arbitrary `PP x TP x EP` CPU meshes.
#[derive(Clone)]
pub struct MeshComm {
    pub pp_stage: usize,
    pub pp_world: usize,
    pub tp_rank: usize,
    pub tp_world: usize,
    pub ep_rank: usize,
    pub ep_world: usize,
    pub endpoints: BTreeMap<CommId, CommEndpoint>,
    /// Stage `P-1` Rank 0 broadcast pipes for `ControlPlan::Overlay` (`ControlSource::CommRecv`).
    pub control_overlay_sends: Vec<Arc<P2pPipe>>,
    /// Receiving shard pipe for `ControlPlan::Overlay` (`ControlSource::CommRecv`).
    pub control_overlay_recv: Option<Arc<P2pPipe>>,
}

/// Canonical communicator ID for `Stage P-1 -> Stage 0..P-1` `ControlPlan::Overlay` broadcast.
pub const COMM_CONTROL_OVERLAY: CommId = CommId(200);

impl MeshComm {
    /// Builds a complete `pp x tp x ep` mesh of wired [`MeshComm`] handles, indexed
    /// by `(pp_stage, tp_rank, ep_rank)`.
    ///
    /// Uses canonical communicator IDs matching `poem_compiler::project`:
    /// - `CommId(0)` = intra-stage TP `Exchange(tp)` per `(pp_stage, ep_rank)`
    /// - `CommId(1)` = stage-scoped EP `Exchange(ep)` per `(pp_stage, tp_rank)`
    /// - `CommId(100 + s)` = forward PP `P2pPipe` from `(s, t, e)` -> `(s + 1, t, e)`
    #[must_use]
    pub fn build_grid(pp: usize, tp: usize, ep: usize) -> BTreeMap<(usize, usize, usize), MeshComm> {
        let mut tp_exchanges: BTreeMap<(usize, usize), Arc<Exchange>> = BTreeMap::new();
        for s in 0..pp {
            for e in 0..ep {
                tp_exchanges.insert((s, e), Exchange::new(tp));
            }
        }

        let mut ep_exchanges: BTreeMap<(usize, usize), Arc<Exchange>> = BTreeMap::new();
        for s in 0..pp {
            for t in 0..tp {
                ep_exchanges.insert((s, t), Exchange::new(ep));
            }
        }

        let mut pp_pipes: BTreeMap<(usize, usize, usize), Arc<P2pPipe>> = BTreeMap::new();
        for s in 0..pp.saturating_sub(1) {
            for t in 0..tp {
                for e in 0..ep {
                    pp_pipes.insert((s, t, e), P2pPipe::new());
                }
            }
        }

        let mut overlay_pipes: BTreeMap<(usize, usize, usize), Arc<P2pPipe>> = BTreeMap::new();
        for s in 0..pp {
            for t in 0..tp {
                for e in 0..ep {
                    if !(s + 1 == pp && t == 0) {
                        overlay_pipes.insert((s, t, e), P2pPipe::new());
                    }
                }
            }
        }

        let mut grid = BTreeMap::new();
        for s in 0..pp {
            for t in 0..tp {
                for e in 0..ep {
                    let mut endpoints = BTreeMap::new();
                    if tp > 1 {
                        endpoints.insert(
                            CommId::DEFAULT_TP,
                            CommEndpoint::Collective {
                                rank: t,
                                exchange: Arc::clone(&tp_exchanges[&(s, e)]),
                            },
                        );
                    }
                    if ep > 1 {
                        endpoints.insert(
                            CommId(1),
                            CommEndpoint::Collective {
                                rank: e,
                                exchange: Arc::clone(&ep_exchanges[&(s, t)]),
                            },
                        );
                    }
                    if s > 0 {
                        let pipe = Arc::clone(&pp_pipes[&(s - 1, t, e)]);
                        endpoints.insert(CommId(100 + (s - 1) as u32), CommEndpoint::P2pRecv(pipe));
                    }
                    if s + 1 < pp {
                        let pipe = Arc::clone(&pp_pipes[&(s, t, e)]);
                        endpoints.insert(CommId(100 + s as u32), CommEndpoint::P2pSend(pipe));
                    }
                    let control_overlay_sends = if s + 1 == pp && t == 0 {
                        overlay_pipes
                            .iter()
                            .filter(|((_, _, pe), _)| *pe == e)
                            .map(|(_, pipe)| Arc::clone(pipe))
                            .collect()
                    } else {
                        Vec::new()
                    };
                    let control_overlay_recv = overlay_pipes.get(&(s, t, e)).cloned();
                    grid.insert(
                        (s, t, e),
                        MeshComm {
                            pp_stage: s,
                            pp_world: pp,
                            tp_rank: t,
                            tp_world: tp,
                            ep_rank: e,
                            ep_world: ep,
                            endpoints,
                            control_overlay_sends,
                            control_overlay_recv,
                        },
                    );
                }
            }
        }
        grid
    }

    /// Broadcasts `ControlPlan::Overlay` masked device-fed tokens from Stage `P-1` Rank 0
    /// to all peer shards on `wave_slot`.
    pub fn send_control_overlay(&self, wave_slot: u32, tokens: &[u32]) {
        let payload = P2pPayload::Ints {
            rows: tokens.len(),
            width: 1,
            v: tokens.iter().map(|&t| t as i32).collect(),
        };
        for pipe in &self.control_overlay_sends {
            pipe.send(wave_slot, payload.clone());
        }
    }

    /// Receives `ControlPlan::Overlay` masked device-fed tokens on a non-Eta peer shard.
    pub fn recv_control_overlay(&self, wave_slot: u32) -> Result<Vec<u32>, String> {
        let Some(pipe) = &self.control_overlay_recv else {
            return Err("rank has no ControlPlan::Overlay receiver pipe".into());
        };
        match pipe.recv(wave_slot)? {
            P2pPayload::Ints { v, .. } => Ok(v.into_iter().map(|t| t as u32).collect()),
            other => Err(format!(
                "unexpected ControlPlan::Overlay payload: {other:?}"
            )),
        }
    }

    /// Looks up a collective endpoint by `comm`.
    #[must_use]
    pub fn collective(&self, comm: CommId) -> Option<(usize, &Arc<Exchange>)> {
        match self.endpoints.get(&comm)? {
            CommEndpoint::Collective { rank, exchange } => Some((*rank, exchange)),
            _ => None,
        }
    }

    /// Looks up a P2P send pipe by `comm`.
    #[must_use]
    pub fn p2p_send(&self, comm: CommId) -> Option<&Arc<P2pPipe>> {
        match self.endpoints.get(&comm)? {
            CommEndpoint::P2pSend(pipe) => Some(pipe),
            _ => None,
        }
    }

    /// Looks up a P2P recv pipe by `comm`.
    #[must_use]
    pub fn p2p_recv(&self, comm: CommId) -> Option<&Arc<P2pPipe>> {
        match self.endpoints.get(&comm)? {
            CommEndpoint::P2pRecv(pipe) => Some(pipe),
            _ => None,
        }
    }

    /// Aborts all outgoing P2P pipes owned by this rank when a mid-stage fault occurs,
    /// and discards any stale activation from the faulted wave on incoming P2P pipes.
    pub fn abort_outgoing(&self, reason: &str) {
        for ep in self.endpoints.values() {
            if let CommEndpoint::P2pSend(pipe) = ep {
                pipe.abort(reason);
            }
        }
        for ep in self.endpoints.values() {
            if let CommEndpoint::P2pRecv(pipe) = ep {
                pipe.discard_one();
            }
        }
        for pipe in &self.control_overlay_sends {
            pipe.abort(reason);
        }
        if let Some(pipe) = &self.control_overlay_recv {
            pipe.try_discard_one();
        }
    }
}
