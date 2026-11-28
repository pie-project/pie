//! Serialized in-memory loopback transport (`Shard::loopback`) exercising the
//! full binary `WireRequest` / `WireResponse` / `ShardEvent` round-trip on a
//! dedicated OS thread without network sockets.
//!
//! Optimizations for ±1% serving parity:
//! - Reused `Vec<u8>` buffer pool (zero steady-state framing allocations).
//! - Asynchronous FIFO pipelined `Fire` (`fire_async`) overlapping wire framing
//!   and host submission with GPU execution and settlement.
//! - Direct single-hop wire-framed `ShardEvent` dispatch (no extra pump thread).
//!
//! Strictly gated behind `#[cfg(not(target_arch = "wasm32"))]` to uphold the
//! single-threaded `web_std` browser lint.

use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use engine::error::{Error, Result};
use engine::fire::FireTicket;
use engine::wire::{
    ApplyAck, Backend, EventSink, FrameAck, FramePacket, ShardEvent, ShardFacts, ShardLoadPlan,
    ShardMutation, WireError, WireRequest, WireResponse,
};
use engine::{StepDone, StepOutcome};

enum WorkerMsg {
    /// Synchronous cold-path RPC (`Open`, `Apply`, `DrainEvents`) using named framing.
    Sync { buf: Vec<u8> },
    /// Synchronous hot-path `Fire` using compact positional MessagePack framing.
    SyncFire { buf: Vec<u8> },
    /// Asynchronous FIFO pipelined `Fire` using compact positional MessagePack framing.
    AsyncFire { buf: Vec<u8> },
}

pub(crate) struct LoopbackClient {
    tx: Sender<WorkerMsg>,
    /// Persistent reply receiver for synchronous RPCs (eliminates per-call channel allocation).
    reply_rx: Receiver<Vec<u8>>,
    /// Recycled `Vec<u8>` buffers returned by the worker after decoding.
    recycle_rx: Receiver<Vec<u8>>,
    /// Returns consumed reply buffers back to the worker for zero-alloc reuse.
    reply_recycle_tx: Sender<Vec<u8>>,
    /// Client-side buffer stash for zero-alloc reuse.
    resp_stash: Vec<Vec<u8>>,
    sink: Arc<Mutex<Option<EventSink>>>,
    events: Arc<Mutex<Vec<ShardEvent>>>,
    worker: Option<JoinHandle<()>>,
    live: engine::live::Live,
    committed_covers: &'static [&'static str],
}

impl LoopbackClient {
    pub(crate) fn spawn(mut backend: Box<dyn Backend>) -> Self {
        let live = backend.live();
        let committed_covers = backend.committed_covers_static();
        let (req_tx, req_rx) = mpsc::channel::<WorkerMsg>();
        let (reply_tx, reply_rx) = mpsc::channel::<Vec<u8>>();
        let (recycle_tx, recycle_rx) = mpsc::channel::<Vec<u8>>();
        let (reply_recycle_tx, reply_recycle_rx) = mpsc::channel::<Vec<u8>>();
        let sink: Arc<Mutex<Option<EventSink>>> = Arc::new(Mutex::new(None));
        let events: Arc<Mutex<Vec<ShardEvent>>> = Arc::new(Mutex::new(Vec::new()));

        // Wire-framed single-hop event dispatch: encodes and decodes every ShardEvent
        // through a reused scratch buffer with compact positional MessagePack framing.
        let sink_for_ev = Arc::clone(&sink);
        let events_for_ev = Arc::clone(&events);
        let ev_buf = Arc::new(Mutex::new(Vec::<u8>::with_capacity(512)));
        let dispatch_event = Arc::new(move |event: ShardEvent| {
            let decoded = {
                let mut scratch = ev_buf.lock().unwrap();
                scratch.clear();
                if rmp_serde::encode::write(&mut *scratch, &event).is_ok() {
                    rmp_serde::from_slice::<ShardEvent>(&scratch).ok()
                } else {
                    None
                }
            };
            if let Some(ev) = decoded {
                if let Some(cb) = sink_for_ev.lock().unwrap().as_ref().cloned() {
                    cb(ev);
                } else {
                    events_for_ev.lock().unwrap().push(ev);
                }
            }
        });
        let ev_dispatch_worker = Arc::clone(&dispatch_event);
        backend.set_piggyback_channels(true);
        backend.set_event_sink(dispatch_event);

        // Pre-seed recycled buffers so steady-state Fire and Apply allocate 0 bytes.
        for _ in 0..8 {
            let _ = recycle_tx.send(Vec::with_capacity(4096));
        }
        for _ in 0..4 {
            let _ = reply_recycle_tx.send(Vec::with_capacity(4096));
        }

        let worker = thread::Builder::new()
            .name("pie-shard-loopback".to_string())
            .spawn(move || {
                let _ = backend.bind_thread();
                let take_reply_buf = || {
                    let mut b = reply_recycle_rx
                        .try_recv()
                        .unwrap_or_else(|_| Vec::with_capacity(4096));
                    b.clear();
                    b
                };
                while let Ok(msg) = req_rx.recv() {
                    match msg {
                        WorkerMsg::Sync { buf } => {
                            let response = match rmp_serde::from_slice::<WireRequest>(&buf) {
                                Ok(WireRequest::Open(plan)) => WireResponse::Opened(
                                    backend.open(*plan).map(Box::new).map_err(WireError::from),
                                ),
                                Ok(WireRequest::Apply(mutations)) => WireResponse::Applied(
                                    backend.apply(mutations).map_err(WireError::from),
                                ),
                                Ok(WireRequest::Fire(packet)) => {
                                    WireResponse::Fired(backend.fire(packet).map_err(WireError::from))
                                }
                                Ok(WireRequest::DrainEvents) => {
                                    WireResponse::Events(backend.drain_events())
                                }
                                Err(err) => WireResponse::Applied(Err(WireError::Invalid(format!(
                                    "loopback decode failed: {err}"
                                )))),
                            };
                            let _ = recycle_tx.send(buf);
                            let mut reply_buf = take_reply_buf();
                            if let Err(err) =
                                rmp_serde::encode::write_named(&mut reply_buf, &response)
                            {
                                reply_buf.clear();
                                let _ = rmp_serde::encode::write_named(
                                    &mut reply_buf,
                                    &WireResponse::Applied(Err(WireError::Invalid(format!(
                                        "loopback encode failed: {err}"
                                    )))),
                                );
                            }
                            let _ = reply_tx.send(reply_buf);
                        }
                        WorkerMsg::SyncFire { buf } => {
                            let res: std::result::Result<FrameAck, WireError> =
                                match rmp_serde::from_slice::<FramePacket>(&buf) {
                                    Ok(packet) => backend.fire(packet).map_err(WireError::from),
                                    Err(err) => Err(WireError::Invalid(format!(
                                        "loopback fire decode failed: {err}"
                                    ))),
                                };
                            let _ = recycle_tx.send(buf);
                            let mut reply_buf = take_reply_buf();
                            if let Err(err) = rmp_serde::encode::write(&mut reply_buf, &res) {
                                reply_buf.clear();
                                let fallback: std::result::Result<FrameAck, WireError> = Err(
                                    WireError::Invalid(format!("loopback fire encode failed: {err}")),
                                );
                                let _ = rmp_serde::encode::write(&mut reply_buf, &fallback);
                            }
                            let _ = reply_tx.send(reply_buf);
                        }
                        WorkerMsg::AsyncFire { buf } => {
                            let decoded = rmp_serde::from_slice::<FramePacket>(&buf);
                            let _ = recycle_tx.send(buf);
                            if let Ok(packet) = decoded {
                                let frame_id = packet.frame_id;
                                let step_lanes: Vec<u32> = packet
                                    .steps
                                    .iter()
                                    .map(|s| u32::try_from(s.step.lanes.len()).unwrap_or(u32::MAX))
                                    .collect();
                                if let Err(err) = backend.fire(packet) {
                                    let reason = err.to_string();
                                    for (step_idx, lanes) in step_lanes.into_iter().enumerate() {
                                        let outcome = match &err {
                                            Error::Lanes(faults) => StepOutcome {
                                                wrote: Vec::new(),
                                                faulted: faults.clone(),
                                                beam_common: Vec::new(),
                                            },
                                            _ => StepOutcome::lost(lanes, reason.clone()),
                                        };
                                        ev_dispatch_worker(ShardEvent::StepSettled {
                                            done: StepDone {
                                                frame: frame_id,
                                                step: u32::try_from(step_idx).unwrap_or(u32::MAX),
                                            },
                                            outcome,
                                            outbound_cells: Vec::new(),
                                            outbound_drained: false,
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            })
            .expect("spawn pie-shard-loopback worker thread");

        Self {
            tx: req_tx,
            reply_rx,
            recycle_rx,
            reply_recycle_tx,
            resp_stash: Vec::with_capacity(4),
            sink,
            events,
            worker: Some(worker),
            live,
            committed_covers,
        }
    }

    fn take_buf(&mut self) -> Vec<u8> {
        let mut buf = self
            .recycle_rx
            .try_recv()
            .or_else(|_| self.resp_stash.pop().ok_or(()))
            .unwrap_or_else(|_| Vec::with_capacity(4096));
        buf.clear();
        buf
    }

    fn call(&mut self, request: WireRequest) -> Result<WireResponse> {
        let mut buf = self.take_buf();
        rmp_serde::encode::write_named(&mut buf, &request)
            .map_err(|err| Error::Invalid(format!("loopback request encode: {err}")))?;
        self.tx
            .send(WorkerMsg::Sync { buf })
            .map_err(|_| Error::Disconnected("loopback shard worker exited".into()))?;
        let raw = self
            .reply_rx
            .recv()
            .map_err(|_| Error::Disconnected("loopback shard worker dropped reply".into()))?;
        let resp = rmp_serde::from_slice::<WireResponse>(&raw)
            .map_err(|err| Error::Invalid(format!("loopback response decode: {err}")))?;
        let _ = self.reply_recycle_tx.send(raw);
        Ok(resp)
    }

    pub(crate) fn live(&self) -> engine::live::Live {
        self.live.clone()
    }

    pub(crate) fn committed_covers_static(&self) -> &'static [&'static str] {
        self.committed_covers
    }

    pub(crate) fn open(&mut self, plan: ShardLoadPlan) -> Result<ShardFacts> {
        match self.call(WireRequest::Open(Box::new(plan)))? {
            WireResponse::Opened(Ok(facts)) => Ok(*facts),
            WireResponse::Opened(Err(err)) => Err(err.into_engine_error()),
            other => Err(Error::Invalid(format!(
                "unexpected loopback response to Open: {other:?}"
            ))),
        }
    }

    pub(crate) fn apply(&mut self, mutations: Vec<ShardMutation>) -> Result<ApplyAck> {
        match self.call(WireRequest::Apply(mutations))? {
            WireResponse::Applied(Ok(ack)) => Ok(ack),
            WireResponse::Applied(Err(err)) => Err(err.into_engine_error()),
            other => Err(Error::Invalid(format!(
                "unexpected loopback response to Apply: {other:?}"
            ))),
        }
    }

    pub(crate) fn fire(&mut self, packet: FramePacket) -> Result<FrameAck> {
        let mut buf = self.take_buf();
        rmp_serde::encode::write(&mut buf, &packet)
            .map_err(|err| Error::Invalid(format!("loopback fire encode: {err}")))?;
        self.tx
            .send(WorkerMsg::SyncFire { buf })
            .map_err(|_| Error::Disconnected("loopback shard worker exited".into()))?;
        let raw = self
            .reply_rx
            .recv()
            .map_err(|_| Error::Disconnected("loopback shard worker dropped reply".into()))?;
        let res = rmp_serde::from_slice::<std::result::Result<FrameAck, WireError>>(&raw)
            .map_err(|err| Error::Invalid(format!("loopback fire response decode: {err}")))?;
        let _ = self.reply_recycle_tx.send(raw);
        res.map_err(WireError::into_engine_error)
    }

    /// Pipelined asynchronous FIFO `Fire`: encodes `FramePacket` into a recycled
    /// buffer with compact positional MessagePack and enqueues without waiting.
    pub(crate) fn fire_async(&mut self, packet: FramePacket) -> Result<FrameAck> {
        let frame_id = packet.frame_id;
        let step_count = packet.steps.len();
        let mut buf = self.take_buf();
        rmp_serde::encode::write(&mut buf, &packet)
            .map_err(|err| Error::Invalid(format!("loopback async fire encode: {err}")))?;
        self.tx
            .send(WorkerMsg::AsyncFire { buf })
            .map_err(|_| Error::Disconnected("loopback shard worker exited".into()))?;
        Ok(FrameAck {
            frame_id,
            steps: (0..step_count).map(|_| FireTicket::default()).collect(),
            refused: Vec::new(),
        })
    }

    pub(crate) fn drain_events(&mut self) -> Vec<ShardEvent> {
        let mut out = std::mem::take(&mut *self.events.lock().unwrap());
        if let Ok(WireResponse::Events(more)) = self.call(WireRequest::DrainEvents) {
            out.extend(more);
        }
        out
    }

    pub(crate) fn set_event_sink(&mut self, sink: EventSink) {
        let pending = std::mem::take(&mut *self.events.lock().unwrap());
        for ev in pending {
            sink(ev);
        }
        *self.sink.lock().unwrap() = Some(sink);
    }
}

impl Drop for LoopbackClient {
    fn drop(&mut self) {
        let (dead_tx, _) = mpsc::channel();
        let old = std::mem::replace(&mut self.tx, dead_tx);
        drop(old);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}
