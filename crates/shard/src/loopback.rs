//! Serialized in-memory loopback transport (`Shard::loopback`) exercising the
//! full binary `WireRequest` / `WireResponse` / `ShardEvent` round-trip on a
//! dedicated OS thread without network sockets.
//!
//! Strictly gated behind `#[cfg(not(target_arch = "wasm32"))]` to uphold the
//! single-threaded `web_std` browser lint.

use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use engine::error::{Error, Result};
use engine::wire::{
    ApplyAck, Backend, EventSink, FrameAck, FramePacket, ShardEvent, ShardFacts, ShardLoadPlan,
    ShardMutation, WireError, WireRequest, WireResponse,
};

struct FramedCall {
    payload: Vec<u8>,
    reply: Sender<Vec<u8>>,
}

pub(crate) struct LoopbackClient {
    tx: Sender<FramedCall>,
    sink: Arc<Mutex<Option<EventSink>>>,
    events: Arc<Mutex<Vec<ShardEvent>>>,
    event_rx: Option<Receiver<Vec<u8>>>,
    worker: Option<JoinHandle<()>>,
    live: engine::live::Live,
}

impl LoopbackClient {
    pub(crate) fn spawn(mut backend: Box<dyn Backend>) -> Self {
        let live = backend.live();
        let (req_tx, req_rx) = mpsc::channel::<FramedCall>();
        let (ev_tx, ev_rx) = mpsc::channel::<Vec<u8>>();
        let sink: Arc<Mutex<Option<EventSink>>> = Arc::new(Mutex::new(None));
        let events: Arc<Mutex<Vec<ShardEvent>>> = Arc::new(Mutex::new(Vec::new()));

        let ev_tx_cb = ev_tx.clone();
        backend.set_event_sink(Arc::new(move |event: ShardEvent| {
            if let Ok(bytes) = rmp_serde::to_vec_named(&event) {
                let _ = ev_tx_cb.send(bytes);
            }
        }));

        let sink_for_ev = Arc::clone(&sink);
        let events_for_ev = Arc::clone(&events);
        let _ev_pump = thread::Builder::new()
            .name("pie-shard-loopback-events".to_string())
            .spawn(move || {
                while let Ok(bytes) = ev_rx.recv() {
                    if let Ok(event) = rmp_serde::from_slice::<ShardEvent>(&bytes) {
                        if let Some(cb) = sink_for_ev.lock().unwrap().as_ref().cloned() {
                            cb(event);
                        } else {
                            events_for_ev.lock().unwrap().push(event);
                        }
                    }
                }
            });

        let worker = thread::Builder::new()
            .name("pie-shard-loopback".to_string())
            .spawn(move || {
                let _ = backend.bind_thread();
                while let Ok(call) = req_rx.recv() {
                    let response = match rmp_serde::from_slice::<WireRequest>(&call.payload) {
                        Ok(WireRequest::Open(plan)) => WireResponse::Opened(
                            backend.open(*plan).map(Box::new).map_err(WireError::from),
                        ),
                        Ok(WireRequest::Apply(mutations)) => {
                            WireResponse::Applied(backend.apply(mutations).map_err(WireError::from))
                        }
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
                    let encoded = rmp_serde::to_vec_named(&response).unwrap_or_else(|err| {
                        rmp_serde::to_vec_named(&WireResponse::Applied(Err(WireError::Invalid(
                            format!("loopback encode failed: {err}"),
                        ))))
                        .unwrap_or_default()
                    });
                    let _ = call.reply.send(encoded);
                }
                drop(ev_tx);
            })
            .expect("spawn pie-shard-loopback worker thread");

        Self {
            tx: req_tx,
            sink,
            events,
            event_rx: None,
            worker: Some(worker),
            live,
        }
    }

    fn call(&self, request: WireRequest) -> Result<WireResponse> {
        let payload = rmp_serde::to_vec_named(&request)
            .map_err(|err| Error::Invalid(format!("loopback request encode: {err}")))?;
        let (reply_tx, reply_rx) = mpsc::channel();
        self.tx
            .send(FramedCall {
                payload,
                reply: reply_tx,
            })
            .map_err(|_| Error::Disconnected("loopback shard worker exited".into()))?;
        let raw = reply_rx
            .recv()
            .map_err(|_| Error::Disconnected("loopback shard worker dropped reply".into()))?;
        rmp_serde::from_slice::<WireResponse>(&raw)
            .map_err(|err| Error::Invalid(format!("loopback response decode: {err}")))
    }

    pub(crate) fn live(&self) -> engine::live::Live {
        self.live.clone()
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
        match self.call(WireRequest::Fire(packet))? {
            WireResponse::Fired(Ok(ack)) => Ok(ack),
            WireResponse::Fired(Err(err)) => Err(err.into_engine_error()),
            other => Err(Error::Invalid(format!(
                "unexpected loopback response to Fire: {other:?}"
            ))),
        }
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
        let _ = self.event_rx.take();
        // Close sender by replacing with a dummy disconnected channel so worker exits cleanly.
        let (dead_tx, _) = mpsc::channel();
        let old = std::mem::replace(&mut self.tx, dead_tx);
        drop(old);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}
