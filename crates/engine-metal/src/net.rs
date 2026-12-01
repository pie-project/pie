//! Cross-host collectives without a host sync on the encoding thread.
//!
//! A host-bridged collective (cross-host tensor parallelism over
//! [`comm::HostBridge`]) used to commit the frame and `waitUntilCompleted`
//! on the lane thread, read the operand back, exchange it over the network
//! and write the result in: ~115 us of every collective was the commit /
//! schedule / complete of a fresh command buffer while the GPU sat idle.
//!
//! [`NetGroup`] splits the frame the way a same-host TP exchange does
//! ([`crate::tp`]): the GPU stages the operand in shared memory and signals
//! `mine` at the exchange's sequence; what is encoded after goes in a buffer
//! enqueued now, waiting on `ready` at that sequence, its commit held by a
//! [`crate::tp::Gate`]. The relay thread takes the exchanges in order, waits
//! for `mine`, runs the network collective over the staged bytes, writes the
//! result in place, raises `ready` and releases the gate, so the held buffer
//! is committed only once its input is there (the GPU never waits on the
//! network, which Metal would fail after a few seconds). The lane thread
//! never blocks: it encodes the rest of the frame meanwhile.
//!
//! One staging buffer serves every exchange: the GPU runs a queue's buffers
//! in order, so exchange `n + 1`'s operand is staged only after exchange
//! `n`'s result was copied out, and the relay takes exchanges in order.
//!
//! Measured on M5 Max TB5 (Qwen3-0.6B TP=2 decode): numerics identical to
//! the blocking path, but no faster (78.7 vs 79.1 tok/s). Each split segment
//! runs ~33 us on the GPU and then idles ~150 us past the relay raising
//! `ready`, whether the held buffer is committed then or was committed ahead
//! waiting on the event: a CPU-side `MTLSharedEvent` signal costs about what
//! the blocking commit + wait did. So it is opt-in (`PIE_METAL_NET_RELAY=1`);
//! a GPU-side wait on a host-written flag would be the next lever.
//!
//! A failed exchange poisons the group: the relay still raises `ready` and
//! releases every gate (no buffer is left holding the queue), the frame that
//! ran it fails at harvest, and every later exchange is refused.

#![allow(unsafe_code)]

#[cfg(target_vendor = "apple")]
pub use imp::*;

#[cfg(target_vendor = "apple")]
mod imp {
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc;
    use std::sync::{Arc, Condvar, Mutex};
    use std::thread::JoinHandle;

    use objc2::rc::Retained;
    use objc2::runtime::ProtocolObject;
    use objc2_metal::{MTLBuffer as _, MTLDevice as _, MTLSharedEvent, MTLSharedEventListener};

    use crate::device::{Buffer, Context};
    use crate::error::{Fault, Result};
    use crate::tp::Gate;

    struct Event(Retained<ProtocolObject<dyn MTLSharedEvent>>);
    // SAFETY: `MTLSharedEvent` is thread-safe: its signaled value is read and
    // set from any thread, and command buffers encode it from any thread.
    unsafe impl Send for Event {}
    // SAFETY: as for `Send`.
    unsafe impl Sync for Event {}

    struct Listener(Retained<MTLSharedEventListener>);
    // SAFETY: a listener only names the dispatch queue its notifications run
    // on; it is handed to `notifyListener:atValue:block:` from the relay only.
    unsafe impl Send for Listener {}
    // SAFETY: as for `Send`.
    unsafe impl Sync for Listener {}

    /// What the relay runs for one exchange.
    pub(crate) enum NetOp {
        /// Sum `bytes` of `dtype` elements across the channel's ranks.
        AllReduce {
            comm: poem_ir::CommId,
            dtype: poem_ir::Dtype,
            bytes: usize,
        },
    }

    struct Job {
        seq: u64,
        op: NetOp,
        /// The shared staging the operand is in and the result goes to (at 0).
        staging: Buffer,
    }

    #[derive(Default)]
    struct Book {
        /// The last sequence the relay finished (its `ready` raised).
        done: u64,
        /// Gates registered for sequences not finished yet.
        gates: BTreeMap<u64, Arc<Gate>>,
    }

    struct Shared {
        mine: Event,
        ready: Event,
        /// Notifies the relay when the GPU reaches an exchange: the relay
        /// never polls the event (hot-polling a Metal object from the CPU
        /// slows the GPU's own progress).
        listener: Listener,
        /// The highest `mine` value a notification reported.
        reached: Mutex<u64>,
        wake: Condvar,
        book: Mutex<Book>,
        poisoned: Mutex<Option<String>>,
        stop: AtomicBool,
    }

    impl Shared {
        fn poison(&self, why: String) {
            let mut p = self.poisoned.lock().expect("net poison lock");
            if p.is_none() {
                tracing::error!(%why, "engine-metal: cross-host collective relay poisoned");
                *p = Some(why);
            }
        }

        /// Raises `ready` to `seq` and releases its gate (and any earlier).
        fn finish(&self, seq: u64) {
            self.ready.0.setSignaledValue(seq);
            let due: Vec<Arc<Gate>> = {
                let mut book = self.book.lock().expect("net book lock");
                book.done = book.done.max(seq);
                let later = book.gates.split_off(&(seq + 1));
                std::mem::replace(&mut book.gates, later)
                    .into_values()
                    .collect()
            };
            for gate in due {
                gate.release();
            }
        }
    }

    /// A shard's cross-host collective relay (see the module docs).
    pub struct NetGroup {
        shared: Arc<Shared>,
        next: std::cell::Cell<u64>,
        jobs: Option<mpsc::Sender<Job>>,
        relay: Option<JoinHandle<()>>,
        relayed: std::cell::Cell<u64>,
    }

    impl NetGroup {
        /// Opens the relay over `bridge`.
        pub fn open(ctx: &Context, bridge: Arc<comm::HostBridge>) -> Result<NetGroup> {
            let event = || {
                ctx.device()
                    .newSharedEvent()
                    .map(Event)
                    .ok_or(Fault::Device {
                        call: "newSharedEvent",
                        why: "the device would not make a shared event for the net relay"
                            .to_string(),
                    })
            };
            let shared = Arc::new(Shared {
                mine: event()?,
                ready: event()?,
                listener: Listener(MTLSharedEventListener::new()),
                reached: Mutex::new(0),
                wake: Condvar::new(),
                book: Mutex::new(Book::default()),
                poisoned: Mutex::new(None),
                stop: AtomicBool::new(false),
            });
            let (tx, rx) = mpsc::channel::<Job>();
            let relay_shared = Arc::clone(&shared);
            let relay = std::thread::Builder::new()
                .name("pie-net-relay".to_string())
                .spawn(move || relay(&relay_shared, &bridge, &rx))
                .map_err(|e| Fault::Device {
                    call: "net relay",
                    why: format!("spawn: {e}"),
                })?;
            Ok(NetGroup {
                shared,
                next: std::cell::Cell::new(0),
                jobs: Some(tx),
                relay: Some(relay),
                relayed: std::cell::Cell::new(0),
            })
        }

        /// Why the group is poisoned, once it is.
        #[must_use]
        pub fn poisoned(&self) -> Option<String> {
            self.shared
                .poisoned
                .lock()
                .expect("net poison lock")
                .clone()
        }

        /// Opens the next exchange: hands `op` over `staging` to the relay
        /// and returns its sequence, for the frame to split at.
        pub(crate) fn post(&self, op: NetOp, staging: Buffer) -> Result<u64> {
            if let Some(why) = self.poisoned() {
                return Err(Fault::Device {
                    call: "net.exchange",
                    why,
                });
            }
            let seq = self.next.get() + 1;
            self.next.set(seq);
            self.jobs
                .as_ref()
                .expect("relay open while the group lives")
                .send(Job { seq, op, staging })
                .map_err(|_| Fault::Device {
                    call: "net.exchange",
                    why: "the net relay thread is gone".to_string(),
                })?;
            self.relayed.set(self.relayed.get() + 1);
            Ok(seq)
        }

        /// Exchanges posted since last taken.
        pub fn take_relayed(&self) -> u64 {
            self.relayed.replace(0)
        }

        pub(crate) fn mine(&self) -> &ProtocolObject<dyn MTLSharedEvent> {
            &self.shared.mine.0
        }

        pub(crate) fn ready(&self) -> &ProtocolObject<dyn MTLSharedEvent> {
            &self.shared.ready.0
        }

        /// `seq`'s gate: released at once if the relay already finished it.
        pub(crate) fn gate(&self, seq: u64) -> Arc<Gate> {
            let gate = Arc::new(Gate::new(seq));
            let mut book = self.shared.book.lock().expect("net book lock");
            if book.done >= seq {
                drop(book);
                gate.release();
            } else {
                book.gates.insert(seq, Arc::clone(&gate));
            }
            gate
        }
    }

    impl Drop for NetGroup {
        fn drop(&mut self) {
            self.shared.stop.store(true, Ordering::Release);
            drop(self.jobs.take());
            if let Some(relay) = self.relay.take() {
                let _ = relay.join();
            }
        }
    }

    /// Waits for the GPU to reach `seq` on `mine`, woken by a listener
    /// notification (fired at once if the value is already there).
    fn await_mine(shared: &Arc<Shared>, seq: u64) -> bool {
        if shared.mine.0.signaledValue() >= seq {
            return true;
        }
        let owner = Arc::clone(shared);
        let block = block2::RcBlock::new(
            move |_: core::ptr::NonNull<ProtocolObject<dyn MTLSharedEvent>>, value: u64| {
                let mut reached = owner.reached.lock().expect("net reached lock");
                *reached = (*reached).max(value);
                owner.wake.notify_all();
            },
        );
        // SAFETY: `notifyListener:atValue:block:` copies the block; the
        // listener and the event are the relay's own and outlive the wait.
        unsafe {
            shared.mine.0.notifyListener_atValue_block(
                &shared.listener.0,
                seq,
                block2::RcBlock::as_ptr(&block),
            );
        }
        let mut reached = shared.reached.lock().expect("net reached lock");
        while *reached < seq {
            if shared.stop.load(Ordering::Acquire) {
                return false;
            }
            reached = shared
                .wake
                .wait_timeout(reached, std::time::Duration::from_millis(100))
                .expect("net reached lock")
                .0;
        }
        true
    }

    fn run_op(bridge: &comm::HostBridge, op: &NetOp, staging: &Buffer) -> Result<()> {
        match *op {
            NetOp::AllReduce { comm, dtype, bytes } => {
                let fault = |e: comm::CommError| Fault::Device {
                    call: "collective.all_reduce",
                    why: e.to_string(),
                };
                // SAFETY: `staging` is a live shared MTLBuffer of at least
                // `bytes` (the job holds a reference); the GPU wrote it before
                // signaling `mine` and does not touch it again until `ready`.
                let region = unsafe {
                    std::slice::from_raw_parts_mut(
                        staging.raw().contents().as_ptr().cast::<u8>(),
                        bytes,
                    )
                };
                let mut vals = comm::decode_bytes_to_f32(dtype, region).map_err(fault)?;
                bridge
                    .all_reduce_f32(comm, comm::ReduceOp::Sum, &mut vals)
                    .map_err(fault)?;
                comm::encode_f32_to_bytes(dtype, &vals, region).map_err(fault)
            }
        }
    }

    fn relay(shared: &Arc<Shared>, bridge: &comm::HostBridge, jobs: &mpsc::Receiver<Job>) {
        while let Ok(job) = jobs.recv() {
            if !await_mine(shared, job.seq) {
                shared.finish(job.seq);
                continue;
            }
            let poisoned = shared.poisoned.lock().expect("net poison lock").is_some();
            let r = if poisoned {
                Ok(())
            } else {
                run_op(bridge, &job.op, &job.staging)
            };
            if !poisoned && let Err(fault) = r {
                shared.poison(format!("net exchange {} failed: {fault}", job.seq));
                // The step is lost: fail this rank's links too, so peers
                // mid-collective with it error out instead of waiting.
                bridge.abort("cross-host collective relay failed");
            }
            shared.finish(job.seq);
        }
    }
}
