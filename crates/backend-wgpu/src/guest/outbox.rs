//! The read-back room guest passes collect their status and puts into: a
//! pool of readback buffers made at load, a frame's passes all reading back
//! into the one it takes. A mapped buffer takes no part in a submission, so
//! a frame's buffer is its own until every pass it carried has been read,
//! and goes back to the pool then. A frame that finds none free waits for a
//! frame ahead of it to land (each was submitted, so each lands). A program
//! one of whose stages reads back more than those hold has one buffer made
//! that does, as it is registered ([`Pool::make_room`]).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use crate::device::{Buffer, Context, Memory};
use backend_gpu::error::{Fault, Result};

/// The pool: its free buffers, of `bytes` each and the one a wider stage
/// asked for.
#[derive(Debug)]
pub struct Pool {
    state: Mutex<State>,
    given: Condvar,
    bytes: u64,
}

#[derive(Debug)]
struct State {
    free: Vec<Buffer>,
    /// The bytes of the widest buffer.
    widest: u64,
}

impl Pool {
    /// A pool of `buffers`, each at least `bytes`.
    #[must_use]
    pub fn new(buffers: Vec<Buffer>) -> Arc<Pool> {
        let bytes = buffers.iter().map(Buffer::bytes).min().unwrap_or(0);
        Arc::new(Pool {
            state: Mutex::new(State {
                free: buffers,
                widest: bytes,
            }),
            given: Condvar::new(),
            bytes,
        })
    }

    /// Makes a buffer of `bytes` where none holds them, in place of the wide
    /// one it passes.
    pub fn make_room(&self, device: &Context, bytes: u64) -> Result<()> {
        if self.lock().widest >= bytes {
            return Ok(());
        }
        let made = Buffer::with(
            device,
            bytes.next_multiple_of(4),
            Memory::Readback,
            backend_gpu::books::owners::GUEST,
        )?;
        let mut state = self.lock();
        state.widest = state.widest.max(made.bytes());
        self.put(&mut state, made);
        self.given.notify_all();
        Ok(())
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().expect("outbox pool lock poisoned")
    }

    /// `buffer` free, unless a wider one took its place.
    fn put(&self, state: &mut State, buffer: Buffer) {
        state.free.push(buffer);
        let (base, widest) = (self.bytes, state.widest);
        state
            .free
            .retain(|held| held.bytes() == base || held.bytes() == widest || widest == base);
    }

    /// The least free readback buffer of `need` bytes, waited for where every one is held by a
    /// frame not yet collected; in the tab, where no wait blocks the page's
    /// one thread, refused by name instead.
    #[cfg_attr(
        target_arch = "wasm32",
        allow(
            clippy::never_loop,
            reason = "the tab refuses where natively it waits and loops"
        )
    )]
    pub fn take(self: &Arc<Self>, need: u64) -> Result<Arc<Outbox>> {
        let mut state = self.lock();
        if need > state.widest {
            return Err(Fault::Ceiling {
                what: "bytes one frame's guest passes read back",
                need,
                have: state.widest,
            });
        }
        loop {
            let least = (state.free.iter().enumerate())
                .filter(|(_, held)| held.bytes() >= need)
                .min_by_key(|(_, held)| held.bytes())
                .map(|(at, _)| at);
            if let Some(at) = least {
                let buffer = state.free.swap_remove(at);
                return Ok(Arc::new(Outbox {
                    buffer: Some(buffer),
                    pool: Arc::clone(self),
                    used: AtomicU64::new(0),
                    collected: OnceLock::new(),
                }));
            }
            #[cfg(target_arch = "wasm32")]
            {
                drop(state);
                return Err(Fault::Ceiling {
                    what: "free guest readback buffers (every one a frame not yet collected \
                           holds; the tab waits on none)",
                    need: 1,
                    have: 0,
                });
            }
            #[cfg(not(target_arch = "wasm32"))]
            {
                state = self.given.wait(state).expect("outbox pool lock poisoned");
            }
        }
    }

    fn give(&self, buffer: Buffer) {
        self.put(&mut self.lock(), buffer);
        self.given.notify_all();
    }
}

/// A frame's read-back buffer: each pass it carries reads back into its own
/// span of it, and once the frame lands every span is read in one map.
#[derive(Debug)]
pub struct Outbox {
    buffer: Option<Buffer>,
    pool: Arc<Pool>,
    used: AtomicU64,
    collected: OnceLock<Vec<u8>>,
}

impl Outbox {
    #[must_use]
    pub fn buffer(&self) -> &Buffer {
        self.buffer
            .as_ref()
            .expect("an outbox holds its buffer until it drops")
    }

    /// A span of `len` bytes for a pass, from a word: refused by name past
    /// the buffer.
    pub fn reserve(&self, len: u64) -> Result<u64> {
        let len = len.next_multiple_of(4);
        let at = self.used.fetch_add(len, Ordering::Relaxed);
        let need = at + len;
        if need > self.buffer().bytes() {
            return Err(Fault::Ceiling {
                what: "bytes one frame's guest passes read back",
                need,
                have: self.buffer().bytes(),
            });
        }
        Ok(at)
    }

    /// The bytes a pass may still reserve.
    #[must_use]
    pub fn left(&self) -> u64 {
        self.buffer()
            .bytes()
            .saturating_sub(self.used.load(Ordering::Relaxed))
    }

    /// Reads what the frame's passes read back, the frame having landed.
    pub fn collect(&self) -> Result<&[u8]> {
        if let Some(collected) = self.collected.get() {
            return Ok(collected);
        }
        let mut out = vec![0u8; self.used.load(Ordering::Relaxed) as usize];
        self.buffer().read(0, &mut out)?;
        Ok(self.collected.get_or_init(|| out))
    }

    /// Reads what the frame's passes read back without blocking the thread
    /// it is called on, then runs `then`: `Some(why)` where it was not read.
    pub fn collect_async(self: &Arc<Self>, then: impl FnOnce(Option<String>) + Send + 'static) {
        let used = self.used.load(Ordering::Relaxed);
        if used == 0 || self.collected.get().is_some() {
            then(None);
            return;
        }
        let outbox = Arc::clone(self);
        self.buffer().read_async(0, used, move |raw| match raw {
            Ok(raw) => {
                let _ = outbox.collected.set(raw);
                then(None);
            }
            Err(fault) => then(Some(fault.to_string())),
        });
    }

    /// The bytes of `len` at `at`, collected.
    #[must_use]
    pub fn collected(&self, at: u64, len: u64) -> Option<&[u8]> {
        let collected = self.collected.get()?;
        collected.get(at as usize..(at + len) as usize)
    }
}

impl Drop for Outbox {
    fn drop(&mut self) {
        if let Some(buffer) = self.buffer.take() {
            self.pool.give(buffer);
        }
    }
}
