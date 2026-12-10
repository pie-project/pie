#![allow(unsafe_code)]
//! The host's half of a host-bridged collective, off the encoding thread.
//!
//! A collective whose exchange runs on the host (a cross-host tensor-parallel
//! group's `comm::HostBridge`) used to end the command buffer for it: the
//! encoding thread drained the GPU, read the operand, ran the exchange, wrote
//! the result, and only then encoded on. Every collective cost a drain and a
//! cold restart of the queue, and the encoding of the work past it sat
//! behind the network.
//!
//! Here the GPU holds the result's landing in the buffer instead, as MLX's
//! fast synch does for its RDMA collectives: a fence kernel publishes the
//! operand's staging (system-coherent) and a rising value to the context's
//! fence word, a one-thread kernel spins on the context's landed word, and
//! a read through a system-coherent pointer takes the host's bytes. The
//! encoding thread commits what it encoded and goes straight on; this
//! service, one thread per device context, waits for each job's fence,
//! runs its exchange, writes the result to the job's staging and stores the
//! job's value to the landed word. Jobs run in the order they were encoded,
//! which is the order every rank of the group encodes them in.
//!
//! A job never leaves the GPU spinning: an exchange that fails lands all the
//! same (its staging keeps whatever it held) and its fault stands for the
//! fires that harvest after it ([`HostService::fault`]); a job whose buffer
//! faulted before its fence ran is let go.

use std::ptr::NonNull;
use std::sync::atomic::{Ordering, fence};
use std::sync::{Arc, Mutex, mpsc};

/// A host address the service reads or writes; the device buffer it lies in
/// outlives every job encoded over it (the shell's staging and the
/// context's words are never freed while a fire is in flight).
#[derive(Clone, Copy)]
pub(crate) struct HostPtr(pub NonNull<u8>);

// SAFETY: the address is into shared device memory, read and written only by
// the job that holds it, ordered against the GPU by the fence and landed
// words.
unsafe impl Send for HostPtr {}

/// One collective's host half.
pub(crate) struct Job {
    /// The fence word and the value the job's fence kernel publishes to it.
    pub fence: (HostPtr, u32),
    /// The landed word and the value to store to it once the result is in
    /// `recv`.
    pub landed: (HostPtr, u32),
    /// The operand the GPU staged, and its byte length.
    pub send: (HostPtr, usize),
    /// Where the result goes, and its byte length.
    pub recv: (HostPtr, usize),
    /// Whether the buffer the job's fence was encoded in ended without
    /// running it (faulted): the job is let go.
    pub ended: Box<dyn Fn() -> bool + Send>,
    /// The exchange: the operand's bytes in, the result's bytes out.
    pub work: Exchange,
}

/// A host-bridged collective's exchange: the operand's bytes in, the
/// result's bytes out.
pub type Exchange = Box<dyn FnOnce(&[u8], &mut [u8]) -> Result<(), String> + Send>;

/// The service thread and what it reports.
pub(crate) struct HostService {
    jobs: mpsc::Sender<Job>,
    fault: Arc<Mutex<Option<String>>>,
}

impl HostService {
    pub(crate) fn start() -> std::io::Result<Self> {
        let (jobs, rx) = mpsc::channel::<Job>();
        let fault = Arc::new(Mutex::new(None));
        let seen = Arc::clone(&fault);
        std::thread::Builder::new()
            .name("pie-host-collective".to_string())
            .spawn(move || {
                for job in rx {
                    run(job, &seen);
                }
            })?;
        Ok(Self { jobs, fault })
    }

    /// Hands `job` to the service. A service whose thread is gone lands the
    /// job here, faulted, so the GPU is never left spinning on it.
    pub(crate) fn submit(&self, job: Job) {
        if let Err(mpsc::SendError(job)) = self.jobs.send(job) {
            let why = "the host collective service is gone".to_string();
            self.fault.lock().unwrap().get_or_insert(why);
            land(job.landed);
        }
    }

    /// The first exchange that failed, if one did: every fire harvested
    /// after it is failed with it (its result never landed).
    pub(crate) fn fault(&self) -> Option<String> {
        self.fault.lock().unwrap().clone()
    }

    /// [`HostService::fault`], read from another thread.
    pub(crate) fn fault_cell(&self) -> Arc<Mutex<Option<String>>> {
        Arc::clone(&self.fault)
    }
}

/// The host half's verdict on the fires that awaited it, read where a
/// fire completes (its completion handler): a failed exchange, or an await
/// that gave up on a landing.
pub(crate) struct HostProbe {
    fault: Option<Arc<Mutex<Option<String>>>>,
    gave_up: Option<HostPtr>,
}

impl HostProbe {
    pub(crate) fn new(fault: Option<Arc<Mutex<Option<String>>>>, gave_up: Option<HostPtr>) -> Self {
        Self { fault, gave_up }
    }

    /// Why a fire that awaited the host half is refused, if it is.
    pub fn fault(&self) -> Option<String> {
        if let Some(why) = self.fault.as_ref().and_then(|f| f.lock().unwrap().clone()) {
            return Some(why);
        }
        let word = self.gave_up?;
        // SAFETY: the context's live landed word's second slot, written by
        // the GPU only through a system-coherent store.
        let value = unsafe { std::ptr::read_volatile(word.0.as_ptr().cast::<u32>()) };
        (value != 0).then(|| {
            format!("the GPU gave up awaiting landing {value}: its host half never landed")
        })
    }
}

fn run(job: Job, fault: &Mutex<Option<String>>) {
    let Job {
        fence: (word, value),
        landed,
        send,
        recv,
        ended,
        work,
    } = job;
    let reached = || {
        // SAFETY: the context's live fence word, written by the GPU only
        // through a system-coherent store.
        let seen = unsafe { std::ptr::read_volatile(word.0.as_ptr().cast::<u32>()) };
        fence(Ordering::Acquire);
        seen.wrapping_sub(value) as i32 >= 0
    };
    // A queued job is a fence the GPU is walking toward (the fire that
    // encoded it is in flight), so the wait is spun, not slept: a sleep's
    // wake-up landed on every collective's path.
    while !reached() {
        if ended() {
            // The buffer ran past where the fence was (it faulted): the
            // GPU runs nothing more of it, so nothing awaits this landing.
            if !reached() {
                land(landed);
                return;
            }
            break;
        }
        std::hint::spin_loop();
    }
    let failed = fault.lock().unwrap().is_some();
    if !failed {
        // SAFETY: the job's staging, which the GPU wrote before the fence
        // and does not touch again until the landing.
        let (input, output) = unsafe {
            (
                std::slice::from_raw_parts(send.0.0.as_ptr(), send.1),
                std::slice::from_raw_parts_mut(recv.0.0.as_ptr(), recv.1),
            )
        };
        let done = work(input, output);
        if let Err(why) = done {
            fault.lock().unwrap().get_or_insert(why);
        }
    }
    land(landed);
}

/// Stores the job's value to the landed word, after every write of its
/// result.
fn land((word, value): (HostPtr, u32)) {
    land_word(word.0.cast::<u32>(), value);
}

/// Stores `value` to the landed word, after every write before it.
pub(crate) fn land_word(word: NonNull<u32>, value: u32) {
    fence(Ordering::Release);
    // SAFETY: the context's live landed word; the GPU reads it only through
    // a system-coherent load.
    unsafe { std::ptr::write_volatile(word.as_ptr(), value) };
    fence(Ordering::SeqCst);
}
