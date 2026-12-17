//! The Metal 4 half of the elastic pool: what maps a tile and what proves
//! the mapping landed.
//!
//! The shell encodes its frames on a legacy `MTLCommandQueue`, and that
//! queue cannot change a sparse buffer's mappings — only an
//! `MTL4CommandQueue` can. So the two coexist: frames go on the legacy
//! queue as before, and remaps go on a second, Metal 4 queue that shares
//! the device. Three things tie them together:
//!
//! * [`MTLResidencySet`]s attached to the legacy queue, so every heap a
//!   sparse buffer maps into is resident while a frame runs. The heaps
//!   are spread over a set a performance core: a commit that names new
//!   heaps backs them then (the kernel zeroes and wires their pages, 17 µs
//!   a MiB on one thread), and the sets commit side by side — 171 heaps
//!   of 16 MiB took 37 ms in one set, 19 ms in two, 11.5 ms in four and
//!   10.4 ms in eight;
//! * an [`MTLSharedEvent`] the mapping queue signals after each batch of
//!   remaps, which the host waits on before a frame that needs the new
//!   tiles reaches the GPU — so a frame never has to encode a wait. A
//!   batch a fire asks for lands behind the fire's encoding
//!   ([`Sparse::land_behind`]): its sets' commits and the wait run on a
//!   worker the frame joins ([`Sparse::settle`]) before its first buffer
//!   is committed;
//! * a rule, not a mechanism, for the unmap direction: tiles are taken
//!   away only when the caller has drained every frame that could read
//!   them. `Pool::release_segments` states that precondition; nothing here can
//!   check it, because the legacy queue signals nothing.
//!
//! Absent on a device without `MTLGPUFamilyMetal4` — [`Sparse::open`]
//! answers `None` and the pool stays a fixed allocation.
#![allow(unsafe_code)]

use std::sync::{Arc, Mutex};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSRange;
use objc2_metal::{
    MTL4CommandQueue, MTL4UpdateSparseBufferMappingOperation, MTLBuffer, MTLCommandQueue,
    MTLDevice, MTLGPUFamily, MTLHeap, MTLResidencySet, MTLResidencySetDescriptor, MTLSharedEvent,
    MTLSparseTextureMappingMode,
};

use crate::error::{Fault, Result};

/// How long one probe of a mapping wait lasts, and how many probes before
/// the wait is declared lost. Probed rather than waited for in one call so a
/// mapping queue that stopped moving is a refusal with a message, not a hang.
const WAIT_PROBE_MS: u64 = 5_000;
const WAIT_PROBES: u32 = 12;

struct Ticks {
    /// The last timeline value the mapping queue was told to signal.
    issued: u64,
    /// The last value the host has observed signalled.
    landed: u64,
    /// Whether a remap has been issued since the last signal.
    dirty: bool,
}

pub struct Sparse {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTL4CommandQueue>>,
    event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    residency: Retained<ProtocolObject<dyn MTLResidencySet>>,
    /// The sets the placement heaps are named in, a heap in the one
    /// [`Sparse::heap_set`] gave it for its life; which changed since
    /// they were last committed; the next to give.
    heaps: Vec<Retained<ProtocolObject<dyn MTLResidencySet>>>,
    heaps_changed: Mutex<Vec<bool>>,
    next_heap_set: std::sync::atomic::AtomicUsize,
    ticks: Mutex<Ticks>,
    /// The worker landing the last batch [`Sparse::land_behind`] issued:
    /// it answers the value it waited for and whether it was reached.
    behind: Mutex<Option<std::thread::JoinHandle<(u64, bool)>>>,
    /// A batch's value the mapping queue never reached, said by the next
    /// [`Sparse::settle`] or [`Sparse::flush`].
    lost: Mutex<Option<u64>>,
}

/// What a landing worker holds: the heap sets it commits and the event it
/// waits on.
struct Behind {
    sets: Vec<Retained<ProtocolObject<dyn MTLResidencySet>>>,
    event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
}

// SAFETY: as `Sparse`'s: residency commits and event waits are
// thread-safe calls, and no other residency edit runs while the worker
// does (every one goes through `Sparse`, which joins it first).
unsafe impl Send for Behind {}

// SAFETY: every Metal object here is documented thread-safe for the calls
// made on it (queue operations, event reads and waits, residency edits), and
// the only mutable state is behind a `Mutex`.
unsafe impl Send for Sparse {}
// SAFETY: as `Send`: `&Sparse` reaches only those thread-safe calls and the
// `Mutex`-guarded ticks.
unsafe impl Sync for Sparse {}

/// Lets go of every allocation the residency set holds. The set is
/// attached to the shell's frame queue, which keeps it, and the
/// allocations in it, past the shell: without this a dropped shell's
/// weight-cache tables stay allocated (`currentAllocatedSize`), and the
/// next load in the process measures them as held outside it.
impl Drop for Sparse {
    fn drop(&mut self) {
        self.join_behind();
        for set in self.heaps.iter().chain([&self.residency]) {
            set.removeAllAllocations();
            set.commit();
        }
    }
}

impl std::fmt::Debug for Sparse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let ticks = self.ticks();
        f.debug_struct("Sparse")
            .field("issued", &ticks.issued)
            .field("landed", &ticks.landed)
            .finish()
    }
}

impl Sparse {
    /// Whether `device` can map tiles at all.
    /// The mapping side for `device`, a Metal 4 device ([`super::Context::bind`]
    /// refuses any other). The residency set is attached to `frames`, the
    /// queue the shell's frames run on, so heaps mapped here are resident
    /// there.
    pub fn open(
        device: &Retained<ProtocolObject<dyn MTLDevice>>,
        frames: &ProtocolObject<dyn MTLCommandQueue>,
    ) -> Result<Arc<Sparse>> {
        if !device.supportsFamily(MTLGPUFamily::Metal4) {
            return Err(Fault::Device {
                call: "supportsFamily(Metal4)",
                why: "placement sparse buffers need a Metal 4 device".to_string(),
            });
        }
        let queue = device.newMTL4CommandQueue().ok_or(Fault::Device {
            call: "newMTL4CommandQueue",
            why: "the device would not open a Metal 4 command queue".to_string(),
        })?;
        let event = device.newSharedEvent().ok_or(Fault::Device {
            call: "newSharedEvent",
            why: "the device would not open a shared event".to_string(),
        })?;
        let residency = device
            .newResidencySetWithDescriptor_error(&MTLResidencySetDescriptor::new())
            .map_err(|error| Fault::Device {
                call: "newResidencySetWithDescriptor:error:",
                why: error.localizedDescription().to_string(),
            })?;
        frames.addResidencySet(&residency);
        let heaps = (0..performance_cores())
            .map(|_| {
                let set = device
                    .newResidencySetWithDescriptor_error(&MTLResidencySetDescriptor::new())
                    .map_err(|error| Fault::Device {
                        call: "newResidencySetWithDescriptor:error:",
                        why: error.localizedDescription().to_string(),
                    })?;
                frames.addResidencySet(&set);
                Ok(set)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Arc::new(Sparse {
            device: device.clone(),
            queue,
            event,
            residency,
            heaps_changed: Mutex::new(vec![false; heaps.len()]),
            heaps,
            next_heap_set: std::sync::atomic::AtomicUsize::new(0),
            ticks: Mutex::new(Ticks {
                issued: 0,
                landed: 0,
                dirty: false,
            }),
            behind: Mutex::new(None),
            lost: Mutex::new(None),
        }))
    }

    pub(crate) fn device(&self) -> &ProtocolObject<dyn MTLDevice> {
        &self.device
    }

    pub(crate) fn residency(&self) -> &ProtocolObject<dyn MTLResidencySet> {
        // No edit while a landing worker commits the set.
        self.join_behind();
        &self.residency
    }

    /// Keeps `slabs` resident for every frame (memory a kernel reaches only
    /// through addresses: the weight cache's tables), or lets them go.
    pub(crate) fn hold<'a>(
        &self,
        slabs: impl IntoIterator<Item = &'a crate::device::alloc::Slab>,
        keep: bool,
    ) {
        let residency = self.residency();
        for slab in slabs {
            let allocation = ProtocolObject::from_ref(&**slab);
            if keep {
                residency.addAllocation(allocation);
            } else {
                residency.removeAllocation(allocation);
            }
        }
        residency.commit();
    }

    /// Asks Metal to make every allocation in the residency set resident
    /// now, ahead of the first frame that reads it.
    pub(crate) fn request_residency(&self) {
        self.residency().requestResidency();
        for set in &self.heaps {
            set.requestResidency();
        }
    }

    /// The set a new placement heap is named in, for its life: the sets in
    /// turn, so a batch of heaps spreads over them.
    pub(crate) fn heap_set(&self) -> usize {
        self.next_heap_set
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            % self.heaps.len()
    }

    /// Names `heap` in its set `set` (`resident`) or takes it out; the
    /// caller commits ([`Sparse::commit_heaps`], [`Sparse::land_behind`]).
    pub(crate) fn reside_heap(
        &self,
        set: usize,
        heap: &ProtocolObject<dyn MTLHeap>,
        resident: bool,
    ) {
        self.join_behind();
        let allocation = ProtocolObject::from_ref(heap);
        if resident {
            self.heaps[set].addAllocation(allocation);
        } else {
            self.heaps[set].removeAllocation(allocation);
        }
        self.heaps_changed.lock().expect("heaps lock poisoned")[set] = true;
    }

    /// Commits the heap sets changed since their last commit, side by side.
    pub(crate) fn commit_heaps(&self) {
        self.join_behind();
        commit_sets(&self.changed_heap_sets());
    }

    /// The heap sets changed since they were last committed, marked
    /// committed.
    fn changed_heap_sets(&self) -> Vec<Retained<ProtocolObject<dyn MTLResidencySet>>> {
        let mut changed = self.heaps_changed.lock().expect("heaps lock poisoned");
        self.heaps
            .iter()
            .zip(changed.iter_mut())
            .filter_map(|(set, changed)| std::mem::take(changed).then(|| set.clone()))
            .collect()
    }

    pub(crate) fn event(&self) -> &Retained<ProtocolObject<dyn MTLSharedEvent>> {
        &self.event
    }

    /// What the timeline has actually reached.
    #[must_use]
    pub fn signalled(&self) -> u64 {
        self.event.signaledValue()
    }

    fn ticks(&self) -> std::sync::MutexGuard<'_, Ticks> {
        self.ticks.lock().expect("ticks lock poisoned")
    }

    /// Queue one remap of `tiles` tiles of `buffer` from `first_tile`,
    /// taking them from `heap` at `heap_tile` (a map) or giving them back
    /// (an unmap, which ignores the heap). Nothing has happened until
    /// [`flush`](Self::flush) returns.
    pub(crate) fn issue(
        &self,
        buffer: &ProtocolObject<dyn MTLBuffer>,
        heap: Option<&ProtocolObject<dyn MTLHeap>>,
        mode: MTLSparseTextureMappingMode,
        first_tile: u64,
        tiles: u64,
        heap_tile: u64,
    ) {
        self.join_behind();
        let mut ticks = self.ticks();
        issue_on(
            &self.queue,
            buffer,
            heap,
            mode,
            first_tile,
            tiles,
            heap_tile,
        );
        ticks.dirty = true;
    }

    /// Signal the timeline past every remap issued so far and wait for it.
    ///
    /// Returns the value the timeline reached, which is what a buffer
    /// records as its fence. Idempotent when nothing was issued.
    pub(crate) fn flush(&self) -> Result<u64> {
        self.settle()?;
        let value = {
            let mut ticks = self.ticks();
            if !ticks.dirty {
                return Ok(ticks.landed);
            }
            ticks.issued += 1;
            ticks.dirty = false;
            ticks.issued
        };
        self.queue
            .signalEvent_value(ProtocolObject::from_ref(&*self.event), value);
        if !self.await_value(value) {
            return Err(Fault::Device {
                call: "updateBufferMappings",
                why: format!(
                    "the mapping queue did not reach {value} within {} s; the kv pool's \
                     memory cannot be trusted",
                    u64::from(WAIT_PROBES) * WAIT_PROBE_MS / 1000
                ),
            });
        }
        self.ticks().landed = value;
        Ok(value)
    }

    /// Block until the timeline reaches `value`; `false` if it never did.
    pub(crate) fn await_value(&self, value: u64) -> bool {
        await_event(&self.event, value)
    }

    /// As [`Sparse::flush`], without waiting: the remaps issued since the
    /// last signal are signalled, and a worker commits the heap sets
    /// changed, side by side (backing the heaps named in them), and waits
    /// for the signal. Answers the value the batch lands at. What reads
    /// the new tiles first [`Sparse::settle`]s: a frame does before its
    /// first buffer is committed, so the backing and the remaps (12 ms and
    /// 13 ms of a 5k-token prefill's 2.9 GB, which the driver runs one
    /// after the other) happen while the frame encodes.
    pub(crate) fn land_behind(&self) -> u64 {
        self.join_behind();
        let sets = self.changed_heap_sets();
        let value = {
            let mut ticks = self.ticks();
            if !ticks.dirty && sets.is_empty() {
                return ticks.landed;
            }
            if ticks.dirty {
                ticks.issued += 1;
                ticks.dirty = false;
                self.queue
                    .signalEvent_value(ProtocolObject::from_ref(&*self.event), ticks.issued);
            }
            ticks.issued
        };
        let behind = std::sync::Arc::new(Mutex::new(Some(Behind {
            sets,
            event: self.event.clone(),
        })));
        let given = std::sync::Arc::clone(&behind);
        let worker = std::thread::Builder::new()
            .name("pie-map-land".to_string())
            .spawn(move || {
                let behind = given
                    .lock()
                    .expect("behind lock poisoned")
                    .take()
                    .expect("given once");
                land(behind, value)
            });
        match worker {
            Ok(worker) => *self.behind.lock().expect("behind lock poisoned") = Some(worker),
            // No thread: landed here, as `flush` does.
            Err(_) => {
                if let Some(behind) = behind.lock().expect("behind lock poisoned").take() {
                    let (value, reached) = land(behind, value);
                    self.landed(value, reached);
                }
            }
        }
        value
    }

    /// Waits for the last batch [`Sparse::land_behind`] issued; refused if
    /// the mapping queue never reached one.
    pub(crate) fn settle(&self) -> Result<()> {
        self.join_behind();
        match *self.lost.lock().expect("lost lock poisoned") {
            Some(value) => Err(Fault::Device {
                call: "updateBufferMappings",
                why: format!(
                    "the mapping queue did not reach {value} within {} s; the kv pool's \
                     memory cannot be trusted",
                    u64::from(WAIT_PROBES) * WAIT_PROBE_MS / 1000
                ),
            }),
            None => Ok(()),
        }
    }

    /// Whether no landing worker is still at its batch: a
    /// [`Sparse::settle`] now would not wait.
    pub(crate) fn settled(&self) -> bool {
        self.behind
            .lock()
            .expect("behind lock poisoned")
            .as_ref()
            .is_none_or(std::thread::JoinHandle::is_finished)
    }

    /// Joins the landing worker, if one runs.
    fn join_behind(&self) {
        let worker = self.behind.lock().expect("behind lock poisoned").take();
        if let Some(worker) = worker {
            let (value, reached) = worker.join().unwrap_or((u64::MAX, false));
            self.landed(value, reached);
        }
    }

    /// Notes `value` landed, or that it never did.
    fn landed(&self, value: u64, reached: bool) {
        if reached {
            let mut ticks = self.ticks();
            ticks.landed = ticks.landed.max(value);
        } else {
            self.lost
                .lock()
                .expect("lost lock poisoned")
                .get_or_insert(value);
        }
    }
}

/// Blocks until `event` reaches `value`; `false` if it never did.
fn await_event(event: &ProtocolObject<dyn MTLSharedEvent>, value: u64) -> bool {
    if event.signaledValue() >= value {
        return true;
    }
    (0..WAIT_PROBES).any(|_| event.waitUntilSignaledValue_timeoutMS(value, WAIT_PROBE_MS))
}

/// Commits `sets` side by side, a thread each past the first.
fn commit_sets(sets: &[Retained<ProtocolObject<dyn MTLResidencySet>>]) {
    struct Set<'a>(&'a ProtocolObject<dyn MTLResidencySet>);
    // SAFETY: a residency set's commit is a thread-safe call, and each set
    // is committed by one thread here.
    unsafe impl Send for Set<'_> {}
    let Some((first, rest)) = sets.split_first() else {
        return;
    };
    std::thread::scope(|scope| {
        for set in rest {
            let set = Set(set);
            scope.spawn(move || {
                let set = set;
                set.0.commit();
            });
        }
        first.commit();
    });
}

/// A landing worker's batch ([`Sparse::land_behind`]): the sets committed
/// side by side, then the wait for `value`. Answers `value` and whether it
/// was reached.
fn land(behind: Behind, value: u64) -> (u64, bool) {
    commit_sets(&behind.sets);
    (value, await_event(&behind.event, value))
}

/// Queues one remap on `queue` (see [`Sparse::issue`]).
fn issue_on(
    queue: &ProtocolObject<dyn MTL4CommandQueue>,
    buffer: &ProtocolObject<dyn MTLBuffer>,
    heap: Option<&ProtocolObject<dyn MTLHeap>>,
    mode: MTLSparseTextureMappingMode,
    first_tile: u64,
    tiles: u64,
    heap_tile: u64,
) {
    let operation = MTL4UpdateSparseBufferMappingOperation {
        mode,
        bufferRange: NSRange {
            location: usize::try_from(first_tile).unwrap_or(usize::MAX),
            length: usize::try_from(tiles).unwrap_or(0),
        },
        heapOffset: usize::try_from(heap_tile).unwrap_or(0),
    };
    // SAFETY: the operation is a live `repr(C)` value for the call, the
    // count is one and matches, and the buffer and heap outlive it (the
    // caller holds both).
    unsafe {
        queue.updateBufferMappings_heap_operations_count(
            buffer,
            heap,
            std::ptr::NonNull::from(&operation),
            1,
        );
    }
}

/// The machine's performance cores (`hw.perflevel0.physicalcpu`), else
/// every core it has: the heap sets commit a core each.
fn performance_cores() -> usize {
    let mut cores: libc::c_int = 0;
    let mut len = std::mem::size_of::<libc::c_int>();
    // SAFETY: a NUL-terminated name, and an out-pointer and length that
    // describe `cores`.
    let read = unsafe {
        libc::sysctlbyname(
            c"hw.perflevel0.physicalcpu".as_ptr(),
            std::ptr::from_mut(&mut cores).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    match usize::try_from(cores) {
        Ok(cores) if read == 0 && cores > 0 => cores,
        _ => std::thread::available_parallelism().map_or(1, std::num::NonZero::get),
    }
}
