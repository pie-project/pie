#![allow(unsafe_code)]
use crate::error::{Fault, Result};

#[derive(Debug)]
pub struct Buffer {
    ptr: u64,
    bytes: usize,
    /// Another owner's bytes ([`Buffer::over`]): never given back here.
    lent: bool,
    /// Whether a lent run lies where its owner laid it; one that does not
    /// yet stands in ([`Buffer::lent`]).
    laid: bool,
}

thread_local! {
    /// Whether this thread's load serves: from its first submitted frame on
    /// ([`serving_from_here`]), no device buffer is made on it. It is the
    /// engine's lane thread's alone: a buffer asked on another thread (a fan
    /// or side stream's, an expert-parallel rank's) after ready is not
    /// caught here; none is asked there on the loads the census traced.
    static SERVING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// This thread's load serves from here: a device buffer asked on it after
/// is refused by name ([`Buffer::zeroed`]), and one dropped is freed only
/// once the shell is down (`device::held::deferred`).
pub fn serving_from_here() {
    SERVING.set(true);
}

/// This thread lays a load from here: what it makes is the load's own.
pub fn loading_from_here() {
    SERVING.set(false);
}

/// Returns whether this thread has transitioned into post-load serving where
/// fresh device allocations are forbidden.
#[must_use]
pub fn is_serving() -> bool {
    SERVING.get()
}

/// `f` on this thread as a load's, not a serving step's: a reload of the
/// weights, a shell made or let go. What it makes is the load's own.
pub fn as_load<R>(f: impl FnOnce() -> R) -> R {
    let was = SERVING.replace(false);
    let out = f();
    SERVING.set(was);
    out
}

/// `bytes` of device memory for a [`Buffer`], given back once in its
/// `Drop`: the driver's, at load. On a thread whose load serves none is
/// made: the load sized no room for it, a sizing bug the request that asked
/// is refused for, by its caller's name.
#[cfg(feature = "device")]
#[track_caller]
fn alloc(bytes: usize) -> Result<*mut core::ffi::c_void> {
    use crate::device::rt;
    if SERVING.get() {
        let at = std::panic::Location::caller();
        return Err(Fault::program(
            "device::alloc",
            format!(
                "a device buffer of {bytes} bytes was asked by {}:{} after the load was ready: \
                 the load's walk sized no room for it, so this request is refused (a sizing bug, \
                 not a shortage)",
                at.file(),
                at.line()
            ),
        ));
    }
    if !crate::device::ctx::present() {
        return Err(Fault::program(
            "device::alloc",
            format!("a device buffer of {bytes} bytes was asked on a machine with no card"),
        ));
    }
    let mut base: *mut core::ffi::c_void = core::ptr::null_mut();
    // SAFETY: `base` is a live local the call fills.
    let code = unsafe { rt::cudaMalloc(&raw mut base, bytes) };
    crate::device::ctx::check("cudaMalloc", code).map_err(|fault| out_of_room(fault, bytes))?;
    Ok(base)
}

#[cfg(feature = "device")]
pub(crate) fn out_of_room(fault: Fault, bytes: usize) -> Fault {
    use crate::device::rt;

    let shortfall = matches!(
        fault,
        Fault::Device { code, .. } if code == rt::cudaError::cudaErrorMemoryAllocation as i32
    );
    if !shortfall {
        return fault;
    }
    let (mut free, mut total) = (0usize, 0usize);
    // SAFETY: two live locals; the call only writes them.
    let asked = unsafe { rt::cudaMemGetInfo(&raw mut free, &raw mut total) };
    if asked != rt::cudaError::cudaSuccess {
        return fault;
    }
    Fault::OutOfMemory {
        need: bytes as u64,
        have: free as u64,
    }
}

/// The calling thread's own stream on its bound device
/// (`cudaStreamPerThread`), where a copy or set that names no stream runs.
/// Never the legacy stream: that one waits on, and is waited on by, every
/// blocking stream of the context, a shell's compute stream that another
/// thread is capturing into among them, and a copy there invalidates that
/// capture (901, the copy itself refused with 906) where two loads overlap.
/// Work here is ordered after nothing another stream holds: a read of what a
/// stream wrote is made on that stream (`read_on`, `copy_d2h_on`), and a
/// write to memory a stream may still read is ordered by its caller.
#[cfg(feature = "device")]
pub(crate) const OWN_STREAM: *mut core::ffi::c_void = core::ptr::without_provenance_mut(2);

/// `len` bytes from `src` to `dst` on this thread's own stream, landed
/// before this returns.
///
/// # Safety
///
/// Both spans are live for `len` bytes, of the kind `kind` names, on the
/// device this thread is bound to.
#[cfg(feature = "device")]
unsafe fn landed_copy(
    dst: *mut core::ffi::c_void,
    src: *const core::ffi::c_void,
    len: usize,
    kind: crate::device::rt::cudaMemcpyKind,
) -> Result<()> {
    use crate::device::rt;

    // SAFETY: the caller's span contract, forwarded; the stream is this
    // thread's own.
    unsafe {
        crate::device::ctx::check(
            "cudaMemcpyAsync",
            rt::cudaMemcpyAsync(dst, src, len, kind, OWN_STREAM.cast()),
        )?;
    }
    crate::device::ctx::sync(OWN_STREAM)
}

/// `len` bytes at `at` zeroed on this thread's own stream, landed before
/// this returns.
///
/// # Safety
///
/// The span is live device memory of `len` bytes, on the device this
/// thread is bound to.
#[cfg(feature = "device")]
unsafe fn landed_zero(at: *mut core::ffi::c_void, len: usize) -> Result<()> {
    use crate::device::rt;

    // SAFETY: the caller's span contract, forwarded; the stream is this
    // thread's own.
    unsafe {
        crate::device::ctx::check(
            "cudaMemsetAsync",
            rt::cudaMemsetAsync(at, 0, len, OWN_STREAM.cast()),
        )?;
    }
    crate::device::ctx::sync(OWN_STREAM)
}

impl Buffer {
    #[track_caller]
    pub fn zeroed(bytes: usize) -> Result<Buffer> {
        Buffer::zeroed_with(bytes, true)
    }

    /// [`Buffer::zeroed`]: what a step that lays buffers of many sizes once
    /// and is gone before the load reads the card asks (the rates measured
    /// at load).
    #[track_caller]
    pub fn zeroed_apart(bytes: usize) -> Result<Buffer> {
        Buffer::zeroed_with(bytes, false)
    }

    #[track_caller]
    fn zeroed_with(bytes: usize, carve: bool) -> Result<Buffer> {
        if bytes == 0 {
            return Ok(Buffer {
                ptr: 0,
                bytes: 0,
                lent: false,
                laid: true,
            });
        }
        #[cfg(feature = "device")]
        {
            let _ = carve;
            let base = alloc(bytes)?;
            // SAFETY: `base` is the allocation just made, of `bytes` bytes;
            // the set lands before any stream is handed the buffer.
            unsafe { landed_zero(base, bytes)? };
            Ok(Buffer {
                ptr: base as u64,
                bytes,
                lent: false,
                laid: true,
            })
        }
        #[cfg(not(feature = "device"))]
        {
            let _ = carve;
            Err(Fault::Runtimeless)
        }
    }

    /// `bytes` zeroed behind whatever `stream` holds: for a buffer that only
    /// `stream`'s work writes and reads. A host write ([`Buffer::write`],
    /// [`write_span`]) runs on the calling thread's own stream, ordered
    /// against nothing here: while `stream` waits its turn on the device, the
    /// zeros land on what the host wrote. A buffer the host fills is
    /// [`Buffer::zeroed`], or staged on `stream` ([`Buffer::stage`]).
    #[track_caller]
    pub fn zeroed_on(stream: *mut core::ffi::c_void, bytes: usize) -> Result<Buffer> {
        if bytes == 0 {
            return Ok(Buffer {
                ptr: 0,
                bytes: 0,
                lent: false,
                laid: true,
            });
        }
        #[cfg(feature = "device")]
        {
            use crate::device::rt;

            let base = alloc(bytes)?;
            // SAFETY: `base` is the allocation just made, of `bytes` bytes, and
            // `stream` is the one every later read and write of it is
            // ordered on.
            unsafe {
                crate::device::ctx::check(
                    "cudaMemsetAsync",
                    rt::cudaMemsetAsync(base, 0, bytes, stream.cast()),
                )?;
            }
            Ok(Buffer {
                ptr: base as u64,
                bytes,
                lent: false,
                laid: true,
            })
        }
        #[cfg(not(feature = "device"))]
        {
            let _ = stream;
            Err(Fault::Runtimeless)
        }
    }

    /// `bytes` at `ptr` that another owner holds (a run of the pool's
    /// activation span): staged into like a buffer, given back by no drop.
    #[must_use]
    pub fn over(ptr: u64, bytes: usize) -> Buffer {
        Buffer {
            ptr,
            bytes,
            lent: true,
            laid: true,
        }
    }

    /// Whether a copy into this buffer has nowhere to land: it stands in
    /// for a run not laid yet, which only a size-only walk
    /// (`crate::sizing`) may stage into.
    fn stood_in(&self) -> Result<bool> {
        // Never by its address: a range the driver places may lie anywhere,
        // the stand-in span included.
        if self.laid {
            return Ok(false);
        }
        if crate::sizing::active() {
            return Ok(true);
        }
        Err(Fault::program(
            "device::alloc",
            "a fire staged into a run of the activation's span before the load laid it",
        ))
    }

    /// `bytes` of a run of the activation's span the load has yet to lay:
    /// it stands in till [`Buffer::lay`].
    #[must_use]
    pub fn lent(bytes: usize) -> Buffer {
        Buffer {
            laid: false,
            ..Buffer::over(crate::sizing::STAND_IN, bytes)
        }
    }

    /// The lent run lies at `ptr` from here on.
    pub fn lay(&mut self, ptr: u64) {
        debug_assert!(self.lent, "only a lent run is laid");
        self.ptr = ptr;
        self.laid = true;
    }

    #[must_use]
    pub fn ptr(&self) -> u64 {
        self.ptr
    }

    #[must_use]
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Whether this was carved from a heap: never, now that device buffers
    /// are the driver's at load.
    #[must_use]
    pub const fn carved(&self) -> bool {
        false
    }

    pub fn at(&self, offset: u64) -> Result<u64> {
        if offset > self.bytes as u64 {
            return Err(Fault::Ceiling {
                what: "bytes into a device buffer",
                need: offset,
                have: self.bytes as u64,
            });
        }
        Ok(self.ptr + offset)
    }

    pub fn write(&mut self, offset: u64, bytes: &[u8]) -> Result<()> {
        self.span(offset, bytes.len())?;
        if bytes.is_empty() {
            return Ok(());
        }
        #[cfg(feature = "device")]
        {
            use crate::device::rt;

            // SAFETY: the span was just checked against this allocation, and
            // `bytes` is a live host slice until the copy lands.
            unsafe {
                landed_copy(
                    (self.ptr + offset) as *mut core::ffi::c_void,
                    bytes.as_ptr().cast(),
                    bytes.len(),
                    rt::cudaMemcpyKind::cudaMemcpyHostToDevice,
                )
            }
        }
        #[cfg(not(feature = "device"))]
        {
            Err(Fault::Runtimeless)
        }
    }

    pub fn zero_span(&mut self, offset: u64, len: usize) -> Result<()> {
        self.span(offset, len)?;
        if len == 0 {
            return Ok(());
        }
        #[cfg(feature = "device")]
        {
            // SAFETY: the span was just checked against this allocation.
            unsafe { landed_zero((self.ptr + offset) as *mut core::ffi::c_void, len) }
        }
        #[cfg(not(feature = "device"))]
        {
            Err(Fault::Runtimeless)
        }
    }

    pub fn stage(
        &mut self,
        stream: *mut core::ffi::c_void,
        offset: u64,
        bytes: &[u8],
    ) -> Result<()> {
        self.span(offset, bytes.len())?;
        if bytes.is_empty() || self.stood_in()? {
            return Ok(());
        }
        #[cfg(feature = "device")]
        {
            use crate::device::rt;

            #[cfg(not(feature = "rocm"))]
            if bounce(stream, self.ptr + offset, bytes)? {
                return Ok(());
            }
            #[cfg(feature = "rocm")]
            if crate::device::hip::held::staged_through_ring(self.ptr + offset, bytes, stream)? {
                return Ok(());
            }
            // SAFETY: the span is checked; `bytes` outlives the enqueue, and the caller synchronizes the stream before it is dropped — every caller in this crate stages inside one `fire`.
            unsafe {
                crate::device::ctx::check(
                    "cudaMemcpyAsync",
                    rt::cudaMemcpyAsync(
                        (self.ptr + offset) as *mut core::ffi::c_void,
                        bytes.as_ptr().cast(),
                        bytes.len(),
                        rt::cudaMemcpyKind::cudaMemcpyHostToDevice,
                        stream.cast(),
                    ),
                )
            }
        }
        #[cfg(not(feature = "device"))]
        {
            let _ = stream;
            Err(Fault::Runtimeless)
        }
    }

    /// # Safety
    ///
    /// Each span's source must stay readable for its length until the copy
    /// on `stream` completes.
    pub unsafe fn stage_batch_from(
        &mut self,
        stream: *mut core::ffi::c_void,
        spans: &[(u64, *const u8, usize)],
    ) -> Result<()> {
        for &(offset, _, len) in spans {
            self.span(offset, len)?;
        }
        if self.stood_in()? {
            return Ok(());
        }
        #[cfg(feature = "device")]
        {
            use crate::device::rt;
            use std::sync::atomic::{AtomicBool, Ordering};

            static REFUSED: AtomicBool = AtomicBool::new(false);

            let live: Vec<(u64, *const u8, usize)> = spans
                .iter()
                .copied()
                .filter(|&(_, _, len)| len > 0)
                .collect();
            if live.is_empty() {
                return Ok(());
            }
            if live.len() > 1 && !REFUSED.load(Ordering::Relaxed) {
                let dsts: Vec<*mut core::ffi::c_void> = live
                    .iter()
                    .map(|&(offset, _, _)| (self.ptr + offset) as *mut core::ffi::c_void)
                    .collect();
                let srcs: Vec<*const core::ffi::c_void> =
                    live.iter().map(|&(_, src, _)| src.cast()).collect();
                let sizes: Vec<usize> = live.iter().map(|&(_, _, len)| len).collect();
                let mut device: i32 = 0;
                // SAFETY: plain query.
                let _ = unsafe { rt::cudaGetDevice(&raw mut device) };
                let mut attrs = [rt::cudaMemcpyAttributes {
                    srcAccessOrder: rt::cudaMemcpySrcAccessOrder::cudaMemcpySrcAccessOrderStream,
                    srcLocHint: rt::cudaMemLocation {
                        type_: rt::cudaMemLocationType::cudaMemLocationTypeHost,
                        id: 0,
                    },
                    dstLocHint: rt::cudaMemLocation {
                        type_: rt::cudaMemLocationType::cudaMemLocationTypeDevice,
                        id: device,
                    },
                    flags: 0,
                }];
                let mut attrs_at = [0usize];
                // SAFETY: every destination span is checked above; the sources are the caller's promise.
                let status = unsafe {
                    rt::cudaMemcpyBatchAsync(
                        dsts.as_ptr(),
                        srcs.as_ptr(),
                        sizes.as_ptr(),
                        live.len(),
                        attrs.as_mut_ptr(),
                        attrs_at.as_mut_ptr(),
                        1,
                        stream.cast(),
                    )
                };
                if status == rt::cudaError::cudaSuccess {
                    return Ok(());
                }
                // SAFETY: takes no arguments; it only clears this thread's
                // sticky error from the refused batch.
                let _ = unsafe { rt::cudaGetLastError() };
                REFUSED.store(true, Ordering::Relaxed);
            }
            for (offset, src, len) in live {
                // SAFETY: as above, one span at a time.
                unsafe { self.stage_from(stream, offset, src, len)? };
            }
            Ok(())
        }
        #[cfg(not(feature = "device"))]
        {
            let _ = stream;
            Err(Fault::Runtimeless)
        }
    }

    /// # Safety
    ///
    /// `src` must stay readable for `len` bytes until the copy on `stream`
    /// completes.
    pub unsafe fn stage_from(
        &mut self,
        stream: *mut core::ffi::c_void,
        offset: u64,
        src: *const u8,
        len: usize,
    ) -> Result<()> {
        self.span(offset, len)?;
        if len == 0 {
            return Ok(());
        }
        #[cfg(feature = "device")]
        {
            use crate::device::rt;

            // SAFETY: the destination span is checked; the source is the caller's promise above.
            unsafe {
                crate::device::ctx::check(
                    "cudaMemcpyAsync",
                    rt::cudaMemcpyAsync(
                        (self.ptr + offset) as *mut core::ffi::c_void,
                        src.cast(),
                        len,
                        rt::cudaMemcpyKind::cudaMemcpyHostToDevice,
                        stream.cast(),
                    ),
                )
            }
        }
        #[cfg(not(feature = "device"))]
        {
            let _ = (stream, src);
            Err(Fault::Runtimeless)
        }
    }

    pub fn zero_span_on(
        &mut self,
        stream: *mut core::ffi::c_void,
        offset: u64,
        len: usize,
    ) -> Result<()> {
        self.span(offset, len)?;
        if len == 0 {
            return Ok(());
        }
        #[cfg(feature = "device")]
        {
            use crate::device::rt;

            // SAFETY: the span was just checked against this allocation, and the caller keeps it alive past the enqueue.
            unsafe {
                crate::device::ctx::check(
                    "cudaMemsetAsync",
                    rt::cudaMemsetAsync(
                        (self.ptr + offset) as *mut core::ffi::c_void,
                        0,
                        len,
                        stream.cast(),
                    ),
                )
            }
        }
        #[cfg(not(feature = "device"))]
        {
            let _ = stream;
            Err(Fault::Runtimeless)
        }
    }

    pub fn clear(&mut self, stream: *mut core::ffi::c_void) -> Result<()> {
        if self.bytes == 0 {
            return Ok(());
        }
        #[cfg(feature = "device")]
        {
            use crate::device::rt;

            // SAFETY: the span is this allocation's own, and the caller synchronizes the stream before the buffer is dropped.
            unsafe {
                crate::device::ctx::check(
                    "cudaMemsetAsync",
                    rt::cudaMemsetAsync(
                        self.ptr as *mut core::ffi::c_void,
                        0,
                        self.bytes,
                        stream.cast(),
                    ),
                )
            }
        }
        #[cfg(not(feature = "device"))]
        {
            let _ = stream;
            Err(Fault::Runtimeless)
        }
    }

    /// Reads `into` from `offset` on the calling thread's own stream
    /// ([`OWN_STREAM`]), ordered after no other: for what is already landed.
    pub fn read(&self, offset: u64, into: &mut [u8]) -> Result<()> {
        #[cfg(feature = "device")]
        {
            self.read_on(OWN_STREAM, offset, into)
        }
        #[cfg(not(feature = "device"))]
        {
            let _ = (offset, into);
            Err(Fault::Runtimeless)
        }
    }

    /// Reads `into` from `offset` on `stream`, behind whatever it holds, and
    /// waits for it to land.
    pub fn read_on(
        &self,
        stream: *mut core::ffi::c_void,
        offset: u64,
        into: &mut [u8],
    ) -> Result<()> {
        self.span(offset, into.len())?;
        if into.is_empty() {
            return Ok(());
        }
        #[cfg(feature = "device")]
        {
            use crate::device::rt;

            // SAFETY: the span is checked and `into` is a live host slice
            // until the copy lands, which the sync below waits for.
            unsafe {
                crate::device::ctx::check(
                    "cudaMemcpyAsync",
                    rt::cudaMemcpyAsync(
                        into.as_mut_ptr().cast(),
                        (self.ptr + offset) as *const core::ffi::c_void,
                        into.len(),
                        rt::cudaMemcpyKind::cudaMemcpyDeviceToHost,
                        stream.cast(),
                    ),
                )?;
            }
            crate::device::ctx::sync(stream)
        }
        #[cfg(not(feature = "device"))]
        {
            let _ = stream;
            Err(Fault::Runtimeless)
        }
    }

    fn span(&self, offset: u64, len: usize) -> Result<()> {
        let end = offset.saturating_add(len as u64);
        if end > self.bytes as u64 {
            return Err(Fault::Ceiling {
                what: "bytes of a device buffer",
                need: end,
                have: self.bytes as u64,
            });
        }
        Ok(())
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        #[cfg(feature = "device")]
        if crate::device::silence::standing() {
            return;
        }
        #[cfg(feature = "device")]
        if self.ptr != 0 && !self.lent {
            if SERVING.get() {
                // A free waits on the device: never while its load serves.
                crate::device::held::deferred::later(self.ptr);
            } else {
                // SAFETY: the allocation this buffer owns, freed once.
                let _ = unsafe { crate::device::rt::cudaFree(self.ptr as *mut core::ffi::c_void) };
            }
        }
    }
}

#[derive(Debug)]
pub struct Pinned {
    host: *mut u8,
    device: u64,
    bytes: usize,
    origin: Origin,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Origin {
    Allocated,
    #[cfg_attr(not(feature = "device"), allow(dead_code))]
    Registered,
    /// A cell of the pinned heap, of this class (`device::held::heap`).
    #[cfg_attr(not(feature = "device"), allow(dead_code))]
    Carved(usize),
    /// Pageable memory no fire reads ([`Pinned::pageable`]).
    Pageable,
}

// SAFETY: concurrent-access soundness comes from the channel's SPSC discipline above this type (guest and engine each own one control word), not from anything here; moving the allocation is as sound as a `Box<[u8]>`.
unsafe impl Send for Pinned {}
// SAFETY: as `Send`; `&Pinned` only hands out addresses/length, and byte access is `unsafe` at the caller's door.
unsafe impl Sync for Pinned {}

impl Pinned {
    /// An empty span, holding nothing to free.
    #[must_use]
    pub const fn empty() -> Pinned {
        Pinned {
            host: core::ptr::null_mut(),
            device: 0,
            bytes: 0,
            origin: Origin::Allocated,
        }
    }

    pub fn mapped(bytes: usize) -> Result<Pinned> {
        Pinned::alloc(bytes, true)
    }

    /// `bytes` of pageable host memory, zeroed (a private anonymous mapping
    /// whose pages are made up front across the machine's cores,
    /// [`prefault`]): a copy
    /// no fire reads in place, the device copying out of it alone, whose
    /// address it takes as any host address (`device` is the host address).
    /// Nothing is pinned, so a span of gigabytes costs no page-locking.
    pub fn pageable(bytes: usize) -> Result<Pinned> {
        if bytes == 0 {
            return Ok(Pinned::empty());
        }
        // Owned by this structure and unmapped once in `Drop`.
        let refused = || {
            Fault::Residency(format!(
                "this machine would not map {bytes} bytes of host memory for the weights' copy"
            ))
        };
        let at = reserve_anon(bytes).ok_or_else(refused)?;
        if !commit_anon(at, bytes) {
            unmap_anon(at, bytes);
            return Err(refused());
        }
        prefault(at, bytes);
        pageable_spans().push(PageableSpan {
            at: at as usize,
            bytes,
            lock: Lock::Unasked,
        });
        Ok(Pinned {
            host: at.cast(),
            device: at as u64,
            bytes,
            origin: Origin::Pageable,
        })
    }

    /// `bytes` of mapped page-locked memory, zeroed, its pages faulted in
    /// first by `threads` threads, in huge pages where the kernel has them
    /// ([`Pinning::faulted`]): the driver then only pins pages that are
    /// there, a fraction of `cudaHostAlloc`'s time under its lock and of its
    /// unpinning at exit. [`Pinned::mapped`]'s where that is refused.
    pub fn mapped_faulted(bytes: usize, threads: usize) -> Result<Pinned> {
        Pinned::faulted_or(bytes, threads, Pinned::mapped)
    }

    /// [`Pinned::mapped_faulted`]'s, `other`'s where that is refused; both
    /// asked again together where the host has plenty.
    pub fn faulted_or(
        bytes: usize,
        threads: usize,
        other: impl Fn(usize) -> Result<Pinned>,
    ) -> Result<Pinned> {
        let make = || {
            #[cfg(target_os = "linux")]
            if bytes > 0
                && let Some(faulted) = Pinning::faulted(bytes, threads)
                && let Ok(pinned) = faulted.lock()
            {
                return Ok(pinned);
            }
            #[cfg(not(target_os = "linux"))]
            let _ = threads;
            other(bytes)
        };
        #[cfg(feature = "device")]
        {
            crate::device::ctx::pinned(bytes, make)
        }
        #[cfg(not(feature = "device"))]
        {
            make()
        }
    }

    pub fn mapped_uninit(bytes: usize) -> Result<Pinned> {
        Pinned::alloc(bytes, false)
    }

    pub fn zero(&self) {
        if self.host.is_null() || self.bytes == 0 {
            return;
        }
        // SAFETY: the span is the allocation, which outlives the write; what makes it writable AT ALL is the discipline the doc above states.
        unsafe { core::ptr::write_bytes(self.host, 0, self.bytes) }
    }

    fn alloc(bytes: usize, zeroed: bool) -> Result<Pinned> {
        if bytes == 0 {
            return Ok(Pinned {
                host: core::ptr::null_mut(),
                device: 0,
                bytes: 0,
                origin: Origin::Allocated,
            });
        }
        // Small spans are carved from the pinned heap: pinning afresh takes
        // the driver's lock, which another process's teardown may hold.
        #[cfg(feature = "device")]
        if let Some(class) =
            crate::device::held::heap::class_of(crate::device::held::heap::Kind::Pinned, bytes)
        {
            let cell =
                crate::device::held::heap::take(crate::device::held::heap::Kind::Pinned, class)?;
            let pinned = Pinned {
                host: cell.host as *mut u8,
                device: cell.device,
                bytes,
                origin: Origin::Carved(class),
            };
            if zeroed {
                pinned.zero();
            }
            return Ok(pinned);
        }
        #[cfg(feature = "device")]
        {
            use crate::device::rt;

            let mut host: *mut core::ffi::c_void = core::ptr::null_mut();
            // SAFETY: `host` is a live local; the allocation is this structure's, freed exactly once in `Drop`.
            unsafe {
                crate::device::ctx::pinned(bytes, || {
                    crate::device::ctx::check(
                        "cudaHostAlloc",
                        rt::cudaHostAlloc(
                            &raw mut host,
                            bytes,
                            rt::cudaHostAllocMapped | rt::cudaHostAllocPortable,
                        ),
                    )
                })?;
                if zeroed {
                    core::ptr::write_bytes(host.cast::<u8>(), 0, bytes);
                }
            }
            let mut device: *mut core::ffi::c_void = core::ptr::null_mut();
            // SAFETY: `host` is the allocation just made and mapped.
            unsafe {
                crate::device::ctx::check(
                    "cudaHostGetDevicePointer",
                    rt::cudaHostGetDevicePointer(&raw mut device, host, 0),
                )?;
            }
            Ok(Pinned {
                host: host.cast(),
                device: device as u64,
                bytes,
                origin: Origin::Allocated,
            })
        }
        #[cfg(not(feature = "device"))]
        {
            let _ = (bytes, zeroed);
            Err(Fault::Runtimeless)
        }
    }

    #[must_use]
    pub fn host(&self) -> *mut u8 {
        self.host
    }

    #[must_use]
    pub fn device(&self) -> u64 {
        self.device
    }

    #[must_use]
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    #[must_use]
    pub fn read(&self, offset: usize, len: usize) -> Vec<u8> {
        if len == 0 || self.host.is_null() || offset + len > self.bytes {
            return vec![0u8; len];
        }
        // SAFETY: the span is inside this allocation, which outlives the copy.
        unsafe { core::slice::from_raw_parts(self.host.add(offset).cast_const(), len).to_vec() }
    }

    #[must_use]
    pub fn view(&self, at: u64, len: u64) -> Option<&[u8]> {
        if len == 0 {
            return Some(&[]);
        }
        let at = usize::try_from(at).ok()?;
        let len = usize::try_from(len).ok()?;
        if self.host.is_null() || at.checked_add(len)? > self.bytes {
            return None;
        }
        // SAFETY: the span is inside this allocation, which outlives the borrow; what makes the bytes readable AT ALL is the discipline the doc above states, exactly as for `Pinned::read`.
        Some(unsafe { core::slice::from_raw_parts(self.host.add(at).cast_const(), len) })
    }

    pub fn write(&self, offset: usize, bytes: &[u8]) -> bool {
        if self.host.is_null() || offset + bytes.len() > self.bytes {
            return false;
        }
        // SAFETY: the span is inside this allocation, which outlives the copy.
        unsafe {
            core::ptr::copy_nonoverlapping(bytes.as_ptr(), self.host.add(offset), bytes.len())
        }
        true
    }
}

impl Drop for Pinned {
    fn drop(&mut self) {
        if crate::device::silence::standing() {
            return;
        }
        if self.host.is_null() {
            return;
        }
        match self.origin {
            #[cfg(feature = "device")]
            Origin::Allocated => {
                // SAFETY: the pointer came from this structure's own `cudaHostAlloc` and is freed exactly once.
                unsafe {
                    let _ = crate::device::rt::cudaFreeHost(self.host.cast());
                }
            }
            #[cfg(feature = "device")]
            Origin::Carved(class) => crate::device::held::heap::give(
                crate::device::held::heap::Kind::Pinned,
                class,
                crate::device::held::heap::Cell {
                    host: self.host as usize,
                    device: self.device,
                    ordinal: -1,
                },
            ),
            #[cfg(not(feature = "device"))]
            Origin::Carved(_) => {}
            Origin::Registered => {
                #[cfg(feature = "device")]
                // SAFETY: the span is the one this structure registered.
                unsafe {
                    let _ = crate::device::rt::cudaHostUnregister(self.host.cast());
                }
                unmap_anon(self.host, self.bytes);
            }
            #[cfg(not(feature = "device"))]
            Origin::Allocated => {}
            Origin::Pageable => {
                let locked = {
                    let mut spans = pageable_spans();
                    let locked = spans.iter().any(|span| {
                        span.at == self.host as usize && matches!(span.lock, Lock::Locked(_))
                    });
                    spans.retain(|span| span.at != self.host as usize);
                    locked
                };
                if locked {
                    #[cfg(feature = "device")]
                    // SAFETY: the span is the one `lock_pageable_copy`
                    // registered.
                    unsafe {
                        let _ = crate::device::rt::cudaHostUnregister(self.host.cast());
                    }
                }
                unmap_anon(self.host, self.bytes);
            }
        }
    }
}

/// `bytes` of private anonymous address space, readable and writable once
/// committed ([`commit_anon`]); released with [`unmap_anon`].
#[cfg(unix)]
pub(crate) fn reserve_anon(bytes: usize) -> Option<*mut u8> {
    // SAFETY: a fresh private anonymous mapping of a stated length; no fd,
    // no offset, owned by the caller.
    let at = unsafe {
        libc::mmap(
            core::ptr::null_mut(),
            bytes.max(1),
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
            -1,
            0,
        )
    };
    (at != libc::MAP_FAILED).then_some(at.cast())
}

#[cfg(windows)]
pub(crate) fn reserve_anon(bytes: usize) -> Option<*mut u8> {
    use windows_sys::Win32::System::Memory::{MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
    // SAFETY: a fresh reservation of a stated length, owned by the caller.
    let at = unsafe {
        VirtualAlloc(
            core::ptr::null_mut(),
            bytes.max(1),
            MEM_RESERVE,
            PAGE_READWRITE,
        )
    };
    (!at.is_null()).then_some(at.cast())
}

/// Commits `bytes` at `at`, inside a [`reserve_anon`] span: false when the
/// OS will not back them. Unix commits a page as it is first written.
#[cfg(unix)]
pub(crate) fn commit_anon(_at: *mut u8, _bytes: usize) -> bool {
    true
}

#[cfg(windows)]
pub(crate) fn commit_anon(at: *mut u8, bytes: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, PAGE_READWRITE, VirtualAlloc};
    // SAFETY: committing pages of the caller's own reservation; committed
    // pages read zero until written.
    !unsafe { VirtualAlloc(at.cast(), bytes, MEM_COMMIT, PAGE_READWRITE) }.is_null()
}

/// Drops the resident pages of `bytes` at `at`, whole pages of a read-only
/// file mapping whose contents were copied elsewhere: a later read faults
/// them back in from the file. The advice is unix's; elsewhere the OS trims
/// a mapping's pages on its own.
pub(crate) fn drop_file_pages(at: usize, bytes: usize) {
    #[cfg(unix)]
    // SAFETY: whole pages inside a live read-only file mapping (the
    // caller's contract); the advice changes no contents.
    unsafe {
        libc::madvise(at as *mut core::ffi::c_void, bytes, libc::MADV_DONTNEED);
    }
    #[cfg(not(unix))]
    let _ = (at, bytes);
}

#[cfg(unix)]
pub(crate) fn unmap_anon(at: *mut u8, bytes: usize) {
    // SAFETY: unmapping a mapping `map_anon` made, exactly once.
    unsafe {
        libc::munmap(at.cast(), bytes.max(1));
    }
}

#[cfg(windows)]
pub(crate) fn unmap_anon(at: *mut u8, _bytes: usize) {
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
    // SAFETY: releasing a reservation `map_anon` made, exactly once.
    unsafe {
        VirtualFree(at.cast(), 0, MEM_RELEASE);
    }
}

#[derive(Debug)]
pub struct Pinning {
    host: *mut u8,
    bytes: usize,
}

// SAFETY: as `Pinned`'s — an address and a length, whose sole writer is the thread that holds it. `Pinning` hands out no aliases at all: `host` is the one door, and `lock` consumes the value.
unsafe impl Send for Pinning {}

impl Pinning {
    /// `bytes` (rounded up to whole 2 MiB pages) from the kernel's reserved
    /// huge pages (`vm.nr_hugepages`), or `None` when the pool cannot hold
    /// them: reserved pages are set aside whole, so this never compacts, and
    /// their unpinning when the process dies holds the driver's lock a fifth
    /// as long as 4 KiB pages'.
    #[cfg(target_os = "linux")]
    #[must_use]
    pub fn huge(bytes: usize) -> Option<Pinning> {
        const HUGE_PAGE: usize = 2 << 20;
        let bytes = bytes.max(1).next_multiple_of(HUGE_PAGE);
        // SAFETY: a fresh private anonymous mapping of a stated length from
        // the huge page pool; no fd, no offset, owned by nobody else.
        let at = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                bytes,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_HUGETLB,
                -1,
                0,
            )
        };
        (at != libc::MAP_FAILED).then(|| Pinning {
            host: at.cast(),
            bytes,
        })
    }

    /// `bytes` (rounded up to whole 2 MiB pages) of anonymous memory in
    /// transparent huge pages where the kernel has them, every page already
    /// faulted in by `threads` threads: locking it then only pins pages
    /// that are there. 4 GiB this way takes ~0.4 s to fault, outside the
    /// driver, and ~0.2 s to lock; `cudaHostAlloc` takes ~6 s for it,
    /// holding the driver's lock throughout, and ~2.5 s to free.
    #[cfg(target_os = "linux")]
    #[must_use]
    pub fn faulted(bytes: usize, threads: usize) -> Option<Pinning> {
        const HUGE_PAGE: usize = 2 << 20;
        const PAGE: usize = 4 << 10;
        let bytes = bytes.max(1).next_multiple_of(HUGE_PAGE);
        // SAFETY: a fresh private anonymous mapping of a stated length; no
        // fd, no offset, owned by nobody else.
        let at = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                bytes,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if at == libc::MAP_FAILED {
            return None;
        }
        // Request transparent huge pages for pinned host staging slabs.
        // SAFETY: advice on this mapping alone; a kernel without
        // transparent huge pages ignores it.
        unsafe {
            libc::madvise(at, bytes, libc::MADV_HUGEPAGE);
        }
        let base = at as usize;
        let share = (bytes / threads.max(1)).next_multiple_of(HUGE_PAGE);
        let touch = |from: usize, to: usize| {
            for page in (from..to).step_by(PAGE) {
                // SAFETY: inside the mapping made above, which no one else
                // reads or writes yet.
                unsafe { core::ptr::write_volatile((base + page) as *mut u8, 0) };
            }
        };
        std::thread::scope(|scope| {
            for from in (share..bytes).step_by(share.max(HUGE_PAGE)) {
                scope.spawn(move || touch(from, (from + share).min(bytes)));
            }
            touch(0, share.min(bytes));
        });
        Some(Pinning {
            host: at.cast(),
            bytes,
        })
    }

    pub fn lock(self) -> Result<Pinned> {
        #[cfg(feature = "device")]
        {
            if self.bytes == 0 {
                return Pinned::mapped(0);
            }
            let device = register(self.host, self.bytes)?;
            let host = self.host;
            let bytes = self.bytes;
            core::mem::forget(self);
            Ok(Pinned {
                host,
                device,
                bytes,
                origin: Origin::Registered,
            })
        }
        #[cfg(not(feature = "device"))]
        {
            Err(Fault::Runtimeless)
        }
    }
}

/// Page-locks `bytes` of this process's own mapping at `host` for the device
/// to read in place, and answers the address it reads them at.
#[cfg(feature = "device")]
fn register(host: *mut u8, bytes: usize) -> Result<u64> {
    use crate::device::rt;

    // SAFETY: the caller's own live mapping, unregistered before it unmaps.
    unsafe {
        crate::device::ctx::pinned(bytes, || {
            crate::device::ctx::check(
                "cudaHostRegister",
                rt::cudaHostRegister(host.cast(), bytes, rt::cudaHostRegisterMapped),
            )
        })
    }?;
    let mut device: *mut core::ffi::c_void = core::ptr::null_mut();
    // SAFETY: `host` is the mapping just registered.
    let asked = unsafe {
        crate::device::ctx::check(
            "cudaHostGetDevicePointer",
            rt::cudaHostGetDevicePointer(&raw mut device, host.cast(), 0),
        )
    };
    if asked.is_err() {
        // SAFETY: undoing the registration this call just made.
        unsafe {
            let _ = rt::cudaHostUnregister(host.cast());
        }
        asked?;
    }
    Ok(device as u64)
}

impl Drop for Pinning {
    fn drop(&mut self) {
        unmap_anon(self.host, self.bytes);
    }
}

/// The least copy that goes through pinned memory: a larger pageable copy waits
/// for every launch already queued on its stream, stalling the host.
#[cfg(feature = "cuda")]
const BOUNCED: usize = 32 << 10;

/// Pinned buffers a thread cycles its bounced copies through, a ring for
/// each device it binds (a ring's events are its device's). A buffer is
/// written again only once the copy that last read it has run, so the ring
/// holds the host back only when the device is that many copies behind.
#[cfg(feature = "cuda")]
const BOUNCES: usize = 8;

#[cfg(feature = "cuda")]
#[derive(Default)]
struct Bounces {
    ring: Vec<(Pinned, crate::device::graph::Event)>,
    next: usize,
}

#[cfg(feature = "cuda")]
thread_local! {
    static BOUNCES_HELD: core::cell::RefCell<std::collections::BTreeMap<i32, Bounces>> =
        core::cell::RefCell::default();
}

/// Copies `bytes` to `dst` on `stream` through this thread's pinned ring
/// when it is `BOUNCED` or longer; false when it is shorter and the caller
/// copies it as it is.
#[cfg(feature = "cuda")]
fn bounce(stream: *mut core::ffi::c_void, dst: u64, bytes: &[u8]) -> Result<bool> {
    use crate::device::rt;

    if bytes.len() < BOUNCED {
        return Ok(false);
    }
    // A capture records the copy's source, the ring's buffer, which the ring
    // writes again once the live copy that read it has run: a replay would
    // read a later copy's bytes. Declined, as HIP's ring declines
    // (`hip::held::staged_through_ring`): the caller copies its own bytes.
    if is_capturing(stream) {
        return Ok(false);
    }
    let Some(device) = crate::device::held::current_device() else {
        return Ok(false);
    };
    BOUNCES_HELD.with(|held| {
        let mut rings = held.borrow_mut();
        let held = rings.entry(device).or_default();
        let at = held.next;
        held.next = (at + 1) % BOUNCES;
        if held.ring.len() <= at {
            let pinned = Pinned::mapped_uninit(bytes.len().next_power_of_two())?;
            held.ring
                .push((pinned, crate::device::graph::Event::new()?));
        } else {
            held.ring[at].1.settle()?;
            if held.ring[at].0.bytes() < bytes.len() {
                held.ring[at].0 = Pinned::mapped_uninit(bytes.len().next_power_of_two())?;
            }
        }
        let (pinned, read) = &held.ring[at];
        pinned.write(0, bytes);
        // SAFETY: the source is this ring's pinned buffer, written again only
        // after `read` reports this copy run; the destination is the caller's
        // checked span.
        unsafe {
            crate::device::ctx::check(
                "cudaMemcpyAsync",
                rt::cudaMemcpyAsync(
                    dst as *mut core::ffi::c_void,
                    pinned.host().cast_const().cast(),
                    bytes.len(),
                    rt::cudaMemcpyKind::cudaMemcpyHostToDevice,
                    stream.cast(),
                ),
            )?;
        }
        read.record(stream)?;
        Ok(true)
    })
}

pub fn stage_raw(stream: *mut core::ffi::c_void, dst: u64, bytes: &[u8]) -> Result<()> {
    // A size-only walk (`crate::sizing`) copies nothing to or from a
    // stand-in span.
    if crate::sizing::active() && (crate::sizing::stands_in(dst as usize)) {
        return Ok(());
    }
    if bytes.is_empty() {
        return Ok(());
    }
    #[cfg(feature = "device")]
    {
        use crate::device::rt;

        #[cfg(not(feature = "rocm"))]
        if bounce(stream, dst, bytes)? {
            return Ok(());
        }
        #[cfg(feature = "rocm")]
        if crate::device::hip::held::staged_through_ring(dst, bytes, stream)? {
            return Ok(());
        }

        // SAFETY: `bytes` is a live host slice for the call; the destination span is the caller's own scratch.
        unsafe {
            crate::device::ctx::check(
                "cudaMemcpyAsync",
                rt::cudaMemcpyAsync(
                    dst as *mut core::ffi::c_void,
                    bytes.as_ptr().cast(),
                    bytes.len(),
                    rt::cudaMemcpyKind::cudaMemcpyHostToDevice,
                    stream.cast(),
                ),
            )
        }
    }
    #[cfg(not(feature = "device"))]
    {
        let _ = (stream, dst);
        Err(Fault::Runtimeless)
    }
}

pub fn copy_d2d(stream: *mut core::ffi::c_void, dst: u64, src: u64, bytes: usize) -> Result<()> {
    // A size-only walk (`crate::sizing`) copies nothing to or from a
    // stand-in span.
    if crate::sizing::active()
        && (crate::sizing::stands_in(dst as usize) || crate::sizing::stands_in(src as usize))
    {
        return Ok(());
    }
    if bytes == 0 {
        return Ok(());
    }
    #[cfg(feature = "device")]
    {
        use crate::device::rt;

        // SAFETY: both addresses are resolutions the caller made against allocations this shell owns for the load's lifetime, and the copy is enqueued on the same stream as the launches around it.
        unsafe {
            crate::device::ctx::check(
                "cudaMemcpyAsync",
                rt::cudaMemcpyAsync(
                    dst as *mut core::ffi::c_void,
                    src as *const core::ffi::c_void,
                    bytes,
                    rt::cudaMemcpyKind::cudaMemcpyDeviceToDevice,
                    stream.cast(),
                ),
            )
        }
    }
    #[cfg(not(feature = "device"))]
    {
        let _ = (stream, dst, src);
        Err(Fault::Runtimeless)
    }
}

/// Copies every `(dst, src, bytes)` span between the device and pinned host
/// memory in one call: a tier move of fragmented pages is thousands of spans
/// (a page a plane), and a call each kept the engine's thread ~4 us a span.
pub fn copy_batch(
    stream: *mut core::ffi::c_void,
    to_host: bool,
    spans: &[(u64, u64, usize)],
) -> Result<()> {
    batch(stream, !to_host, to_host, spans)
}

/// Copies every `(dst, src, bytes)` span within the device in one call, in
/// the stream's order: what moves a pool's chunks out of a segment.
pub fn copy_batch_d2d(stream: *mut core::ffi::c_void, spans: &[(u64, u64, usize)]) -> Result<()> {
    batch(stream, false, false, spans)
}

fn batch(
    stream: *mut core::ffi::c_void,
    src_host: bool,
    dst_host: bool,
    spans: &[(u64, u64, usize)],
) -> Result<()> {
    // A size-only walk (`crate::sizing`) copies no span to or from a
    // stand-in.
    let live: Vec<(u64, u64, usize)> = spans
        .iter()
        .copied()
        .filter(|s| {
            s.2 > 0
                && !(crate::sizing::active()
                    && (crate::sizing::stands_in(s.0 as usize)
                        || crate::sizing::stands_in(s.1 as usize)))
        })
        .collect();
    #[cfg(all(feature = "cuda", not(feature = "rocm")))]
    if live.len() > 1 {
        use crate::device::rt;
        use std::sync::atomic::{AtomicBool, Ordering};
        static REFUSED: AtomicBool = AtomicBool::new(false);
        if !REFUSED.load(Ordering::Relaxed)
            && let Some(device) = crate::device::held::current_device()
        {
            let dsts: Vec<*mut core::ffi::c_void> =
                live.iter().map(|s| s.0 as *mut core::ffi::c_void).collect();
            let srcs: Vec<*const core::ffi::c_void> = live
                .iter()
                .map(|s| s.1 as *const core::ffi::c_void)
                .collect();
            let sizes: Vec<usize> = live.iter().map(|s| s.2).collect();
            let host = rt::cudaMemLocation {
                type_: rt::cudaMemLocationType::cudaMemLocationTypeHost,
                id: 0,
            };
            let on_device = rt::cudaMemLocation {
                type_: rt::cudaMemLocationType::cudaMemLocationTypeDevice,
                id: device,
            };
            let hint = |on_host: bool| if on_host { host } else { on_device };
            let (src_hint, dst_hint) = (hint(src_host), hint(dst_host));
            let mut attrs = [rt::cudaMemcpyAttributes {
                srcAccessOrder: rt::cudaMemcpySrcAccessOrder::cudaMemcpySrcAccessOrderStream,
                srcLocHint: src_hint,
                dstLocHint: dst_hint,
                flags: 0,
            }];
            let mut attrs_at = [0usize];
            // SAFETY: the spans are the caller's: device spans it resolved
            // against its arenas, host spans inside its pinned tier.
            let status = unsafe {
                rt::cudaMemcpyBatchAsync(
                    dsts.as_ptr(),
                    srcs.as_ptr(),
                    sizes.as_ptr(),
                    live.len(),
                    attrs.as_mut_ptr(),
                    attrs_at.as_mut_ptr(),
                    1,
                    stream.cast(),
                )
            };
            if status == rt::cudaError::cudaSuccess {
                return Ok(());
            }
            // SAFETY: clearing the sticky error of the refused batch.
            let _ = unsafe { rt::cudaGetLastError() };
            REFUSED.store(true, Ordering::Relaxed);
        }
    }
    #[cfg(not(all(feature = "cuda", not(feature = "rocm"))))]
    let _ = (src_host, dst_host);
    for (dst, src, bytes) in live {
        copy_any(stream, dst, src, bytes)?;
    }
    Ok(())
}

pub fn copy_any(stream: *mut core::ffi::c_void, dst: u64, src: u64, bytes: usize) -> Result<()> {
    // A size-only walk (`crate::sizing`) copies nothing to or from a
    // stand-in span.
    if crate::sizing::active()
        && (crate::sizing::stands_in(dst as usize) || crate::sizing::stands_in(src as usize))
    {
        return Ok(());
    }
    if bytes == 0 {
        return Ok(());
    }
    #[cfg(feature = "device")]
    {
        use crate::device::rt;

        // SAFETY: both addresses are resolutions the caller made against allocations this shell owns for the load's lifetime, and the copy is enqueued on a stream the caller keeps ordered around it.
        unsafe {
            crate::device::ctx::check(
                "cudaMemcpyAsync",
                rt::cudaMemcpyAsync(
                    dst as *mut core::ffi::c_void,
                    src as *const core::ffi::c_void,
                    bytes,
                    rt::cudaMemcpyKind::cudaMemcpyDefault,
                    stream.cast(),
                ),
            )
        }
    }
    #[cfg(not(feature = "device"))]
    {
        let _ = (stream, dst, src);
        Err(Fault::Runtimeless)
    }
}

pub fn write_span(dst: u64, bytes: &[u8]) -> Result<()> {
    if crate::sizing::active() && crate::sizing::stands_in(dst as usize) {
        return Ok(());
    }
    if bytes.is_empty() {
        return Ok(());
    }
    #[cfg(feature = "device")]
    {
        use crate::device::rt;

        // SAFETY: `dst` is a device span resolved against an allocation owned by
        // this shell, and `bytes` stays live until `landed_copy` synchronizes.
        unsafe {
            landed_copy(
                dst as *mut core::ffi::c_void,
                bytes.as_ptr().cast(),
                bytes.len(),
                rt::cudaMemcpyKind::cudaMemcpyHostToDevice,
            )
        }
    }
    #[cfg(not(feature = "device"))]
    {
        let _ = dst;
        Err(Fault::Runtimeless)
    }
}

pub fn zero_span(at: u64, len: usize) -> Result<()> {
    // A size-only walk (`crate::sizing`) copies nothing to or from a
    // stand-in span.
    if crate::sizing::active() && (crate::sizing::stands_in(at as usize)) {
        return Ok(());
    }
    if len == 0 {
        return Ok(());
    }
    #[cfg(feature = "device")]
    {
        // SAFETY: the address is a span the caller resolved against an allocation this shell owns.
        unsafe { landed_zero(at as *mut core::ffi::c_void, len) }
    }
    #[cfg(not(feature = "device"))]
    {
        let _ = at;
        Err(Fault::Runtimeless)
    }
}

/// Fills `len` bytes at `at` with `byte`, landed before it returns, on the
/// calling thread's own stream: a diagnostic's fill of memory nothing wrote
/// (`unwritten-nan`).
pub fn fill_span(at: u64, len: usize, byte: u8) -> Result<()> {
    if crate::sizing::active() && (crate::sizing::stands_in(at as usize)) {
        return Ok(());
    }
    if len == 0 {
        return Ok(());
    }
    #[cfg(feature = "device")]
    {
        use crate::device::rt;

        // SAFETY: the address is a span the caller resolved against an
        // allocation this shell owns; the stream is this thread's own.
        unsafe {
            crate::device::ctx::check(
                "cudaMemsetAsync",
                rt::cudaMemsetAsync(
                    at as *mut core::ffi::c_void,
                    core::ffi::c_int::from(byte),
                    len,
                    OWN_STREAM.cast(),
                ),
            )?;
        }
        crate::device::ctx::sync(OWN_STREAM)
    }
    #[cfg(not(feature = "device"))]
    {
        let _ = (at, byte);
        Err(Fault::Runtimeless)
    }
}

pub fn zero_span_on(stream: *mut core::ffi::c_void, at: u64, len: usize) -> Result<()> {
    // A size-only walk (`crate::sizing`) copies nothing to or from a
    // stand-in span.
    if crate::sizing::active() && (crate::sizing::stands_in(at as usize)) {
        return Ok(());
    }
    if len == 0 {
        return Ok(());
    }
    #[cfg(feature = "device")]
    {
        use crate::device::rt;

        // SAFETY: as `zero_span`, and the caller keeps the span alive past the enqueue.
        unsafe {
            crate::device::ctx::check(
                "cudaMemsetAsync",
                rt::cudaMemsetAsync(at as *mut core::ffi::c_void, 0, len, stream.cast()),
            )
        }
    }
    #[cfg(not(feature = "device"))]
    {
        let _ = (stream, at);
        Err(Fault::Runtimeless)
    }
}

/// Reads `into` from `at` on the calling thread's own stream
/// ([`OWN_STREAM`]), ordered after no other: for what is already landed.
pub fn copy_d2h(at: u64, into: &mut [u8]) -> Result<()> {
    #[cfg(feature = "device")]
    {
        copy_d2h_on(OWN_STREAM, at, into)
    }
    #[cfg(not(feature = "device"))]
    {
        let _ = (at, into);
        Err(Fault::Runtimeless)
    }
}

/// Reads `into` from `at` on `stream`, behind whatever it holds, and waits
/// for it to land.
pub fn copy_d2h_on(stream: *mut core::ffi::c_void, at: u64, into: &mut [u8]) -> Result<()> {
    // A read of a stand-in span back to the host has no answer in a
    // size-only walk (`crate::sizing`): it refuses.
    if crate::sizing::active() && crate::sizing::stands_in(at as usize) {
        return Err(Fault::program(
            "device::copy_d2h",
            "a size-only walk read a span it never backed back to the host",
        ));
    }
    if into.is_empty() {
        return Ok(());
    }
    #[cfg(feature = "device")]
    {
        use crate::device::rt;

        // SAFETY: the address is a checked span and `into` is a live host
        // slice of exactly the length copied, until the copy lands, which
        // the sync below waits for.
        unsafe {
            crate::device::ctx::check(
                "cudaMemcpyAsync",
                rt::cudaMemcpyAsync(
                    into.as_mut_ptr().cast(),
                    at as *const core::ffi::c_void,
                    into.len(),
                    rt::cudaMemcpyKind::cudaMemcpyDeviceToHost,
                    stream.cast(),
                ),
            )?;
        }
        crate::device::ctx::sync(stream)
    }
    #[cfg(not(feature = "device"))]
    {
        let _ = (stream, at);
        Err(Fault::Runtimeless)
    }
}

/// Writes `bytes` to `at` on `stream`, behind whatever it holds, and waits for
/// it to land before returning so the caller may drop `bytes`.
pub fn copy_h2d_on(stream: *mut core::ffi::c_void, at: u64, bytes: &[u8]) -> Result<()> {
    if crate::sizing::active() && crate::sizing::stands_in(at as usize) {
        return Ok(());
    }
    if bytes.is_empty() {
        return Ok(());
    }
    #[cfg(feature = "device")]
    {
        use crate::device::rt;

        // SAFETY: `at` is a live device tensor span and `bytes` stays live
        // until `sync(stream)` completes below.
        unsafe {
            crate::device::ctx::check(
                "cudaMemcpyAsync",
                rt::cudaMemcpyAsync(
                    at as *mut core::ffi::c_void,
                    bytes.as_ptr().cast(),
                    bytes.len(),
                    rt::cudaMemcpyKind::cudaMemcpyHostToDevice,
                    stream.cast(),
                ),
            )?;
        }
        crate::device::ctx::sync(stream)
    }
    #[cfg(not(feature = "device"))]
    {
        let _ = (stream, at, bytes);
        Err(Fault::Runtimeless)
    }
}

#[must_use]
pub fn free_bytes() -> Option<u64> {
    #[cfg(feature = "device")]
    {
        crate::device::card::memory().ok().map(|(free, _)| free)
    }
    #[cfg(not(feature = "device"))]
    {
        None
    }
}

/// Makes every page of the fresh anonymous mapping `at` (`bytes`) at once,
/// a stripe of pages a thread: a copy of tens of gigabytes first touched a
/// page at a time by one writer faults millions of times in a row (20 s of
/// a held Qwen3-30B-A3B-FP8's 27.9 GB on an L40S host), populated by the
/// kernel alone it takes 10 s, and huge pages asked for instead stall on
/// compaction where the page cache has fragmented memory, a boot slower
/// each run.
fn prefault(at: *mut u8, bytes: usize) {
    const PAGE: usize = 4096;
    let pages = bytes.div_ceil(PAGE);
    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .clamp(1, 32)
        .min(pages.max(1));
    let base = at as usize;
    std::thread::scope(|scope| {
        for t in 0..threads {
            scope.spawn(move || {
                let mut page = t;
                while page < pages {
                    // SAFETY: a page of the private mapping just made, which
                    // nothing else holds yet; writing its first byte zero
                    // leaves it as mapped (zero) and makes the page.
                    unsafe { core::ptr::write_volatile((base + page * PAGE) as *mut u8, 0) };
                    page += threads;
                }
            });
        }
    });
}

/// A copy [`Pinned::pageable`] mapped: where, how long, and whether
/// [`lock_pageable_copy`] page-locked it.
struct PageableSpan {
    at: usize,
    bytes: usize,
    lock: Lock,
}

/// Whether a pageable copy is page-locked where it lies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Lock {
    Unasked,
    /// The address the device reads it at.
    Locked(u64),
    /// This machine would not lock it, asked once.
    Refused,
}

impl PageableSpan {
    const fn holds(&self, at: u64) -> bool {
        at as usize >= self.at && (at as usize) < self.at + self.bytes
    }
}

/// The spans [`Pinned::pageable`] mapped and holds: anonymous memory, which
/// advice that lets a file's pages go would zero.
#[allow(
    clippy::disallowed_methods,
    reason = "each update of the list is one push or removal, never left half-made by a panic"
)]
fn pageable_spans() -> std::sync::MutexGuard<'static, Vec<PageableSpan>> {
    static SPANS: std::sync::Mutex<Vec<PageableSpan>> = std::sync::Mutex::new(Vec::new());
    SPANS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Whether `at` lies in a pageable copy [`Pinned::pageable`] made.
#[must_use]
pub fn in_pageable_copy(at: u64) -> bool {
    pageable_spans().iter().any(|span| span.holds(at))
}

/// Page-locks the pageable copy `at` lies in, once and where it lies, and
/// answers the address the device reads `at` at; `None` where `at` lies in
/// none, or this machine will not lock that much (a limit on locked memory),
/// said once: the caller then copies it to memory the driver pins. A load
/// that streams after all reads its misses there, with no second copy made.
#[must_use]
pub fn lock_pageable_copy(at: u64) -> Option<u64> {
    #[cfg(feature = "device")]
    return lock_copy_by(at, register);
    #[cfg(not(feature = "device"))]
    lock_copy_by(at, |_, _| Err(Fault::Runtimeless))
}

/// [`lock_pageable_copy`], the span page-locked by `lock`.
fn lock_copy_by(at: u64, lock: impl FnOnce(*mut u8, usize) -> Result<u64>) -> Option<u64> {
    let mut spans = pageable_spans();
    let span = spans.iter_mut().find(|span| span.holds(at))?;
    if span.lock == Lock::Unasked {
        span.lock = match lock(span.at as *mut u8, span.bytes) {
            Ok(device) => Lock::Locked(device),
            Err(why) => {
                tracing::warn!(
                    "{} MiB of weights on the host cannot be page-locked where they lie \
                     ({why}): a second, pinned copy is made of them, which takes their size \
                     again while the load copies. Where a limit on locked memory refused it, \
                     raise that (`ulimit -l`)",
                    span.bytes >> 20
                );
                Lock::Refused
            }
        };
    }
    match span.lock {
        Lock::Locked(device) => Some(device + (at - span.at as u64)),
        Lock::Unasked | Lock::Refused => None,
    }
}

#[must_use]
pub fn is_host_pointer(at: u64) -> bool {
    // (a test's walk seats its weights where no memory is)
    if cfg!(test) && crate::sizing::stands_in(usize::try_from(at).unwrap_or(usize::MAX)) {
        return false;
    }
    #[cfg(feature = "device")]
    {
        use crate::device::rt;
        // SAFETY: a zeroed attribute record the call fills; the query reads nothing else.
        let mut attrs: rt::cudaPointerAttributes = unsafe { core::mem::zeroed() };
        // SAFETY: `attrs` is a live local the call writes; `at` is only
        // looked up, never dereferenced, so any value is a valid query.
        let asked =
            unsafe { rt::cudaPointerGetAttributes(&raw mut attrs, at as *const core::ffi::c_void) };
        // Pinned host memory, or pageable memory CUDA never registered (a
        // pageable weights copy, `Pinned::pageable`), which it reports as
        // unregistered: host memory either way.
        at != 0
            && asked == rt::cudaError::cudaSuccess
            && matches!(
                attrs.type_,
                rt::cudaMemoryType::cudaMemoryTypeHost
                    | rt::cudaMemoryType::cudaMemoryTypeUnregistered
            )
    }
    #[cfg(not(feature = "device"))]
    {
        let _ = at;
        false
    }
}

/// Whether `at` is memory the device was given (its own, or host memory
/// allocated or registered for it), where [`is_host_pointer`] counts pageable
/// memory too.
#[must_use]
pub fn is_mapped(at: u64) -> bool {
    #[cfg(feature = "device")]
    {
        use crate::device::rt;
        // SAFETY: a zeroed attribute record the call fills; the query reads nothing else.
        let mut attrs: rt::cudaPointerAttributes = unsafe { core::mem::zeroed() };
        // SAFETY: as in [`is_host_pointer`]: `at` is only looked up.
        let asked =
            unsafe { rt::cudaPointerGetAttributes(&raw mut attrs, at as *const core::ffi::c_void) };
        asked == rt::cudaError::cudaSuccess
            && attrs.type_ != rt::cudaMemoryType::cudaMemoryTypeUnregistered
    }
    #[cfg(not(feature = "device"))]
    {
        let _ = at;
        false
    }
}

#[must_use]
pub fn is_capturing(stream: *mut core::ffi::c_void) -> bool {
    #[cfg(feature = "device")]
    {
        use crate::device::rt;
        if !crate::device::ctx::present() {
            return false;
        }
        let mut status = rt::cudaStreamCaptureStatus::cudaStreamCaptureStatusNone;
        // SAFETY: a live stream handle and a local the query writes.
        let asked = unsafe { rt::cudaStreamIsCapturing(stream.cast(), &raw mut status) };
        asked == rt::cudaError::cudaSuccess
            && status != rt::cudaStreamCaptureStatus::cudaStreamCaptureStatusNone
    }
    #[cfg(not(feature = "device"))]
    {
        let _ = stream;
        false
    }
}

#[must_use]
pub fn raw_alloc(bytes: usize) -> Option<u64> {
    #[cfg(feature = "device")]
    {
        use crate::device::rt;
        let mut fresh: *mut core::ffi::c_void = core::ptr::null_mut();
        // SAFETY: a local the call fills.
        let code = unsafe { rt::cudaMalloc(&raw mut fresh, bytes) };
        (code == rt::cudaError::cudaSuccess && !fresh.is_null()).then_some(fresh as u64)
    }
    #[cfg(not(feature = "device"))]
    {
        let _ = bytes;
        None
    }
}

#[cfg(test)]
mod lock_copy_tests {
    use super::{Pinned, lock_copy_by};
    use crate::error::Fault;

    /// A machine that will not page-lock a held load's copy leaves it to be
    /// copied, and is asked once for all of its planes.
    #[test]
    fn a_refused_lock_leaves_the_copy_to_be_copied() {
        let copy = Pinned::pageable(8192).expect("two pages");
        let at = copy.device();
        let refuse = |_, _| Err(Fault::Residency("no more locked memory".into()));
        assert_eq!(lock_copy_by(at, refuse), None);
        assert_eq!(lock_copy_by(at + 4096, |_, _| panic!("asked again")), None);
        assert_eq!(lock_copy_by(8, |_, _| panic!("no copy of ours")), None);
    }
}
