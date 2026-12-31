#![allow(unsafe_code)]
use core::ffi::c_void;

use crate::kernels_cuda::attn::plan::{Device, Toggles};
use crate::kernels_cuda::{Ctx, Slabs};

use crate::error::{Fault, Result};

#[must_use]
pub fn count() -> usize {
    #[cfg(feature = "device")]
    {
        if !present() {
            return 0;
        }
        let mut count: i32 = 0;
        // SAFETY: a live local; the runtime is loaded (`present` said so).
        let status = unsafe { crate::device::rt::cudaGetDeviceCount(&raw mut count) };
        if status == crate::device::rt::cudaError::cudaSuccess {
            usize::try_from(count).unwrap_or(0)
        } else {
            0
        }
    }
    #[cfg(not(feature = "device"))]
    {
        0
    }
}

/// Whether a CUDA device answers. Probed once a process: the probe quiets the
/// panic hook while the runtime loads (a missing library panics), and two
/// threads swapping the process's one hook at once could leave it quiet for
/// good, every later panic's message lost; so the first caller probes and
/// the rest read its answer.
#[must_use]
pub fn present() -> bool {
    #[cfg(feature = "device")]
    {
        static PRESENT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *PRESENT.get_or_init(|| {
            let hook = std::panic::take_hook();
            std::panic::set_hook(Box::new(|_| {}));
            let probe = std::panic::catch_unwind(|| {
                let mut count: i32 = 0;
                // SAFETY: count is a live local, and this is the process's
                // first cudarc call.
                let status = unsafe { crate::device::rt::cudaGetDeviceCount(&raw mut count) };
                (status, count)
            });
            std::panic::set_hook(hook);
            matches!(
                probe,
                Ok((crate::device::rt::cudaError::cudaSuccess, count)) if count > 0
            )
        })
    }
    #[cfg(not(feature = "device"))]
    {
        false
    }
}

#[cfg_attr(not(feature = "device"), allow(dead_code))]
struct Side {
    stream: *mut c_void,
    cublas: *mut c_void,
    ctx: Ctx,
}

pub struct Context {
    ordinal: i32,
    stream: *mut c_void,
    notify: *mut c_void,
    /// Where taps read pages out, behind the layers that wrote them.
    tap: *mut c_void,
    /// Where kv pages move between the device and the host tier, beside
    /// the fires: a move waits on the fires that wrote its pages, and a fire
    /// on the moves that hold its own.
    swap: *mut c_void,
    #[cfg_attr(not(feature = "device"), allow(dead_code))]
    cublas: *mut c_void,
    ctx: Ctx,
    /// Where the ranks of a tensor-parallel group agree (`Comm::quiet`).
    quiet: Option<&'static crate::ep::Quiet>,
    side: Vec<Side>,
    conditional: Option<Side>,
    events: Vec<crate::device::graph::Event>,
    #[cfg_attr(not(feature = "device"), allow(dead_code))]
    slabs: Slabs,
    device: Device,
    capability: (i32, i32),
    name: String,
}

impl Context {
    pub fn bind(ordinal: i32, comm: Option<&crate::comm::Comm>) -> Result<Context> {
        #[cfg(feature = "device")]
        {
            use crate::device::blas;
            use crate::device::rt;

            // SAFETY: each call takes a live out-parameter and the handles
            // the prior calls produced. cudaSetDevice binds this thread.
            unsafe {
                check("cudaSetDevice", rt::cudaSetDevice(ordinal))?;
                // The units this process's queues run on, from its CU masks,
                // stated before anything reads the device's count (the
                // probe below, every grid and arena laid after).
                #[cfg(feature = "rocm")]
                {
                    let at = ordinal.unsigned_abs();
                    let all = crate::kernels_cuda::hip::all_multiprocessors(at)
                        .map_err(|error| Fault::Unsupported(error.to_string()))?;
                    crate::kernels_cuda::hip::hold_queue_units(
                        at,
                        crate::program::launch::masked_units(all, at),
                    );
                }
                // What the process keeps idle (an earlier shell's dropped
                // buffers) goes back first: the load measures the card from
                // here, and fits as it would in a fresh process.
                crate::device::held::release_idle();
                let mut stream: rt::cudaStream_t = core::ptr::null_mut();
                check("cudaStreamCreate", rt::cudaStreamCreate(&raw mut stream))?;
                crate::device::held::adopt_stream(ordinal, stream.cast());
                // The pinned heap's first chunk, while the load may wait.
                let reserved =
                    crate::device::held::heap::reserve(crate::device::held::heap::Kind::Pinned);
                if let Err(fault) = reserved {
                    destroy_stream(ordinal, stream.cast());
                    return Err(fault);
                }

                let handle: blas::cublasHandle_t = match blas_on(ordinal, stream.cast()) {
                    Ok(handle) => handle.cast(),
                    Err(fault) => {
                        destroy_stream(ordinal, stream.cast());
                        return Err(fault);
                    }
                };

                let mut notify: rt::cudaStream_t = core::ptr::null_mut();
                let status = rt::cudaStreamCreateWithFlags(&raw mut notify, 1);
                if status != rt::cudaError::cudaSuccess {
                    give_blas(ordinal, handle.cast());
                    destroy_stream(ordinal, stream.cast());
                    return Err(Fault::Device {
                        call: "cudaStreamCreateWithFlags",
                        code: status as i32,
                    });
                }

                let mut tap: rt::cudaStream_t = core::ptr::null_mut();
                let status = rt::cudaStreamCreateWithFlags(&raw mut tap, 1);
                if status != rt::cudaError::cudaSuccess {
                    let _ = rt::cudaStreamDestroy(notify);
                    give_blas(ordinal, handle.cast());
                    destroy_stream(ordinal, stream.cast());
                    return Err(Fault::Device {
                        call: "cudaStreamCreateWithFlags",
                        code: status as i32,
                    });
                }

                let mut swap: rt::cudaStream_t = core::ptr::null_mut();
                let status = rt::cudaStreamCreateWithFlags(&raw mut swap, 1);
                if status != rt::cudaError::cudaSuccess {
                    let _ = rt::cudaStreamDestroy(tap);
                    let _ = rt::cudaStreamDestroy(notify);
                    give_blas(ordinal, handle.cast());
                    destroy_stream(ordinal, stream.cast());
                    return Err(Fault::Device {
                        call: "cudaStreamCreateWithFlags",
                        code: status as i32,
                    });
                }

                let stream: *mut c_void = stream.cast();
                let notify: *mut c_void = notify.cast();
                let tap: *mut c_void = tap.cast();
                let swap: *mut c_void = swap.cast();
                let cublas: *mut c_void = handle.cast();
                let slabs = Slabs::open();
                slabs.attach(stream);
                #[cfg(not(feature = "rocm"))]
                let ctx = Ctx::on(stream).with_cublas(cublas).with_slabs(slabs);
                #[cfg(feature = "rocm")]
                let ctx = Ctx::on(stream).with_blas(cublas).with_slabs(slabs);
                // SAFETY: `comm` is the rank's live communicator, and its peer
                // stages live as long, owned by the boot for as long as this
                // shell fires on it.
                let ctx = match comm {
                    None => ctx,
                    Some(comm) => match comm.peers() {
                        None => ctx.with_comm(comm.raw()),
                        Some(peers) => ctx.with_comm(comm.raw()).with_peers(peers),
                    }
                    .with_rank(Some(comm.rank())),
                };
                let Some(device) = Device::probe(&ctx) else {
                    return Err(Fault::Unsupported(format!(
                        "device {ordinal} would not say its multiprocessor count, compute \
                         capability or shared memory"
                    )));
                };
                #[cfg(not(feature = "rocm"))]
                if device.cc_major < Device::FLOOR_MAJOR {
                    return Err(Fault::Unsupported(format!(
                        "device {ordinal} is compute capability {}.x; the CUDA engine serves \
                         sm_80 (Ampere) and newer",
                        device.cc_major
                    )));
                }
                // The kernels are wave64, and the prefill attention's bf16
                // MFMA arrived with CDNA 2.
                #[cfg(feature = "rocm")]
                if device.cc_major != 9 {
                    return Err(Fault::Unsupported(format!(
                        "device {ordinal} is gfx{}; the ROCm engine serves CDNA (gfx9: MI200 \
                         and MI300 series)",
                        device.cc_major
                    )));
                }
                Ok(Context {
                    ordinal,
                    stream,
                    notify,
                    tap,
                    swap,
                    cublas,
                    ctx,
                    quiet: comm.and_then(crate::comm::Comm::quiet),
                    slabs,
                    side: Vec::new(),
                    conditional: None,
                    events: Vec::new(),
                    device,
                    capability: capability(ordinal),
                    name: crate::chip::probe(ordinal)
                        .map(|(name, _)| name)
                        .unwrap_or_default(),
                })
            }
        }
        #[cfg(not(feature = "device"))]
        {
            let _ = (ordinal, comm);
            Err(Fault::Runtimeless)
        }
    }

    pub fn bind_thread(&self) -> Result<()> {
        bind_thread(self.ordinal)
    }

    #[must_use]
    pub fn ctx(&self) -> &Ctx {
        &self.ctx
    }

    #[must_use]
    pub fn quiet(&self) -> Option<&'static crate::ep::Quiet> {
        self.quiet
    }

    #[must_use]
    pub fn stream(&self) -> *mut c_void {
        self.stream
    }

    #[must_use]
    pub fn notify_stream(&self) -> *mut c_void {
        self.notify
    }

    #[must_use]
    pub fn tap_stream(&self) -> *mut c_void {
        self.tap
    }

    #[must_use]
    pub fn swap_stream(&self) -> *mut c_void {
        self.swap
    }

    pub fn host_fn(&self, work: Box<dyn FnOnce() + Send + 'static>) -> Result<()> {
        host_fn_on(self.notify, work)
    }

    pub fn open_lanes(&mut self, side: u32, events: u32) -> Result<()> {
        #[cfg(feature = "device")]
        {
            while self.side.len() < side as usize {
                let opened = self.open_side()?;
                self.side.push(opened);
            }
            while self.events.len() < events as usize {
                self.events.push(crate::device::graph::Event::new()?);
            }
            Ok(())
        }
        #[cfg(not(feature = "device"))]
        {
            if side == 0 && events == 0 {
                return Ok(());
            }
            let _ = (side, events);
            Err(Fault::Runtimeless)
        }
    }

    #[cfg(feature = "device")]
    fn open_side(&mut self) -> Result<Side> {
        use crate::device::rt;

        // SAFETY: each call takes a live out-parameter, using handles the
        // prior calls produced; this thread bound the device.
        unsafe {
            let mut stream: rt::cudaStream_t = core::ptr::null_mut();
            check("cudaStreamCreate", rt::cudaStreamCreate(&raw mut stream))?;
            let cublas = match blas_on(self.ordinal, stream.cast()) {
                Ok(handle) => handle,
                Err(fault) => {
                    rt::cudaStreamDestroy(stream);
                    return Err(fault);
                }
            };
            let stream: *mut c_void = stream.cast();
            self.slabs.attach(stream);
            let mut side = Side {
                stream,
                cublas,
                // a side stream's kernels launch plainly: a programmatic
                // dependent there waits beside the main stream's kernels on
                // the SMs they need (gpt-oss-20b decode 276 -> 236 tok/s)
                #[cfg(not(feature = "rocm"))]
                ctx: Ctx::on(stream)
                    .with_cublas(cublas)
                    .with_slabs(self.slabs)
                    .with_tuning(crate::kernels_cuda::tuning::Tuning {
                        pdl: false,
                        ..self.ctx.tuning()
                    })
                    .with_rank(self.ctx.rank()),
                #[cfg(feature = "rocm")]
                ctx: Ctx::on(stream)
                    .with_blas(cublas)
                    .with_slabs(self.slabs)
                    .with_tuning(self.ctx.tuning())
                    .with_rank(self.ctx.rank()),
            };
            // The routes the main context holds, as `set_routes` keeps them.
            if let Some(routes) = self.ctx.routes() {
                side.ctx.set_routes(routes.clone());
            }
            Ok(side)
        }
    }

    /// Records the TP rank on the primary context (and any future side streams)
    /// when collectives run over a host-bridged `comm::HostBridge` without NCCL.
    pub fn set_rank(&mut self, rank: u32) {
        self.ctx.set_rank(Some(rank));
    }

    pub fn open_conditional(&mut self) -> Result<()> {
        #[cfg(feature = "device")]
        {
            if self.conditional.is_none() {
                let mut side = self.open_side()?;
                side.ctx = side.ctx.in_order_of(self.stream);
                self.conditional = Some(side);
            }
            Ok(())
        }
        #[cfg(not(feature = "device"))]
        {
            Err(Fault::Runtimeless)
        }
    }

    #[must_use]
    pub fn conditional_stream(&self) -> *mut c_void {
        self.conditional
            .as_ref()
            .map_or(core::ptr::null_mut(), |side| side.stream)
    }

    #[must_use]
    pub fn conditional_ctx(&self) -> Option<&Ctx> {
        self.conditional.as_ref().map(|side| &side.ctx)
    }

    #[must_use]
    pub fn side_streams(&self) -> Vec<*mut c_void> {
        self.side.iter().map(|side| side.stream).collect()
    }

    #[must_use]
    pub fn side_ctx(&self) -> Vec<&Ctx> {
        self.side.iter().map(|side| &side.ctx).collect()
    }

    #[must_use]
    pub fn events(&self) -> &[crate::device::graph::Event] {
        &self.events
    }

    #[must_use]
    pub fn lanes(&self) -> usize {
        self.side.len()
    }

    #[must_use]
    pub fn ordinal(&self) -> i32 {
        self.ordinal
    }

    #[must_use]
    pub fn device(&self) -> Device {
        self.device
    }

    #[must_use]
    pub fn toggles(&self) -> Toggles {
        Toggles::of(self.ctx.tuning())
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Lay a load's kernel decisions on this context, before it opens side
    /// streams.
    pub fn set_tuning(&mut self, tuning: crate::kernels_cuda::tuning::Tuning) {
        self.ctx.set_tuning(tuning);
    }

    /// Lay the device's measured product times on this context
    /// (`crate::kernels_cuda::linear::routes`).
    /// The side streams' contexts take it too: a kernel the table picks (a
    /// decode product's) launches on whichever stream its fire places it,
    /// and reads the same choice there.
    pub fn set_routes(
        &mut self,
        routes: std::sync::Arc<crate::kernels_cuda::linear::routes::Routes>,
    ) {
        for side in self.side.iter_mut().chain(self.conditional.as_mut()) {
            side.ctx.set_routes(routes.clone());
        }
        self.ctx.set_routes(routes);
    }

    #[must_use]
    pub fn capability(&self) -> (i32, i32) {
        self.capability
    }

    /// Waits until what each of its streams holds now has landed.
    pub fn synchronize(&self) -> Result<()> {
        [self.stream, self.swap, self.tap, self.notify]
            .into_iter()
            .try_for_each(sync)
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        #[cfg(feature = "device")]
        if crate::device::silence::standing() {
            return;
        }
        #[cfg(feature = "device")]
        {
            // SAFETY: the shell is being torn down, so nothing else holds
            // either handle; both were produced by this context's `bind`.
            // The slabs are this context's own: every `Ctx` and graph that
            // carried them belongs to the shell going down with it.
            unsafe {
                self.events.clear();
                self.slabs.release();
                for side in self.side.drain(..).chain(self.conditional.take()) {
                    if !side.cublas.is_null() {
                        give_blas(self.ordinal, side.cublas);
                    }
                    crate::device::held::destroy_unadopted_stream(side.stream);
                }
                if !self.cublas.is_null() {
                    give_blas(self.ordinal, self.cublas);
                }
                if !self.stream.is_null() {
                    destroy_stream(self.ordinal, self.stream);
                }
                crate::device::held::destroy_unadopted_stream(self.notify);
                crate::device::held::destroy_unadopted_stream(self.tap);
                crate::device::held::destroy_unadopted_stream(self.swap);
            }
        }
    }
}

/// `work` on the host once what `stream` has before it is done.
/// Holds `stream` until the 32-bit word at device address `word` (mapped
/// host memory a host thread writes) is at least `value`, compared as the
/// driver does, wrapping: the stream waits on the device, no host function
/// and no driver thread blocked for it.
pub fn wait_value(stream: *mut c_void, word: u64, value: u32) -> Result<()> {
    #[cfg(feature = "device")]
    {
        use crate::device::dr;
        #[cfg(feature = "cuda")]
        let geq = dr::CUstreamWaitValue_flags::CU_STREAM_WAIT_VALUE_GEQ as core::ffi::c_uint;
        #[cfg(feature = "rocm")]
        let geq = dr::CU_STREAM_WAIT_VALUE_GEQ;
        // SAFETY: `word` is a live device-visible address of mapped host
        // memory the caller holds while the stream may read it.
        let code = unsafe { dr::cuStreamWaitValue32_v2(stream.cast(), word, value, geq) };
        if code != dr::CUresult::CUDA_SUCCESS {
            return Err(Fault::Device {
                call: "cuStreamWaitValue32_v2",
                code: code as i32,
            });
        }
        Ok(())
    }
    #[cfg(not(feature = "device"))]
    {
        let _ = (stream, word, value);
        Err(Fault::Runtimeless)
    }
}

/// Writes `value` to the 32-bit word at device address `word` (mapped host
/// memory a host thread reads) once what `stream` has before it is done,
/// its writes to host memory seen first.
pub fn write_value(stream: *mut c_void, word: u64, value: u32) -> Result<()> {
    #[cfg(feature = "device")]
    {
        use crate::device::dr;
        #[cfg(feature = "cuda")]
        let flags =
            dr::CUstreamWriteValue_flags::CU_STREAM_WRITE_VALUE_DEFAULT as core::ffi::c_uint;
        #[cfg(feature = "rocm")]
        let flags = 0;
        // SAFETY: `word` is a live device-visible address of mapped host
        // memory the caller holds while the stream may write it.
        let code = unsafe { dr::cuStreamWriteValue32_v2(stream.cast(), word, value, flags) };
        if code != dr::CUresult::CUDA_SUCCESS {
            return Err(Fault::Device {
                call: "cuStreamWriteValue32_v2",
                code: code as i32,
            });
        }
        Ok(())
    }
    #[cfg(not(feature = "device"))]
    {
        let _ = (stream, word, value);
        Err(Fault::Runtimeless)
    }
}

pub fn host_fn_on(stream: *mut c_void, work: Box<dyn FnOnce() + Send + 'static>) -> Result<()> {
    #[cfg(feature = "device")]
    {
        use crate::device::rt;

        #[cfg(windows)]
        host_runner::start();
        let ordinal = current()?;
        if let Some(lost) = crate::device::health::lost(ordinal, "cudaLaunchHostFunc") {
            return Err(lost);
        }
        let owed = crate::device::silence::owe(ordinal);
        let work: Box<dyn FnOnce() + Send + 'static> = Box::new(move || {
            owed.landed();
            drop(owed);
            work();
        });
        let carried: *mut Box<dyn FnOnce() + Send + 'static> = Box::into_raw(Box::new(work));
        posted().push((ordinal, carried as usize));
        // SAFETY: carried is a live leaked allocation, reclaimed exactly
        // once — here on the failure path, or by whoever claims it from
        // `POSTED` (the trampoline, or `run_stranded`).
        let code = unsafe {
            rt::cudaLaunchHostFunc(stream.cast(), Some(host_fn_trampoline), carried.cast())
        };
        if code != rt::cudaError::cudaSuccess {
            if claim(carried as usize) {
                // SAFETY: the launch failed and the claim is ours, so
                // nothing else will ever see this pointer.
                drop(unsafe { Box::from_raw(carried) });
            }
            return Err(Fault::Device {
                call: "cudaLaunchHostFunc",
                code: code as i32,
            });
        }
        Ok(())
    }
    #[cfg(not(feature = "device"))]
    {
        let _ = (stream, work);
        Err(Fault::Runtimeless)
    }
}

#[cfg(feature = "device")]
extern "C" fn host_fn_trampoline(user: *mut c_void) {
    if user.is_null() {
        return;
    }
    #[cfg(windows)]
    host_runner::run(user);
    #[cfg(not(windows))]
    run_carried(user);
}

/// Host functions posted and not run yet, with the device each was posted
/// on. A queue that faults (a sticky device fault) may never run what it
/// holds: HIP drops it, where CUDA still runs it. A step's settle is one
/// such function, so a step in flight at the fault would never report, and
/// the scheduler would wait on it past the drain grace. The device's watch
/// runs them itself ([`run_stranded`]); whoever takes an entry from here
/// runs it, once.
#[cfg(feature = "device")]
#[allow(
    clippy::disallowed_methods,
    reason = "each update of the list is one push or swap_remove, never left half-made"
)]
fn posted() -> std::sync::MutexGuard<'static, Vec<(i32, usize)>> {
    static POSTED: std::sync::Mutex<Vec<(i32, usize)>> = std::sync::Mutex::new(Vec::new());
    POSTED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Takes `user` from the posted list: true when this caller runs it.
#[cfg(feature = "device")]
fn claim(user: usize) -> bool {
    let mut posted = posted();
    match posted.iter().position(|&(_, at)| at == user) {
        Some(at) => {
            posted.swap_remove(at);
            true
        }
        None => false,
    }
}

/// Runs every host function posted on device `ordinal` that its queue has
/// not run: the device faulted, and its queue will run none of them.
#[cfg(feature = "device")]
pub fn run_stranded(ordinal: i32) {
    let stranded: Vec<usize> = {
        let mut posted = posted();
        let mut taken = Vec::new();
        posted.retain(|&(device, at)| {
            if device == ordinal {
                taken.push(at);
                false
            } else {
                true
            }
        });
        taken
    };
    for user in stranded {
        // SAFETY: taken from the posted list, so no trampoline runs it.
        let work = unsafe { Box::from_raw(user as *mut Box<dyn FnOnce() + Send + 'static>) };
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(work));
    }
}

/// Reclaims and runs a closure [`host_fn_on`] leaked, unless the device's
/// watch already ran it ([`run_stranded`]).
#[cfg(feature = "device")]
fn run_carried(user: *mut c_void) {
    if !claim(user as usize) {
        return;
    }
    // SAFETY: user is the pointer host_fn leaked, and the claim above makes
    // this its one run.
    let work = unsafe { Box::from_raw(user.cast::<Box<dyn FnOnce() + Send + 'static>>()) };
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(work));
}

/// On Windows the driver calls host functions on a thread of its own, and
/// the global allocator (mimalloc) faults allocating or freeing there: a
/// 2-process PP fire's settle read null+8 inside the allocator on that
/// thread. So the driver thread only hands the closure to a Rust-owned
/// thread and waits for it to finish (keeping the host function's place in
/// stream order); every allocation and free happens on the Rust thread. The
/// handoff itself allocates nothing: one slot under a mutex.
#[cfg(all(feature = "device", windows))]
mod host_runner {
    use std::sync::{Condvar, Mutex, OnceLock};

    use super::c_void;

    #[derive(Default)]
    struct Slot {
        /// The leaked closure pointer, as an address.
        work: Option<usize>,
        /// Bumped as each handed closure finishes.
        finished: u64,
        handed: u64,
    }

    struct Runner {
        slot: Mutex<Slot>,
        wake: Condvar,
    }

    fn runner() -> &'static Runner {
        static RUNNER: OnceLock<&'static Runner> = OnceLock::new();
        RUNNER.get_or_init(|| {
            let runner: &'static Runner = Box::leak(Box::new(Runner {
                slot: Mutex::new(Slot::default()),
                wake: Condvar::new(),
            }));
            std::thread::Builder::new()
                .name("pie-cuda-host-fn".to_string())
                .spawn(move || {
                    loop {
                        let user = {
                            let mut slot = runner.slot.lock().expect("host-fn runner poisoned");
                            loop {
                                if let Some(user) = slot.work.take() {
                                    break user;
                                }
                                slot = runner.wake.wait(slot).expect("host-fn runner poisoned");
                            }
                        };
                        super::run_carried(user as *mut c_void);
                        let mut slot = runner.slot.lock().expect("host-fn runner poisoned");
                        slot.finished += 1;
                        runner.wake.notify_all();
                    }
                })
                .expect("spawn the CUDA host-function thread");
            runner
        })
    }

    /// Starts the runner from a Rust thread, before any host function is
    /// posted, so the driver's thread never spawns it (spawning allocates).
    pub(super) fn start() {
        runner();
    }

    /// Runs the closure on the runner and returns once it has finished.
    pub(super) fn run(user: *mut c_void) {
        let runner = runner();
        let mut slot = runner.slot.lock().expect("host-fn runner poisoned");
        while slot.work.is_some() || slot.finished != slot.handed {
            slot = runner.wake.wait(slot).expect("host-fn runner poisoned");
        }
        slot.work = Some(user as usize);
        slot.handed += 1;
        let mine = slot.handed;
        runner.wake.notify_all();
        while slot.finished < mine {
            slot = runner.wake.wait(slot).expect("host-fn runner poisoned");
        }
    }
}

impl std::fmt::Debug for Context {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Context")
            .field("ordinal", &self.ordinal)
            .field("device", &self.device)
            .finish_non_exhaustive()
    }
}

#[cfg_attr(not(feature = "device"), allow(dead_code))]
fn capability(ordinal: i32) -> (i32, i32) {
    #[cfg(feature = "device")]
    {
        use crate::device::rt;

        let attribute = |which: rt::cudaDeviceAttr| -> i32 {
            let mut value = 0i32;
            // SAFETY: value is a live out-parameter; ordinal was just
            // accepted by cudaSetDevice above.
            let status = unsafe { rt::cudaDeviceGetAttribute(&raw mut value, which, ordinal) };
            if status == rt::cudaError::cudaSuccess {
                value
            } else {
                0
            }
        };
        (
            attribute(rt::cudaDeviceAttr::cudaDevAttrComputeCapabilityMajor),
            attribute(rt::cudaDeviceAttr::cudaDevAttrComputeCapabilityMinor),
        )
    }
    #[cfg(not(feature = "device"))]
    {
        let _ = ordinal;
        (0, 0)
    }
}

pub fn current() -> Result<i32> {
    #[cfg(feature = "device")]
    {
        let mut ordinal = 0i32;
        // SAFETY: ordinal is a live out-parameter.
        unsafe {
            check(
                "cudaGetDevice",
                crate::device::rt::cudaGetDevice(&raw mut ordinal),
            )?;
        }
        Ok(ordinal)
    }
    #[cfg(not(feature = "device"))]
    {
        Err(Fault::Runtimeless)
    }
}

pub fn bind_thread(ordinal: i32) -> Result<()> {
    #[cfg(feature = "device")]
    {
        // SAFETY: an ordinal the runtime itself answered with.
        unsafe { check("cudaSetDevice", crate::device::rt::cudaSetDevice(ordinal))? };
        // The kernels' own per-thread binding here, not at a kernel's first
        // resolution mid-fire, where its `cudaFree` waits on the device.
        #[cfg(all(feature = "cuda", not(feature = "rocm")))]
        crate::kernels_cuda::jit::bind_context().map_err(crate::error::kernel)?;
        Ok(())
    }
    #[cfg(not(feature = "device"))]
    {
        let _ = ordinal;
        Err(Fault::Runtimeless)
    }
}

/// Waits until what `stream` holds now has landed.
pub fn sync(stream: *mut c_void) -> Result<()> {
    crate::device::silence::stream(stream)
}

/// Destroys a context's compute stream, out of the reach of the memory held
/// behind it first.
///
/// # Safety
///
/// `stream` is a live stream nothing launches on again.
#[cfg(feature = "device")]
unsafe fn destroy_stream(ordinal: i32, stream: *mut c_void) {
    crate::device::held::retire_stream(ordinal, stream, || {
        // SAFETY: as the caller promises.
        let _ = unsafe { crate::device::rt::cudaStreamDestroy(stream.cast()) };
    });
}

/// cuBLAS handles dropped contexts gave back, by device, for the next bind
/// or side stream to take. `cublasDestroy` synchronizes the whole device,
/// and a stream another thread is capturing into is invalidated by it
/// (`cudaErrorStreamCaptureInvalidated`): a shell dropped while another
/// model's load captures its graphs broke that capture. A handle is set to
/// its new stream when taken, and the math mode is laid on each use
/// (`Ctx::cublas`), so a kept one serves as a fresh one would; the process
/// holds at most as many as it ever had live at once.
#[cfg(feature = "device")]
static BLAS: std::sync::Mutex<Vec<(i32, usize)>> = std::sync::Mutex::new(Vec::new());

/// A cuBLAS handle of `ordinal` on `stream`: a kept one, else a fresh one.
///
/// # Safety
///
/// This thread is bound to `ordinal`, and `stream` is a live stream of it.
#[cfg(feature = "device")]
unsafe fn blas_on(ordinal: i32, stream: *mut c_void) -> Result<*mut c_void> {
    use crate::device::blas;

    let kept = {
        let mut kept = BLAS.lock().expect("blas lock poisoned");
        kept.iter()
            .position(|&(device, _)| device == ordinal)
            .map(|at| kept.swap_remove(at).1)
    };
    let handle: blas::cublasHandle_t = match kept {
        Some(handle) => handle as blas::cublasHandle_t,
        None => {
            let mut handle: blas::cublasHandle_t = core::ptr::null_mut();
            // SAFETY: `handle` is a live local the call fills.
            let status = unsafe { blas::cublasCreate_v2(&raw mut handle) };
            if status != blas::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                return Err(Fault::Device {
                    call: "cublasCreate_v2",
                    code: status as i32,
                });
            }
            handle
        }
    };
    // SAFETY: the handle is live and no one else's; `stream` is the caller's.
    let status = unsafe { blas::cublasSetStream_v2(handle, stream.cast()) };
    if status != blas::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
        give_blas(ordinal, handle.cast());
        return Err(Fault::Device {
            call: "cublasSetStream_v2",
            code: status as i32,
        });
    }
    Ok(handle.cast())
}

/// Keeps `handle`, of `ordinal`, for the next [`blas_on`] rather than
/// destroying it. Its stream may be destroyed after: a kept handle launches
/// nothing until it is taken and set to another.
#[cfg(feature = "device")]
fn give_blas(ordinal: i32, handle: *mut c_void) {
    BLAS.lock()
        .expect("blas lock poisoned")
        .push((ordinal, handle as usize));
}

/// `make`'s `bytes` of page-locked memory, asked again where the driver
/// refuses it and the host has plenty ([`engine::reclaim::with_room`]).
#[cfg(feature = "device")]
pub(crate) fn pinned<T>(bytes: usize, make: impl FnMut() -> Result<T>) -> Result<T> {
    let refused = crate::device::rt::cudaError::cudaErrorMemoryAllocation as i32;
    let short = |fault: &Fault| matches!(fault, Fault::Device { code, .. } if *code == refused);
    engine::reclaim::with_room("page-locked memory", bytes as u64, short, make).map_err(
        |(fault, host)| match (fault, host) {
            (Fault::Device { call, .. }, Some(host)) => Fault::Unpinned {
                call,
                need: bytes as u64,
                host,
            },
            (fault, _) => fault,
        },
    )
}

#[cfg(feature = "device")]
pub(crate) fn check(call: &'static str, status: crate::device::rt::cudaError) -> Result<()> {
    if status == crate::device::rt::cudaError::cudaSuccess {
        Ok(())
    } else {
        Err(Fault::Device {
            call,
            code: status as i32,
        })
    }
}
