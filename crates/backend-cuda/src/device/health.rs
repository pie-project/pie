//! Device health: a sticky device fault is noticed and reported.
//!
//! A fault such as an illegal address (CUDA 700, HIP's `hipErrorIllegalAddress`)
//! kills the context. Every later call on it answers the same error, and
//! nothing that was enqueued completes, so the settle callbacks a step
//! completes through never fire. Without a check the server waits forever for
//! a step that will never settle. [`Watch`] keeps one OS thread asking the
//! context, through an event of its own, whether it is still alive. When the
//! answer is an error that does not clear, it reports the fault once through
//! its sink, which ends the process in the structured fatal exit instead of
//! a wedge.
//!
//! The query touches only the watch's own event: no engine stream, no
//! capture. The engine's graph captures are thread-local, and the one global
//! capture (the plugin capture check) runs at load, before the watch starts.

#![allow(unsafe_code)]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use crate::error::Fault;

/// Where the watch reports a sticky fault: once, with what the device said.
pub type FaultSink = Arc<dyn Fn(String) + Send + Sync>;

/// How often the watch asks.
pub const PERIOD: Duration = Duration::from_millis(500);

/// A running device-health watch. Dropping it stops and joins its thread, so
/// the context's own teardown (a shutdown, a reload) is never taken for a
/// fault.
pub struct Watch {
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Watch {
    /// Starts watching device `ordinal`, asking every `period`. `None` where
    /// no thread could be started or the device answers nothing to watch
    /// with; serving then goes on as it did without one.
    #[must_use]
    pub fn start(ordinal: i32, period: Duration, sink: FaultSink) -> Option<Self> {
        let stop = Arc::new(AtomicBool::new(false));
        let watching = Arc::clone(&stop);
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<bool>();
        let thread = std::thread::Builder::new()
            .name(format!("pie-device-health-{ordinal}"))
            .spawn(move || watch(ordinal, period, &watching, &sink, &ready_tx))
            .ok()?;
        if ready_rx.recv().unwrap_or(false) {
            Some(Self {
                stop,
                thread: Some(thread),
            })
        } else {
            let _ = thread.join();
            None
        }
    }
}

impl Drop for Watch {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(thread) = self.thread.take() {
            thread.thread().unpark();
            // (a device given up may hold it in the driver)
            if !super::silence::standing() {
                let _ = thread.join();
            }
        }
    }
}

/// The watch thread: binds the device, makes its event, then asks until told
/// to stop or until the device answers a fault twice.
#[cfg_attr(not(feature = "device"), allow(unused_variables))]
fn watch(
    ordinal: i32,
    period: Duration,
    stop: &AtomicBool,
    sink: &FaultSink,
    ready: &std::sync::mpsc::Sender<bool>,
) {
    #[cfg(feature = "device")]
    {
        use crate::device::rt;

        // SAFETY: an ordinal the runtime answered with; binding a fresh
        // thread to it touches no other thread's state.
        if unsafe { rt::cudaSetDevice(ordinal) } != rt::cudaError::cudaSuccess {
            let _ = ready.send(false);
            return;
        }
        let mut event: rt::cudaEvent_t = std::ptr::null_mut();
        // SAFETY: `event` is a local out-pointer; flag 2 is
        // `cudaEventDisableTiming`, the cheapest event there is.
        if unsafe { rt::cudaEventCreateWithFlags(&raw mut event, 2) } != rt::cudaError::cudaSuccess
        {
            let _ = ready.send(false);
            return;
        }
        let _ = ready.send(true);
        loop {
            std::thread::park_timeout(period);
            if stop.load(Ordering::Acquire) {
                // SAFETY: the event was made above and nothing else holds it.
                unsafe {
                    let _ = rt::cudaEventDestroy(event);
                }
                return;
            }
            let Some(code) = fault_of(event) else {
                continue;
            };
            // A transient answer is asked again before it is believed: a
            // sticky fault answers the same thing every time.
            std::thread::sleep(Duration::from_millis(50));
            if stop.load(Ordering::Acquire) {
                return;
            }
            if fault_of(event) == Some(code) {
                let reason = format!(
                    "device {ordinal} faulted: its context answers error {code} to every call \
                     (a sticky fault, such as an illegal-address write), so nothing in flight \
                     will settle"
                );
                tracing::error!(device = ordinal, code, "{reason}");
                mark_faulted(ordinal, code);
                // What the dead queue held runs here: each step in flight
                // reports itself lost (its settle sees the mark).
                crate::device::ctx::run_stranded(ordinal);
                sink(reason);
                // The context is dead: its event is not destroyed, as no
                // call on it can succeed.
                return;
            }
        }
    }
    #[cfg(not(feature = "device"))]
    {
        let _ = ready.send(false);
    }
}

/// The devices a watch found faulted, a bit an ordinal (below 64), and the
/// code each answered. After a sticky fault HIP leaves the events recorded
/// on a queue before it faulted answering not ready for good, where CUDA
/// answers the fault: a settle polling one would wait out the drain grace.
/// A query on a device marked here answers its fault instead, and a
/// teardown makes no device wait on it. One relaxed load while none is.
static FAULTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FAULT_CODES: [std::sync::atomic::AtomicI32; 64] =
    [const { std::sync::atomic::AtomicI32::new(0) }; 64];

/// Marks device `ordinal` faulted with `code` (what its context answered).
pub fn mark_faulted(ordinal: i32, code: i32) {
    engine::note_device_ended();
    if let Ok(at) = u32::try_from(ordinal)
        && at < 64
    {
        FAULT_CODES[at as usize].store(code, Ordering::Relaxed);
        FAULTED.fetch_or(1u64 << at, Ordering::Release);
    }
}

/// The code device `ordinal` faulted with, if a watch found it faulted.
#[must_use]
pub fn faulted(ordinal: i32) -> Option<i32> {
    let mask = FAULTED.load(Ordering::Acquire);
    if mask == 0 {
        return None;
    }
    let at = u32::try_from(ordinal).ok().filter(|&at| at < 64)?;
    (mask & (1u64 << at) != 0).then(|| FAULT_CODES[at as usize].load(Ordering::Relaxed))
}

/// The fault of a device no wait on will end: found faulted, answered as
/// `call`'s, or given up as silent ([`super::silence`]).
#[must_use]
pub fn lost(ordinal: i32, call: &'static str) -> Option<Fault> {
    (faulted(ordinal).map(|code| Fault::Device { call, code }))
        .or_else(|| super::silence::given_up(ordinal).map(Fault::GivenUp))
}

/// [`lost`] for the device this thread is bound to.
#[must_use]
pub fn bound_lost(call: &'static str) -> Option<Fault> {
    if FAULTED.load(Ordering::Acquire) == 0 && !super::silence::standing() {
        return None;
    }
    #[cfg(feature = "device")]
    {
        let mut device = 0i32;
        // SAFETY: a live local the call only writes.
        let asked = unsafe { crate::device::rt::cudaGetDevice(&raw mut device) };
        if asked != crate::device::rt::cudaError::cudaSuccess {
            return None;
        }
        lost(device, call)
    }
    #[cfg(not(feature = "device"))]
    {
        let _ = call;
        None
    }
}

/// The error the context answers a query of `event` with, if any.
/// `cudaErrorNotReady` is no fault: the event never recorded answers ready,
/// and a recorded one still running answers not ready.
#[cfg(feature = "device")]
fn fault_of(event: crate::device::rt::cudaEvent_t) -> Option<i32> {
    use crate::device::rt;
    // SAFETY: `event` is this thread's own, alive until it returns.
    let status = unsafe { rt::cudaEventQuery(event) };
    match status {
        rt::cudaError::cudaSuccess | rt::cudaError::cudaErrorNotReady => None,
        other => Some(other as i32),
    }
}

/// Faults device `ordinal`'s context on purpose: launches a kernel that
/// writes through an address nothing maps, which leaves the context with
/// the sticky illegal-address error (700) a real out-of-bounds write does.
///
/// A test seam only, compiled under the `fault-injection` feature (off by
/// default; the crate's own tests turn it on). A served binary has no such
/// path: no config, env var or protocol reaches it. The context it faults
/// cannot be used again by the process, so the tests that call it run it in
/// a child process.
#[cfg(all(feature = "fault-injection", feature = "cuda", not(feature = "rocm")))]
pub fn inject_illegal_address(ordinal: i32) -> Result<(), String> {
    use crate::device::{dr, rt};
    use std::ffi::CString;

    const SOURCE: &str = "extern \"C\" __global__ void pie_inject_fault(int *where) {\n    \
                          *where = 1;\n}\n";
    // SAFETY: an ordinal the caller holds a context on.
    let bound = unsafe { rt::cudaSetDevice(ordinal) };
    if bound != rt::cudaError::cudaSuccess {
        return Err(format!("cudaSetDevice({ordinal}) failed: {}", bound as i32));
    }
    let (mut major, mut minor) = (0i32, 0i32);
    // SAFETY: plain attribute reads for this ordinal into locals.
    unsafe {
        rt::cudaDeviceGetAttribute(
            &raw mut major,
            rt::cudaDeviceAttr::cudaDevAttrComputeCapabilityMajor,
            ordinal,
        );
        rt::cudaDeviceGetAttribute(
            &raw mut minor,
            rt::cudaDeviceAttr::cudaDevAttrComputeCapabilityMinor,
            ordinal,
        );
    }
    let arch = format!("sm_{major}{minor}");
    let unit = crate::jit::compile_nvrtc(
        "pie_inject_fault.cu",
        SOURCE,
        &arch,
        &[],
        &[],
        &["pie_inject_fault"],
    )?;
    let mut module: dr::CUmodule = std::ptr::null_mut();
    // SAFETY: `unit.cubin` is the CUBIN NVRTC just built for this device.
    let rc = unsafe { dr::cuModuleLoadData(&raw mut module, unit.cubin.as_ptr().cast()) };
    if rc != dr::CUresult::CUDA_SUCCESS {
        return Err(format!("cuModuleLoadData(inject) failed: {}", rc as i32));
    }
    let name = CString::new("pie_inject_fault").map_err(|e| e.to_string())?;
    let mut function: dr::CUfunction = std::ptr::null_mut();
    // SAFETY: `module` was loaded above; `name` is NUL-terminated.
    let rc = unsafe { dr::cuModuleGetFunction(&raw mut function, module, name.as_ptr()) };
    if rc != dr::CUresult::CUDA_SUCCESS {
        return Err(format!("cuModuleGetFunction(inject) failed: {}", rc as i32));
    }
    // An address in the first page, which no allocation is ever given.
    let mut target: u64 = 0x10;
    let mut params = [(&raw mut target).cast::<std::ffi::c_void>()];
    // SAFETY: a one-thread launch of the function above with its one pointer
    // argument; the write it makes faulting is the point.
    let rc = unsafe {
        dr::cuLaunchKernel(
            function,
            1,
            1,
            1,
            1,
            1,
            1,
            0,
            std::ptr::null_mut(),
            params.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    if rc != dr::CUresult::CUDA_SUCCESS {
        return Err(format!("cuLaunchKernel(inject) failed: {}", rc as i32));
    }
    Ok(())
}

/// [`inject_illegal_address`] on HIP: the same one-thread write through an
/// address nothing maps, compiled by hiprtc for the device's arch and
/// launched through the driver shim. A test seam only, as the CUDA one.
#[cfg(all(feature = "fault-injection", feature = "rocm"))]
pub fn inject_illegal_address(ordinal: i32) -> Result<(), String> {
    use crate::device::{dr, rt};
    use crate::kernels_cuda::jit::hiprtc;
    use std::ffi::CString;

    const SOURCE: &str = "extern \"C\" __global__ void pie_inject_fault(int *where) {\n    \
                          *where = 1;\n}\n";
    // SAFETY: an ordinal the caller holds a context on.
    let bound = unsafe { rt::cudaSetDevice(ordinal) };
    if bound != rt::cudaError::cudaSuccess {
        return Err(format!("hipSetDevice({ordinal}) failed: {bound:?}"));
    }
    let arch = crate::kernels_cuda::jit::cache::arch(ordinal).unwrap_or("gfx942");
    let wanted = ["pie_inject_fault".to_string()];
    let built = hiprtc::compile_text(&hiprtc::Job {
        name: "pie_inject_fault",
        source: SOURCE.to_string(),
        arch,
        headers: &[],
        wanted: &wanted,
    })
    .map_err(|e| format!("hiprtc(inject): {e}"))?;
    let mut module: dr::CUmodule = std::ptr::null_mut();
    // SAFETY: `built.code` is the code object hiprtc just built for this device.
    let rc = unsafe { dr::cuModuleLoadData(&raw mut module, built.code.as_ptr().cast()) };
    if rc != dr::CUresult::CUDA_SUCCESS {
        return Err(format!("hipModuleLoadData(inject) failed: {rc:?}"));
    }
    let lowered = built
        .lowered
        .first()
        .cloned()
        .unwrap_or_else(|| "pie_inject_fault".to_string());
    let name = CString::new(lowered).map_err(|e| e.to_string())?;
    let mut function: dr::CUfunction = std::ptr::null_mut();
    // SAFETY: `module` was loaded above; `name` is NUL-terminated.
    let rc = unsafe { dr::cuModuleGetFunction(&raw mut function, module, name.as_ptr()) };
    if rc != dr::CUresult::CUDA_SUCCESS {
        return Err(format!("hipModuleGetFunction(inject) failed: {rc:?}"));
    }
    // An address in the first page, which no allocation is ever given.
    let mut target: u64 = 0x10;
    let mut params = [(&raw mut target).cast::<std::ffi::c_void>()];
    // SAFETY: a one-thread launch of the function above with its one pointer
    // argument; the write it makes faulting is the point.
    let rc = unsafe {
        dr::cuLaunchKernel(
            function,
            1,
            1,
            1,
            1,
            1,
            1,
            0,
            std::ptr::null_mut(),
            params.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    if rc != dr::CUresult::CUDA_SUCCESS {
        return Err(format!("hipModuleLaunchKernel(inject) failed: {rc:?}"));
    }
    Ok(())
}

#[cfg(all(
    test,
    feature = "fault-injection",
    any(feature = "cuda", feature = "rocm")
))]
mod tests {
    use std::time::{Duration, Instant};

    const ROLE: &str = "PIE_TEST_HEALTH_CHILD";
    const SAID: &str = "health watch reported: ";

    /// A context faulted by an illegal-address write is reported by the
    /// watch, once, within a couple of its periods: no step settling is
    /// needed to notice it.
    #[test]
    fn a_sticky_fault_is_reported_by_the_watch() {
        if !crate::device::present() {
            eprintln!("skipping: no CUDA device on this machine");
            return;
        }
        let t0 = Instant::now();
        let out = std::process::Command::new(std::env::current_exe().expect("the test binary"))
            .args([
                "--exact",
                "device::health::tests::faulting_child",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(ROLE, "1")
            .output()
            .expect("the child runs");
        let took = t0.elapsed();
        let text = String::from_utf8_lossy(&out.stdout).into_owned()
            + &String::from_utf8_lossy(&out.stderr);
        let reports: Vec<&str> = text.lines().filter(|l| l.contains(SAID)).collect();
        assert_eq!(
            reports.len(),
            1,
            "one report, not {}:\n{text}",
            reports.len()
        );
        assert!(
            reports[0].contains("faulted"),
            "the fault is named: {}",
            reports[0]
        );
        assert!(out.status.success(), "the child ends on its own:\n{text}");
        assert!(took < Duration::from_secs(60), "the child took {took:?}");
    }

    /// The faulting process [`a_sticky_fault_is_reported_by_the_watch`]
    /// runs; inert unless it is that child.
    #[test]
    fn faulting_child() {
        if std::env::var_os("PIE_TEST_HEALTH_CHILD").is_none() {
            return;
        }
        let device = crate::device::Context::bind(0, None).expect("device 0 opens");
        let (tx, rx) = std::sync::mpsc::channel::<String>();
        let watch = super::Watch::start(
            device.ordinal(),
            Duration::from_millis(100),
            std::sync::Arc::new(move |why| {
                let _ = tx.send(why);
            }),
        )
        .expect("the watch starts");
        // Healthy, it reports nothing.
        assert!(
            rx.recv_timeout(Duration::from_millis(500)).is_err(),
            "a live device is no fault"
        );
        super::inject_illegal_address(device.ordinal()).expect("the faulting kernel launches");
        let why = rx
            .recv_timeout(Duration::from_secs(5))
            .expect("the watch reports the fault");
        println!("{SAID}{why}");
        assert!(
            rx.recv_timeout(Duration::from_millis(500)).is_err(),
            "it reports once"
        );
        drop(watch);
        // The dead context's teardown is not this test's: leave at once.
        std::process::exit(0);
    }
}
