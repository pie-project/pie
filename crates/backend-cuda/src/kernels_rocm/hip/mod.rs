//! The thin layer over HIP this crate launches through: hiprtc compiles a
//! unit to a code object, a [`Module`] loads it, and [`Module::launch`] fires
//! one of its kernels on a [`Stream`].
#![allow(unsafe_code)]

pub mod blas;
pub mod code_object;
pub mod kfd;
pub mod lt;
pub mod lt_grouped;
pub mod lt_kernel;
mod msgpack;
pub mod rt;
pub mod sys;

use core::ffi::{c_char, c_int, c_void};
use std::ffi::{CStr, CString};

use crate::kernels_cuda::error::Error;

/// Takes now, on the current device, what the HIP runtime and the libraries
/// this crate calls take of the device on their first use: the blit kernels
/// HIP loads at its first device memset (with their buffers, about 146 MiB
/// on gfx942) and the hipBLASLt handle (about 26 MiB). A load calls it
/// before its pools read the card, so what the process holds beside them
/// is held when they are sized, and no later first call takes device
/// memory the pools were promised.
pub fn open() -> Result<(), Error> {
    const OP: &str = "hip.open";
    let mut probe: *mut c_void = core::ptr::null_mut();
    // SAFETY: a live out-parameter.
    let code = unsafe { rt::hipMalloc(&raw mut probe, 4) };
    if code != sys::HIP_SUCCESS {
        return Err(hip_fault(OP, "hipMalloc", code));
    }
    // SAFETY: `probe` is the four device bytes just allocated, freed once
    // below after the memset has run.
    let memset = unsafe { rt::hipMemset(probe, 0, 4) };
    // SAFETY: as above.
    let freed = unsafe { rt::hipFree(probe) };
    if memset != sys::HIP_SUCCESS {
        return Err(hip_fault(OP, "hipMemset", memset));
    }
    if freed != sys::HIP_SUCCESS {
        return Err(hip_fault(OP, "hipFree", freed));
    }
    lt::open().map_err(|refused| Error::Backend {
        op: OP,
        detail: refused.to_string(),
    })?;
    // hipBLASLt's grouped kernels, which every routed MLP and live-row
    // product past a decode's rows runs: a box whose hipBLASLt is not the
    // release they are driven for is refused here, at the load.
    lt_grouped::library(dtype::Dtype::Bf16)
        .map(|_| ())
        .map_err(|why| Error::Backend {
            op: OP,
            detail: why,
        })
}

/// Makes each of `streams`' copy queue now ([`kfd::warm_copies`]): the
/// streams a load copies on while serving, so no first copy makes a queue,
/// and the device memory its save area holds, after the load.
pub fn warm_copies(streams: &[sys::Stream]) -> Result<(), Error> {
    const OP: &str = "hip.warm_copies";
    if sys::copy_queues() == sys::CopyQueues::Off {
        return Ok(());
    }
    let bytes = kfd::blit_threshold() + 1;
    let mut scratch: *mut c_void = core::ptr::null_mut();
    // SAFETY: a live out-parameter; freed below.
    let code = unsafe { rt::hipMalloc(&raw mut scratch, bytes) };
    if code != sys::HIP_SUCCESS {
        return Err(hip_fault(OP, "hipMalloc", code));
    }
    // SAFETY: `scratch` was just allocated with `bytes`, one past the blit
    // threshold, and nothing else holds it; the streams are the caller's
    // live ones.
    let warmed = unsafe { kfd::warm_copies(streams, scratch) };
    // SAFETY: allocated above, freed once, after every copy synchronized.
    unsafe { rt::hipFree(scratch) };
    warmed.map_err(|detail| Error::Backend { op: OP, detail })
}

fn hip_fault(op: &'static str, call: &'static str, code: sys::HipError) -> Error {
    let text = sys::api()
        .ok()
        // SAFETY: `hipGetErrorString` returns a static, NUL-terminated string.
        .map(|api| unsafe { CStr::from_ptr((api.hip.hipGetErrorString)(code)) })
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    Error::Backend {
        op,
        detail: format!("`{call}` answered {code} ({text})"),
    }
}

fn loaded(op: &'static str) -> Result<&'static sys::Api, Error> {
    sys::api().map_err(|detail| Error::Backend { op, detail })
}

macro_rules! check {
    ($op:expr, $call:ident ( $($arg:expr),* $(,)? )) => {{
        let api = loaded($op)?;
        // SAFETY: the caller of this macro upholds the HIP contract for
        // `$call`; every pointer it passes is live for the call.
        let code = unsafe { (api.hip.$call)($($arg),*) };
        if code != sys::HIP_SUCCESS {
            return Err(hip_fault($op, stringify!($call), code));
        }
    }};
}

/// The compute units of device `ordinal` that this process's queues run
/// on, as the engine stated them from the process's CU masks
/// ([`hold_queue_units`]); every count of the device's units here answers
/// these, never the device's whole.
fn queue_units() -> &'static std::sync::Mutex<std::collections::HashMap<u32, u32>> {
    static HELD: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<u32, u32>>> =
        std::sync::OnceLock::new();
    HELD.get_or_init(Default::default)
}

/// States that this process's queues on device `ordinal` run on `units` of
/// its compute units (a CU mask), before anything is shaped by the count:
/// [`multiprocessors`], the launchers' grids and occupancy math, read it
/// from then on.
pub fn hold_queue_units(ordinal: u32, units: u32) {
    queue_units()
        .lock()
        .expect("queue units lock poisoned")
        .insert(ordinal, units.max(1));
}

/// `units` of device `ordinal` as its queues hold them: the stated count
/// where one was stated, at most the device's.
pub(crate) fn held_units(ordinal: u32, units: u32) -> u32 {
    queue_units()
        .lock()
        .expect("queue units lock poisoned")
        .get(&ordinal)
        .map_or(units, |&held| held.min(units))
}

/// The compute units this process's queues on device `ordinal` run on
/// (the device's, less what a stated CU mask keeps them off:
/// [`hold_queue_units`]).
pub fn multiprocessors(ordinal: u32) -> Result<u32, Error> {
    Ok(held_units(ordinal, all_multiprocessors(ordinal)?))
}

/// Every compute unit device `ordinal` has, whatever this process's queues
/// are masked to: what a CU mask is read against.
pub fn all_multiprocessors(ordinal: u32) -> Result<u32, Error> {
    let mut value: c_int = 0;
    check!(
        "hip.multiprocessors",
        hipDeviceGetAttribute(
            &raw mut value,
            sys::ATTR_MULTIPROCESSOR_COUNT,
            ordinal as c_int
        )
    );
    Ok(value as u32)
}

/// A compiled code object plus the mangled names hiprtc lowered each
/// requested expression to.
pub struct Built {
    pub code: Vec<u8>,
    pub lowered: Vec<String>,
    pub log: String,
}

/// Why [`compile`] produced no code object.
#[derive(Clone, Debug)]
pub enum CompileError {
    /// The source does not compile: the same source always fails.
    Rejected(String),
    /// hiprtc itself failed (not loaded, out of memory, ...): a retry may not.
    Failed(String),
}

impl core::fmt::Display for CompileError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Rejected(why) | Self::Failed(why) => f.write_str(why),
        }
    }
}

impl From<CompileError> for Error {
    fn from(why: CompileError) -> Self {
        Error::Backend {
            op: "hiprtc.compile",
            detail: why.to_string(),
        }
    }
}

/// `HIPRTC_ERROR_COMPILATION`.
const RTC_COMPILATION: sys::HiprtcResult = 6;

fn rtc_fault(unit: &str, call: &'static str, code: sys::HiprtcResult, log: &str) -> CompileError {
    let text = sys::api()
        .ok()
        // SAFETY: `hiprtcGetErrorString` returns a static, NUL-terminated string.
        .map(|api| unsafe { CStr::from_ptr((api.rtc.hiprtcGetErrorString)(code)) })
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let why = format!("`{unit}`: `{call}` answered {code} ({text}){log}");
    if code == RTC_COMPILATION {
        CompileError::Rejected(why)
    } else {
        CompileError::Failed(why)
    }
}

/// Compiles `source` for `arch` (e.g. `gfx942`) and lowers each of `wanted`
/// (a kernel name or template instantiation) to the symbol to load it by;
/// `wanted` may be empty for `extern "C"` entries, loaded by their own name.
pub fn compile(
    unit: &str,
    source: &str,
    arch: &str,
    options: &[&str],
    wanted: &[&str],
) -> Result<Built, CompileError> {
    let api = sys::api().map_err(CompileError::Failed)?;
    let nul = |what: &str| CompileError::Rejected(format!("`{unit}`: {what} contains a NUL"));
    let c_source = CString::new(source).map_err(|_| nul("the source"))?;
    let c_name = CString::new(unit).map_err(|_| nul("the unit name"))?;
    let mut owned: Vec<CString> =
        vec![CString::new(format!("--offload-arch={arch}")).map_err(|_| nul("the arch"))?];
    for option in options {
        owned.push(CString::new(*option).map_err(|_| nul("an option"))?);
    }
    let option_ptrs: Vec<*const c_char> = owned.iter().map(|o| o.as_ptr()).collect();
    let c_wanted: Vec<CString> = wanted
        .iter()
        .map(|w| CString::new(*w).map_err(|_| nul("a wanted name")))
        .collect::<Result<_, _>>()?;

    let mut program: sys::Program = core::ptr::null_mut();
    // SAFETY: every pointer is a live NUL-terminated string; no headers.
    let code = unsafe {
        (api.rtc.hiprtcCreateProgram)(
            &raw mut program,
            c_source.as_ptr(),
            c_name.as_ptr(),
            0,
            core::ptr::null(),
            core::ptr::null(),
        )
    };
    if code != sys::HIPRTC_SUCCESS {
        return Err(rtc_fault(unit, "hiprtcCreateProgram", code, ""));
    }
    struct Owned(sys::Program, &'static sys::Api);
    impl Drop for Owned {
        fn drop(&mut self) {
            // SAFETY: the program came from `hiprtcCreateProgram` and is destroyed once.
            unsafe { (self.1.rtc.hiprtcDestroyProgram)(&raw mut self.0) };
        }
    }
    let program = Owned(program, api);

    for name in &c_wanted {
        // SAFETY: `program` is live and `name` is NUL-terminated.
        let code = unsafe { (api.rtc.hiprtcAddNameExpression)(program.0, name.as_ptr()) };
        if code != sys::HIPRTC_SUCCESS {
            return Err(rtc_fault(unit, "hiprtcAddNameExpression", code, ""));
        }
    }

    // SAFETY: `option_ptrs` points into `owned`, which outlives the call.
    let compiled = unsafe {
        (api.rtc.hiprtcCompileProgram)(program.0, option_ptrs.len() as c_int, option_ptrs.as_ptr())
    };
    let log = {
        let mut bytes = 0usize;
        // SAFETY: `program` is live and `bytes` a live out-parameter.
        let sized = unsafe { (api.rtc.hiprtcGetProgramLogSize)(program.0, &raw mut bytes) };
        let mut text = vec![0u8; bytes.max(1)];
        if sized == sys::HIPRTC_SUCCESS {
            // SAFETY: `text` holds at least the `bytes` the size query just
            // reported, which is all the log call writes.
            unsafe { (api.rtc.hiprtcGetProgramLog)(program.0, text.as_mut_ptr().cast()) };
        }
        String::from_utf8_lossy(&text)
            .trim_end_matches('\0')
            .trim()
            .to_owned()
    };
    if compiled != sys::HIPRTC_SUCCESS {
        return Err(rtc_fault(
            unit,
            "hiprtcCompileProgram",
            compiled,
            &format!(":\n{log}"),
        ));
    }

    let mut lowered = Vec::with_capacity(c_wanted.len());
    for name in &c_wanted {
        let mut out: *const c_char = core::ptr::null();
        // SAFETY: the lowered string is owned by `program`; it is copied out
        // before the program is destroyed.
        let code =
            unsafe { (api.rtc.hiprtcGetLoweredName)(program.0, name.as_ptr(), &raw mut out) };
        if code != sys::HIPRTC_SUCCESS || out.is_null() {
            return Err(rtc_fault(unit, "hiprtcGetLoweredName", code, ""));
        }
        lowered.push(
            // SAFETY: `out` is non-null and NUL-terminated, owned by `program`,
            // which outlives this copy.
            unsafe { CStr::from_ptr(out) }
                .to_string_lossy()
                .into_owned(),
        );
    }

    let mut size = 0usize;
    // SAFETY: `program` compiled; the buffer is sized by the first call.
    let code = unsafe { (api.rtc.hiprtcGetCodeSize)(program.0, &raw mut size) };
    if code != sys::HIPRTC_SUCCESS {
        return Err(rtc_fault(unit, "hiprtcGetCodeSize", code, ""));
    }
    let mut image = vec![0u8; size];
    // SAFETY: `image` holds the `size` bytes `hiprtcGetCodeSize` just reported
    // for this program.
    let code = unsafe { (api.rtc.hiprtcGetCode)(program.0, image.as_mut_ptr().cast()) };
    if code != sys::HIPRTC_SUCCESS {
        return Err(rtc_fault(unit, "hiprtcGetCode", code, ""));
    }
    Ok(Built {
        code: image,
        lowered,
        log,
    })
}

/// Enqueues `bytes` from the host's `src` to the device's `dst` on `stream`;
/// `Err` names the HIP code it answered.
///
/// # Safety
/// Both ranges must be live for `bytes` until the stream reaches the copy.
pub unsafe fn memcpy_async(
    dst: *mut c_void,
    src: *const c_void,
    bytes: usize,
    stream: sys::Stream,
) -> Result<(), sys::HipError> {
    // A size-only walk (`crate::kernels_cuda::sizing`) copies nothing to or from a
    // stand-in.
    if crate::kernels_cuda::sizing::active()
        && (crate::kernels_cuda::sizing::stands_in(dst.addr())
            || crate::kernels_cuda::sizing::stands_in(src.addr()))
    {
        return Ok(());
    }
    let api = sys::api().map_err(|_| -1)?;
    // SAFETY: the caller vouches for both ranges and the stream.
    let code =
        unsafe { (api.hip.hipMemcpyAsync)(dst, src, bytes, sys::MEMCPY_HOST_TO_DEVICE, stream) };
    if code == sys::HIP_SUCCESS {
        Ok(())
    } else {
        Err(code)
    }
}

/// The marketing name of device `ordinal` ("AMD Instinct MI300X"), from
/// `hipDeviceProp_tR0600.name`, its first field.
#[must_use]
pub fn device_name(ordinal: u32) -> Option<String> {
    let api = sys::api().ok()?;
    let mut prop = vec![0u8; sys::DEVICE_PROP_BYTES];
    // SAFETY: `prop` is a zeroed buffer the size of `hipDeviceProp_tR0600`.
    let code = unsafe {
        (api.hip.hipGetDevicePropertiesR0600)(prop.as_mut_ptr().cast(), ordinal as c_int)
    };
    if code != sys::HIP_SUCCESS {
        return None;
    }
    let name = CStr::from_bytes_until_nul(&prop[..256]).ok()?;
    Some(name.to_string_lossy().into_owned())
}
