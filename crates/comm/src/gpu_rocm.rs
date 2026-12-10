//! ROCm / HIP GPU-to-GPU transport layer (`RcclTransport` + `HipIpcTransport`)
//! loaded dynamically via `libloading` (`librccl.so.1`, `libamdhip64.so`,
//! `libhiprtc.so`), requiring zero compile-time ROCm SDK installation.

#![allow(unsafe_code)]

use core::ffi::{c_char, c_int, c_uint, c_void};
use std::ffi::CString;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use libloading::Library;
use poem_ir::Dtype;

use super::{DevicePtr, StreamHandle};
use crate::bridge::parse_transport_addr;
use crate::host::{FaultWatcherCloser, HostClient};
use crate::{
    CollectiveBackend, CommAuth, CommChannelConfig, CommError, CommHandshake, CommResult,
    CommTransportKind, ReduceOp,
};

pub(super) const MAX_IPC_RANKS: usize = 8;
pub(super) const STAGE_BYTES: usize = 16 * 1024 * 1024;
const OVERLAY_BYTES: usize = 64 * 1024;
const OFF_OVERLAY: u64 = STAGE_BYTES as u64;
const OFF_READY: u64 = OFF_OVERLAY + OVERLAY_BYTES as u64;
const OFF_DONE: u64 = OFF_READY + (MAX_IPC_RANKS as u64) * 4;
const OFF_OV_READY: u64 = OFF_DONE + (MAX_IPC_RANKS as u64) * 4;
const OFF_OV_DONE: u64 = OFF_OV_READY + (MAX_IPC_RANKS as u64) * 4;
const SLAB_BYTES: usize = (OFF_OV_DONE as usize) + MAX_IPC_RANKS * 4;

const HIP_MEMCPY_D2D: c_int = 3;
const HIP_IPC_MEM_LAZY_ENABLE_PEER_ACCESS: c_uint = 1;
/// `hipHostMallocMapped`: pinned host memory the device reads through an alias.
const HIP_HOST_MALLOC_MAPPED: c_uint = 0x2;
const HIP_STREAM_WRITE_VALUE_DEFAULT: c_uint = 0;

// RCCL data types (ABI-compatible with NCCL 2.x / RCCL 2.x).
const NCCL_INT8: c_int = 0;
const NCCL_UINT8: c_int = 1;
const NCCL_INT32: c_int = 2;
const NCCL_UINT32: c_int = 3;
const NCCL_FLOAT16: c_int = 6;
const NCCL_FLOAT32: c_int = 7;
const NCCL_BFLOAT16: c_int = 9;

// RCCL reduce ops.
const NCCL_SUM: c_int = 0;
const NCCL_MAX: c_int = 2;
const NCCL_MIN: c_int = 3;

#[repr(C)]
#[derive(Clone, Copy)]
struct HipIpcMemHandle {
    reserved: [c_char; 64],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RcclUniqueId {
    internal: [c_char; 128],
}

fn load_so(candidates: &[&str]) -> CommResult<Library> {
    let mut searched = Vec::new();
    let rocm_root = std::env::var("ROCM_PATH").unwrap_or_else(|_| "/opt/rocm".into());
    for name in candidates {
        searched.push((*name).to_string());
        // SAFETY: dynamic lookup of standard ROCm shared libraries.
        if let Ok(lib) = unsafe { Library::new(*name) } {
            return Ok(lib);
        }
        let full = format!("{rocm_root}/lib/{name}");
        searched.push(full.clone());
        // SAFETY: dynamic lookup under `$ROCM_PATH/lib` or `/opt/rocm/lib`.
        if let Ok(lib) = unsafe { Library::new(&full) } {
            return Ok(lib);
        }
    }
    Err(CommError::Transport(format!(
        "failed to load ROCm library (tried {})",
        searched.join(", ")
    )))
}

unsafe fn sym<T: Copy>(lib: &Library, name: &[u8]) -> CommResult<T> {
    // SAFETY: caller matches the C symbol signature in ROCm headers.
    let s: libloading::Symbol<'_, T> = unsafe { lib.get(name) }.map_err(|e| {
        CommError::Transport(format!(
            "missing ROCm symbol {}: {e}",
            String::from_utf8_lossy(name).trim_end_matches('\0')
        ))
    })?;
    Ok(*s)
}

#[allow(non_snake_case)]
struct HipApi {
    _lib: Library,
    hipGetDevice: unsafe extern "C" fn(*mut c_int) -> c_int,
    hipSetDevice: unsafe extern "C" fn(c_int) -> c_int,
    hipMalloc: unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int,
    hipFree: unsafe extern "C" fn(*mut c_void) -> c_int,
    hipMemset: unsafe extern "C" fn(*mut c_void, c_int, usize) -> c_int,
    hipMemcpyAsync:
        unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int, *mut c_void) -> c_int,
    hipMemcpy2DAsync: unsafe extern "C" fn(
        *mut c_void,
        usize,
        *const c_void,
        usize,
        usize,
        usize,
        c_int,
        *mut c_void,
    ) -> c_int,
    hipIpcGetMemHandle: unsafe extern "C" fn(*mut HipIpcMemHandle, *mut c_void) -> c_int,
    hipIpcOpenMemHandle: unsafe extern "C" fn(*mut *mut c_void, HipIpcMemHandle, c_uint) -> c_int,
    hipIpcCloseMemHandle: unsafe extern "C" fn(*mut c_void) -> c_int,
    hipStreamWriteValue32: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, c_uint) -> c_int,
    hipHostMalloc: unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> c_int,
    hipHostGetDevicePointer: unsafe extern "C" fn(*mut *mut c_void, *mut c_void, c_uint) -> c_int,
    hipHostFree: unsafe extern "C" fn(*mut c_void) -> c_int,
    hipModuleLoadData: unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> c_int,
    hipModuleUnload: unsafe extern "C" fn(*mut c_void) -> c_int,
    hipModuleGetFunction:
        unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> c_int,
    hipModuleLaunchKernel: unsafe extern "C" fn(
        *mut c_void,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        *mut c_void,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> c_int,
}

// SAFETY: loaded dynamic function pointers are immutable process-wide.
unsafe impl Send for HipApi {}
// SAFETY: see above.
unsafe impl Sync for HipApi {}

fn hip() -> CommResult<&'static HipApi> {
    static HIP: OnceLock<std::result::Result<HipApi, String>> = OnceLock::new();
    HIP.get_or_init(|| {
        let lib = load_so(&["libamdhip64.so", "libamdhip64.so.6", "libamdhip64.so.5"])
            .map_err(|e| e.to_string())?;
        // SAFETY: symbols match HIP runtime C ABI (`hip/hip_runtime_api.h`).
        unsafe {
            Ok(HipApi {
                hipGetDevice: sym(&lib, b"hipGetDevice\0").map_err(|e| e.to_string())?,
                hipSetDevice: sym(&lib, b"hipSetDevice\0").map_err(|e| e.to_string())?,
                hipMalloc: sym(&lib, b"hipMalloc\0").map_err(|e| e.to_string())?,
                hipFree: sym(&lib, b"hipFree\0").map_err(|e| e.to_string())?,
                hipMemset: sym(&lib, b"hipMemset\0").map_err(|e| e.to_string())?,
                hipMemcpyAsync: sym(&lib, b"hipMemcpyAsync\0").map_err(|e| e.to_string())?,
                hipMemcpy2DAsync: sym(&lib, b"hipMemcpy2DAsync\0").map_err(|e| e.to_string())?,
                hipIpcGetMemHandle: sym(&lib, b"hipIpcGetMemHandle\0")
                    .map_err(|e| e.to_string())?,
                hipIpcOpenMemHandle: sym(&lib, b"hipIpcOpenMemHandle\0")
                    .map_err(|e| e.to_string())?,
                hipIpcCloseMemHandle: sym(&lib, b"hipIpcCloseMemHandle\0")
                    .map_err(|e| e.to_string())?,
                hipStreamWriteValue32: sym(&lib, b"hipStreamWriteValue32\0")
                    .map_err(|e| e.to_string())?,
                hipHostMalloc: sym(&lib, b"hipHostMalloc\0").map_err(|e| e.to_string())?,
                hipHostGetDevicePointer: sym(&lib, b"hipHostGetDevicePointer\0")
                    .map_err(|e| e.to_string())?,
                hipHostFree: sym(&lib, b"hipHostFree\0").map_err(|e| e.to_string())?,
                hipModuleLoadData: sym(&lib, b"hipModuleLoadData\0").map_err(|e| e.to_string())?,
                hipModuleUnload: sym(&lib, b"hipModuleUnload\0").map_err(|e| e.to_string())?,
                hipModuleGetFunction: sym(&lib, b"hipModuleGetFunction\0")
                    .map_err(|e| e.to_string())?,
                hipModuleLaunchKernel: sym(&lib, b"hipModuleLaunchKernel\0")
                    .map_err(|e| e.to_string())?,
                _lib: lib,
            })
        }
    })
    .as_ref()
    .map_err(|e| CommError::Transport(e.clone()))
}

#[allow(non_snake_case)]
struct HiprtcApi {
    _lib: Library,
    hiprtcCreateProgram: unsafe extern "C" fn(
        *mut *mut c_void,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> c_int,
    hiprtcCompileProgram: unsafe extern "C" fn(*mut c_void, c_int, *const *const c_char) -> c_int,
    hiprtcGetCodeSize: unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int,
    hiprtcGetCode: unsafe extern "C" fn(*mut c_void, *mut c_char) -> c_int,
    hiprtcDestroyProgram: unsafe extern "C" fn(*mut *mut c_void) -> c_int,
}

// SAFETY: loaded dynamic function pointers are immutable process-wide.
unsafe impl Send for HiprtcApi {}
// SAFETY: see above.
unsafe impl Sync for HiprtcApi {}

fn hiprtc() -> CommResult<&'static HiprtcApi> {
    static RTC: OnceLock<std::result::Result<HiprtcApi, String>> = OnceLock::new();
    RTC.get_or_init(|| {
        let lib = load_so(&["libhiprtc.so", "libhiprtc.so.6", "libhiprtc.so.5"])
            .map_err(|e| e.to_string())?;
        // SAFETY: symbols match HIPRTC C ABI (`hip/hiprtc.h`).
        unsafe {
            Ok(HiprtcApi {
                hiprtcCreateProgram: sym(&lib, b"hiprtcCreateProgram\0")
                    .map_err(|e| e.to_string())?,
                hiprtcCompileProgram: sym(&lib, b"hiprtcCompileProgram\0")
                    .map_err(|e| e.to_string())?,
                hiprtcGetCodeSize: sym(&lib, b"hiprtcGetCodeSize\0").map_err(|e| e.to_string())?,
                hiprtcGetCode: sym(&lib, b"hiprtcGetCode\0").map_err(|e| e.to_string())?,
                hiprtcDestroyProgram: sym(&lib, b"hiprtcDestroyProgram\0")
                    .map_err(|e| e.to_string())?,
                _lib: lib,
            })
        }
    })
    .as_ref()
    .map_err(|e| CommError::Transport(e.clone()))
}

#[allow(non_snake_case)]
struct RcclApi {
    _lib: Library,
    ncclGetUniqueId: unsafe extern "C" fn(*mut RcclUniqueId) -> c_int,
    ncclCommInitRank: unsafe extern "C" fn(*mut *mut c_void, c_int, RcclUniqueId, c_int) -> c_int,
    ncclCommDestroy: unsafe extern "C" fn(*mut c_void) -> c_int,
    ncclGroupStart: unsafe extern "C" fn() -> c_int,
    ncclGroupEnd: unsafe extern "C" fn() -> c_int,
    ncclAllReduce: unsafe extern "C" fn(
        *const c_void,
        *mut c_void,
        usize,
        c_int,
        c_int,
        *mut c_void,
        *mut c_void,
    ) -> c_int,
    ncclAllGather: unsafe extern "C" fn(
        *const c_void,
        *mut c_void,
        usize,
        c_int,
        *mut c_void,
        *mut c_void,
    ) -> c_int,
    ncclReduceScatter: unsafe extern "C" fn(
        *const c_void,
        *mut c_void,
        usize,
        c_int,
        c_int,
        *mut c_void,
        *mut c_void,
    ) -> c_int,
    ncclBroadcast: unsafe extern "C" fn(
        *const c_void,
        *mut c_void,
        usize,
        c_int,
        c_int,
        *mut c_void,
        *mut c_void,
    ) -> c_int,
    ncclSend:
        unsafe extern "C" fn(*const c_void, usize, c_int, c_int, *mut c_void, *mut c_void) -> c_int,
    ncclRecv:
        unsafe extern "C" fn(*mut c_void, usize, c_int, c_int, *mut c_void, *mut c_void) -> c_int,
}

// SAFETY: loaded dynamic function pointers are immutable process-wide.
unsafe impl Send for RcclApi {}
// SAFETY: see above.
unsafe impl Sync for RcclApi {}

fn rccl() -> CommResult<&'static RcclApi> {
    static RCCL: OnceLock<std::result::Result<RcclApi, String>> = OnceLock::new();
    RCCL.get_or_init(|| {
        let lib = load_so(&["librccl.so.1", "librccl.so"]).map_err(|e| e.to_string())?;
        // SAFETY: symbols match RCCL C ABI (`rccl/rccl.h`).
        unsafe {
            Ok(RcclApi {
                ncclGetUniqueId: sym(&lib, b"ncclGetUniqueId\0").map_err(|e| e.to_string())?,
                ncclCommInitRank: sym(&lib, b"ncclCommInitRank\0").map_err(|e| e.to_string())?,
                ncclCommDestroy: sym(&lib, b"ncclCommDestroy\0").map_err(|e| e.to_string())?,
                ncclGroupStart: sym(&lib, b"ncclGroupStart\0").map_err(|e| e.to_string())?,
                ncclGroupEnd: sym(&lib, b"ncclGroupEnd\0").map_err(|e| e.to_string())?,
                ncclAllReduce: sym(&lib, b"ncclAllReduce\0").map_err(|e| e.to_string())?,
                ncclAllGather: sym(&lib, b"ncclAllGather\0").map_err(|e| e.to_string())?,
                ncclReduceScatter: sym(&lib, b"ncclReduceScatter\0").map_err(|e| e.to_string())?,
                ncclBroadcast: sym(&lib, b"ncclBroadcast\0").map_err(|e| e.to_string())?,
                ncclSend: sym(&lib, b"ncclSend\0").map_err(|e| e.to_string())?,
                ncclRecv: sym(&lib, b"ncclRecv\0").map_err(|e| e.to_string())?,
                _lib: lib,
            })
        }
    })
    .as_ref()
    .map_err(|e| CommError::Transport(e.clone()))
}

fn hip_ok(call: &'static str, code: c_int) -> CommResult<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(CommError::Transport(format!(
            "{call} failed with hipError {code}"
        )))
    }
}

fn rccl_ok(call: &'static str, code: c_int) -> CommResult<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(CommError::Transport(format!(
            "{call} failed with rcclResult {code}"
        )))
    }
}

struct HipDeviceGuard(Option<i32>);

impl HipDeviceGuard {
    fn push(ordinal: i32) -> CommResult<Self> {
        let api = hip()?;
        let mut prev: c_int = -1;
        // SAFETY: querying and binding thread-local HIP device ordinal.
        let saved = unsafe { ((api.hipGetDevice)(&raw mut prev) == 0).then_some(prev) };
        // SAFETY: valid ordinal requested by caller.
        hip_ok("hipSetDevice", unsafe { (api.hipSetDevice)(ordinal) })?;
        Ok(Self(saved))
    }

    fn push_best_effort(ordinal: i32) -> Self {
        let Ok(api) = hip() else {
            return Self(None);
        };
        let mut prev: c_int = -1;
        // SAFETY: best-effort save/restore inside `Drop`.
        let saved = unsafe {
            let s = ((api.hipGetDevice)(&raw mut prev) == 0).then_some(prev);
            let _ = (api.hipSetDevice)(ordinal);
            s
        };
        Self(saved)
    }
}

impl Drop for HipDeviceGuard {
    fn drop(&mut self) {
        if let Some(prev) = self.0
            && let Ok(api) = hip()
        {
            // SAFETY: restoring previous thread-local HIP device.
            unsafe {
                let _ = (api.hipSetDevice)(prev);
            }
        }
    }
}

pub(super) fn rccl_group_start() -> CommResult<()> {
    let api = rccl()?;
    // SAFETY: standard RCCL group batching call.
    rccl_ok("ncclGroupStart", unsafe { (api.ncclGroupStart)() })
}

pub(super) fn rccl_group_end() -> CommResult<()> {
    let api = rccl()?;
    // SAFETY: pairs with `rccl_group_start`.
    rccl_ok("ncclGroupEnd", unsafe { (api.ncclGroupEnd)() })
}

pub(super) fn memcpy_d2d_async(
    dst: DevicePtr,
    src: DevicePtr,
    bytes: usize,
    stream: StreamHandle,
) -> CommResult<()> {
    if bytes == 0 {
        return Ok(());
    }
    let api = hip()?;
    // SAFETY: caller provides live HIP device addresses valid for `bytes` on `stream`.
    hip_ok("hipMemcpyAsync(D2D)", unsafe {
        (api.hipMemcpyAsync)(
            dst as usize as *mut c_void,
            src as usize as *const c_void,
            bytes,
            HIP_MEMCPY_D2D,
            stream as usize as *mut c_void,
        )
    })
}

fn memcpy_2d_d2d_async(
    dst: DevicePtr,
    dpitch: usize,
    src: DevicePtr,
    spitch: usize,
    width_bytes: usize,
    height: usize,
    stream: StreamHandle,
) -> CommResult<()> {
    if width_bytes == 0 || height == 0 {
        return Ok(());
    }
    let api = hip()?;
    // SAFETY: caller provides valid 2D HIP device spans and stream.
    hip_ok("hipMemcpy2DAsync(D2D)", unsafe {
        (api.hipMemcpy2DAsync)(
            dst as usize as *mut c_void,
            dpitch,
            src as usize as *const c_void,
            spitch,
            width_bytes,
            height,
            HIP_MEMCPY_D2D,
            stream as usize as *mut c_void,
        )
    })
}

fn stream_write_u32(stream: StreamHandle, addr: u64, val: u32) -> CommResult<()> {
    let api = hip()?;
    // SAFETY: `addr` points to a 4-byte aligned flag word in a live HIP IPC slab.
    hip_ok("hipStreamWriteValue32", unsafe {
        (api.hipStreamWriteValue32)(
            stream as usize as *mut c_void,
            addr as usize as *mut c_void,
            val,
            HIP_STREAM_WRITE_VALUE_DEFAULT,
        )
    })
}

fn connect_bootstrap(ch: &CommChannelConfig, auth_token: Option<&str>) -> CommResult<HostClient> {
    let peer = ch.peers.first().ok_or_else(|| {
        CommError::InvalidConfig(format!(
            "ROCm GPU channel {:?} has no bootstrap coordinator endpoint",
            ch.id
        ))
    })?;
    let addr = parse_transport_addr(CommTransportKind::Tcp, &peer.address)?;
    let mut hs = CommHandshake::new(ch.id, ch.local_rank, ch.world_size);
    if let CommAuth::SharedSecret { token_id } = &ch.auth {
        let secret = auth_token.ok_or_else(|| {
            CommError::Auth(format!(
                "ROCm GPU channel {:?} requires shared secret `{token_id}`",
                ch.id
            ))
        })?;
        hs.credential = Some(secret.to_string());
    }
    HostClient::connect(&addr, hs)
}

fn dtype_bytes(dtype: Dtype) -> CommResult<usize> {
    match dtype {
        Dtype::F32 | Dtype::I32 | Dtype::U32 => Ok(4),
        Dtype::Bf16 | Dtype::F16 | Dtype::I16 | Dtype::U16 => Ok(2),
        Dtype::U8 | Dtype::I8 | Dtype::E4m3 | Dtype::E5m2 | Dtype::E8m0 => Ok(1),
        other => Err(CommError::Unsupported(format!(
            "unsupported ROCm GPU collective dtype {other:?}"
        ))),
    }
}

pub(super) fn build_hip_reduce_source() -> &'static str {
    r#"
extern "C" {

static __device__ inline float bf16_to_f32(unsigned short bits) {
    unsigned int u = static_cast<unsigned int>(bits) << 16;
    return __uint_as_float(u);
}

static __device__ inline unsigned short f32_to_bf16_rn_nan(float x) {
    unsigned int u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<unsigned short>((u >> 16) | 0x0040u);
    }
    unsigned int rounding = 0x7fffu + ((u >> 16) & 1u);
    return static_cast<unsigned short>((u + rounding) >> 16);
}

static __device__ inline float f16_to_f32(unsigned short bits) {
    return __half2float(*reinterpret_cast<const __half*>(&bits));
}

static __device__ inline unsigned short f32_to_f16(float x) {
    __half h = __float2half_rn(x);
    return *reinterpret_cast<const unsigned short*>(&h);
}

// Single-thread wait-and-clear on this rank's IPC flag (`flag`, a peer
// writes it) AND a host-mapped pinned abort word (`abort`): the HIP form of
// CUDA's `pie_ipc_wait_flag`. A dead peer never writes the flag; the abort
// word, flipped by one CPU store (the fault watcher, or `GpuComm::abort`),
// ends the wait, so the stream drains and teardown does not hang on it.
__global__ void pie_ipc_wait_flag(unsigned int* flag, const unsigned int* abort) {
    for (;;) {
        if (__hip_atomic_load(flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0u) {
            __hip_atomic_store(flag, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            return;
        }
        if (__hip_atomic_load(abort, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0u) {
            return;
        }
        __builtin_amdgcn_s_sleep(2);
    }
}

__global__ void reduce_f32(
    float* __restrict__ out,
    const float* const* __restrict__ peers,
    unsigned int world,
    unsigned int n,
    unsigned int op)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float acc = peers[0][i];
    for (unsigned int r = 1; r < world; ++r) {
        float v = peers[r][i];
        if (op == 0u) acc += v;
        else if (op == 1u) acc = fmaxf(acc, v);
        else acc = fminf(acc, v);
    }
    out[i] = acc;
}

__global__ void reduce_bf16(
    unsigned short* __restrict__ out,
    const unsigned short* const* __restrict__ peers,
    unsigned int world,
    unsigned int n,
    unsigned int op)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float acc = bf16_to_f32(peers[0][i]);
    for (unsigned int r = 1; r < world; ++r) {
        float v = bf16_to_f32(peers[r][i]);
        if (op == 0u) acc += v;
        else if (op == 1u) acc = fmaxf(acc, v);
        else acc = fminf(acc, v);
    }
    out[i] = f32_to_bf16_rn_nan(acc);
}

__global__ void reduce_f16(
    unsigned short* __restrict__ out,
    const unsigned short* const* __restrict__ peers,
    unsigned int world,
    unsigned int n,
    unsigned int op)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float acc = f16_to_f32(peers[0][i]);
    for (unsigned int r = 1; r < world; ++r) {
        float v = f16_to_f32(peers[r][i]);
        if (op == 0u) acc += v;
        else if (op == 1u) acc = fmaxf(acc, v);
        else acc = fminf(acc, v);
    }
    out[i] = f32_to_f16(acc);
}

}
"#
}

fn compile_hip_reduce_code_object() -> CommResult<Vec<u8>> {
    let rtc = hiprtc()?;
    let src = CString::new(build_hip_reduce_source()).unwrap();
    let name = CString::new("pie_hip_ipc_reduce.hip").unwrap();
    let mut prog: *mut c_void = core::ptr::null_mut();
    // SAFETY: valid C strings and out-pointer.
    hip_ok("hiprtcCreateProgram", unsafe {
        (rtc.hiprtcCreateProgram)(
            &raw mut prog,
            src.as_ptr(),
            name.as_ptr(),
            0,
            core::ptr::null(),
            core::ptr::null(),
        )
    })?;
    // SAFETY: `prog` was created by `hiprtcCreateProgram` above.
    let compile_res = unsafe { (rtc.hiprtcCompileProgram)(prog, 0, core::ptr::null()) };
    if compile_res != 0 {
        // SAFETY: releasing failed HIPRTC program handle.
        unsafe {
            let _ = (rtc.hiprtcDestroyProgram)(&raw mut prog);
        }
        return Err(CommError::Transport(format!(
            "hiprtcCompileProgram failed ({compile_res})"
        )));
    }
    let mut size: usize = 0;
    let res = (|| -> CommResult<Vec<u8>> {
        // SAFETY: compiled `prog` handle.
        hip_ok("hiprtcGetCodeSize", unsafe {
            (rtc.hiprtcGetCodeSize)(prog, &raw mut size)
        })?;
        let mut code = vec![0u8; size];
        // SAFETY: buffer holds `size` bytes.
        hip_ok("hiprtcGetCode", unsafe {
            (rtc.hiprtcGetCode)(prog, code.as_mut_ptr().cast::<c_char>())
        })?;
        Ok(code)
    })();
    // SAFETY: always release HIPRTC program handle.
    unsafe {
        let _ = (rtc.hiprtcDestroyProgram)(&raw mut prog);
    }
    res
}

pub(super) struct HipIpcTransport {
    rank: u32,
    world: u32,
    device_ordinal: i32,
    local_ptr: *mut c_void,
    peer_ptrs_dev: *mut c_void,
    peer_ptrs: [u64; MAX_IPC_RANKS],
    module: *mut c_void,
    fn_reduce_f32: *mut c_void,
    fn_reduce_bf16: *mut c_void,
    fn_reduce_f16: *mut c_void,
    fn_wait_flag: *mut c_void,
    /// A 64-byte host-mapped pinned word the wait kernel polls beside its
    /// flag: one CPU store releases every wait, with no HIP call.
    abort_host_ptr: *mut c_void,
    abort_dev_ptr: u64,
    abort_state: Arc<IpcAbortState>,
    watch_closer: Option<FaultWatcherCloser>,
    watch_thread: Option<std::thread::JoinHandle<()>>,
}

/// Whether a HipIpc channel was aborted (a peer's fault, or this rank's
/// shard faulting out of a step), and why.
struct IpcAbortState {
    aborted: AtomicBool,
    stopped: AtomicBool,
    reason: Mutex<Option<String>>,
}

impl IpcAbortState {
    fn new() -> Self {
        Self {
            aborted: AtomicBool::new(false),
            stopped: AtomicBool::new(false),
            reason: Mutex::new(None),
        }
    }

    fn reason(&self) -> Option<String> {
        if !self.aborted.load(Ordering::Acquire) {
            return None;
        }
        Some(
            self.reason
                .lock()
                .ok()
                .and_then(|g| g.clone())
                .unwrap_or_else(|| "HIP IPC peer aborted".into()),
        )
    }

    /// Records `reason` (the first one stands) and flips the pinned word
    /// at `word`, releasing every wait kernel polling it.
    fn raise(&self, reason: &str, word: usize) {
        if let Ok(mut g) = self.reason.lock()
            && g.is_none()
        {
            *g = Some(reason.to_string());
        }
        self.aborted.store(true, Ordering::Release);
        if word != 0 {
            // SAFETY: `word` is the transport's 4-byte aligned host-mapped
            // pinned word, live until the transport drops.
            unsafe { (*(word as *const AtomicU32)).store(1, Ordering::Release) };
        }
    }
}

// SAFETY: HIP pointers and compiled module/function handles are immutable after `open`.
unsafe impl Send for HipIpcTransport {}
// SAFETY: see above.
unsafe impl Sync for HipIpcTransport {}

impl Drop for HipIpcTransport {
    fn drop(&mut self) {
        // Release any wait still queued on a stream before the teardown.
        self.abort_state.stopped.store(true, Ordering::Release);
        if !self.abort_host_ptr.is_null() {
            // SAFETY: the transport's live host-mapped pinned word.
            unsafe { (*self.abort_host_ptr.cast::<AtomicU32>()).store(1, Ordering::Release) };
        }
        if let Some(closer) = self.watch_closer.take() {
            closer.close();
        }
        if let Some(handle) = self.watch_thread.take() {
            let _ = handle.join();
        }
        let _dev = HipDeviceGuard::push_best_effort(self.device_ordinal);
        let Ok(api) = hip() else {
            return;
        };
        // SAFETY: best-effort cleanup of resources owned by this transport.
        unsafe {
            for (r, &ptr) in self.peer_ptrs.iter().take(self.world as usize).enumerate() {
                if r as u32 != self.rank && ptr != 0 {
                    let _ = (api.hipIpcCloseMemHandle)(ptr as usize as *mut c_void);
                }
            }
            if !self.peer_ptrs_dev.is_null() {
                let _ = (api.hipFree)(self.peer_ptrs_dev);
            }
            if !self.local_ptr.is_null() {
                let _ = (api.hipFree)(self.local_ptr);
            }
            if !self.module.is_null() {
                let _ = (api.hipModuleUnload)(self.module);
            }
            if !self.abort_host_ptr.is_null() {
                let _ = (api.hipHostFree)(self.abort_host_ptr);
            }
        }
    }
}

impl HipIpcTransport {
    pub(super) fn open(
        ch: &CommChannelConfig,
        auth_token: Option<&str>,
        device_ordinal: i32,
    ) -> CommResult<Self> {
        let (world, rank) = (ch.world_size, ch.local_rank);
        if world == 0 || (world as usize) > MAX_IPC_RANKS || rank >= world {
            return Err(CommError::InvalidConfig(format!(
                "HipIpcTransport invalid rank {rank} / world {world} (max {MAX_IPC_RANKS})"
            )));
        }
        let api = hip()?;
        let _dev = HipDeviceGuard::push(device_ordinal)?;

        let mut local_ptr: *mut c_void = core::ptr::null_mut();
        // SAFETY: allocating zeroed HIP IPC slab.
        hip_ok("hipMalloc(ipc_slab)", unsafe {
            (api.hipMalloc)(&raw mut local_ptr, SLAB_BYTES)
        })?;
        // SAFETY: `local_ptr` was just allocated for `SLAB_BYTES`.
        hip_ok("hipMemset(ipc_slab)", unsafe {
            (api.hipMemset)(local_ptr, 0, SLAB_BYTES)
        })?;

        let mut my_handle = HipIpcMemHandle { reserved: [0; 64] };
        let handle_bytes: [u8; 64] = if world > 1 {
            // SAFETY: exporting IPC handle for `local_ptr`.
            hip_ok("hipIpcGetMemHandle", unsafe {
                (api.hipIpcGetMemHandle)(&raw mut my_handle, local_ptr)
            })?;
            my_handle.reserved.map(|b| b as u8)
        } else {
            [0u8; 64]
        };

        let mut peer_ptrs = [0u64; MAX_IPC_RANKS];
        peer_ptrs[rank as usize] = local_ptr as usize as u64;
        let mut watch = None;
        if world > 1 {
            let client = connect_bootstrap(ch, auth_token)?;
            let mut gathered = vec![0u8; 64 * world as usize];
            client.all_gather_bytes(ch.id, &handle_bytes, &mut gathered)?;
            for (r, slot) in peer_ptrs.iter_mut().enumerate().take(world as usize) {
                if r as u32 == rank {
                    continue;
                }
                let mut h = HipIpcMemHandle { reserved: [0; 64] };
                for (dst, &src) in h.reserved.iter_mut().zip(&gathered[r * 64..(r + 1) * 64]) {
                    *dst = src as c_char;
                }
                let mut opened: *mut c_void = core::ptr::null_mut();
                // SAFETY: importing peer IPC memory handle.
                hip_ok("hipIpcOpenMemHandle", unsafe {
                    (api.hipIpcOpenMemHandle)(
                        &raw mut opened,
                        h,
                        HIP_IPC_MEM_LAZY_ENABLE_PEER_ACCESS,
                    )
                })?;
                *slot = opened as usize as u64;
            }
            client.barrier(ch.id)?;
            watch = Some(client.into_fault_watcher()?);
        }

        // The pinned abort word the wait kernel polls (`pie_ipc_wait_flag`).
        let mut abort_host_ptr: *mut c_void = core::ptr::null_mut();
        // SAFETY: a 64-byte host-mapped pinned allocation, zeroed before use.
        hip_ok("hipHostMalloc(ipc_abort)", unsafe {
            (api.hipHostMalloc)(&raw mut abort_host_ptr, 64, HIP_HOST_MALLOC_MAPPED)
        })?;
        // SAFETY: `abort_host_ptr` holds 64 bytes.
        unsafe { core::ptr::write_bytes(abort_host_ptr.cast::<u8>(), 0, 64) };
        let mut abort_dev: *mut c_void = core::ptr::null_mut();
        // SAFETY: the device alias of the mapped allocation just made.
        hip_ok("hipHostGetDevicePointer(ipc_abort)", unsafe {
            (api.hipHostGetDevicePointer)(&raw mut abort_dev, abort_host_ptr, 0)
        })?;
        let abort_state = Arc::new(IpcAbortState::new());
        // A peer's fault (its connection to the coordinator ends, or the
        // coordinator aborts) flips the word with one CPU store.
        let (watch_closer, watch_thread) = match watch {
            Some((reader, closer)) => {
                let state = Arc::clone(&abort_state);
                let word = abort_host_ptr as usize;
                let handle = std::thread::Builder::new()
                    .name(format!("pie-hipc-watch-r{rank}"))
                    .spawn(move || {
                        let reason = reader.wait_for_fault();
                        if state.stopped.load(Ordering::Acquire) {
                            return;
                        }
                        state.raise(&reason, word);
                    })
                    .map_err(|e| CommError::Transport(format!("spawn pie-hipc-watch: {e}")))?;
                (Some(closer), Some(handle))
            }
            None => (None, None),
        };

        // Upload peer pointer table to device memory for `reduce_*` kernels.
        let mut peer_ptrs_dev: *mut c_void = core::ptr::null_mut();
        let table_bytes = (world as usize) * core::mem::size_of::<u64>();
        // SAFETY: small device array of `world` u64 pointers.
        hip_ok("hipMalloc(peer_ptrs)", unsafe {
            (api.hipMalloc)(&raw mut peer_ptrs_dev, table_bytes)
        })?;
        // SAFETY: synchronous H2D on default stream before any fire.
        hip_ok("hipMemcpyAsync(peer_ptrs)", unsafe {
            (api.hipMemcpyAsync)(
                peer_ptrs_dev,
                peer_ptrs.as_ptr().cast::<c_void>(),
                table_bytes,
                1, // hipMemcpyHostToDevice
                core::ptr::null_mut(),
            )
        })?;

        let code = compile_hip_reduce_code_object()?;
        let mut module: *mut c_void = core::ptr::null_mut();
        // SAFETY: loading HIPRTC-compiled code object.
        hip_ok("hipModuleLoadData", unsafe {
            (api.hipModuleLoadData)(&raw mut module, code.as_ptr().cast::<c_void>())
        })?;
        let get_fn = |name: &str| -> CommResult<*mut c_void> {
            let cn = CString::new(name).unwrap();
            let mut f: *mut c_void = core::ptr::null_mut();
            // SAFETY: resolving exported kernel symbol in `module`.
            hip_ok("hipModuleGetFunction", unsafe {
                (api.hipModuleGetFunction)(&raw mut f, module, cn.as_ptr())
            })?;
            Ok(f)
        };
        let fn_reduce_f32 = get_fn("reduce_f32")?;
        let fn_reduce_bf16 = get_fn("reduce_bf16")?;
        let fn_reduce_f16 = get_fn("reduce_f16")?;
        let fn_wait_flag = get_fn("pie_ipc_wait_flag")?;

        Ok(Self {
            rank,
            world,
            device_ordinal,
            local_ptr,
            peer_ptrs_dev,
            peer_ptrs,
            module,
            fn_reduce_f32,
            fn_reduce_bf16,
            fn_reduce_f16,
            fn_wait_flag,
            abort_host_ptr,
            abort_dev_ptr: abort_dev as usize as u64,
            abort_state,
            watch_closer,
            watch_thread,
        })
    }

    /// Fails this channel on this rank: every wait queued or to come on it
    /// is released (one CPU store to the pinned word), and every operation
    /// after refuses with `reason`.
    pub(super) fn abort(&self, reason: &str) {
        self.abort_state.raise(reason, self.abort_host_ptr as usize);
    }

    /// Why this channel was aborted, if it was.
    pub(super) fn abort_reason(&self) -> Option<String> {
        self.abort_state.reason()
    }

    fn check_aborted(&self) -> CommResult<()> {
        match self.abort_reason() {
            Some(reason) => Err(CommError::Transport(format!(
                "HIP IPC channel aborted: {reason}"
            ))),
            None => Ok(()),
        }
    }

    /// Waits on `stream` until this rank's flag at `flag` is set, then
    /// clears it; released early by the abort word.
    fn wait_and_clear(&self, flag: u64, stream: StreamHandle) -> CommResult<()> {
        let api = hip()?;
        let mut flag_a = flag;
        let mut abort_a = self.abort_dev_ptr;
        let mut params: [*mut c_void; 2] = [(&raw mut flag_a).cast(), (&raw mut abort_a).cast()];
        // SAFETY: both parameters match `pie_ipc_wait_flag(unsigned*, const unsigned*)`
        // and live through the launch.
        hip_ok("hipModuleLaunchKernel(pie_ipc_wait_flag)", unsafe {
            (api.hipModuleLaunchKernel)(
                self.fn_wait_flag,
                1,
                1,
                1,
                1,
                1,
                1,
                0,
                stream as usize as *mut c_void,
                params.as_mut_ptr(),
                core::ptr::null_mut(),
            )
        })
    }

    fn flag_addr(&self, owner: u32, base_off: u64, peer: u32) -> u64 {
        self.peer_ptrs[owner as usize] + base_off + u64::from(peer) * 4
    }

    fn signal_all_ready(&self, stream: StreamHandle) -> CommResult<()> {
        for p in 0..self.world {
            if p != self.rank {
                stream_write_u32(stream, self.flag_addr(p, OFF_READY, self.rank), 1)?;
            }
        }
        for p in 0..self.world {
            if p != self.rank {
                let flag = self.flag_addr(self.rank, OFF_READY, p);
                self.wait_and_clear(flag, stream)?;
            }
        }
        Ok(())
    }

    fn signal_all_done(&self, stream: StreamHandle) -> CommResult<()> {
        for p in 0..self.world {
            if p != self.rank {
                stream_write_u32(stream, self.flag_addr(p, OFF_DONE, self.rank), 1)?;
            }
        }
        for p in 0..self.world {
            if p != self.rank {
                let flag = self.flag_addr(self.rank, OFF_DONE, p);
                self.wait_and_clear(flag, stream)?;
            }
        }
        Ok(())
    }

    fn launch_reduce(
        &self,
        op: ReduceOp,
        dtype: Dtype,
        out: DevicePtr,
        n: u32,
        stream: StreamHandle,
    ) -> CommResult<()> {
        let api = hip()?;
        let func = match dtype {
            Dtype::F32 => self.fn_reduce_f32,
            Dtype::Bf16 => self.fn_reduce_bf16,
            Dtype::F16 => self.fn_reduce_f16,
            other => {
                return Err(CommError::Unsupported(format!(
                    "HipIpc reduce unsupported dtype {other:?}"
                )));
            }
        };
        let op_code: u32 = match op {
            ReduceOp::Sum => 0,
            ReduceOp::Max => 1,
            ReduceOp::Min => 2,
        };
        let mut out_arg = out;
        let mut peers_arg = self.peer_ptrs_dev as usize as u64;
        let mut world_arg = self.world;
        let mut n_arg = n;
        let mut op_arg = op_code;
        let mut params: [*mut c_void; 5] = [
            (&raw mut out_arg).cast(),
            (&raw mut peers_arg).cast(),
            (&raw mut world_arg).cast(),
            (&raw mut n_arg).cast(),
            (&raw mut op_arg).cast(),
        ];
        let block = 256u32;
        let grid = n.div_ceil(block).max(1);
        // SAFETY: valid HIP kernel launch with matching 5-argument ABI.
        hip_ok("hipModuleLaunchKernel(reduce)", unsafe {
            (api.hipModuleLaunchKernel)(
                func,
                grid,
                1,
                1,
                block,
                1,
                1,
                0,
                stream as usize as *mut c_void,
                params.as_mut_ptr(),
                core::ptr::null_mut(),
            )
        })
    }

    pub(super) fn all_reduce(
        &self,
        op: ReduceOp,
        dtype: Dtype,
        ptr: DevicePtr,
        elements: usize,
        stream: StreamHandle,
    ) -> CommResult<()> {
        self.check_aborted()?;
        if self.world <= 1 || elements == 0 {
            return Ok(());
        }
        let elem_bytes = dtype_bytes(dtype)?;
        let chunk_elems = (STAGE_BYTES / elem_bytes).max(1);
        let mut off = 0usize;
        while off < elements {
            let n = (elements - off).min(chunk_elems);
            let nbytes = n * elem_bytes;
            let cur = ptr + (off * elem_bytes) as u64;
            memcpy_d2d_async(self.peer_ptrs[self.rank as usize], cur, nbytes, stream)?;
            self.signal_all_ready(stream)?;
            self.launch_reduce(op, dtype, cur, u32::try_from(n).unwrap_or(u32::MAX), stream)?;
            self.signal_all_done(stream)?;
            off += n;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn all_gather(
        &self,
        dtype: Dtype,
        send_ptr: DevicePtr,
        recv_ptr: DevicePtr,
        send_elements: usize,
        rows: u32,
        width: u32,
        stream: StreamHandle,
    ) -> CommResult<()> {
        self.check_aborted()?;
        if send_elements == 0 {
            return Ok(());
        }
        let elem_bytes = dtype_bytes(dtype)?;
        let chunk_bytes = send_elements * elem_bytes;
        if self.world <= 1 {
            return memcpy_d2d_async(recv_ptr, send_ptr, chunk_bytes, stream);
        }
        let multi_row =
            rows > 1 && width > 0 && (rows as usize) * (width as usize) == send_elements;
        let row_bytes = (width as usize) * elem_bytes;
        let total_row_bytes = row_bytes * (self.world as usize);

        let mut off = 0usize;
        while off < chunk_bytes {
            let nbytes = (chunk_bytes - off).min(STAGE_BYTES);
            memcpy_d2d_async(
                self.peer_ptrs[self.rank as usize],
                send_ptr + off as u64,
                nbytes,
                stream,
            )?;
            self.signal_all_ready(stream)?;
            for r in 0..self.world {
                let src = self.peer_ptrs[r as usize];
                if multi_row && off == 0 && nbytes == chunk_bytes {
                    memcpy_2d_d2d_async(
                        recv_ptr + (r as usize * row_bytes) as u64,
                        total_row_bytes,
                        src,
                        row_bytes,
                        row_bytes,
                        rows as usize,
                        stream,
                    )?;
                } else {
                    memcpy_d2d_async(
                        recv_ptr + (r as usize * chunk_bytes + off) as u64,
                        src,
                        nbytes,
                        stream,
                    )?;
                }
            }
            self.signal_all_done(stream)?;
            off += nbytes;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn reduce_scatter(
        &self,
        op: ReduceOp,
        dtype: Dtype,
        send_ptr: DevicePtr,
        recv_ptr: DevicePtr,
        recv_elements: usize,
        stream: StreamHandle,
    ) -> CommResult<()> {
        self.check_aborted()?;
        if recv_elements == 0 {
            return Ok(());
        }
        let elem_bytes = dtype_bytes(dtype)?;
        let slice_bytes = recv_elements * elem_bytes;
        if self.world <= 1 {
            return memcpy_d2d_async(recv_ptr, send_ptr, slice_bytes, stream);
        }
        let chunk_elems = (STAGE_BYTES / elem_bytes).max(1);
        let my_slice_off = (self.rank as usize) * slice_bytes;
        let mut off = 0usize;
        while off < recv_elements {
            let n = (recv_elements - off).min(chunk_elems);
            let nbytes = n * elem_bytes;
            let elem_off = off * elem_bytes;
            // Each rank stages its contribution for every target slice in round-robin order.
            for target in 0..self.world {
                let src = send_ptr + ((target as usize) * slice_bytes + elem_off) as u64;
                memcpy_d2d_async(self.peer_ptrs[self.rank as usize], src, nbytes, stream)?;
                self.signal_all_ready(stream)?;
                if target == self.rank {
                    self.launch_reduce(
                        op,
                        dtype,
                        recv_ptr + elem_off as u64,
                        u32::try_from(n).unwrap_or(u32::MAX),
                        stream,
                    )?;
                }
                self.signal_all_done(stream)?;
            }
            let _ = my_slice_off;
            off += n;
        }
        Ok(())
    }

    pub(super) fn broadcast(
        &self,
        root: u32,
        ptr: DevicePtr,
        bytes: usize,
        stream: StreamHandle,
    ) -> CommResult<()> {
        self.check_aborted()?;
        if root >= self.world {
            return Err(CommError::RankOutOfRange {
                rank: root,
                world: self.world,
            });
        }
        if self.world <= 1 || bytes == 0 {
            return Ok(());
        }
        let mut off = 0usize;
        while off < bytes {
            let chunk = (bytes - off).min(OVERLAY_BYTES);
            if self.rank == root {
                memcpy_d2d_async(
                    self.peer_ptrs[root as usize] + OFF_OVERLAY,
                    ptr + off as u64,
                    chunk,
                    stream,
                )?;
                for p in 0..self.world {
                    if p != root {
                        stream_write_u32(stream, self.flag_addr(p, OFF_OV_READY, root), 1)?;
                    }
                }
                for p in 0..self.world {
                    if p != root {
                        let done = self.flag_addr(root, OFF_OV_DONE, p);
                        self.wait_and_clear(done, stream)?;
                    }
                }
            } else {
                let ready = self.flag_addr(self.rank, OFF_OV_READY, root);
                self.wait_and_clear(ready, stream)?;
                memcpy_d2d_async(
                    ptr + off as u64,
                    self.peer_ptrs[root as usize] + OFF_OVERLAY,
                    chunk,
                    stream,
                )?;
                stream_write_u32(stream, self.flag_addr(root, OFF_OV_DONE, self.rank), 1)?;
            }
            off += chunk;
        }
        Ok(())
    }

    /// Broadcasts `bytes` from `root` to all peers using the 16 MiB
    /// `STAGE_BYTES` slab (for 1-to-N `PpEdge` activation fan-out, zero host
    /// sync, HIP Graph capturable).
    pub(super) fn broadcast_stage(
        &self,
        root: u32,
        ptr: DevicePtr,
        bytes: usize,
        stream: StreamHandle,
    ) -> CommResult<()> {
        self.check_aborted()?;
        if root >= self.world {
            return Err(CommError::RankOutOfRange {
                rank: root,
                world: self.world,
            });
        }
        if self.world <= 1 || bytes == 0 {
            return Ok(());
        }
        let mut off = 0usize;
        while off < bytes {
            let chunk = (bytes - off).min(STAGE_BYTES);
            if self.rank == root {
                memcpy_d2d_async(
                    self.peer_ptrs[root as usize],
                    ptr + off as u64,
                    chunk,
                    stream,
                )?;
                for p in 0..self.world {
                    if p != root {
                        stream_write_u32(stream, self.flag_addr(p, OFF_READY, root), 1)?;
                    }
                }
                for p in 0..self.world {
                    if p != root {
                        let done = self.flag_addr(root, OFF_DONE, p);
                        self.wait_and_clear(done, stream)?;
                    }
                }
            } else {
                let ready = self.flag_addr(self.rank, OFF_READY, root);
                self.wait_and_clear(ready, stream)?;
                memcpy_d2d_async(
                    ptr + off as u64,
                    self.peer_ptrs[root as usize],
                    chunk,
                    stream,
                )?;
                stream_write_u32(stream, self.flag_addr(root, OFF_DONE, self.rank), 1)?;
            }
            off += chunk;
        }
        Ok(())
    }

    pub(super) fn send(
        &self,
        dst_rank: u32,
        _tag: u32,
        ptr: DevicePtr,
        bytes: usize,
        stream: StreamHandle,
    ) -> CommResult<()> {
        self.check_aborted()?;
        if dst_rank >= self.world {
            return Err(CommError::RankOutOfRange {
                rank: dst_rank,
                world: self.world,
            });
        }
        if bytes == 0 || dst_rank == self.rank {
            return Ok(());
        }
        let mut off = 0usize;
        while off < bytes {
            let chunk = (bytes - off).min(STAGE_BYTES);
            memcpy_d2d_async(
                self.peer_ptrs[self.rank as usize],
                ptr + off as u64,
                chunk,
                stream,
            )?;
            stream_write_u32(stream, self.flag_addr(dst_rank, OFF_READY, self.rank), 1)?;
            let done = self.flag_addr(self.rank, OFF_DONE, dst_rank);
            self.wait_and_clear(done, stream)?;
            off += chunk;
        }
        Ok(())
    }

    pub(super) fn recv(
        &self,
        src_rank: u32,
        _tag: u32,
        ptr: DevicePtr,
        bytes: usize,
        stream: StreamHandle,
    ) -> CommResult<()> {
        self.check_aborted()?;
        if src_rank >= self.world {
            return Err(CommError::RankOutOfRange {
                rank: src_rank,
                world: self.world,
            });
        }
        if bytes == 0 || src_rank == self.rank {
            return Ok(());
        }
        let mut off = 0usize;
        while off < bytes {
            let chunk = (bytes - off).min(STAGE_BYTES);
            let ready = self.flag_addr(self.rank, OFF_READY, src_rank);
            self.wait_and_clear(ready, stream)?;
            memcpy_d2d_async(
                ptr + off as u64,
                self.peer_ptrs[src_rank as usize],
                chunk,
                stream,
            )?;
            stream_write_u32(stream, self.flag_addr(src_rank, OFF_DONE, self.rank), 1)?;
            off += chunk;
        }
        Ok(())
    }
}

pub(super) fn rccl_dtype(dtype: Dtype) -> CommResult<c_int> {
    match dtype {
        Dtype::F32 => Ok(NCCL_FLOAT32),
        Dtype::Bf16 => Ok(NCCL_BFLOAT16),
        Dtype::F16 => Ok(NCCL_FLOAT16),
        Dtype::I32 => Ok(NCCL_INT32),
        Dtype::U32 => Ok(NCCL_UINT32),
        Dtype::U8 => Ok(NCCL_UINT8),
        Dtype::I8 => Ok(NCCL_INT8),
        other => Err(CommError::Unsupported(format!(
            "RcclTransport unsupported dtype {other:?}"
        ))),
    }
}

pub(super) fn rccl_red_op(op: ReduceOp) -> c_int {
    match op {
        ReduceOp::Sum => NCCL_SUM,
        ReduceOp::Max => NCCL_MAX,
        ReduceOp::Min => NCCL_MIN,
    }
}

pub(super) struct RcclTransport {
    world: u32,
    device_ordinal: i32,
    raw: *mut c_void,
    gather_stage: Mutex<Option<usize>>,
}

// SAFETY: RCCL communicator is driven serially on the shard's lane thread.
unsafe impl Send for RcclTransport {}
// SAFETY: `raw` is immutable after `open`; `gather_stage` is mutex-guarded.
unsafe impl Sync for RcclTransport {}

impl Drop for RcclTransport {
    fn drop(&mut self) {
        let _dev = HipDeviceGuard::push_best_effort(self.device_ordinal);
        // SAFETY: best-effort cleanup of RCCL comm and staging buffer.
        unsafe {
            if let Ok(mut g) = self.gather_stage.lock()
                && let Some(ptr) = g.take()
                && let Ok(api) = hip()
            {
                let _ = (api.hipFree)(ptr as *mut c_void);
            }
            if !self.raw.is_null()
                && let Ok(api) = rccl()
            {
                let _ = (api.ncclCommDestroy)(self.raw);
            }
        }
    }
}

impl RcclTransport {
    pub(super) fn open(
        ch: &CommChannelConfig,
        auth_token: Option<&str>,
        device_ordinal: i32,
    ) -> CommResult<Self> {
        let (world, rank) = (ch.world_size, ch.local_rank);
        if world == 0 || rank >= world {
            return Err(CommError::InvalidConfig(format!(
                "RcclTransport invalid rank {rank} / world {world}"
            )));
        }
        let api = rccl()?;
        let _dev = HipDeviceGuard::push(device_ordinal)?;
        let mut my_uid = [0u8; 128];
        if rank == 0 {
            let mut uid = RcclUniqueId { internal: [0; 128] };
            // SAFETY: live out-parameter.
            rccl_ok("ncclGetUniqueId", unsafe {
                (api.ncclGetUniqueId)(&raw mut uid)
            })?;
            my_uid = uid.internal.map(|b| b as u8);
        }
        let root_uid = if world == 1 {
            my_uid
        } else {
            let client = connect_bootstrap(ch, auth_token)?;
            let mut gathered = vec![0u8; 128 * world as usize];
            client.all_gather_bytes(ch.id, &my_uid, &mut gathered)?;
            let mut u = [0u8; 128];
            u.copy_from_slice(&gathered[..128]);
            u
        };
        let uid = RcclUniqueId {
            internal: root_uid.map(|b| b as c_char),
        };
        let mut raw: *mut c_void = core::ptr::null_mut();
        // SAFETY: valid `uid`, `world`, and `rank` on the bound HIP device.
        rccl_ok("ncclCommInitRank", unsafe {
            (api.ncclCommInitRank)(&raw mut raw, world as c_int, uid, rank as c_int)
        })?;
        Ok(Self {
            world,
            device_ordinal,
            raw,
            gather_stage: Mutex::new(None),
        })
    }

    fn ensure_gather_stage(&self, bytes: usize) -> CommResult<DevicePtr> {
        let mut guard = self.gather_stage.lock().unwrap();
        if let Some(ptr) = *guard
            && bytes <= STAGE_BYTES
        {
            return Ok(ptr as u64);
        }
        let api = hip()?;
        let _dev = HipDeviceGuard::push(self.device_ordinal)?;
        if let Some(old) = guard.take() {
            // SAFETY: freeing previous staging buffer before growing.
            unsafe {
                let _ = (api.hipFree)(old as *mut c_void);
            }
        }
        let alloc_bytes = bytes.max(STAGE_BYTES);
        let mut ptr: *mut c_void = core::ptr::null_mut();
        // SAFETY: allocating device staging buffer for multi-row AllGather transpose.
        hip_ok("hipMalloc(rccl_gather_stage)", unsafe {
            (api.hipMalloc)(&raw mut ptr, alloc_bytes)
        })?;
        *guard = Some(ptr as usize);
        Ok(ptr as usize as u64)
    }

    pub(super) fn all_reduce(
        &self,
        op: ReduceOp,
        dtype: Dtype,
        ptr: DevicePtr,
        elements: usize,
        stream: StreamHandle,
    ) -> CommResult<()> {
        if self.world <= 1 || elements == 0 {
            return Ok(());
        }
        let api = rccl()?;
        let dt = rccl_dtype(dtype)?;
        // SAFETY: valid in-place RCCL AllReduce on live HIP device pointer and stream.
        rccl_ok("ncclAllReduce", unsafe {
            (api.ncclAllReduce)(
                ptr as usize as *const c_void,
                ptr as usize as *mut c_void,
                elements,
                dt,
                rccl_red_op(op),
                self.raw,
                stream as usize as *mut c_void,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn all_gather(
        &self,
        dtype: Dtype,
        send_ptr: DevicePtr,
        recv_ptr: DevicePtr,
        send_elements: usize,
        rows: u32,
        width: u32,
        stream: StreamHandle,
    ) -> CommResult<()> {
        if send_elements == 0 {
            return Ok(());
        }
        let elem_bytes = dtype_bytes(dtype)?;
        if self.world <= 1 {
            return memcpy_d2d_async(recv_ptr, send_ptr, send_elements * elem_bytes, stream);
        }
        let api = rccl()?;
        let dt = rccl_dtype(dtype)?;
        let multi_row =
            rows > 1 && width > 0 && (rows as usize) * (width as usize) == send_elements;
        if !multi_row {
            // SAFETY: valid RCCL AllGather into contiguous `recv_ptr`.
            return rccl_ok("ncclAllGather", unsafe {
                (api.ncclAllGather)(
                    send_ptr as usize as *const c_void,
                    recv_ptr as usize as *mut c_void,
                    send_elements,
                    dt,
                    self.raw,
                    stream as usize as *mut c_void,
                )
            });
        }
        let chunk_bytes = send_elements * elem_bytes;
        let total_bytes = chunk_bytes * (self.world as usize);
        let stage = self.ensure_gather_stage(total_bytes)?;
        // SAFETY: valid RCCL AllGather into device staging buffer.
        rccl_ok("ncclAllGather", unsafe {
            (api.ncclAllGather)(
                send_ptr as usize as *const c_void,
                stage as usize as *mut c_void,
                send_elements,
                dt,
                self.raw,
                stream as usize as *mut c_void,
            )
        })?;
        let row_bytes = (width as usize) * elem_bytes;
        let total_row_bytes = row_bytes * (self.world as usize);
        for r in 0..self.world {
            memcpy_2d_d2d_async(
                recv_ptr + (r as usize * row_bytes) as u64,
                total_row_bytes,
                stage + (r as usize * chunk_bytes) as u64,
                row_bytes,
                row_bytes,
                rows as usize,
                stream,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn reduce_scatter(
        &self,
        op: ReduceOp,
        dtype: Dtype,
        send_ptr: DevicePtr,
        recv_ptr: DevicePtr,
        recv_elements: usize,
        stream: StreamHandle,
    ) -> CommResult<()> {
        if recv_elements == 0 {
            return Ok(());
        }
        if self.world <= 1 {
            return memcpy_d2d_async(
                recv_ptr,
                send_ptr,
                recv_elements * dtype_bytes(dtype)?,
                stream,
            );
        }
        let api = rccl()?;
        let dt = rccl_dtype(dtype)?;
        // SAFETY: valid RCCL ReduceScatter.
        rccl_ok("ncclReduceScatter", unsafe {
            (api.ncclReduceScatter)(
                send_ptr as usize as *const c_void,
                recv_ptr as usize as *mut c_void,
                recv_elements,
                dt,
                rccl_red_op(op),
                self.raw,
                stream as usize as *mut c_void,
            )
        })
    }

    pub(super) fn broadcast(
        &self,
        root: u32,
        ptr: DevicePtr,
        bytes: usize,
        stream: StreamHandle,
    ) -> CommResult<()> {
        if root >= self.world {
            return Err(CommError::RankOutOfRange {
                rank: root,
                world: self.world,
            });
        }
        if self.world <= 1 || bytes == 0 {
            return Ok(());
        }
        let api = rccl()?;
        // SAFETY: byte-wise RCCL Broadcast on `ptr`.
        rccl_ok("ncclBroadcast", unsafe {
            (api.ncclBroadcast)(
                ptr as usize as *const c_void,
                ptr as usize as *mut c_void,
                bytes,
                NCCL_UINT8,
                root as c_int,
                self.raw,
                stream as usize as *mut c_void,
            )
        })
    }

    pub(super) fn broadcast_stage(
        &self,
        root: u32,
        ptr: DevicePtr,
        bytes: usize,
        stream: StreamHandle,
    ) -> CommResult<()> {
        self.broadcast(root, ptr, bytes, stream)
    }

    pub(super) fn send(
        &self,
        dst_rank: u32,
        _tag: u32,
        ptr: DevicePtr,
        bytes: usize,
        stream: StreamHandle,
    ) -> CommResult<()> {
        if dst_rank >= self.world {
            return Err(CommError::RankOutOfRange {
                rank: dst_rank,
                world: self.world,
            });
        }
        if bytes == 0 {
            return Ok(());
        }
        let api = rccl()?;
        // SAFETY: byte-wise RCCL P2P Send.
        rccl_ok("ncclSend", unsafe {
            (api.ncclSend)(
                ptr as usize as *const c_void,
                bytes,
                NCCL_UINT8,
                dst_rank as c_int,
                self.raw,
                stream as usize as *mut c_void,
            )
        })
    }

    pub(super) fn recv(
        &self,
        src_rank: u32,
        _tag: u32,
        ptr: DevicePtr,
        bytes: usize,
        stream: StreamHandle,
    ) -> CommResult<()> {
        if src_rank >= self.world {
            return Err(CommError::RankOutOfRange {
                rank: src_rank,
                world: self.world,
            });
        }
        if bytes == 0 {
            return Ok(());
        }
        let api = rccl()?;
        // SAFETY: byte-wise RCCL P2P Recv.
        rccl_ok("ncclRecv", unsafe {
            (api.ncclRecv)(
                ptr as usize as *mut c_void,
                bytes,
                NCCL_UINT8,
                src_rank as c_int,
                self.raw,
                stream as usize as *mut c_void,
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rocm_hip_reduce_source_and_mappings_are_well_formed() {
        let src = build_hip_reduce_source();
        assert!(src.contains("reduce_f32"));
        assert!(src.contains("reduce_bf16"));
        assert!(src.contains("reduce_f16"));
        assert!(src.contains("f32_to_bf16_rn_nan"));
        assert_eq!(rccl_dtype(Dtype::F32).unwrap(), NCCL_FLOAT32);
        assert_eq!(rccl_dtype(Dtype::Bf16).unwrap(), NCCL_BFLOAT16);
        assert_eq!(rccl_dtype(Dtype::F16).unwrap(), NCCL_FLOAT16);
        assert_eq!(rccl_red_op(ReduceOp::Sum), NCCL_SUM);
        assert_eq!(rccl_red_op(ReduceOp::Max), NCCL_MAX);
        assert_eq!(rccl_red_op(ReduceOp::Min), NCCL_MIN);
        // Invalid rank/world fails cleanly before attempting dynamic library load.
        let bad = CommChannelConfig {
            id: poem_ir::CommId(1),
            kind: crate::CommGroupKind::Tp,
            transport: CommTransportKind::Rccl,
            world_size: 2,
            local_rank: 2,
            peers: Vec::new(),
            auth: CommAuth::None,
            topology: crate::CommTopology::Star,
            listen_addr: None,
        };
        assert!(matches!(
            RcclTransport::open(&bad, None, 0),
            Err(CommError::InvalidConfig(_))
        ));
        assert!(matches!(
            HipIpcTransport::open(&bad, None, 0),
            Err(CommError::InvalidConfig(_))
        ));
    }
}
