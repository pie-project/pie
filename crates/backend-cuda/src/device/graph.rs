#![allow(unsafe_code)]
use core::ffi::c_void;
use std::cell::{Cell, RefCell};
#[cfg(feature = "device")]
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(feature = "device")]
static NEXT_CAPTURE_EPOCH: AtomicU64 = AtomicU64::new(1);

use crate::error::{Fault, Result};

/// One parameter slot inside a captured Layer-1 kernel node that can be
/// re-patched before `cudaGraphLaunch` via `cuGraphExecKernelNodeSetParams`.
#[derive(Debug, Clone)]
pub enum PatchParam {
    /// Static 4-byte scalar (`u32`, `i32`, `f32`).
    Fixed4([u8; 4]),
    /// Static 8-byte pointer/scalar (`u64`).
    Fixed8([u8; 8]),
    /// Host `live_rows: u32` patched per replay.
    LiveRows,
    /// Base device pointer shifted by `offset_rows * row_stride_bytes` per replay.
    OffsetPtr { base: u64, row_stride_bytes: u64 },
}

/// Recorded Layer-1 kernel node captured inside a [`Graph`] whose params/grid
/// depend on per-fire `live_rows` or `offset_rows`.
#[derive(Debug, Clone)]
pub struct PatchableKernelNode {
    /// Opaque `CUgraphNode` handle captured during `Graph::capture`.
    pub node: *mut c_void,
    /// Opaque `CUfunction` handle.
    pub func: *mut c_void,
    /// `(div, fixed)` per grid axis: when `div > 0`, `ceil_div(live_rows, div)`, else `fixed`.
    pub grid_live_div: [u32; 3],
    pub grid_fixed: [u32; 3],
    pub block: [u32; 3],
    pub shared_mem_bytes: u32,
    pub params: Vec<PatchParam>,
}

// SAFETY: `CUgraphNode` and `CUfunction` are driver handles managed exclusively
// under the owning `Shell` thread / context.
unsafe impl Send for PatchableKernelNode {}

thread_local! {
    static CAPTURE_PATCHES: RefCell<Option<Vec<PatchableKernelNode>>> = const { RefCell::new(None) };
    static ACTIVE_CAPTURE_EPOCH: Cell<u64> = const { Cell::new(0) };
}

/// Returns a unique non-zero monotonic epoch while executing inside
/// [`Graph::capture`], or `0` outside graph capture.
#[must_use]
pub fn active_capture_epoch() -> u64 {
    ACTIVE_CAPTURE_EPOCH.with(Cell::get)
}

/// Records a captured Layer-1 kernel node into the active `Graph::capture`, if any.
pub fn record_patchable_kernel_node(entry: PatchableKernelNode) {
    CAPTURE_PATCHES.with(|slot| {
        if let Some(list) = slot.borrow_mut().as_mut() {
            list.push(entry);
        }
    });
}

/// Returns the current capturing `CUgraph` and its node list on `stream`,
/// or `None` if `stream` is not capturing.
#[cfg(all(feature = "cuda", not(feature = "rocm")))]
pub fn capture_graph_nodes(
    stream: *mut c_void,
) -> Option<(
    crate::device::dr::CUgraph,
    Vec<crate::device::dr::CUgraphNode>,
)> {
    use crate::device::dr;
    let mut status = dr::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
    let mut id: u64 = 0;
    let mut graph: dr::CUgraph = core::ptr::null_mut();
    // SAFETY: local out-params; `stream` is live.
    let code = unsafe {
        dr::cuStreamGetCaptureInfo_v3(
            stream.cast(),
            &raw mut status,
            &raw mut id,
            &raw mut graph,
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
        )
    };
    if code != dr::CUresult::CUDA_SUCCESS
        || status != dr::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_ACTIVE
        || graph.is_null()
    {
        return None;
    }
    let mut count: usize = 0;
    // SAFETY: `graph` is the active capture graph; null node pointer queries node count.
    let c1 = unsafe { dr::cuGraphGetNodes(graph, core::ptr::null_mut(), &raw mut count) };
    if c1 != dr::CUresult::CUDA_SUCCESS {
        return None;
    }
    let mut nodes = vec![core::ptr::null_mut(); count];
    if count > 0 {
        // SAFETY: `nodes` has capacity `count` for `cuGraphGetNodes` to fill.
        let c2 = unsafe { dr::cuGraphGetNodes(graph, nodes.as_mut_ptr(), &raw mut count) };
        if c2 != dr::CUresult::CUDA_SUCCESS {
            return None;
        }
        nodes.truncate(count);
    }
    Some((graph, nodes))
}

#[derive(Debug)]
pub struct Graph {
    raw: *mut c_void,
    #[cfg_attr(not(feature = "device"), allow(dead_code))]
    patches: Vec<PatchableKernelNode>,
}

#[derive(Debug)]
pub struct GraphExec {
    raw: *mut c_void,
    /// Keeps the template `CUgraph` alive when `patches` is non-empty so
    /// every `CUgraphNode` handle remains valid for `cuGraphExecKernelNodeSetParams_v2`.
    #[cfg_attr(not(feature = "device"), allow(dead_code))]
    template_graph: *mut c_void,
    nodes: usize,
    patches: Vec<PatchableKernelNode>,
}

impl Graph {
    pub fn capture(stream: *mut c_void, body: impl FnOnce() -> Result<()>) -> Result<Graph> {
        #[cfg(feature = "device")]
        {
            use crate::device::rt;

            // What the stream held before is marked for the fences kept
            // memory waits on.
            crate::device::held::begin_capture(stream, || {
                // SAFETY: `stream` is the shell's, live for the whole call,
                // and this thread is the one that bound the device.
                unsafe {
                    crate::device::ctx::check(
                        "cudaStreamBeginCapture",
                        rt::cudaStreamBeginCapture(
                            stream.cast(),
                            rt::cudaStreamCaptureMode::cudaStreamCaptureModeThreadLocal,
                        ),
                    )
                }
            })?;

            let epoch = NEXT_CAPTURE_EPOCH.fetch_add(1, Ordering::Relaxed);
            let prev_epoch = ACTIVE_CAPTURE_EPOCH.with(|e| e.replace(epoch));
            let prev_patches = CAPTURE_PATCHES.with(|s| s.borrow_mut().replace(Vec::new()));
            let walked = body();
            ACTIVE_CAPTURE_EPOCH.with(|e| e.set(prev_epoch));
            let patches = CAPTURE_PATCHES
                .with(|s| std::mem::replace(&mut *s.borrow_mut(), prev_patches))
                .unwrap_or_default();

            let mut raw: rt::cudaGraph_t = core::ptr::null_mut();
            let ended = crate::device::held::end_capture(stream, || {
                // SAFETY: `raw` is a live local; the capture was begun above
                // and is ended here on every path.
                unsafe {
                    crate::device::ctx::check(
                        "cudaStreamEndCapture",
                        rt::cudaStreamEndCapture(stream.cast(), &raw mut raw),
                    )
                }
            });

            let graph = (!raw.is_null()).then(|| Graph {
                raw: raw.cast(),
                patches,
            });
            walked?;
            ended?;
            graph.ok_or(Fault::Device {
                call: "cudaStreamEndCapture",
                code: 0,
            })
        }
        #[cfg(not(feature = "device"))]
        {
            let _ = (stream, body);
            Err(Fault::Runtimeless)
        }
    }

    #[must_use]
    pub fn raw(&self) -> *mut c_void {
        self.raw
    }
}

/// Returns true if `stream` is currently recording a CUDA graph capture.
#[must_use]
pub fn is_capturing(stream: *mut c_void) -> bool {
    #[cfg(feature = "device")]
    {
        use crate::device::rt;
        let mut status = rt::cudaStreamCaptureStatus::cudaStreamCaptureStatusNone;
        // SAFETY: `status` is a live out-parameter; `stream` is live.
        let rc = unsafe { rt::cudaStreamIsCapturing(stream.cast(), &raw mut status) };
        rc == rt::cudaError::cudaSuccess
            && status == rt::cudaStreamCaptureStatus::cudaStreamCaptureStatusActive
    }
    #[cfg(not(feature = "device"))]
    {
        let _ = stream;
        false
    }
}

impl Graph {
    pub fn debug_dot(&self, path: &str) -> bool {
        #[cfg(feature = "device")]
        {
            use crate::device::rt;
            let Ok(c_path) = std::ffi::CString::new(path) else {
                return false;
            };
            let flags = 1 | 4 | 512;
            // SAFETY: `raw` is this graph's live handle; `c_path` outlives the call.
            let code =
                unsafe { rt::cudaGraphDebugDotPrint(self.raw.cast(), c_path.as_ptr(), flags) };
            code == rt::cudaError_t::cudaSuccess
        }
        #[cfg(not(feature = "device"))]
        {
            let _ = path;
            false
        }
    }

    #[must_use]
    pub fn nodes(&self) -> Option<usize> {
        #[cfg(feature = "device")]
        {
            use crate::device::dr;

            let mut count: usize = 0;
            // SAFETY: null node array + live count is the documented way to
            // ask for count alone; `raw` is this graph's handle
            // (`cudaGraph_t`/`CUgraph` are one pointer).
            let code = unsafe {
                dr::cuGraphGetNodes(self.raw.cast(), core::ptr::null_mut(), &raw mut count)
            };
            (code == dr::CUresult::CUDA_SUCCESS).then_some(count)
        }
        #[cfg(not(feature = "device"))]
        {
            None
        }
    }

    #[must_use]
    pub fn edges(&self) -> Option<usize> {
        #[cfg(feature = "device")]
        {
            use crate::device::dr;

            let mut count: usize = 0;
            // SAFETY: null endpoint/edge-data arrays + live count asks for
            // count alone, on this graph's own handle.
            let code = unsafe {
                dr::cuGraphGetEdges_v2(
                    self.raw.cast(),
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                    &raw mut count,
                )
            };
            (code == dr::CUresult::CUDA_SUCCESS).then_some(count)
        }
        #[cfg(not(feature = "device"))]
        {
            None
        }
    }

    #[cfg_attr(not(feature = "device"), allow(unused_mut))]
    pub fn instantiate(mut self, stream: *mut c_void) -> Result<GraphExec> {
        #[cfg(feature = "device")]
        {
            use crate::device::rt;

            let mut raw: rt::cudaGraphExec_t = core::ptr::null_mut();
            // SAFETY: `raw` is a live local; `self.raw` is this graph's
            // handle. Uses `cudaGraphInstantiateWithFlags`, not plain
            // `cudaGraphInstantiate`, since only the flagged form is spelled
            // the same way under both runtimes this crate builds against.
            unsafe {
                crate::device::ctx::check(
                    "cudaGraphInstantiateWithFlags",
                    rt::cudaGraphInstantiateWithFlags(&raw mut raw, self.raw.cast(), 0),
                )?;
            }
            let node_count = self.nodes().unwrap_or(0);
            let patches = std::mem::take(&mut self.patches);
            let template_graph = if patches.is_empty() {
                core::ptr::null_mut()
            } else {
                std::mem::replace(&mut self.raw, core::ptr::null_mut())
            };
            let exec = GraphExec {
                raw: raw.cast(),
                template_graph,
                nodes: node_count,
                patches,
            };
            // SAFETY: the exec was just created and the stream is the shell's.
            unsafe {
                crate::device::ctx::check(
                    "cudaGraphUpload",
                    rt::cudaGraphUpload(raw, stream.cast()),
                )?;
            }
            Ok(exec)
        }
        #[cfg(not(feature = "device"))]
        {
            let _ = stream;
            Err(Fault::Runtimeless)
        }
    }
}

impl GraphExec {
    pub fn launch(&self, stream: *mut c_void) -> Result<()> {
        #[cfg(feature = "device")]
        {
            // SAFETY: the exec is this handle's, alive until `Drop`, and the
            // stream is the shell's.
            unsafe {
                crate::device::ctx::check(
                    "cudaGraphLaunch",
                    crate::device::rt::cudaGraphLaunch(self.raw.cast(), stream.cast()),
                )
            }
        }
        #[cfg(not(feature = "device"))]
        {
            let _ = stream;
            Err(Fault::Runtimeless)
        }
    }

    #[must_use]
    pub fn patch_count(&self) -> usize {
        self.patches.len()
    }

    /// Patches every recorded Layer-1 kernel node in this [`GraphExec`] with
    /// fresh `(live_rows, offset_rows)` via `cuGraphExecKernelNodeSetParams`
    /// before launching the graph!
    pub fn patch_live(&self, live_rows: u32, offset_rows: u32) -> Result<()> {
        if self.patches.is_empty() {
            return Ok(());
        }
        #[cfg(all(feature = "cuda", not(feature = "rocm")))]
        {
            use crate::device::dr;
            for entry in &self.patches {
                let mut storage8: Vec<u64> = Vec::with_capacity(entry.params.len());
                for p in &entry.params {
                    let word = match *p {
                        PatchParam::Fixed4(b) => u64::from(u32::from_le_bytes(b)),
                        PatchParam::Fixed8(b) => u64::from_le_bytes(b),
                        PatchParam::LiveRows => u64::from(live_rows),
                        PatchParam::OffsetPtr {
                            base,
                            row_stride_bytes,
                        } => base.wrapping_add(u64::from(offset_rows) * row_stride_bytes),
                    };
                    storage8.push(word);
                }
                let mut ptrs: Vec<*mut c_void> = storage8
                    .iter_mut()
                    .map(|w| (w as *mut u64).cast::<c_void>())
                    .collect();
                let gx = if entry.grid_live_div[0] > 0 {
                    live_rows.max(1).div_ceil(entry.grid_live_div[0])
                } else {
                    entry.grid_fixed[0]
                };
                let gy = if entry.grid_live_div[1] > 0 {
                    live_rows.max(1).div_ceil(entry.grid_live_div[1])
                } else {
                    entry.grid_fixed[1]
                };
                let gz = if entry.grid_live_div[2] > 0 {
                    live_rows.max(1).div_ceil(entry.grid_live_div[2])
                } else {
                    entry.grid_fixed[2]
                };
                let params = dr::CUDA_KERNEL_NODE_PARAMS {
                    func: entry.func.cast(),
                    gridDimX: gx,
                    gridDimY: gy,
                    gridDimZ: gz,
                    blockDimX: entry.block[0],
                    blockDimY: entry.block[1],
                    blockDimZ: entry.block[2],
                    sharedMemBytes: entry.shared_mem_bytes,
                    kernelParams: ptrs.as_mut_ptr(),
                    extra: core::ptr::null_mut(),
                    kern: core::ptr::null_mut(),
                    ctx: core::ptr::null_mut(),
                };
                // SAFETY: `self.raw`, `entry.node`, and `entry.func` are live
                // handles owned by this `GraphExec` / `LoadedPacks`; `storage8`
                // and `ptrs` outlive the driver call.
                let code = unsafe {
                    dr::cuGraphExecKernelNodeSetParams_v2(
                        self.raw.cast(),
                        entry.node.cast(),
                        &raw const params,
                    )
                };
                if code != dr::CUresult::CUDA_SUCCESS {
                    return Err(Fault::Device {
                        call: "cuGraphExecKernelNodeSetParams",
                        code: code as i32,
                    });
                }
            }
            Ok(())
        }
        #[cfg(not(all(feature = "cuda", not(feature = "rocm"))))]
        {
            let _ = (live_rows, offset_rows);
            Ok(())
        }
    }

    #[must_use]
    pub fn nodes(&self) -> usize {
        self.nodes
    }

    #[must_use]
    pub fn raw(&self) -> *mut c_void {
        self.raw
    }
}

impl Drop for Graph {
    fn drop(&mut self) {
        #[cfg(feature = "device")]
        if !self.raw.is_null() {
            // SAFETY: handle came from this graph's own capture, destroyed
            // once; an exec instantiated from it does not borrow it.
            unsafe {
                let _ = crate::device::rt::cudaGraphDestroy(self.raw.cast());
            }
        }
    }
}

impl Drop for GraphExec {
    fn drop(&mut self) {
        #[cfg(feature = "device")]
        {
            if !self.raw.is_null() {
                // SAFETY: destroyed once, and the shell synchronizes its stream
                // before it drops a cache entry (`record.rs`'s eviction).
                unsafe {
                    let _ = crate::device::rt::cudaGraphExecDestroy(self.raw.cast());
                }
            }
            if !self.template_graph.is_null() {
                // SAFETY: template graph ownership was transferred from `Graph`
                // to keep `CUgraphNode` handles valid for `cuGraphExecKernelNodeSetParams_v2`.
                unsafe {
                    let _ = crate::device::rt::cudaGraphDestroy(self.template_graph.cast());
                }
            }
        }
    }
}

#[derive(Debug)]
pub struct Event {
    #[cfg_attr(not(feature = "device"), allow(dead_code))]
    raw: *mut c_void,
}

impl Event {
    pub fn new() -> Result<Event> {
        #[cfg(feature = "device")]
        {
            use crate::device::rt;
            let mut raw: rt::cudaEvent_t = core::ptr::null_mut();
            // SAFETY: `raw` is a live out-parameter and this thread bound the
            // device.
            unsafe {
                crate::device::ctx::check(
                    "cudaEventCreateWithFlags",
                    rt::cudaEventCreateWithFlags(&raw mut raw, 2),
                )?;
            }
            Ok(Event { raw: raw.cast() })
        }
        #[cfg(not(feature = "device"))]
        {
            Err(Fault::Runtimeless)
        }
    }

    /// An event a host thread waits on asleep (blocking sync), not spinning a
    /// core: what a waiter that only ever waits takes.
    pub fn blocking() -> Result<Event> {
        #[cfg(feature = "device")]
        {
            use crate::device::rt;
            let mut raw: rt::cudaEvent_t = core::ptr::null_mut();
            // SAFETY: `raw` is a live out-parameter and this thread bound the
            // device. Flags: blocking sync (1) and no timing (2).
            unsafe {
                crate::device::ctx::check(
                    "cudaEventCreateWithFlags",
                    rt::cudaEventCreateWithFlags(&raw mut raw, 3),
                )?;
            }
            Ok(Event { raw: raw.cast() })
        }
        #[cfg(not(feature = "device"))]
        {
            Err(Fault::Runtimeless)
        }
    }

    pub fn done(&self) -> Result<bool> {
        #[cfg(feature = "device")]
        {
            use crate::device::rt;
            // SAFETY: the handle is live and this crate created it.
            let status = unsafe { rt::cudaEventQuery(self.raw.cast()) };
            match status {
                rt::cudaError::cudaSuccess => Ok(true),
                rt::cudaError::cudaErrorNotReady => {
                    #[allow(unused_must_use)]
                    // SAFETY: takes no arguments; it only clears the
                    // not-ready status the query left on this thread.
                    unsafe {
                        rt::cudaGetLastError();
                    }
                    // A faulted device's pending event never settles (HIP
                    // answers not ready for good): it answers the fault.
                    if let Some(code) = crate::device::health::bound_faulted() {
                        return Err(Fault::Device {
                            call: "cudaEventQuery",
                            code,
                        });
                    }
                    Ok(false)
                }
                code => Err(Fault::Device {
                    call: "cudaEventQuery",
                    code: code as i32,
                }),
            }
        }
        #[cfg(not(feature = "device"))]
        {
            Err(Fault::Runtimeless)
        }
    }

    pub fn settle(&self) -> Result<()> {
        #[cfg(feature = "device")]
        {
            use crate::device::rt;
            // No wait on a faulted device: it would never return.
            if let Some(code) = crate::device::health::bound_faulted() {
                return Err(Fault::Device {
                    call: "cudaEventSynchronize",
                    code,
                });
            }
            // SAFETY: the handle is live and this crate created it.
            let status = unsafe { rt::cudaEventSynchronize(self.raw.cast()) };
            if status != rt::cudaError::cudaSuccess {
                return Err(Fault::Device {
                    call: "cudaEventSynchronize",
                    code: status as i32,
                });
            }
            Ok(())
        }
        #[cfg(not(feature = "device"))]
        {
            Err(Fault::Runtimeless)
        }
    }

    pub fn record(&self, stream: *mut c_void) -> Result<()> {
        #[cfg(feature = "device")]
        {
            // SAFETY: both handles are the shell's and live for the call.
            unsafe {
                crate::device::ctx::check(
                    "cudaEventRecord",
                    crate::device::rt::cudaEventRecord(self.raw.cast(), stream.cast()),
                )
            }
        }
        #[cfg(not(feature = "device"))]
        {
            let _ = stream;
            Err(Fault::Runtimeless)
        }
    }

    pub fn wait(&self, stream: *mut c_void) -> Result<()> {
        #[cfg(feature = "device")]
        {
            // SAFETY: both handles are the shell's and live for the call.
            unsafe {
                crate::device::ctx::check(
                    "cudaStreamWaitEvent",
                    crate::device::rt::cudaStreamWaitEvent(stream.cast(), self.raw.cast(), 0),
                )
            }
        }
        #[cfg(not(feature = "device"))]
        {
            let _ = stream;
            Err(Fault::Runtimeless)
        }
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        #[cfg(feature = "device")]
        if !self.raw.is_null() {
            // SAFETY: created by this handle's `new`, destroyed once, and the
            // shell synchronizes before it tears a load down.
            unsafe {
                let _ = crate::device::rt::cudaEventDestroy(self.raw.cast());
            }
        }
    }
}
