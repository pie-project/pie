#![allow(unsafe_code)]
#[cfg(target_vendor = "apple")]
use std::cell::RefCell;

use crate::error::{Fault, Result};

#[cfg(target_vendor = "apple")]
use objc2::rc::Retained;
#[cfg(target_vendor = "apple")]
use objc2::runtime::ProtocolObject;
#[cfg(target_vendor = "apple")]
use objc2_foundation::NSString;
#[cfg(target_vendor = "apple")]
use objc2_metal::{
    MTLBlitCommandEncoder, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder,
    MTLCommandQueue, MTLComputeCommandEncoder, MTLComputePipelineState,
    MTLCreateSystemDefaultDevice, MTLDevice, MTLEvent, MTLGPUFamily, MTLResourceOptions, MTLSize,
};

static RESERVATIONS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[must_use]
pub fn reservations() -> u64 {
    RESERVATIONS.load(std::sync::atomic::Ordering::Relaxed)
}

#[must_use]
pub fn present() -> bool {
    #[cfg(target_vendor = "apple")]
    {
        MTLCreateSystemDefaultDevice().is_some()
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        false
    }
}

#[cfg(target_vendor = "apple")]
fn family(device: &ProtocolObject<dyn MTLDevice>) -> u32 {
    const NEWEST_FIRST: [(MTLGPUFamily, u32); 4] = [
        (MTLGPUFamily::Apple10, 10),
        (MTLGPUFamily::Apple9, 9),
        (MTLGPUFamily::Apple8, 8),
        (MTLGPUFamily::Apple7, 7),
    ];
    for (family, number) in NEWEST_FIRST {
        if device.supportsFamily(family) {
            return number;
        }
    }
    0
}

#[cfg(target_vendor = "apple")]
type Device = Retained<ProtocolObject<dyn MTLDevice>>;
#[cfg(not(target_vendor = "apple"))]
type Device = ();

#[cfg(target_vendor = "apple")]
type Queue = Retained<ProtocolObject<dyn MTLCommandQueue>>;
#[cfg(not(target_vendor = "apple"))]
type Queue = ();

/// Where a GPU core count came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoresFrom {
    /// The IORegistry's `gpu-core-count`: macOS.
    Registry,
    /// The checked-in model table, by this model identifier.
    Model(&'static str),
    /// Measured as the device opened: the full workgroups it keeps resident
    /// at once ([`Context::resident_groups`]), [`RESIDENT_PER_CORE`] a core.
    Probe,
}

/// The full workgroups (1024 threads, 32 KiB of threadgroup memory each) an
/// Apple GPU core keeps resident at once: 48 on a 24-core M1 Max (Apple7),
/// whatever the groups' count or length (`the_resident_probe_counts_the_cores`).
pub const RESIDENT_PER_CORE: u32 = 2;

impl CoresFrom {
    /// Its value of the `cores_from` fact.
    #[must_use]
    pub fn word(self) -> &'static str {
        match self {
            CoresFrom::Registry => "registry",
            CoresFrom::Model(_) => "model",
            CoresFrom::Probe => "probe",
        }
    }
}

impl std::fmt::Display for CoresFrom {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CoresFrom::Registry => write!(f, "from the IORegistry"),
            CoresFrom::Model(id) => write!(f, "from the model table, as {id}"),
            CoresFrom::Probe => write!(f, "measured from the workgroups it keeps resident"),
        }
    }
}

/// Where it is said that the system takes no more of this process's work
/// ([`Context::on_loss`]): once, whatever ends so after.
#[derive(Default)]
pub(crate) struct Loss(std::sync::Mutex<Heard>);

#[derive(Default)]
struct Heard {
    sink: Option<engine::DeviceFaultSink>,
    /// What was said, kept for a sink that comes after it.
    said: Option<String>,
}

#[cfg(target_vendor = "apple")]
impl Loss {
    fn say(&self, why: &str) {
        let said = format!(
            "the system no longer lets this process use the GPU ({why}): start it again, and \
             restart this machine if it still cannot"
        );
        let Ok(mut heard) = self.0.lock() else {
            return;
        };
        if heard.said.is_some() {
            return;
        }
        heard.said = Some(said.clone());
        let sink = heard.sink.take();
        drop(heard);
        if let Some(sink) = sink {
            sink(said);
        }
    }

    /// Says so where `error` is one every later command buffer ends with too.
    fn ask(&self, error: &objc2_foundation::NSError) {
        use objc2_metal::MTLCommandBufferError as Ended;
        let code = usize::try_from(error.code()).ok().map(Ended);
        if matches!(code, Some(Ended::AccessRevoked | Ended::DeviceRemoved)) {
            self.say(&error.localizedDescription().to_string());
        }
    }
}

pub struct Context {
    /// Shared with every frame, whose command buffers tell it.
    loss: std::sync::Arc<Loss>,
    #[cfg_attr(not(target_vendor = "apple"), allow(dead_code))]
    device: Device,
    #[cfg_attr(not(target_vendor = "apple"), allow(dead_code))]
    queue: Queue,
    name: String,
    working_set: u64,
    max_buffer: u64,
    /// The GPU's cores, where the IORegistry or the model table says.
    cores: Option<(u32, CoresFrom)>,
    /// The newest `MTLGPUFamily::AppleN` the device supports.
    family: u32,
    /// The Metal 4 mapping side, opened on first use: most loads never map a
    /// tile, and a second command queue is a scheduler context in the
    /// driver. `None` inside once opened means the device is not Metal 4.
    #[cfg(target_vendor = "apple")]
    sparse: std::cell::OnceCell<std::sync::Arc<super::sparse::Sparse>>,
    /// What [`Frame::barrier`] signals and waits on, and the value it last set.
    #[cfg(target_vendor = "apple")]
    barrier: (Retained<ProtocolObject<dyn MTLEvent>>, std::cell::Cell<u64>),
    /// The word a host read's fence kernel publishes to, and the value it
    /// last handed out ([`Context::host_fence`]).
    host_fence: std::cell::OnceCell<super::alloc::Buffer>,
    host_fence_value: std::cell::Cell<u32>,
    /// The word the host stores a host-bridged collective's landing to, and
    /// the value it last handed out ([`Context::host_landed`]).
    host_landed: std::cell::OnceCell<super::alloc::Buffer>,
    host_landed_value: std::cell::Cell<u32>,
    /// The last value a routed fill's landing was given
    /// ([`Context::host_filled`]).
    host_filled_value: std::cell::Cell<u32>,
    /// The thread that runs host-bridged collectives' exchanges
    /// ([`super::host_service`]), started on first use.
    host_service: std::cell::OnceCell<super::host_service::HostService>,
    /// What the reads of a held fill's slots wait on where they read them
    /// through plain pointers, and the ticket it last handed out
    /// ([`Context::host_fill_ticket`]): the host signals each once the
    /// fill's slot writes are done.
    #[cfg(target_vendor = "apple")]
    host_fills: std::cell::OnceCell<Retained<ProtocolObject<dyn objc2_metal::MTLSharedEvent>>>,
    #[cfg(target_vendor = "apple")]
    host_fills_value: std::cell::Cell<u64>,
    /// The last ticket a frame was held behind ([`Frame::await_host_fills`]).
    #[cfg(target_vendor = "apple")]
    host_fills_awaited: std::cell::Cell<u64>,
    /// Buffers kernels reach through an address in another (the pool's
    /// buffers past the first): every compute pass declares them
    /// (`useResource`), so Metal orders their writes and reads as it does a
    /// bound buffer's.
    #[cfg(target_vendor = "apple")]
    indirect: RefCell<Vec<super::alloc::Slab>>,
    /// The shared empty binding ([`Context::empty`]).
    #[cfg(target_vendor = "apple")]
    empty: std::cell::OnceCell<super::alloc::Slab>,
}

// SAFETY: `MTLDevice` and `MTLCommandQueue` are documented thread-safe.
// `Send` only lets the boot thread hand the bound context to the lane thread.
unsafe impl Send for Context {}

/// The byte of the landed word's buffer routed fills land at
/// ([`Context::host_filled`]): past the collectives' word and the slot an
/// await that gives up marks.
pub(crate) const FILLED: u64 = 8;

impl std::fmt::Debug for Context {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Context")
            .field("name", &self.name)
            .field("working_set", &self.working_set)
            .finish()
    }
}

impl Context {
    pub fn bind() -> Result<Context> {
        #[cfg(target_vendor = "apple")]
        {
            let device = MTLCreateSystemDefaultDevice().ok_or(Fault::Device {
                call: "MTLCreateSystemDefaultDevice",
                why: "this machine publishes no Metal device".to_string(),
            })?;
            if !device.hasUnifiedMemory() {
                return Err(Fault::Device {
                    call: "hasUnifiedMemory",
                    why: format!(
                        "`{}` does not share memory with the host, and this shell writes \
                         its buffers through `contents()`",
                        device.name()
                    ),
                });
            }
            let queue = device
                .newCommandQueueWithMaxCommandBufferCount(QUEUE_DEPTH)
                .ok_or(Fault::Device {
                    call: "newCommandQueue",
                    why: "the device would not open a command queue".to_string(),
                })?;
            let name = device.name().to_string();
            if !device.supportsFamily(MTLGPUFamily::Metal4) {
                return Err(Fault::Device {
                    call: "supportsFamily(Metal4)",
                    why: format!(
                        "`{name}` does not run Metal 4, and pie's Metal engine needs it: \
                         Apple Silicon on macOS 26 or newer"
                    ),
                });
            }
            let family = family(&device);
            let cores = super::iokit::gpu_cores().map(|n| (n, CoresFrom::Registry));
            #[cfg(target_os = "ios")]
            let cores = cores.or_else(|| {
                let (n, id) = super::models::gpu_cores(&super::models::machine()?, family)?;
                Some((n, CoresFrom::Model(id)))
            });
            let working_set = device.recommendedMaxWorkingSetSize();
            let max_buffer = device.maxBufferLength() as u64;
            let barrier = device.newEvent().ok_or(Fault::Device {
                call: "newEvent",
                why: "the device would not open an event".to_string(),
            })?;
            let mut context = Context {
                loss: std::sync::Arc::default(),
                device,
                queue,
                name,
                working_set,
                max_buffer,
                cores,
                family,
                sparse: std::cell::OnceCell::new(),
                barrier: (barrier, std::cell::Cell::new(0)),
                host_fence: std::cell::OnceCell::new(),
                host_fence_value: std::cell::Cell::new(0),
                host_landed: std::cell::OnceCell::new(),
                host_landed_value: std::cell::Cell::new(0),
                host_filled_value: std::cell::Cell::new(0),
                host_service: std::cell::OnceCell::new(),
                host_fills: std::cell::OnceCell::new(),
                host_fills_value: std::cell::Cell::new(0),
                host_fills_awaited: std::cell::Cell::new(0),
                indirect: RefCell::new(Vec::new()),
                empty: std::cell::OnceCell::new(),
            };
            // A device that states no cores is measured: the compiler prices
            // its parallelism, and the tuner fills it, at what it runs.
            if context.cores.is_none() {
                context.cores = context
                    .resident_groups()
                    .filter(|&groups| groups >= RESIDENT_PER_CORE)
                    .map(|groups| (groups / RESIDENT_PER_CORE, CoresFrom::Probe));
            }
            Ok(context)
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            Err(Fault::Deviceless)
        }
    }

    /// Where to say that the system takes no more of this process's work:
    /// no command buffer lands from then on. An error a later one may end
    /// without is its own frame's alone. Told at once where it was so before.
    pub fn on_loss(&self, sink: engine::DeviceFaultSink) {
        let Ok(mut heard) = self.loss.0.lock() else {
            return;
        };
        let Some(said) = heard.said.clone() else {
            heard.sink = Some(sink);
            return;
        };
        drop(heard);
        sink(said);
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// What this process may place on the GPU now: the GPU's wired-memory
    /// limit where the operator set one (`iogpu.wired_limit_mb`), else the
    /// working set Metal recommends less what the process holds on the host
    /// beside its GPU memory ([`host_resident`]: its guests, staging, the
    /// weights' host side). On unified memory the device and the host are
    /// one pool, so a load sized to the recommended working set alone,
    /// beside a large host side, outgrows what the GPU can wire (the M1's
    /// "Insufficient Memory" command buffers under gemma-4-E4B at c256).
    /// Read now, not at bind: the host side grows as guests bind.
    #[must_use]
    pub fn working_set(&self) -> u64 {
        derived_working_set(self.working_set, self.allocated())
    }

    /// The working set Metal recommends for this process, as the device
    /// states it.
    #[must_use]
    pub fn recommended_working_set(&self) -> u64 {
        self.working_set
    }

    /// What a load may take of the GPU, read once as it begins.
    pub(crate) fn load_memory(&self) -> LoadMemory {
        #[cfg(target_vendor = "apple")]
        let in_use = super::iokit::gpu_system_in_use();
        #[cfg(not(target_vendor = "apple"))]
        let in_use: Option<u64> = None;
        let mine = self.allocated();
        LoadMemory {
            working_set: self.working_set(),
            used: in_use.map_or(mine, |all| all.max(mine)),
            system_wide: in_use.is_some(),
        }
    }

    /// The bytes this device holds for the process now
    /// (`currentAllocatedSize`): every buffer, heap and the driver's own
    /// allocations on our behalf.
    #[must_use]
    pub fn allocated(&self) -> u64 {
        #[cfg(target_vendor = "apple")]
        {
            use objc2_metal::MTLDevice as _;
            self.device().currentAllocatedSize() as u64
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            0
        }
    }

    /// What the host can still give this process's GPU memory now (the
    /// governor's `host_room`, read on its tick): [`Context::working_set`]'s
    /// rule over a fresh read of the device, less the GPU memory every
    /// process has in use and the driver's floor. Negative where they
    /// already hold more: the pool gives the difference back.
    pub fn host_room() -> std::result::Result<i64, String> {
        #[cfg(target_vendor = "apple")]
        {
            let device = MTLCreateSystemDefaultDevice()
                .ok_or_else(|| "no Metal device to read the room of".to_string())?;
            let mine = device.currentAllocatedSize() as u64;
            let all = super::iokit::gpu_system_in_use().unwrap_or(mine).max(mine);
            let usable = derived_working_set(device.recommendedMaxWorkingSetSize(), mine);
            let held = all.saturating_add(crate::store::accounting::DRIVER_FLOOR);
            Ok(i64::try_from(usable).unwrap_or(i64::MAX) - i64::try_from(held).unwrap_or(i64::MAX))
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            Err("no Metal device off Apple platforms".to_string())
        }
    }

    #[must_use]
    pub fn physical_memory() -> u64 {
        #[cfg(target_vendor = "apple")]
        {
            let mut size: u64 = 0;
            let mut len = std::mem::size_of::<u64>();
            // SAFETY: `hw.memsize` is a u64 sysctl; `len` states the out
            // buffer's size and the call writes at most that many bytes.
            let rc = unsafe {
                libc::sysctlbyname(
                    c"hw.memsize".as_ptr(),
                    (&raw mut size).cast(),
                    &raw mut len,
                    std::ptr::null_mut(),
                    0,
                )
            };
            if rc == 0 { size } else { 0 }
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            0
        }
    }

    #[must_use]
    pub fn max_buffer(&self) -> u64 {
        self.max_buffer
    }

    #[must_use]
    /// The full workgroups the GPU keeps resident at once, measured: a probe
    /// launch of many groups that each take a group's most threads and
    /// threadgroup memory, counting the most in at once. `None` where the
    /// probe did not run.
    pub fn resident_groups(&self) -> Option<u32> {
        #[cfg(target_vendor = "apple")]
        {
            const GROUPS: u32 = 1024;
            const ITERS: u32 = 20_000;
            let handles = super::Handles::new();
            let pipelines = super::Pipelines::new();
            let mut counters = super::Buffer::zeroed(self, 16).ok()?;
            counters.write(0, &[0u8; 16]).ok()?;
            let sink = super::Buffer::zeroed(self, 16).ok()?;
            let counted = crate::kernels_metal::Tensor::new(
                handles.bind(&counters, 0, 16).ok()?,
                1,
                4,
                poem_ir::Dtype::U32,
            );
            let sunk = crate::kernels_metal::Tensor::new(
                handles.bind(&sink, 0, 16).ok()?,
                1,
                4,
                poem_ir::Dtype::F32,
            );
            let frame = self.frame().ok()?;
            let encoder = crate::encode::Sink::new(self, &frame, &pipelines, &handles);
            crate::kernels_metal::runtime::resident::resident_groups(
                &encoder, counted, sunk, GROUPS, ITERS,
            )
            .ok()?;
            frame.commit().ok()?;
            let bytes = handles.read(counted.buf, 8).ok()?;
            Some(u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]))
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            None
        }
    }

    pub fn cores(&self) -> Option<u32> {
        self.cores.map(|(n, _)| n)
    }

    #[must_use]
    pub fn cores_from(&self) -> Option<CoresFrom> {
        self.cores.map(|(_, from)| from)
    }

    #[must_use]
    pub fn family(&self) -> u32 {
        self.family
    }

    pub fn bind_thread(&self) -> Result<()> {
        Ok(())
    }

    #[cfg_attr(not(target_vendor = "apple"), allow(dead_code))]
    pub(crate) fn reserve(&self, bytes: u64) -> Result<super::alloc::Slab> {
        RESERVATIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        #[cfg(target_vendor = "apple")]
        {
            #[cfg(feature = "fault-injection")]
            if bytes >= MOST_RESERVED.with(std::cell::Cell::get) {
                return Err(Fault::Refused { bytes });
            }
            if bytes > self.max_buffer {
                return Err(Fault::Ceiling {
                    what: "bytes in one buffer",
                    need: bytes,
                    have: self.max_buffer,
                });
            }
            let len = usize::try_from(bytes).map_err(|_| Fault::Ceiling {
                what: "bytes in one buffer",
                need: bytes,
                have: self.max_buffer,
            })?;
            crate::diag::made("buffer", bytes);
            self.device
                .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
                .ok_or(Fault::Device {
                    call: "newBufferWithLength:options:",
                    why: format!("the device declined {bytes} bytes of shared storage"),
                })
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            let _ = bytes;
            Err(Fault::Deviceless)
        }
    }

    #[cfg(target_vendor = "apple")]
    pub(crate) unsafe fn no_copy(
        &self,
        at: std::ptr::NonNull<u8>,
        span: usize,
    ) -> Result<super::alloc::Slab> {
        RESERVATIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let bytes = span as u64;
        if bytes > self.max_buffer {
            return Err(Fault::Ceiling {
                what: "bytes in one buffer",
                need: bytes,
                have: self.max_buffer,
            });
        }
        crate::diag::made("no-copy buffer", bytes);
        // SAFETY: the caller's contract is exactly this call's — an aligned
        // live mapping of `span` readable bytes that outlives the buffer —
        // and a nil deallocator is what leaves the pages theirs.
        unsafe {
            self.device
                .newBufferWithBytesNoCopy_length_options_deallocator(
                    at.cast::<std::ffi::c_void>(),
                    span,
                    MTLResourceOptions::StorageModeShared,
                    None,
                )
                .ok_or(Fault::Device {
                    call: "newBufferWithBytesNoCopy:length:options:deallocator:",
                    why: format!("the device declined a zero-copy wrap of {bytes} bytes"),
                })
        }
    }

    /// The one empty binding every zero-byte buffer shares, made on first
    /// ask: an empty bind allocates nothing after that.
    #[cfg_attr(not(target_vendor = "apple"), allow(dead_code))]
    pub(crate) fn empty(&self) -> super::alloc::Slab {
        #[cfg(target_vendor = "apple")]
        {
            // One byte every empty binding shares: one of the three tiny
            // fixed buffers outside the pool (this, the keepalive sink, the
            // warm-load bind placeholder), left there by ruling.
            self.empty
                .get_or_init(|| {
                    RESERVATIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    crate::diag::made("empty buffer", 1);
                    self.device
                        .newBufferWithLength_options(1, MTLResourceOptions::StorageModeShared)
                        .expect("one byte of shared storage")
                })
                .clone()
        }
        #[cfg(not(target_vendor = "apple"))]
        {}
    }

    #[cfg(target_vendor = "apple")]
    pub(crate) fn device(&self) -> &ProtocolObject<dyn MTLDevice> {
        &self.device
    }

    /// The mapping side, opened on first ask: every pool and span is a
    /// placement sparse buffer over it. Its residency set is attached to
    /// this context's frame queue.
    #[cfg(target_vendor = "apple")]
    pub fn sparse(&self) -> Result<std::sync::Arc<super::sparse::Sparse>> {
        if let Some(opened) = self.sparse.get() {
            return Ok(opened.clone());
        }
        let opened = super::sparse::Sparse::open(&self.device, &self.queue)?;
        let _ = self.sparse.set(opened.clone());
        Ok(opened)
    }

    /// Makes what this context's frames read resident before the first one
    /// that reads it: the residency set asked resident, then one empty frame
    /// committed and waited for, so the first fire after ready pays no
    /// first-submit wiring of the pool and spans. Answers how long it took.
    pub fn warm_residency(&self) -> Result<std::time::Duration> {
        let began = std::time::Instant::now();
        #[cfg(target_vendor = "apple")]
        if let Some(sparse) = self.sparse.get() {
            sparse.request_residency();
        }
        self.frame()?.commit()?;
        Ok(began.elapsed())
    }

    /// Commits an empty frame behind what is in flight, and has `told` hear
    /// how it ended ([`engine::Completion::ask_device`]).
    pub fn ask(&self, told: engine::DeviceAnswer) -> Result<()> {
        let told = std::sync::Mutex::new(Some(told));
        let told = move |refused| {
            if let Some(told) = told.lock().ok().and_then(|mut told| told.take()) {
                told(refused);
            }
        };
        self.frame()?.commit_async(Some(Box::new(told))).map(drop)
    }

    /// Keeps `slabs` resident for every frame on this context's queue (or
    /// lets them go, `keep` false), through the Metal 4 residency set the
    /// queue carries: answers false where there is none.
    pub fn hold_resident<'a>(
        &self,
        slabs: impl IntoIterator<Item = &'a super::alloc::Slab>,
        keep: bool,
    ) -> Result<bool> {
        #[cfg(target_vendor = "apple")]
        {
            self.sparse()?.hold(slabs, keep);
            Ok(true)
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            let _ = (slabs.into_iter().count(), keep);
            Ok(false)
        }
    }

    /// Declares `slabs` to every compute pass from now on: buffers kernels
    /// reach through an address in another (the pool's past the first).
    #[cfg(target_vendor = "apple")]
    pub(crate) fn reach_indirectly(&self, slabs: Vec<super::alloc::Slab>) {
        *self.indirect.borrow_mut() = slabs;
    }

    /// No device off Apple: no pass to declare anything to.
    #[cfg(not(target_vendor = "apple"))]
    pub(crate) fn reach_indirectly(&self, _slabs: Vec<super::alloc::Slab>) {}

    pub fn frame(&self) -> Result<Frame> {
        #[cfg(target_vendor = "apple")]
        {
            let buffer = self.queue.commandBuffer().ok_or(Fault::Device {
                call: "commandBuffer",
                why: "the queue would not open a command buffer".to_string(),
            })?;
            // `hold_next_frame`: the frame's first pass waits for the host.
            #[cfg(feature = "fault-injection")]
            if HOLD_NEXT.with(|next| next.replace(false)) {
                use objc2_metal::MTLDevice as _;
                let event = self.device().newSharedEvent().ok_or(Fault::Device {
                    call: "newSharedEvent",
                    why: "the device would not make a shared event".to_string(),
                })?;
                buffer.encodeWaitForEvent_value(ProtocolObject::from_ref(&*event), 1);
                HELD.with(|held| *held.borrow_mut() = Some(event));
            }
            let encoder = buffer.computeCommandEncoder().ok_or(Fault::Device {
                call: "computeCommandEncoder",
                why: "the command buffer would not open a compute pass".to_string(),
            })?;
            let indirect = self.indirect.borrow().clone();
            declare(&encoder, &indirect);
            Ok(Frame {
                loss: std::sync::Arc::clone(&self.loss),
                indirect,
                buffer: RefCell::new(buffer),
                encoder: RefCell::new(Some(encoder)),
                blit: None,
                committed: RefCell::new(Vec::new()),
                flushed: RefCell::new(Vec::new()),
                behind: Vec::new(),
                gate: RefCell::new(None),
                fenced: std::cell::Cell::new(false),
                signalled: None,
                sparse: self.sparse.get().cloned(),
            })
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            Err(Fault::Deviceless)
        }
    }
}

/// One command buffer and the compute pass open on it. A fence (see
/// [`Frame::fence`]) closes the pass, encodes an event signal or wait on
/// the buffer, and opens the next pass. The cells let a fence happen
/// through a shared `&Frame`, which is all a live encode holds.
pub struct Frame {
    #[cfg(target_vendor = "apple")]
    loss: std::sync::Arc<Loss>,
    /// [`Context`]'s indirect buffers, declared in every compute pass.
    #[cfg(target_vendor = "apple")]
    indirect: Vec<super::alloc::Slab>,
    #[cfg(target_vendor = "apple")]
    buffer: RefCell<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    #[cfg(not(target_vendor = "apple"))]
    #[allow(dead_code)]
    buffer: (),
    #[cfg(target_vendor = "apple")]
    encoder: RefCell<Option<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>>>,
    #[cfg(not(target_vendor = "apple"))]
    encoder: Option<()>,
    #[cfg(target_vendor = "apple")]
    blit: Option<Retained<ProtocolObject<dyn MTLBlitCommandEncoder>>>,
    #[cfg(not(target_vendor = "apple"))]
    #[allow(dead_code)]
    blit: Option<()>,
    /// What runs once the buffer is committed, in the order it was added.
    #[cfg(target_vendor = "apple")]
    committed: RefCell<Vec<Box<dyn FnOnce() + Send>>>,
    /// The buffers [`Frame::flush`] committed ahead of the one open now, in
    /// the order the queue runs them.
    #[cfg(target_vendor = "apple")]
    flushed: RefCell<Vec<Retained<ProtocolObject<dyn MTLCommandBuffer>>>>,
    /// The copies this frame may read what they wrote ([`Frame::behind`]).
    #[cfg(target_vendor = "apple")]
    behind: Vec<Ran>,
    /// The TP exchange the open buffer waits behind: committed through it
    /// ([`crate::tp::Gate::seal`]) once the peers published, not directly.
    #[cfg(target_vendor = "apple")]
    gate: RefCell<Option<std::sync::Arc<crate::tp::Gate>>>,
    /// Whether the open buffer holds a fence a host waiter watches
    /// ([`Frame::watch_open`]): it must reach the GPU even if the frame is
    /// dropped, or the waiter never sees the fence.
    #[cfg(target_vendor = "apple")]
    fenced: std::cell::Cell<bool>,
    /// The shared event and value [`Frame::signal_comm_event`] last had the
    /// open buffer signal: the frame's landing, where nothing is encoded
    /// after it ([`Pending`]).
    #[cfg(target_vendor = "apple")]
    signalled: Option<(
        Retained<ProtocolObject<dyn objc2_metal::MTLSharedEvent>>,
        u64,
    )>,
    /// The mapping side, whose batches landing behind the encode
    /// ([`super::sparse::Sparse::land_behind`]) a buffer settles before it
    /// is committed.
    #[cfg(target_vendor = "apple")]
    sparse: Option<std::sync::Arc<super::sparse::Sparse>>,
}

// SAFETY: a `Frame` is created, encoded into and committed on one thread —
// the lane thread. `Send` is what lets a `Shell` holding one move.
unsafe impl Send for Frame {}

impl Frame {
    /// The open compute pass, retained: a fence may replace it while the
    /// caller still holds this one, so nothing borrows the cell for long.
    #[cfg(target_vendor = "apple")]
    pub(crate) fn encoder(&self) -> Retained<ProtocolObject<dyn MTLComputeCommandEncoder>> {
        self.encoder
            .borrow()
            .clone()
            .expect("the pass is open until `commit` closes it")
    }

    /// Whether committing now would not wait for a mapping batch landing
    /// behind the encode ([`super::sparse::Sparse::land_behind`]).
    #[cfg(target_vendor = "apple")]
    pub(crate) fn settled(&self) -> bool {
        self.sparse.as_ref().is_none_or(|sparse| sparse.settled())
    }

    /// Has `then` run once this frame's buffer is committed; a frame dropped
    /// uncommitted never runs it.
    #[cfg(target_vendor = "apple")]
    pub(crate) fn on_commit(&self, then: Box<dyn FnOnce() + Send>) {
        self.committed.borrow_mut().push(then);
    }

    /// Runs `body`'s encoding in a command buffer of its own (the frame's work
    /// before it flushed ahead, the frame's after it in the next buffer) and
    /// waits for it: its device seconds, or `None` where a blit pass is open
    /// and the frame can't flush. The kernel profile's guest regions.
    #[cfg(target_vendor = "apple")]
    pub(crate) fn timed<R>(&self, body: impl FnOnce() -> Result<R>) -> Result<(R, Option<f64>)> {
        if !self.flush()? {
            return Ok((body()?, None));
        }
        let out = body()?;
        if !self.flush()? {
            return Ok((out, None));
        }
        let buffer = self
            .flushed
            .borrow()
            .last()
            .cloned()
            .expect("a flush keeps its buffer");
        buffer.waitUntilCompleted();
        Ok((out, Some(buffer.GPUEndTime() - buffer.GPUStartTime())))
    }

    /// Has this frame answer for `copy` too, committed before it: it fails
    /// where the copy did.
    pub(crate) fn behind(&mut self, copy: &Pending) {
        #[cfg(target_vendor = "apple")]
        self.behind.extend(copy.ran());
        #[cfg(not(target_vendor = "apple"))]
        let _ = copy;
    }

    /// Commits what is encoded so far and opens a fresh buffer on the same
    /// queue for the rest, so the device starts on the head of a long fire
    /// while its tail is still being encoded. The queue runs the two in
    /// order and the buffers' resources are tracked, so nothing reads ahead
    /// of what it waits for. Refused (`false`) while a blit pass is open.
    #[cfg(target_vendor = "apple")]
    pub(crate) fn flush(&self) -> Result<bool> {
        if self.blit.is_some() {
            return Ok(false);
        }
        let head = self.buffer.borrow().clone();
        let tail = head.commandQueue().commandBuffer().ok_or(Fault::Device {
            call: "commandBuffer",
            why: "the queue would not open the buffer a flushed frame goes on in".to_string(),
        })?;
        if let Some(encoder) = self.encoder.borrow_mut().take() {
            encoder.endEncoding();
        }
        let encoder = tail.computeCommandEncoder().ok_or(Fault::Device {
            call: "computeCommandEncoder",
            why: "the command buffer would not open a compute pass".to_string(),
        })?;
        declare(&encoder, &self.indirect);
        self.commit_through_gate(&head)?;
        for then in self.committed.borrow_mut().drain(..) {
            then();
        }
        *self.buffer.borrow_mut() = tail;
        *self.encoder.borrow_mut() = Some(encoder);
        self.flushed.borrow_mut().push(head);
        self.fenced.set(false);
        Ok(true)
    }

    /// Commits `buffer`, the open one: through the TP exchange it waits
    /// behind where there is one, so it reaches the GPU only once the peers
    /// published (the GPU never waits on a peer that is merely slow).
    #[cfg(target_vendor = "apple")]
    fn commit_through_gate(
        &self,
        buffer: &Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    ) -> Result<()> {
        if let Some(sparse) = &self.sparse {
            sparse.settle()?;
        }
        match self.gate.borrow_mut().take() {
            Some(gate) => gate.seal(buffer.clone()),
            None => buffer.commit(),
        }
        Ok(())
    }

    /// Splits the frame at a TP exchange (see [`crate::tp`]): the GPU signals
    /// the group's `mine` at the exchange's sequence once everything encoded
    /// so far ran (this rank's slot written); what is encoded after goes in a
    /// fresh buffer, enqueued now to keep its place, waiting on the group's
    /// `ready` at the sequence, and committed by the group once every peer
    /// published it. Refused while a blit pass is open.
    #[cfg(target_vendor = "apple")]
    pub(crate) fn exchange(&self, group: &crate::tp::TpGroup, seq: u64) -> Result<()> {
        if self.blit.is_some() {
            return Err(Fault::Device {
                call: "tp.exchange",
                why: "a blit pass is open across a TP exchange".to_string(),
            });
        }
        let head = self.buffer.borrow().clone();
        if let Some(encoder) = self.encoder.borrow_mut().take() {
            encoder.endEncoding();
        }
        head.encodeSignalEvent_value(ProtocolObject::from_ref(group.mine()), seq);
        let tail = head.commandQueue().commandBuffer().ok_or(Fault::Device {
            call: "commandBuffer",
            why: "the queue would not open the buffer past a TP exchange".to_string(),
        })?;
        self.commit_through_gate(&head)?;
        for then in self.committed.borrow_mut().drain(..) {
            then();
        }
        self.flushed.borrow_mut().push(head);
        // Its place in the queue now; its commit once the peers are there.
        tail.enqueue();
        tail.encodeWaitForEvent_value(ProtocolObject::from_ref(group.ready()), seq);
        let encoder = tail.computeCommandEncoder().ok_or(Fault::Device {
            call: "computeCommandEncoder",
            why: "the command buffer would not open a compute pass".to_string(),
        })?;
        declare(&encoder, &self.indirect);
        *self.buffer.borrow_mut() = tail;
        *self.encoder.borrow_mut() = Some(encoder);
        *self.gate.borrow_mut() = Some(group.gate(seq));
        self.fenced.set(false);
        Ok(())
    }

    #[cfg(target_vendor = "apple")]
    fn commit_buffer(&mut self) -> Result<Retained<ProtocolObject<dyn MTLCommandBuffer>>> {
        self.end_pass();
        let buffer = self.buffer.get_mut().clone();
        self.commit_through_gate(&buffer)?;
        for then in self.committed.get_mut().drain(..) {
            then();
        }
        Ok(buffer)
    }

    #[cfg(target_vendor = "apple")]
    fn end_pass(&mut self) {
        if let Some(encoder) = self.encoder.get_mut().take() {
            encoder.endEncoding();
        }
        if let Some(blit) = self.blit.take() {
            blit.endEncoding();
        }
    }

    /// No device off Apple: no pass to open.
    #[cfg(not(target_vendor = "apple"))]
    #[cfg_attr(not(target_vendor = "apple"), allow(dead_code))]
    pub(crate) fn next_pass(&mut self) -> Result<()> {
        Err(Fault::Deviceless)
    }

    #[cfg(target_vendor = "apple")]
    pub(crate) fn next_pass(&mut self) -> Result<&ProtocolObject<dyn MTLComputeCommandEncoder>> {
        self.end_pass();
        let encoder = self
            .buffer
            .get_mut()
            .computeCommandEncoder()
            .ok_or(Fault::Device {
                call: "computeCommandEncoder",
                why: "the command buffer would not open a second compute pass".to_string(),
            })?;
        declare(&encoder, &self.indirect);
        *self.encoder.get_mut() = Some(encoder);
        Ok(self.encoder.get_mut().as_deref().expect("just opened"))
    }

    /// Ends the pass here and opens a concurrent one: its dispatches may
    /// run together, ordered only by [`Frame::level`] barriers between them.
    #[cfg(target_vendor = "apple")]
    pub(crate) fn concurrent_pass(&mut self) -> Result<()> {
        use objc2_metal::MTLDispatchType;
        self.end_pass();
        let encoder = self
            .buffer
            .get_mut()
            .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
            .ok_or(Fault::Device {
                call: "computeCommandEncoderWithDispatchType",
                why: "the command buffer would not open a concurrent compute pass".to_string(),
            })?;
        declare(&encoder, &self.indirect);
        *self.encoder.get_mut() = Some(encoder);
        Ok(())
    }

    /// In a concurrent pass: every dispatch before this one is done with the
    /// pass's buffers before any after it starts.
    #[cfg(target_vendor = "apple")]
    pub(crate) fn level(&self) {
        use objc2_metal::{MTLBarrierScope, MTLComputeCommandEncoder};
        self.encoder()
            .memoryBarrierWithScope(MTLBarrierScope::Buffers);
    }

    /// Ends the pass here and opens the next once the GPU has done all the
    /// work before it: a pass that reads through an address, which Metal
    /// tracks no hazard by, sees what the passes before it wrote.
    #[cfg(target_vendor = "apple")]
    pub(crate) fn barrier(&mut self, context: &Context) -> Result<()> {
        self.end_pass();
        let (event, last) = &context.barrier;
        let value = last.get() + 1;
        last.set(value);
        let buffer = self.buffer.get_mut();
        buffer.encodeSignalEvent_value(event, value);
        buffer.encodeWaitForEvent_value(event, value);
        let encoder = buffer.computeCommandEncoder().ok_or(Fault::Device {
            call: "computeCommandEncoder",
            why: "the command buffer would not open a compute pass after a barrier".to_string(),
        })?;
        declare(&encoder, &self.indirect);
        *self.encoder.get_mut() = Some(encoder);
        Ok(())
    }

    /// Ends the pass here and opens the next, with an event between them
    /// in the same command buffer. With `signal`, the GPU signals `event`
    /// to `value` once the work so far is done; without, it waits for
    /// `event` to reach `value` before the work after. Either way the GPU
    /// work on both sides stays ordered, and the other engine runs between.
    ///
    /// The buffer stays one: closing it at each fence and chaining the next
    /// on the queue was seen to cost ~200 ms at a boundary every so often,
    /// the GPU starting the scheduled buffer late, which a long prefill
    /// paid a dozen times over.
    #[cfg(target_vendor = "apple")]
    pub(crate) fn fence(
        &self,
        event: &ProtocolObject<dyn objc2_metal::MTLEvent>,
        value: u64,
        signal: bool,
    ) -> Result<()> {
        if self.blit.is_some() {
            return Err(Fault::Device {
                call: "fence",
                why: "a blit pass is open where a compute pass was expected".to_string(),
            });
        }
        if let Some(encoder) = self.encoder.borrow_mut().take() {
            encoder.endEncoding();
        }
        let current = self.buffer.borrow().clone();
        if signal {
            current.encodeSignalEvent_value(event, value);
        } else {
            current.encodeWaitForEvent_value(event, value);
        }
        let reopened = self
            .buffer
            .borrow()
            .computeCommandEncoder()
            .ok_or(Fault::Device {
                call: "computeCommandEncoder",
                why: "the command buffer would not reopen a compute pass after a fence".to_string(),
            })?;
        declare(&reopened, &self.indirect);
        *self.encoder.borrow_mut() = Some(reopened);
        Ok(())
    }

    /// [`Frame::sync_for_host`] where a fence kernel encoded last publishes
    /// `value` to the host word at `word`: waits for the word, not the
    /// buffer's completion (or the buffer done, as an errored one runs
    /// nothing past its fault).
    pub(crate) fn sync_for_host_until(
        &self,
        word: std::ptr::NonNull<u32>,
        value: u32,
    ) -> Result<()> {
        #[cfg(target_vendor = "apple")]
        {
            if !self.flush()? {
                return Err(Fault::Device {
                    call: "sync_for_host",
                    why: "cannot flush frame while a blit pass is open".to_string(),
                });
            }
            let Some(buffer) = self.flushed.borrow().last().cloned() else {
                return Ok(());
            };
            let since = std::time::Instant::now();
            let reached = || {
                // SAFETY: `word` is the context's live fence word, written by
                // the GPU only through a system-coherent store.
                let seen = unsafe { std::ptr::read_volatile(word.as_ptr()) };
                std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
                seen.wrapping_sub(value) as i32 >= 0
            };
            let mut spins = 0u32;
            while !reached() {
                if matches!(
                    buffer.status(),
                    MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error
                ) {
                    break;
                }
                spins += 1;
                if since.elapsed() < std::time::Duration::from_micros(200) {
                    std::hint::spin_loop();
                } else {
                    std::thread::sleep(std::time::Duration::from_micros(
                        if spins.is_multiple_of(64) { 200 } else { 20 },
                    ));
                }
            }
            if let Some(error) = buffer.error() {
                return Err(Fault::Device {
                    call: "sync_for_host",
                    why: error.localizedDescription().to_string(),
                });
            }
            Ok(())
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            let _ = (word, value);
            Err(Fault::Deviceless)
        }
    }

    /// Whether the buffer open now ends faulted, asked from any thread: a
    /// host-bridged collective's job, whose fence was just encoded in it,
    /// is let go if the buffer faults before running the fence.
    #[cfg(target_vendor = "apple")]
    pub(crate) fn watch_open(&self) -> Result<Box<dyn Fn() -> bool + Send>> {
        #[cfg(target_vendor = "apple")]
        {
            struct Watched(Retained<ProtocolObject<dyn MTLCommandBuffer>>);
            // SAFETY: a command buffer's status is documented safe to read
            // from any thread.
            unsafe impl Send for Watched {}
            let watched = Watched(self.buffer.borrow().clone());
            self.fenced.set(true);
            Ok(Box::new(move || {
                let watched = &watched;
                matches!(watched.0.status(), MTLCommandBufferStatus::Error)
            }))
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            Err(Fault::Deviceless)
        }
    }

    /// Whether opening one more buffer would wait on the queue: it holds
    /// [`QUEUE_DEPTH`] unfinished buffers at most, and this frame's open one
    /// and every one it committed that has not finished count. A walk whose
    /// host must land an await before the GPU finishes them lands its awaits
    /// first.
    pub(crate) fn queue_full(&self) -> bool {
        #[cfg(target_vendor = "apple")]
        {
            let unfinished = self
                .flushed
                .borrow()
                .iter()
                .filter(|buffer| {
                    !matches!(
                        buffer.status(),
                        MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error
                    )
                })
                .count();
            unfinished + 2 > QUEUE_DEPTH
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            false
        }
    }

    /// Commits what is encoded so far and goes on in a fresh buffer without
    /// waiting for any of it: a host-bridged collective's landing is held in
    /// the buffer itself ([`super::host_service`]).
    #[cfg(target_vendor = "apple")]
    pub(crate) fn commit_ahead(&self) -> Result<()> {
        #[cfg(target_vendor = "apple")]
        {
            if !self.flush()? {
                return Err(Fault::Device {
                    call: "commit_ahead",
                    why: "cannot commit a frame while a blit pass is open".to_string(),
                });
            }
            Ok(())
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            Err(Fault::Deviceless)
        }
    }

    /// Commits work encoded so far in this frame and waits for GPU completion,
    /// opening a fresh command buffer for subsequent ops. Used by mid-graph
    /// unified-memory collectives (`AllReduce`/`AllGather`/`ReduceScatter`).
    pub(crate) fn sync_for_host(&self) -> Result<()> {
        #[cfg(target_vendor = "apple")]
        {
            if !self.flush()? {
                return Err(Fault::Device {
                    call: "sync_for_host",
                    why: "cannot flush frame while a blit pass is open".to_string(),
                });
            }
            if let Some(buffer) = self.flushed.borrow().last().cloned() {
                buffer.waitUntilCompleted();
            }
            Ok(())
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            Err(Fault::Deviceless)
        }
    }

    /// Holds the work encoded after this point until every held fill's
    /// ticket handed out so far ([`Context::host_fill_ticket`]) is
    /// released: host writes reach the GPU's reads through the shared
    /// event's signal, whether the buffer was committed before them or not.
    /// Nothing is encoded where no ticket is outstanding.
    #[cfg(target_vendor = "apple")]
    pub(crate) fn await_host_fills(&self, context: &Context) -> Result<()> {
        let issued = context.host_fills_value.get();
        if issued <= context.host_fills_awaited.get() {
            return Ok(());
        }
        let event = context.host_fills.get().ok_or(Fault::Device {
            call: "await_host_fills",
            why: "a ticket was handed out with no event".to_string(),
        })?;
        self.fence(ProtocolObject::from_ref(&**event), issued, false)?;
        context.host_fills_awaited.set(issued);
        Ok(())
    }

    /// Closes any open blit/compute pass and encodes a GPU-side
    /// `MTLSharedEvent` signal on the current command buffer (e.g., right after
    /// `Collective::Send` blit copies into unified staging), advancing `ev`.
    pub(crate) fn signal_comm_event(&mut self, ev: &CommSharedEvent) {
        #[cfg(target_vendor = "apple")]
        {
            self.end_pass();
            let next = ev.value.get() + 1;
            ev.value.set(next);
            self.buffer
                .get_mut()
                .encodeSignalEvent_value(ProtocolObject::from_ref(&*ev.event), next);
            self.signalled = Some((ev.event.clone(), next));
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            let _ = ev;
        }
    }

    /// Closes any open blit/compute pass and encodes a GPU-side
    /// `MTLSharedEvent` wait for the latest signaled value on `ev` before
    /// reopening a compute pass.
    pub(crate) fn wait_comm_event(&mut self, ev: &CommSharedEvent) -> Result<()> {
        #[cfg(target_vendor = "apple")]
        {
            let val = ev.value.get();
            if val > 0 {
                self.end_pass();
                self.buffer
                    .get_mut()
                    .encodeWaitForEvent_value(ProtocolObject::from_ref(&*ev.event), val);
                self.next_pass()?;
            }
            Ok(())
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            let _ = ev;
            Ok(())
        }
    }
}

/// A held fill's ticket. Reads of its slots through plain pointers wait
/// until the host releases it.
pub struct HostRelease {
    #[cfg(target_vendor = "apple")]
    event: Retained<ProtocolObject<dyn objc2_metal::MTLSharedEvent>>,
    #[cfg(target_vendor = "apple")]
    value: u64,
}

// SAFETY: `MTLSharedEvent` is Metal's cross-thread event: its signaled
// value is set from any thread.
unsafe impl Send for HostRelease {}

impl HostRelease {
    /// Lets the GPU past the wait, once the host's writes its reads after
    /// it take are done. Releases are made in the order the waits were
    /// encoded (the value only rises).
    pub(crate) fn release(&self) {
        #[cfg(target_vendor = "apple")]
        {
            use objc2_metal::MTLSharedEvent as _;
            self.event.setSignaledValue(self.value);
        }
    }
}

/// The most unfinished command buffers a context's queue holds: opening one
/// more waits until one finishes ([`Frame::queue_full`]).
#[cfg(target_vendor = "apple")]
pub(crate) const QUEUE_DEPTH: usize = 64;

/// Monotonic `MTLSharedEvent` pair for ordering collective staging blits against
/// GPU compute passes and host/RDMA transport completion without stalling the
/// entire command queue.
pub(crate) struct CommSharedEvent {
    #[cfg(target_vendor = "apple")]
    event: Retained<ProtocolObject<dyn objc2_metal::MTLSharedEvent>>,
    #[cfg(target_vendor = "apple")]
    value: std::cell::Cell<u64>,
}

// SAFETY: `MTLSharedEvent` is thread-safe for retain/release and command-buffer
// encoding; `Shell` moves across threads only at construction/ownership transfer.
unsafe impl Send for CommSharedEvent {}

impl Context {
    /// The shared word a host read's fence kernel publishes to, its host
    /// address, and the next value to publish: the frames of this context
    /// run in queue order, so the word only rises (wrapping).
    /// The next ticket for a held fill's host writes: released (signalled)
    /// once they are done. A frame's work is held behind it only where
    /// [`Frame::await_host_fills`] is encoded.
    #[cfg(target_vendor = "apple")]
    pub(crate) fn host_fill_ticket(&self) -> Result<HostRelease> {
        use objc2_metal::MTLDevice as _;
        if self.host_fills.get().is_none() {
            let event = self.device().newSharedEvent().ok_or(Fault::Device {
                call: "newSharedEvent",
                why: "the device would not make a shared event".to_string(),
            })?;
            let _ = self.host_fills.set(event);
        }
        let event = self.host_fills.get().expect("seated above").clone();
        let value = self.host_fills_value.get() + 1;
        self.host_fills_value.set(value);
        Ok(HostRelease { event, value })
    }

    pub(crate) fn host_fence(
        &self,
    ) -> Result<(&super::alloc::Buffer, std::ptr::NonNull<u32>, u32)> {
        if self.host_fence.get().is_none() {
            let word = super::alloc::Buffer::zeroed(self, 64)?;
            let _ = self.host_fence.set(word);
        }
        let word = self.host_fence.get().expect("seated above");
        let at = word.host_span(0, 4)?.cast::<u32>();
        let value = self.host_fence_value.get().wrapping_add(1);
        self.host_fence_value.set(value);
        Ok((word, at, value))
    }

    /// The shared word the host stores a host-bridged collective's landing
    /// to, its host address, and the next value to store: the GPU's await
    /// kernel spins until the word reaches the value. Jobs land in the
    /// order they were encoded, so the word only rises (wrapping).
    pub(crate) fn host_landed(
        &self,
    ) -> Result<(&super::alloc::Buffer, std::ptr::NonNull<u32>, u32)> {
        if self.host_landed.get().is_none() {
            let word = super::alloc::Buffer::zeroed(self, 64)?;
            let _ = self.host_landed.set(word);
        }
        let word = self.host_landed.get().expect("seated above");
        let at = word.host_span(0, 4)?.cast::<u32>();
        let value = self.host_landed_value.get().wrapping_add(1);
        self.host_landed_value.set(value);
        Ok((word, at, value))
    }

    /// The landed word ([`Context::host_landed`]) and the last value
    /// stored to it, not a new one.
    pub(crate) fn host_landed_last(&self) -> Result<(&super::alloc::Buffer, u32)> {
        if self.host_landed.get().is_none() {
            let word = super::alloc::Buffer::zeroed(self, 64)?;
            let _ = self.host_landed.set(word);
        }
        let word = self.host_landed.get().expect("seated above");
        Ok((word, self.host_landed_value.get()))
    }

    /// The landed word's buffer ([`Context::host_landed`]), the host
    /// address of its third word, where routed fills land (this walk's
    /// thread seats them, in the order they were encoded, apart from the
    /// collectives the service lands: an await that finds its experts
    /// seated runs on before its fill lands, so the two count apart and
    /// neither word ever falls back), and the next value to store there.
    pub(crate) fn host_filled(
        &self,
    ) -> Result<(&super::alloc::Buffer, std::ptr::NonNull<u32>, u32)> {
        let (word, _) = self.host_landed_last()?;
        let at = word.host_span(FILLED, 4)?.cast::<u32>();
        let value = self.host_filled_value.get().wrapping_add(1);
        self.host_filled_value.set(value);
        Ok((word, at, value))
    }

    /// The landed word's buffer and the last value a routed fill's landing
    /// was given ([`Context::host_filled`]), not a new one.
    pub(crate) fn host_filled_last(&self) -> Result<(&super::alloc::Buffer, u32)> {
        let (word, _) = self.host_landed_last()?;
        Ok((word, self.host_filled_value.get()))
    }

    /// The service that runs host-bridged collectives' exchanges, started
    /// on first use.
    pub(crate) fn host_service(&self) -> Result<&super::host_service::HostService> {
        if self.host_service.get().is_none() {
            let service = super::host_service::HostService::start().map_err(|e| Fault::Device {
                call: "host collective service",
                why: e.to_string(),
            })?;
            let _ = self.host_service.set(service);
        }
        Ok(self.host_service.get().expect("started above"))
    }

    /// The first host-bridged exchange that failed on the service, if one
    /// did: a fire harvested after it did not get its result.
    pub(crate) fn host_service_fault(&self) -> Option<String> {
        self.host_service
            .get()
            .and_then(super::host_service::HostService::fault)
            .or_else(|| self.await_gave_up())
    }

    /// An await on the landed word that gave up on a host half that never
    /// landed (`host_await` marks the word's second slot with its value).
    fn await_gave_up(&self) -> Option<String> {
        super::host_service::HostProbe::new(None, self.gave_up_slot()).fault()
    }

    /// The landed word's second slot, where an await that gave up marks
    /// its value; none before the word is made.
    fn gave_up_slot(&self) -> Option<super::host_service::HostPtr> {
        let word = self.host_landed.get()?;
        let at = word.host_span(4, 4).ok()?;
        Some(super::host_service::HostPtr(at.cast::<u8>()))
    }

    /// The host half's verdict ([`Context::host_service_fault`]) for a
    /// fire's completion handler to read off the lane thread; none where
    /// nothing awaits a host half.
    pub(crate) fn host_probe(&self) -> Option<super::host_service::HostProbe> {
        let fault = self
            .host_service
            .get()
            .map(super::host_service::HostService::fault_cell);
        let gave_up = self.gave_up_slot();
        (fault.is_some() || gave_up.is_some())
            .then(|| super::host_service::HostProbe::new(fault, gave_up))
    }

    /// Allocates a monotonic `MTLSharedEvent` for collective staging sync on
    /// Apple Silicon (`None` off-Apple).
    pub(crate) fn new_comm_shared_event(&self) -> Option<CommSharedEvent> {
        #[cfg(target_vendor = "apple")]
        {
            use objc2_metal::MTLDevice as _;
            self.device().newSharedEvent().map(|event| CommSharedEvent {
                event,
                value: std::cell::Cell::new(0),
            })
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            None
        }
    }
}

impl Frame {
    /// `len` bytes of `slab` from `at` set to `value`, in a blit pass
    /// (test builds: the guest scratch's poison).
    #[cfg(feature = "test-slot-fill")]
    #[cfg_attr(not(target_vendor = "apple"), allow(unused_variables))]
    #[cfg_attr(not(target_vendor = "apple"), allow(dead_code))]
    pub(crate) fn fill_with(
        &mut self,
        slab: &super::alloc::Slab,
        at: u64,
        len: u64,
        value: u8,
    ) -> Result<()> {
        #[cfg(target_vendor = "apple")]
        {
            if len == 0 {
                return Ok(());
            }
            if self.blit.is_none() {
                if let Some(encoder) = self.encoder.get_mut().take() {
                    encoder.endEncoding();
                }
                self.blit = Some(self.buffer.get_mut().blitCommandEncoder().ok_or(
                    Fault::Device {
                        call: "blitCommandEncoder",
                        why: "the command buffer would not open a blit pass".to_string(),
                    },
                )?);
            }
            let blit = self.blit.as_deref().expect("just opened");
            blit.fillBuffer_range_value(
                slab,
                objc2_foundation::NSRange {
                    location: at as usize,
                    length: len as usize,
                },
                value,
            );
            Ok(())
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            Err(Fault::Deviceless)
        }
    }

    #[cfg_attr(not(target_vendor = "apple"), allow(unused_variables))]
    pub(crate) fn fill_zero(
        &mut self,
        into: &super::alloc::Slab,
        into_at: u64,
        len: u64,
    ) -> Result<()> {
        #[cfg(target_vendor = "apple")]
        {
            if len == 0 {
                return Ok(());
            }
            if self.blit.is_none() {
                if let Some(encoder) = self.encoder.get_mut().take() {
                    encoder.endEncoding();
                }
                self.blit = Some(self.buffer.get_mut().blitCommandEncoder().ok_or(
                    Fault::Device {
                        call: "blitCommandEncoder",
                        why: "the command buffer would not open a blit pass".to_string(),
                    },
                )?);
            }
            let blit = self.blit.as_deref().expect("just opened");
            blit.fillBuffer_range_value(
                into,
                objc2_foundation::NSRange::new(into_at as usize, len as usize),
                0,
            );
            Ok(())
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            Err(Fault::Deviceless)
        }
    }

    /// Blit `len` bytes from `source_at` of `source` to `into_at` of
    /// `into`, both spans checked against their buffers first.
    pub fn copy_span(
        &mut self,
        source: &super::Buffer,
        source_at: u64,
        into: &super::Buffer,
        into_at: u64,
        len: u64,
    ) -> Result<()> {
        source.span(source_at, len)?;
        into.span(into_at, len)?;
        self.copy(source.slab(), source_at, into.slab(), into_at, len)
    }

    #[cfg_attr(not(target_vendor = "apple"), allow(unused_variables))]
    pub(crate) fn copy(
        &mut self,
        source: &super::alloc::Slab,
        source_at: u64,
        into: &super::alloc::Slab,
        into_at: u64,
        len: u64,
    ) -> Result<()> {
        #[cfg(target_vendor = "apple")]
        {
            if len == 0 {
                return Ok(());
            }
            if self.blit.is_none() {
                if let Some(encoder) = self.encoder.get_mut().take() {
                    encoder.endEncoding();
                }
                self.blit = Some(self.buffer.get_mut().blitCommandEncoder().ok_or(
                    Fault::Device {
                        call: "blitCommandEncoder",
                        why: "the command buffer would not open a blit pass".to_string(),
                    },
                )?);
            }
            let blit = self.blit.as_deref().expect("just opened");
            // SAFETY: both spans were bounds-checked by `Buffer::span`, and
            // both buffers outlive the command buffer (owned by the shell
            // for the life of the load, or retained via the handle row).
            unsafe {
                blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    source,
                    source_at as usize,
                    into,
                    into_at as usize,
                    len as usize,
                );
            }
            Ok(())
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            Err(Fault::Deviceless)
        }
    }

    pub fn commit(mut self) -> Result<()> {
        #[cfg(target_vendor = "apple")]
        {
            let buffer = self.commit_buffer()?;
            buffer.waitUntilCompleted();
            for buffer in self.flushed.get_mut().iter().chain([&buffer]) {
                if let Some(error) = buffer.error() {
                    self.loss.ask(&error);
                    return Err(Fault::Device {
                        call: "waitUntilCompleted",
                        why: error.localizedDescription().to_string(),
                    });
                }
            }
            #[cfg(feature = "fault-injection")]
            if FAIL_NEXT.with(|next| next.replace(false)) {
                return Err(Fault::Device {
                    call: "waitUntilCompleted",
                    why: INJECTED.to_string(),
                });
            }
            Ok(())
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            let _ = self.encoder.take();
            Err(Fault::Deviceless)
        }
    }

    pub fn commit_timed(mut self) -> Result<f64> {
        #[cfg(target_vendor = "apple")]
        {
            let buffer = self.commit_buffer()?;
            buffer.waitUntilCompleted();
            for buffer in self.flushed.get_mut().iter().chain([&buffer]) {
                if let Some(error) = buffer.error() {
                    return Err(Fault::Device {
                        call: "waitUntilCompleted",
                        why: error.localizedDescription().to_string(),
                    });
                }
            }
            let start = self
                .flushed
                .get_mut()
                .first()
                .map_or_else(|| buffer.GPUStartTime(), |head| head.GPUStartTime());
            Ok(buffer.GPUEndTime() - start)
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            let _ = self.encoder.take();
            Err(Fault::Deviceless)
        }
    }

    #[cfg_attr(not(target_vendor = "apple"), allow(unused_variables))]
    pub fn commit_async(
        mut self,
        on_done: Option<Box<dyn Fn(Option<String>) + Send + 'static>>,
    ) -> Result<Pending> {
        #[cfg(target_vendor = "apple")]
        {
            let flushed = std::mem::take(self.flushed.get_mut());
            let behind = std::mem::take(&mut self.behind);
            // The shared event signalled last, nothing encoded after it.
            let landing = if self.encoder.get_mut().is_none() && self.blit.is_none() {
                self.signalled.take()
            } else {
                None
            };
            #[cfg(feature = "fault-injection")]
            let lost = LOSE_NEXT.with(|next| next.replace(false));
            #[cfg(feature = "fault-injection")]
            let injected = FAIL_NEXT.with(|next| next.replace(false)) || lost;
            if let Some(on_done) = on_done {
                let heads = Flushed(flushed.clone());
                let loss = std::sync::Arc::clone(&self.loss);
                let copies = behind.clone();
                let handler = block2::RcBlock::new(
                    move |buffer: core::ptr::NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                        // SAFETY: Metal hands the handler a live reference to
                        // the command buffer it is about to retire, valid for
                        // the length of this call.
                        let buffer = unsafe { buffer.as_ref() };
                        // The queue retired every flushed head before this
                        // tail, so their verdicts are in.
                        let refused = heads
                            .0
                            .iter()
                            .find_map(|head| head.error())
                            .or_else(|| buffer.error());
                        let ended = refused.clone();
                        let refused = refused.map(|error| error.localizedDescription().to_string());
                        let refused = copies.iter().find_map(Ran::unlanded).or(refused);
                        #[cfg(feature = "fault-injection")]
                        let refused = if injected {
                            Some(INJECTED.to_string())
                        } else {
                            refused
                        };
                        // (the frame's own answer first)
                        on_done(refused);
                        if let Some(error) = ended {
                            loss.ask(&error);
                        }
                        #[cfg(feature = "fault-injection")]
                        if lost {
                            loss.say(INJECTED);
                        }
                    },
                );
                // SAFETY: `addCompletedHandler:` copies the block, so the
                // `RcBlock` may be dropped at the end of this scope; the
                // closure owns everything it touches and is `Send`.
                unsafe {
                    self.buffer
                        .get_mut()
                        .addCompletedHandler(block2::RcBlock::as_ptr(&handler));
                }
            }
            Ok(Pending {
                loss: std::sync::Arc::clone(&self.loss),
                buffer: self.commit_buffer()?,
                flushed,
                behind,
                landing,
                #[cfg(feature = "fault-injection")]
                injected,
            })
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            let _ = self.encoder.take();
            Err(Fault::Deviceless)
        }
    }
}

impl Drop for Frame {
    fn drop(&mut self) {
        #[cfg(target_vendor = "apple")]
        {
            self.end_pass();
            // What it may commit below reads tiles mapped for it: they land
            // first (a batch that never lands is said by the next settle).
            if let Some(sparse) = &self.sparse {
                let _ = sparse.settle();
            }
            // A buffer enqueued behind a TP exchange holds every buffer after
            // it in the queue until it is committed: a frame dropped past an
            // exchange (its step refused while encoding) still hands it to
            // the group, which commits it once the peers published or the
            // group is poisoned. What it runs is the refused step's, read by
            // no one.
            if let Some(gate) = self.gate.get_mut().take() {
                gate.seal(self.buffer.get_mut().clone());
            } else if self.fenced.get() {
                // A fence a host waiter watches (a host-bridged collective's,
                // a held fill's) in a buffer never committed would hold the
                // waiter, and every job queued behind it, forever: the
                // buffer is committed all the same, and what it runs is the
                // refused step's, read by no one.
                let buffer = self.buffer.get_mut();
                if matches!(
                    buffer.status(),
                    MTLCommandBufferStatus::NotEnqueued | MTLCommandBufferStatus::Enqueued
                ) {
                    buffer.commit();
                }
            }
        }
    }
}

/// Flushed heads a completion handler reads the verdicts of.
#[cfg(target_vendor = "apple")]
struct Flushed(Vec<Retained<ProtocolObject<dyn MTLCommandBuffer>>>);

// SAFETY: the handler only reads `error` off buffers already retired, which
// is documented safe from any thread.
#[cfg(target_vendor = "apple")]
unsafe impl Send for Flushed {}

// SAFETY: as for `Send`; nothing but `error` is read through a shared one.
#[cfg(target_vendor = "apple")]
unsafe impl Sync for Flushed {}

/// A command buffer of a copy, and how it ended.
#[cfg(target_vendor = "apple")]
#[derive(Clone)]
struct Ran {
    buffer: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    #[cfg(feature = "fault-injection")]
    injected: bool,
}

// SAFETY: only `status`, `error` and `waitUntilCompleted` are asked of the
// buffer, all documented safe from any thread.
#[cfg(target_vendor = "apple")]
unsafe impl Send for Ran {}

// SAFETY: as for `Send`.
#[cfg(target_vendor = "apple")]
unsafe impl Sync for Ran {}

#[cfg(target_vendor = "apple")]
impl Ran {
    /// Why it did not land, once it ended.
    fn error(&self) -> Option<String> {
        #[cfg(feature = "fault-injection")]
        if self.injected {
            return Some(INJECTED.to_string());
        }
        let error = self.buffer.error()?;
        Some(error.localizedDescription().to_string())
    }

    /// [`Ran::error`], to a frame that reads what the copy wrote.
    fn unlanded(&self) -> Option<String> {
        (self.error()).map(|why| format!("a copy it reads did not land: {why}"))
    }
}

pub struct Pending {
    #[cfg(target_vendor = "apple")]
    loss: std::sync::Arc<Loss>,
    #[cfg(target_vendor = "apple")]
    buffer: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    /// The heads a flushed frame committed ahead of `buffer`.
    #[cfg(target_vendor = "apple")]
    flushed: Vec<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    /// The copies the frame answers for ([`Frame::behind`]).
    #[cfg(target_vendor = "apple")]
    behind: Vec<Ran>,
    /// A shared event `buffer` signals as its last command, and the value:
    /// what a wait reads before the buffer's completion. A pipeline stage's
    /// buffers were seen reported complete ~750 ms after the GPU ran their
    /// last command, in a fifth of its fires, while the event that command
    /// signalled was seen at once.
    #[cfg(target_vendor = "apple")]
    landing: Option<(
        Retained<ProtocolObject<dyn objc2_metal::MTLSharedEvent>>,
        u64,
    )>,
    /// Answers as failed whatever the device did ([`fail_next_frame`]).
    #[cfg(all(target_vendor = "apple", feature = "fault-injection"))]
    injected: bool,
    #[cfg(not(target_vendor = "apple"))]
    #[allow(dead_code)]
    buffer: (),
}

#[cfg(feature = "fault-injection")]
thread_local! {
    static FAIL_NEXT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static LOSE_NEXT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
#[cfg(feature = "fault-injection")]
thread_local! {
    static MOST_RESERVED: std::cell::Cell<u64> = const { std::cell::Cell::new(u64::MAX) };
}

/// Refuses every buffer of `bytes` or more this thread asks the device for,
/// until it is called again. A test seam only, under the `fault-injection`
/// feature, as [`fail_next_frame`].
#[cfg(feature = "fault-injection")]
pub fn refuse_buffers_from(bytes: u64) {
    MOST_RESERVED.with(|most| most.set(bytes));
}

#[cfg(feature = "fault-injection")]
thread_local! {
    static LATE_FILLS: std::cell::Cell<std::time::Duration> =
        const { std::cell::Cell::new(std::time::Duration::ZERO) };
}

/// Has this thread land the held fills only where it must, and `late` even
/// then, so a test sees the GPU run on past the awaits that do not wait.
/// A test seam only, under the `fault-injection` feature, as
/// [`fail_next_frame`].
#[cfg(feature = "fault-injection")]
pub fn land_fills_late(late: std::time::Duration) {
    LATE_FILLS.with(|fills| fills.set(late));
}

/// Whether the held fills are left for later ([`land_fills_late`]); where
/// they must land now (`wait`), it has waited as stated.
#[cfg(feature = "fault-injection")]
pub(crate) fn late_fills(wait: bool) -> bool {
    let late = LATE_FILLS.with(std::cell::Cell::get);
    if wait {
        std::thread::sleep(late);
    }
    !wait && !late.is_zero()
}

#[cfg(all(target_vendor = "apple", feature = "fault-injection"))]
const INJECTED: &str = "a failure injected by `fail_next_frame`";

/// Answers the next frame this thread commits ([`Frame::commit`],
/// [`Frame::commit_async`]) as failed, to its handler and to who waits for it,
/// whatever the device did: tests of what a failed
/// command buffer leaves, which a real device fault can't be made to give.
///
/// A test seam only, compiled under the `fault-injection` feature (off by
/// default; backend-metal's tests turn it on): a served binary has no such
/// path, and nothing in serving, no config, env var or protocol, reaches
/// it. Its flag is per thread and inert unless this is called there.
#[cfg(feature = "fault-injection")]
pub fn fail_next_frame() {
    FAIL_NEXT.with(|next| next.set(true));
}

/// [`fail_next_frame`], as one the system takes no more work after
/// ([`Context::on_loss`]).
#[cfg(feature = "fault-injection")]
pub fn lose_next_frame() {
    LOSE_NEXT.with(|next| next.set(true));
}

#[cfg(all(target_vendor = "apple", feature = "fault-injection"))]
thread_local! {
    static HOLD_NEXT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static HELD: RefCell<Option<Retained<ProtocolObject<dyn objc2_metal::MTLSharedEvent>>>> =
        const { RefCell::new(None) };
}

/// Holds the next frame this thread opens on the device until
/// [`release_held_frame`]: its first pass waits for the host, so a test can
/// stage the next frame while this one is genuinely still to run. A test
/// seam only, under the `fault-injection` feature, as [`fail_next_frame`].
#[cfg(all(target_vendor = "apple", feature = "fault-injection"))]
pub fn hold_next_frame() {
    HOLD_NEXT.with(|next| next.set(true));
}

/// Lets the frame [`hold_next_frame`] held run.
#[cfg(all(target_vendor = "apple", feature = "fault-injection"))]
pub fn release_held_frame() {
    use objc2_metal::MTLSharedEvent as _;
    if let Some(event) = HELD.with(|held| held.borrow_mut().take()) {
        event.setSignaledValue(1);
    }
}

/// Lets the frame [`hold_next_frame`] held run `after` from now, from a
/// thread of its own: a test whose own thread may wait on the device meanwhile
/// (a wait it means to show does not happen) is let go there, not hung.
#[cfg(all(target_vendor = "apple", feature = "fault-injection"))]
pub fn release_held_frame_after(after: std::time::Duration) -> std::thread::JoinHandle<()> {
    struct Held(Option<Retained<ProtocolObject<dyn objc2_metal::MTLSharedEvent>>>);
    // SAFETY: a shared event's signalled value is set from any thread; it is
    // what an event shared with the host is for.
    unsafe impl Send for Held {}
    let held = Held(HELD.with(|held| held.borrow_mut().take()));
    std::thread::spawn(move || {
        use objc2_metal::MTLSharedEvent as _;
        let held = held;
        std::thread::sleep(after);
        if let Some(event) = held.0.as_ref() {
            event.setSignaledValue(1);
        }
    })
}

// SAFETY: what a `Pending` does to its command buffer is `status`, `error`
// and `waitUntilCompleted`, all documented safe from any thread; encoding —
// the part that is not — is over before one exists.
unsafe impl Send for Pending {}

impl std::fmt::Debug for Pending {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Pending").finish()
    }
}

impl Pending {
    /// Its command buffers, as a frame behind it answers for them.
    #[cfg(target_vendor = "apple")]
    fn ran(&self) -> impl Iterator<Item = Ran> + '_ {
        (self.flushed.iter().chain([&self.buffer])).map(|buffer| Ran {
            buffer: buffer.clone(),
            #[cfg(feature = "fault-injection")]
            injected: self.injected,
        })
    }

    /// Whether it ended, and landed; `None` while it runs.
    pub(crate) fn ended(&self) -> Option<bool> {
        self.landed().then(|| self.wait().is_ok())
    }

    #[must_use]
    pub fn landed(&self) -> bool {
        #[cfg(target_vendor = "apple")]
        {
            use objc2_metal::MTLSharedEvent as _;
            self.landing
                .as_ref()
                .is_some_and(|(event, value)| event.signaledValue() >= *value)
                || matches!(
                    self.buffer.status(),
                    MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error
                )
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            true
        }
    }

    #[must_use]
    pub fn gpu_span_us(&self) -> (u64, u64) {
        #[cfg(target_vendor = "apple")]
        {
            // SAFETY: documented safe to read after completion; both are plain
            // `CFTimeInterval` getters.
            let start = self
                .flushed
                .first()
                .map_or_else(|| self.buffer.GPUStartTime(), |head| head.GPUStartTime());
            let end = self.buffer.GPUEndTime();
            ((start * 1e6) as u64, (end * 1e6) as u64)
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            (0, 0)
        }
    }

    /// Each command buffer of the frame, heads then tail: its GPU start and
    /// end on the host clock in µs, and its label.
    #[must_use]
    pub fn buffer_spans_us(&self) -> Vec<(u64, u64, String)> {
        #[cfg(target_vendor = "apple")]
        {
            self.flushed
                .iter()
                .chain([&self.buffer])
                .map(|b| {
                    let label = b.label().map(|l| l.to_string()).unwrap_or_default();
                    (
                        (b.GPUStartTime() * 1e6) as u64,
                        (b.GPUEndTime() * 1e6) as u64,
                        label,
                    )
                })
                .collect()
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            Vec::new()
        }
    }

    pub fn wait(&self) -> Result<()> {
        #[cfg(target_vendor = "apple")]
        {
            // The landing event where the frame signals one (or the buffer
            // done, as an errored one signals nothing past its fault); else
            // the buffer's completion.
            match &self.landing {
                Some((event, value)) => {
                    use objc2_metal::MTLSharedEvent as _;
                    while !self.landed() {
                        let _ = event.waitUntilSignaledValue_timeoutMS(*value, 10);
                    }
                }
                None => self.buffer.waitUntilCompleted(),
            }
            #[cfg(feature = "fault-injection")]
            if self.injected {
                return Err(Fault::Device {
                    call: "waitUntilCompleted",
                    why: INJECTED.to_string(),
                });
            }
            for copy in &self.behind {
                copy.buffer.waitUntilCompleted();
                if let Some(why) = copy.unlanded() {
                    return Err(Fault::Device {
                        call: "waitUntilCompleted",
                        why,
                    });
                }
            }
            for buffer in self.flushed.iter().chain([&self.buffer]) {
                if let Some(error) = buffer.error() {
                    self.loss.ask(&error);
                    return Err(Fault::Device {
                        call: "waitUntilCompleted",
                        why: error.localizedDescription().to_string(),
                    });
                }
            }
            Ok(())
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            Err(Fault::Deviceless)
        }
    }
}

#[cfg(target_vendor = "apple")]
pub(crate) fn threadgroup(
    pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
    lanes: [u32; 3],
) -> MTLSize {
    let width = pipeline.threadExecutionWidth().max(1);
    let total = pipeline.maxTotalThreadsPerThreadgroup().max(1);
    let x = width.min(lanes[0].max(1) as usize).max(1);
    let y = (total / x).min(lanes[1].max(1) as usize).max(1);
    let z = (total / (x * y)).min(lanes[2].max(1) as usize).max(1);
    MTLSize {
        width: x,
        height: y,
        depth: z,
    }
}

/// The threadgroup `fire` launches in: the one it states, else the widest
/// `pipeline` runs over its lanes. A stated group wider than the pipeline
/// runs is refused: Metal drops such a dispatch without a word, and the
/// kernel's writes never land.
#[cfg(target_vendor = "apple")]
pub(crate) fn group_of(
    pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
    fire: crate::kernels_metal::Fire,
) -> Result<MTLSize> {
    if fire.group == [0, 0, 0] {
        return Ok(threadgroup(pipeline, fire.lanes));
    }
    let group = MTLSize {
        width: fire.group[0].max(1) as usize,
        height: fire.group[1].max(1) as usize,
        depth: fire.group[2].max(1) as usize,
    };
    let threads = group.width * group.height * group.depth;
    let most = pipeline.maxTotalThreadsPerThreadgroup();
    if threads > most {
        return Err(Fault::Shader {
            file: fire.file,
            entrypoint: fire.entrypoint,
            why: format!(
                "the fire asks for {threads} threads a group and this device runs the pipeline at most {most}"
            ),
        });
    }
    Ok(group)
}

/// Without a stated version a library compiles as the default of the SDK the
/// app linked against, which can predate the MSL 4.0 some kernels need, so
/// name 4.0 wherever the OS has it (26 on both macOS and iOS).
#[cfg(target_vendor = "apple")]
pub(crate) fn compile_options() -> Retained<objc2_metal::MTLCompileOptions> {
    use objc2_foundation::{NSOperatingSystemVersion, NSProcessInfo};

    let options = objc2_metal::MTLCompileOptions::new();
    let msl4 =
        NSProcessInfo::processInfo().isOperatingSystemAtLeastVersion(NSOperatingSystemVersion {
            majorVersion: 26,
            minorVersion: 0,
            patchVersion: 0,
        });
    if msl4 {
        options.setLanguageVersion(objc2_metal::MTLLanguageVersion::Version4_0);
    }
    options
}

#[cfg(target_vendor = "apple")]
pub(crate) fn nsstring(text: &str) -> Retained<NSString> {
    NSString::from_str(text)
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    #[test]
    fn the_core_count_is_the_registrys_not_a_guess() {
        let ctx = super::Context::bind().expect("a Metal 4 device");
        let cores = super::super::iokit::gpu_cores().expect("the registry says");
        assert_eq!(ctx.cores(), Some(cores));
        assert_eq!(ctx.cores_from(), Some(super::CoresFrom::Registry));
        assert!(
            cores >= 7,
            "no Apple Silicon GPU has fewer than 7 cores: {cores}"
        );
    }

    /// The loss of the device is said once, after the frame that met it was
    /// answered, and to who asks after it; a frame that failed alone says none.
    #[test]
    #[cfg(feature = "fault-injection")]
    fn a_device_lost_is_said_once_its_frame_answered() {
        let device = super::Context::bind().expect("a device");
        let (says, said) = std::sync::mpsc::channel();
        let lost = says.clone();
        device.on_loss(std::sync::Arc::new(move |why| {
            let _ = lost.send(why);
        }));
        for seam in [
            super::fail_next_frame,
            super::lose_next_frame,
            super::lose_next_frame,
        ] {
            seam();
            let says = says.clone();
            let told = Box::new(move |_: Option<String>| {
                let _ = says.send("frame".to_string());
            });
            let frame = device.frame().expect("a frame");
            let frame = frame.commit_async(Some(told)).expect("commits");
            frame.wait().expect_err("it failed");
        }
        device.on_loss(std::sync::Arc::new(move |why| {
            let _ = says.send(why);
        }));
        drop(device);
        let said: Vec<String> = said.iter().collect();
        assert_eq!(said.len(), 5, "{said:?}");
        assert_eq!(said[4], said[2]);
        assert_eq!([&said[0], &said[1], &said[3]], ["frame"; 3]);
        assert!(said[2].contains("start it again"), "{}", said[2]);
    }

    /// Asked whether it stands, a device answers once by an empty frame's
    /// end: it lands, or says why not.
    #[test]
    #[cfg(feature = "fault-injection")]
    fn a_device_asked_answers_by_an_empty_frame() {
        let device = super::Context::bind().expect("a device");
        let asked = || {
            let (says, said) = std::sync::mpsc::channel();
            let told = move |refused| says.send(refused).expect("it is heard");
            device.ask(Box::new(told)).expect("it is asked");
            said.iter().collect::<Vec<Option<String>>>()
        };
        assert_eq!(asked(), [None]);
        super::fail_next_frame();
        assert!(matches!(&asked()[..], [Some(_)]));
        assert_eq!(asked(), [None], "it stands again");
    }

    /// A frame behind a copy that did not land is told failed, to its handler
    /// and to who waits for it; one behind a copy that did is not.
    #[test]
    #[cfg(feature = "fault-injection")]
    fn a_frame_answers_for_the_copy_it_is_behind() {
        let device = super::Context::bind().expect("a device");
        for fails in [true, false] {
            if fails {
                super::fail_next_frame();
            }
            let copy = device.frame().expect("a frame");
            let copy = copy.commit_async(None).expect("commits");
            let mut frame = device.frame().expect("a frame");
            frame.behind(&copy);
            let (says, said) = std::sync::mpsc::channel();
            let told = Box::new(move |refused: Option<String>| {
                let _ = says.send(refused);
            });
            let frame = frame.commit_async(Some(told)).expect("commits");
            assert_eq!(frame.wait().is_err(), fails);
            assert_eq!(said.recv().expect("told").is_some(), fails);
            assert_eq!(copy.ended(), Some(!fails));
        }
    }

    /// A frame's head waits, past the launches it is counted by, until what
    /// they read and write is mapped.
    #[test]
    fn a_head_waits_for_what_its_launches_were_given() {
        let device = super::Context::bind().expect("a device");
        let handles = crate::device::Handles::new();
        let pipelines = crate::device::Pipelines::new();
        let cell = crate::device::Buffer::zeroed(&device, 16).expect("a cell");
        let cell = crate::kernels_metal::Tensor::new(
            handles.bind(&cell, 0, 16).expect("bound"),
            1,
            4,
            poem_ir::Dtype::U32,
        );
        let frame = device.frame().expect("a frame");
        let mapped = std::cell::Cell::new(false);
        let answers = || mapped.get();
        let sink = crate::encode::Sink::new(&device, &frame, &pipelines, &handles)
            .flushing_after(1, &answers);
        let launch = || {
            crate::kernels_metal::runtime::resident::resident_groups(&sink, cell, cell, 1, 1)
                .expect("encodes");
            frame.flushed.borrow().len()
        };
        assert_eq!(
            [launch(), launch()],
            [0, 0],
            "the head went before its memory"
        );
        mapped.set(true);
        assert_eq!([launch(), launch()], [1, 1], "the head goes once");
        frame.commit().expect("commits");
    }
}

/// Declares `slabs` read and written through addresses in `encoder`'s
/// dispatches, so Metal tracks their hazards as a bound buffer's.
#[cfg(target_vendor = "apple")]
fn declare(encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>, slabs: &[super::alloc::Slab]) {
    for slab in slabs {
        encoder.useResource_usage(
            ProtocolObject::from_ref(&**slab),
            objc2_metal::MTLResourceUsage::Read | objc2_metal::MTLResourceUsage::Write,
        );
    }
}

/// What a load may take of the GPU ([`Context::load_memory`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LoadMemory {
    /// [`Context::working_set`].
    pub working_set: u64,
    /// The GPU memory in use before the load: every process's where the
    /// registry says ([`Self::system_wide`]), else this process's.
    pub used: u64,
    pub system_wide: bool,
}

/// [`Context::working_set`]'s rule: the operator's GPU wired limit where
/// set, else `recommended` less this process's host-resident memory beside
/// the `gpu` bytes Metal holds for it.
#[must_use]
pub fn derived_working_set(recommended: u64, gpu: u64) -> u64 {
    match wired_limit() {
        Some(limit) => limit,
        None => recommended.saturating_sub(host_resident(gpu)),
    }
}

/// The GPU's wired-memory limit the operator set (`sysctl
/// iogpu.wired_limit_mb`), in bytes; `None` at the system's default (0).
#[must_use]
pub fn wired_limit() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        let mut mb: i32 = 0;
        let mut len = std::mem::size_of::<i32>();
        // SAFETY: `iogpu.wired_limit_mb` is an int sysctl; `len` states the
        // out buffer's size and the call writes at most that many bytes.
        let rc = unsafe {
            libc::sysctlbyname(
                c"iogpu.wired_limit_mb".as_ptr(),
                (&raw mut mb).cast(),
                &raw mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        (rc == 0 && mb > 0).then(|| u64::try_from(mb).unwrap_or(0) << 20)
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

/// What this process holds on the host beside the `gpu` bytes Metal holds
/// for it: its physical footprint (which counts its GPU memory on unified
/// memory) less those. 0 where the footprint cannot be read: off macOS (iOS
/// offers no `proc_pid_rusage`).
#[must_use]
pub fn host_resident(gpu: u64) -> u64 {
    #[cfg(target_os = "macos")]
    {
        // SAFETY: `rusage_info_v2` is a plain C struct of integers, for
        // which all-zero bytes are a valid value.
        let mut info: libc::rusage_info_v2 = unsafe { std::mem::zeroed() };
        // SAFETY: `info` is a `rusage_info_v2`, the struct the
        // RUSAGE_INFO_V2 flavor writes, owned here for the call.
        let rc = unsafe {
            libc::proc_pid_rusage(libc::getpid(), libc::RUSAGE_INFO_V2, (&raw mut info).cast())
        };
        if rc == 0 {
            info.ri_phys_footprint.saturating_sub(gpu)
        } else {
            0
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = gpu;
        0
    }
}
