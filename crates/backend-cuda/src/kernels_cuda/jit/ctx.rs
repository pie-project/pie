#![allow(unsafe_code)]
use core::ffi::c_void;

use crate::kernels_cuda::error::Error;

use crate::kernels_cuda::jit::{ArgValue, Kernel, refuse};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Launch {
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub smem: u32,
    pub cooperative: bool,
    /// CTAs a cluster along x; 1 launches none.
    pub cluster: u32,
    /// Programmatic dependent launch: this kernel may start while the one
    /// before it on the stream finishes, and waits on it in-kernel
    /// (`griddepcontrol.wait`) before it reads anything that one wrote. Set
    /// only on a kernel that waits so (sm_90 and later).
    pub pdl: bool,
}

impl Launch {
    #[must_use]
    pub const fn flat(n: u32, block: u32) -> Self {
        let grid = if block == 0 { 0 } else { n.div_ceil(block) };
        Self {
            grid: [grid, 1, 1],
            block: [block, 1, 1],
            smem: 0,
            cooperative: false,
            cluster: 1,
            pdl: false,
        }
    }

    #[must_use]
    pub const fn per_row(rows: u32, block: u32) -> Self {
        Self {
            grid: [rows, 1, 1],
            block: [block, 1, 1],
            smem: 0,
            cooperative: false,
            cluster: 1,
            pdl: false,
        }
    }

    #[must_use]
    pub const fn grid(grid: [u32; 3], block: [u32; 3]) -> Self {
        Self {
            grid,
            block,
            smem: 0,
            cooperative: false,
            cluster: 1,
            pdl: false,
        }
    }

    #[must_use]
    pub const fn smem(mut self, bytes: u32) -> Self {
        self.smem = bytes;
        self
    }

    #[must_use]
    pub const fn cooperative(mut self) -> Self {
        self.cooperative = true;
        self
    }

    /// Launches `ctas` consecutive CTAs along x as one cluster; the grid's
    /// x must be a multiple of it.
    #[must_use]
    pub const fn cluster(mut self, ctas: u32) -> Self {
        self.cluster = ctas;
        self
    }

    /// Launches as a programmatic dependent of the stream's previous kernel
    /// where `on`; see [`Launch::pdl`].
    #[must_use]
    pub const fn programmatic(mut self, on: bool) -> Self {
        self.pdl = on;
        self
    }

    #[must_use]
    pub const fn empty(&self) -> bool {
        self.grid[0] == 0
            || self.grid[1] == 0
            || self.grid[2] == 0
            || self.block[0] == 0
            || self.block[1] == 0
            || self.block[2] == 0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fire {
    pub kernel: &'static Kernel,

    pub launch: Launch,
}

impl Fire {
    #[must_use]
    pub const fn at(kernel: &'static Kernel) -> Self {
        Self {
            kernel,
            launch: Launch::grid([0, 0, 0], [0, 0, 0]),
        }
    }

    #[must_use]
    pub const fn apply(mut self, launch: Launch) -> Self {
        self.launch = launch;
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Slabs(u32);

/// What names a slab: the arena it is one of ([`Slabs::id`]), its name, the
/// region that takes it (or `NO_REGION`), and the stream it is scoped to (0
/// where it is a region's).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SlabKey {
    pub arena: u32,
    pub name: &'static str,
    pub region: u32,
    pub scope: usize,
}

/// What a placed slab is aligned to.
pub const PLACED_ALIGN: usize = 256;

impl Slabs {
    pub const PROCESS: Slabs = Slabs(0);

    /// The arena a [`SlabKey`] names these slabs by.
    #[must_use]
    pub const fn id(self) -> u32 {
        self.0
    }

    /// The bytes `slabs` take laid one after another, each of `(key,
    /// bytes)` at [`PLACED_ALIGN`].
    #[must_use]
    pub fn placed_bytes(slabs: &[(SlabKey, usize)]) -> usize {
        slabs.iter().fold(0usize, |at, (_, bytes)| {
            at.saturating_add(bytes.next_multiple_of(PLACED_ALIGN))
        })
    }

    /// Lays `slabs` one after another from `base`: a take of one answers
    /// its place there, and nothing is allocated for it. A slab laid before
    /// is laid anew.
    ///
    /// # Safety
    ///
    /// `base` must be device memory of [`Slabs::placed_bytes`] bytes, zeroed,
    /// that the caller keeps backed for as long as the slabs' arenas live.
    pub unsafe fn place(base: *mut c_void, slabs: &[(SlabKey, usize)]) {
        #[cfg(feature = "cuda")]
        {
            crate::kernels_cuda::jit::device::place(base, slabs);
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (base, slabs);
        }
    }

    /// The bytes takes asked past what was placed for them (a slab not
    /// placed, or placed smaller) since the process began: each one a
    /// launch refused.
    #[must_use]
    pub fn unplaced_bytes() -> usize {
        #[cfg(feature = "cuda")]
        {
            crate::kernels_cuda::jit::device::unplaced_bytes()
        }
        #[cfg(not(feature = "cuda"))]
        {
            0
        }
    }

    #[must_use]
    pub fn open() -> Slabs {
        static NEXT: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(1);
        Slabs(NEXT.fetch_add(1, core::sync::atomic::Ordering::Relaxed))
    }

    /// # Safety
    ///
    /// `stream` must be a live CUDA stream that outlives every launch
    /// this context is used for.
    pub unsafe fn attach(self, stream: *mut c_void) {
        #[cfg(feature = "cuda")]
        {
            crate::kernels_cuda::jit::device::attach(self.0, stream);
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = stream;
        }
    }

    /// Forgets the slabs laid for these arenas; their memory is the placing
    /// caller's to free.
    ///
    /// # Safety
    ///
    /// Nothing reads the slabs again through these arenas: no `Ctx` carrying
    /// them fires after this, and no graph captured on their stream is
    /// replayed. A `Slabs` is `Copy`, so that is the caller's to keep across
    /// every copy.
    pub unsafe fn release(self) {
        #[cfg(feature = "cuda")]
        {
            crate::kernels_cuda::jit::device::release(self.0);
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Pad {
    pub rows: u32,
    pub bucket: u32,
}

impl Pad {
    /// The rows a kernel launches over for an operand of `rows` rows: the
    /// fire's rows are padded to the bucket, whatever axis they were read on.
    #[must_use]
    pub fn extent(self, rows: u32) -> u32 {
        if self.bucket > self.rows && rows == self.rows {
            self.bucket
        } else {
            rows
        }
    }
}

pub const NO_REGION: u32 = u32::MAX;

#[cfg(feature = "cuda")]
pub const SHARED_REGION: u32 = u32::MAX - 1;

pub struct Ctx {
    stream: *mut c_void,
    owner: *mut c_void,
    cublas: *mut c_void,
    comm: *mut c_void,
    /// This rank's place in its tensor-parallel group, for the launches
    /// that only need to know it (a vocab-sharded embed): a side stream's
    /// context carries it but no communicator, so collectives stay on the
    /// main stream.
    rank: Option<u32>,
    peers: Option<crate::kernels_cuda::collective::Peers>,
    slabs: Slabs,

    pad: core::cell::Cell<Pad>,

    stage: core::cell::Cell<u64>,
    region: core::cell::Cell<u32>,
    lane: core::cell::Cell<u32>,

    tuning: crate::kernels_cuda::tuning::Tuning,
    /// The device's measured product times (`crate::kernels_cuda::linear::routes`).
    routes: Option<std::sync::Arc<crate::kernels_cuda::linear::routes::Routes>>,
}

impl Ctx {
    /// # Safety
    ///
    /// `stream` must be a live CUDA stream that outlives this context.
    #[must_use]
    pub const unsafe fn on(stream: *mut c_void) -> Self {
        Self {
            stream,
            owner: stream,
            cublas: core::ptr::null_mut(),
            comm: core::ptr::null_mut(),
            rank: None,
            peers: None,
            slabs: Slabs::PROCESS,
            pad: core::cell::Cell::new(Pad { rows: 0, bucket: 0 }),
            stage: core::cell::Cell::new(0),
            region: core::cell::Cell::new(NO_REGION),
            lane: core::cell::Cell::new(0),
            tuning: crate::kernels_cuda::tuning::Tuning::DEFAULT,
            routes: None,
        }
    }

    /// Launches that run in `owner`'s order — a conditional body, captured
    /// on its own stream and replayed inside `owner`'s graph — share
    /// `owner`'s per-stream slabs, so what a load laid there serves them.
    #[must_use]
    pub const fn in_order_of(mut self, owner: *mut c_void) -> Self {
        self.owner = owner;
        self
    }

    #[must_use]
    pub const fn with_tuning(mut self, tuning: crate::kernels_cuda::tuning::Tuning) -> Self {
        self.tuning = tuning;
        self
    }

    pub fn set_tuning(&mut self, tuning: crate::kernels_cuda::tuning::Tuning) {
        self.tuning = tuning;
    }

    /// Lay the device's measured product times on this context.
    pub fn set_routes(
        &mut self,
        routes: std::sync::Arc<crate::kernels_cuda::linear::routes::Routes>,
    ) {
        self.routes = Some(routes);
    }

    /// The measured product times a load stated (`set_routes`).
    #[must_use]
    pub fn routes(&self) -> Option<&std::sync::Arc<crate::kernels_cuda::linear::routes::Routes>> {
        self.routes.as_ref()
    }

    #[must_use]
    pub const fn tuning(&self) -> crate::kernels_cuda::tuning::Tuning {
        self.tuning
    }

    #[must_use]
    pub const fn with_slabs(mut self, slabs: Slabs) -> Self {
        self.slabs = slabs;
        self
    }

    /// # Safety
    ///
    /// `handle` must be a live cuBLAS handle bound to this context's stream.
    #[must_use]
    pub const unsafe fn with_cublas(mut self, handle: *mut c_void) -> Self {
        self.cublas = handle;
        self
    }

    /// # Safety
    ///
    /// `comm` must be a live communicator that outlives this context.
    #[must_use]
    pub const unsafe fn with_comm(mut self, comm: *mut c_void) -> Self {
        self.comm = comm;
        self
    }

    /// # Safety
    ///
    /// Every pointer in `peers` must stay live, and mapped on this context's
    /// device, for as long as this context fires collectives.
    #[must_use]
    pub const unsafe fn with_peers(
        mut self,
        peers: crate::kernels_cuda::collective::Peers,
    ) -> Self {
        self.peers = Some(peers);
        self
    }

    #[must_use]
    pub const fn with_rank(mut self, rank: Option<u32>) -> Self {
        self.rank = rank;
        self
    }

    pub const fn set_rank(&mut self, rank: Option<u32>) {
        self.rank = rank;
    }

    #[must_use]
    pub const fn rank(&self) -> Option<u32> {
        self.rank
    }

    #[must_use]
    pub const fn peers(&self) -> Option<crate::kernels_cuda::collective::Peers> {
        self.peers
    }

    /// The stream whose order the launches run in ([`Ctx::in_order_of`]).
    #[must_use]
    pub const fn owner(&self) -> *mut c_void {
        self.owner
    }

    #[must_use]
    pub const fn stream(&self) -> *mut c_void {
        self.stream
    }

    /// The context's cuBLAS handle, set to sum a split K's partials in the
    /// compute type: cuBLAS's default adds them in a bf16 or f16 output's own
    /// type, and over a cancelling K that is off by percents (sm89 splits a
    /// hundred-row bf16 product so).
    pub fn cublas(&self, op: &'static str) -> Result<*mut c_void, Error> {
        if self.cublas.is_null() {
            // (a test's size-only walk multiplies nothing)
            if cfg!(test) && crate::kernels_cuda::sizing::active() {
                return Ok(self.cublas);
            }
            return Err(refuse(op, "this context carries no cuBLAS handle"));
        }
        #[cfg(feature = "cuda")]
        {
            use cudarc::cublas::sys::{cublasMath_t, cublasSetMathMode};
            // SAFETY: a live handle this context carries.
            let _ = unsafe {
                cublasSetMathMode(
                    self.cublas.cast(),
                    cublasMath_t::CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION,
                )
            };
        }
        Ok(self.cublas)
    }

    pub fn comm(&self, op: &'static str) -> Result<*mut c_void, Error> {
        if self.comm.is_null() {
            return Err(refuse(op, "this context carries no communicator"));
        }
        Ok(self.comm)
    }

    pub fn scratch(
        &self,
        op: &'static str,
        name: &'static str,
        bytes: usize,
    ) -> Result<*mut c_void, Error> {
        #[cfg(feature = "cuda")]
        {
            crate::kernels_cuda::jit::device::take(
                self.slabs.0,
                self.stream,
                name,
                self.region.get(),
                bytes,
            )
            .map_err(|fault| fault.at(op))
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (name, bytes);
            Err(crate::kernels_cuda::jit::runtimeless(op))
        }
    }

    /// The laid byte capacity of stream-scoped slab `name`, or `None` while
    /// sizing or when no slab was placed for it.
    #[must_use]
    pub fn scratch_stream_laid(&self, name: &'static str) -> Option<usize> {
        #[cfg(feature = "cuda")]
        {
            crate::kernels_cuda::jit::device::laid_bytes(self.slabs.0, self.owner, name, NO_REGION)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = name;
            None
        }
    }

    /// A slab one per stream, whatever region asks: for a tile a launch
    /// fills and the next launch on the same stream consumes, so a model
    /// with hundreds of such regions holds one tile a stream, not one a
    /// region.
    pub fn scratch_stream(
        &self,
        op: &'static str,
        name: &'static str,
        bytes: usize,
    ) -> Result<*mut c_void, Error> {
        #[cfg(feature = "cuda")]
        {
            crate::kernels_cuda::jit::device::take(self.slabs.0, self.owner, name, NO_REGION, bytes)
                .map_err(|fault| fault.at(op))
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (name, bytes);
            Err(crate::kernels_cuda::jit::runtimeless(op))
        }
    }

    /// [`Ctx::scratch_stream`] for counts a kernel leaves at zero between
    /// launches: a slab is laid zeroed, so every take finds them zero.
    pub fn scratch_stream_zeroed(
        &self,
        op: &'static str,
        name: &'static str,
        bytes: usize,
    ) -> Result<*mut c_void, Error> {
        #[cfg(feature = "cuda")]
        {
            crate::kernels_cuda::jit::device::take(self.slabs.0, self.owner, name, NO_REGION, bytes)
                .map_err(|fault| fault.at(op))
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (name, bytes);
            Err(crate::kernels_cuda::jit::runtimeless(op))
        }
    }

    pub fn scratch_shared(
        &self,
        op: &'static str,
        name: &'static str,
        bytes: usize,
    ) -> Result<*mut c_void, Error> {
        #[cfg(feature = "cuda")]
        {
            let region = SHARED_REGION.saturating_sub(self.lane.get().min(1 << 8));
            crate::kernels_cuda::jit::device::take(self.slabs.0, self.stream, name, region, bytes)
                .map_err(|fault| fault.at(op))
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (name, bytes);
            Err(crate::kernels_cuda::jit::runtimeless(op))
        }
    }

    #[must_use]
    pub const fn slabs(&self) -> Slabs {
        self.slabs
    }

    pub fn arm(&self, pad: Pad) {
        self.pad.set(pad);
    }

    pub fn disarm(&self) {
        self.pad.set(Pad::default());
    }

    pub fn arm_stage(&self, addr: u64) {
        self.stage.set(addr);
    }

    pub fn disarm_stage(&self) {
        self.stage.set(0);
    }

    pub fn arm_lane(&self, lane: u32) {
        self.lane.set(lane);
    }
    pub fn arm_region(&self, region: u32) {
        self.region.set(region);
    }

    pub fn disarm_region(&self) {
        self.region.set(NO_REGION);
    }

    #[must_use]
    pub fn stage(&self) -> ArgValue<'static> {
        ArgValue::Ptr(self.stage.get())
    }

    #[must_use]
    pub fn pad(&self) -> Pad {
        self.pad.get()
    }

    #[must_use]
    pub fn opaque_rows(&self, rows: i32) -> i32 {
        let Ok(stated) = u32::try_from(rows) else {
            return rows;
        };
        i32::try_from(self.pad.get().extent(stated))
            .unwrap_or(rows)
            .max(rows)
    }

    #[allow(clippy::unused_self)]
    #[must_use]
    pub fn multiprocessors(&self) -> Option<u32> {
        #[cfg(feature = "cuda")]
        {
            crate::kernels_cuda::jit::device::multiprocessors()
        }
        #[cfg(not(feature = "cuda"))]
        {
            None
        }
    }

    /// The dynamic shared memory one block may opt into on this device.
    #[allow(clippy::unused_self)]
    #[must_use]
    pub fn smem_per_block_optin(&self) -> Option<u32> {
        #[cfg(feature = "cuda")]
        {
            crate::kernels_cuda::jit::device::max_shared_memory_per_block_optin()
        }
        #[cfg(not(feature = "cuda"))]
        {
            None
        }
    }

    /// Whether a block asking `bytes` of dynamic shared memory can launch
    /// here; true where the device does not say.
    #[must_use]
    pub fn smem_fits(&self, bytes: u32) -> bool {
        self.smem_per_block_optin().is_none_or(|max| bytes <= max)
    }

    /// The shared memory one SM holds across its resident blocks.
    #[allow(clippy::unused_self)]
    #[must_use]
    pub fn smem_per_sm(&self) -> Option<u32> {
        #[cfg(feature = "cuda")]
        {
            crate::kernels_cuda::jit::device::max_shared_memory_per_sm()
        }
        #[cfg(not(feature = "cuda"))]
        {
            None
        }
    }

    pub fn fire(&self, op: &'static str, fire: Fire, args: &[ArgValue]) -> Result<(), Error> {
        if fire.kernel.root.is_none() {
            return Err(refuse(
                op,
                format!("no carried unit is named `{}`", fire.kernel.file),
            ));
        }
        if fire.launch.empty() {
            return Err(refuse(op, "the grid is empty"));
        }
        if trace_fires() {
            let now = std::time::Instant::now();
            let gap = {
                static LAST: std::sync::Mutex<Option<std::time::Instant>> =
                    std::sync::Mutex::new(None);
                let mut last = LAST.lock().expect("last lock poisoned");
                let gap = last.map_or(0, |at| now.duration_since(at).as_micros());
                *last = Some(now);
                gap
            };
            eprintln!("fire: {gap} {op} {}", fire.kernel.name);
        }
        self.issue(op, fire.kernel, fire.launch, args)?;
        // A size-only walk launches nothing.
        if COUNTING.load(std::sync::atomic::Ordering::Relaxed)
            && !crate::kernels_cuda::sizing::active()
        {
            *FIRES
                .lock()
                .expect("fire count lock poisoned")
                .entry(op)
                .or_insert(0) += 1;
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn issue(
        &self,
        op: &'static str,
        kernel: &'static Kernel,
        launch: Launch,
        args: &[ArgValue],
    ) -> Result<(), Error> {
        // During a size-only walk (`crate::kernels_cuda::sizing`):
        // - If `kernel` is already resolved on this device, verify its ABI
        //   immediately at zero compile cost.
        // - Otherwise, record `(op, kernel, arg_widths)` so `validate_footprint`
        //   compiles the full set in one parallel chunked `load_batch` and
        //   checks every recorded call's resolution and ABI arity/widths before
        //   arming starts.
        if crate::kernels_cuda::sizing::active() {
            if let Some(cached) = kernel.try_resolved() {
                let resolved = cached.as_ref().map_err(|why| unfireable(op, kernel, why))?;
                if let Some(why) = mismatch(&resolved.params, args) {
                    return Err(refuse(op, format!("`{}`: {why}", kernel.name)));
                }
            } else {
                let widths: Vec<usize> = args.iter().map(|a| a.width()).collect();
                crate::kernels_cuda::sizing::record_call(op, kernel, widths);
            }
            crate::kernels_cuda::sizing::counted();
            return Ok(());
        }
        let fresh = kernel.try_resolved().is_none();
        let resolved = match kernel.resolve() {
            Ok(resolved) => resolved,
            Err(why) => return Err(unfireable(op, kernel, &why)),
        };
        // A kernel no walk resolved, first resolved at its launch, has its
        // local memory laid before it fires, and said by name where that
        // grows what the load laid.
        #[cfg(not(feature = "rocm"))]
        if fresh {
            crate::program::compile::function_local(resolved.function)
                .and_then(|need| {
                    crate::kernels_cuda::sizing::reserve_most([(kernel.name, need)], true)
                })
                .map_err(|why| Error::Backend {
                    op,
                    detail: format!("`{}`: {why}", kernel.name),
                })?;
        }
        #[cfg(feature = "rocm")]
        let _ = fresh;

        if let Some(why) = mismatch(&resolved.params, args) {
            return Err(refuse(op, format!("`{}`: {why}", kernel.name)));
        }
        let mut bound = crate::kernels_cuda::jit::abi::Bound::new(args);

        // SAFETY: `resolved.function` lives for the process (the cache
        // leaks it) and was loaded in the context `resolve` bound to this
        // thread; `self.stream` is live by `Ctx::on`'s contract. `bound`
        // owns one slot per argument and outlives the call, and `mismatch`
        // held the arguments to the kernel's parameters, so the driver reads
        // no slot past its value. That every pointer among them is a live
        // device address is not checked here: `fire` takes it on trust from
        // its caller.
        let fired = unsafe {
            crate::kernels_cuda::jit::launch::issue(
                resolved.function,
                launch,
                bound.slots_mut(),
                self.stream,
            )
        };
        match fired {
            Ok(()) => Ok(()),
            Err(why) => Err(unfireable(op, kernel, &why)),
        }
    }

    #[cfg(not(feature = "cuda"))]
    #[allow(clippy::unused_self, clippy::needless_pass_by_value)]
    fn issue(
        &self,
        op: &'static str,
        _kernel: &'static Kernel,
        _launch: Launch,
        _args: &[ArgValue],
    ) -> Result<(), Error> {
        Err(crate::kernels_cuda::jit::runtimeless(op))
    }
}

/// Why `args` cannot fill a kernel whose parameters are `params` bytes each,
/// or `None` when each argument is exactly its parameter's width.
#[cfg(any(feature = "cuda", test))]
fn mismatch(params: &[usize], args: &[ArgValue]) -> Option<String> {
    if params.len() != args.len() {
        return Some(format!(
            "the kernel takes {} parameters and the fire passes {}",
            params.len(),
            args.len()
        ));
    }
    for (at, (&size, arg)) in params.iter().zip(args).enumerate() {
        if arg.width() != size {
            return Some(format!(
                "parameter {at} is {size} bytes and the fire passes {} of {}",
                arg.kind(),
                arg.width()
            ));
        }
    }
    None
}

/// Turns on, for this process, the count [`fires`] reads: each fire an op
/// issues (eagerly or into a capture), so a test can tell a fused kernel
/// that took its fire from one that declined to its primitives.
pub fn count_fires() {
    COUNTING.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// The fires `op` has issued since [`count_fires`]; 0 before it.
#[must_use]
pub fn fires(op: &str) -> u64 {
    FIRES
        .lock()
        .expect("fire count lock poisoned")
        .get(op)
        .copied()
        .unwrap_or(0)
}

/// Every op's fires since [`count_fires`], by op: what a test compares
/// across two loads that should fire alike.
#[must_use]
pub fn fire_counts() -> std::collections::BTreeMap<&'static str, u64> {
    FIRES.lock().expect("fire count lock poisoned").clone()
}

static COUNTING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static FIRES: std::sync::Mutex<std::collections::BTreeMap<&'static str, u64>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Width-only ABI check used by [`crate::kernels_cuda::sizing::validate_footprint`] after
/// parallel batch compilation.
#[cfg(feature = "cuda")]
pub(crate) fn mismatch_widths(params: &[usize], widths: &[usize]) -> Option<String> {
    if params.len() != widths.len() {
        return Some(format!(
            "the kernel takes {} parameters and the fire passes {}",
            params.len(),
            widths.len()
        ));
    }
    for (at, (&size, &width)) in params.iter().zip(widths).enumerate() {
        if width != size {
            return Some(format!(
                "parameter {at} is {size} bytes and the fire passes {width}"
            ));
        }
    }
    None
}

/// A device instantiation that will not fire (it does not compile, its
/// module does not load, or its launch is refused): a fault naming the op,
/// the unit and the instantiation, never a fallback that serves in its place.
#[cfg(feature = "cuda")]
pub(crate) fn unfireable_pub(
    op: &'static str,
    kernel: &Kernel,
    why: &crate::kernels_cuda::jit::Fault,
) -> Error {
    unfireable(op, kernel, why)
}

#[cfg(feature = "cuda")]
fn unfireable(op: &'static str, kernel: &Kernel, why: &crate::kernels_cuda::jit::Fault) -> Error {
    Error::Backend {
        op,
        detail: format!("`{}` {} will not fire: {why}", kernel.file, kernel.name),
    }
}

fn trace_fires() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PIE_CUDA_TRACE_FIRES").is_some_and(|v| v == "1"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bare() -> Ctx {
        // SAFETY: no method called here fires, so the null stream is never
        // handed to the runtime.
        unsafe { Ctx::on(core::ptr::null_mut()) }
    }

    #[test]
    fn ctx_every_case() {
        an_unarmed_context_quantizes_nothing();
        the_full_fires_extent_rounds_up_to_the_bucket();
        disarming_puts_the_extent_back_the_way_the_fire_found_it();
    }

    fn an_unarmed_context_quantizes_nothing() {
        let ctx = bare();
        for rows in [0, 1, 3, 9, 4096] {
            assert_eq!(
                ctx.opaque_rows(rows),
                rows,
                "a context no fire armed hands back the extent it was given"
            );
        }
    }

    fn the_full_fires_extent_rounds_up_to_the_bucket() {
        let ctx = bare();
        ctx.arm(Pad {
            rows: 9,
            bucket: 16,
        });
        assert_eq!(
            ctx.opaque_rows(9),
            16,
            "an Always launch is handed the fire's rows and computes the bucket's"
        );
    }

    fn disarming_puts_the_extent_back_the_way_the_fire_found_it() {
        let ctx = bare();
        ctx.arm(Pad {
            rows: 9,
            bucket: 16,
        });
        ctx.disarm();
        assert_eq!(
            ctx.opaque_rows(9),
            9,
            "the pad is the fire's, and the stream outlives the fire"
        );
    }

    #[test]
    fn a_fire_is_held_to_its_kernels_parameters() {
        let args = [ArgValue::F32(2.0), ArgValue::Ptr(0), ArgValue::I32(3)];
        assert_eq!(mismatch(&[4, 8, 4], &args), None, "every width matches");
        assert!(
            mismatch(&[4, 8, 4, 8], &args).is_some_and(|why| why.contains("takes 4")),
            "a missing argument would have the driver read past the slots"
        );
        assert!(
            mismatch(&[4, 8, 8], &args).is_some_and(|why| why.contains("parameter 2")),
            "an i32 into an 8-byte parameter is refused"
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn size_walk_fire_surfaces_abi_and_resolve_errors() {
        if !crate::device::present() {
            eprintln!("skipping: no CUDA device on this machine");
            return;
        }
        if !crate::kernels_cuda::jit::nvrtc::nvrtc_is_here() {
            return;
        }
        // 1. Unresolvable symbol recorded during size-walk is caught by
        //    `validate_footprint` with exact `op` and kernel name context.
        let broken = crate::kernels_cuda::jit::kernel(
            "elemwise/pointwise.cu",
            "definitely_does_not_exist_symbol_xyz",
        );
        assert!(broken.root.is_some(), "carried unit must exist");
        let ctx = bare();
        let launch = Launch::per_row(1, 32);
        crate::kernels_cuda::sizing::begin();
        let _ = ctx.fire(
            "test.broken_sym",
            Fire {
                kernel: broken,
                launch,
            },
            &[],
        );
        let fp = crate::kernels_cuda::sizing::end();
        let err = crate::kernels_cuda::sizing::validate_footprint(&fp)
            .expect_err("validate_footprint must reject unresolvable kernel");
        assert!(
            err.to_string().contains("test.broken_sym")
                && err
                    .to_string()
                    .contains("definitely_does_not_exist_symbol_xyz"),
            "expected op + kernel name in error, got: {err}"
        );

        // 2. Valid kernel with wrong argument arity during size-walk is caught
        //    by `validate_footprint` AND immediately on subsequent size-walks
        //    once cached!
        let silu = crate::kernels_cuda::jit::kernel(
            "elemwise/pointwise.cu",
            "::pie::elemwise::residual_add_vec8",
        );
        assert!(silu.root.is_some());
        crate::kernels_cuda::sizing::begin();
        let first = ctx.fire(
            "test.bad_arity",
            Fire {
                kernel: silu,
                launch,
            },
            &[],
        );
        let fp2 = crate::kernels_cuda::sizing::end();
        let abi_err = match first {
            Err(e) => e,
            Ok(()) => crate::kernels_cuda::sizing::validate_footprint(&fp2)
                .expect_err("validate_footprint must catch ABI arity mismatch"),
        };
        assert!(
            abi_err.to_string().contains("test.bad_arity")
                && abi_err.to_string().contains("parameters"),
            "expected ABI arity error, got: {abi_err}"
        );

        // Now that `silu` is resolved on-device, even a direct `ctx.fire` in
        // sizing mode catches the ABI mismatch immediately.
        crate::kernels_cuda::sizing::begin();
        let immediate = ctx.fire(
            "test.bad_arity_cached",
            Fire {
                kernel: silu,
                launch,
            },
            &[],
        );
        let _ = crate::kernels_cuda::sizing::end();
        assert!(
            immediate.is_err(),
            "cached kernel must reject ABI mismatch immediately during size-walk"
        );
    }
}
