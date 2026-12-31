//! The device the kernel tests fire on, the first device (a software
//! one such as lavapipe will do): rows up and down as bf16 or f32, a frame
//! the kernels fire into, and the comparison with an f64 host reference
//! every test shares.

use crate::backend::{ALLOWANCE, Buffer, Context, DeviceBoot, Handles, Pipelines, Sink};

pub fn bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

pub fn widen(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << 16)
}

/// A small deterministic stream in `[-2, 2)`.
pub fn noise(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0
        })
        .collect()
}

/// The boot of a test that reads no device rates (it fires kernels itself, or
/// its load states its own profiles): the backend's default, which times
/// nothing.
pub fn bare_boot() -> DeviceBoot {
    open(false);
    DeviceBoot::default()
}

/// The boot every suite load takes: the backend's default with a profiles
/// directory of this test process's own ([`profiles`]), so a load reads the
/// device's measured `[rates]` (and keeps what it measures) instead of the
/// checked-in profiles alone, which leave an unprofiled device (a phone's
/// GPU) with no roofline rates, and reads nothing an earlier run, or pie's
/// own loads (`<cache_dir>`), left there.
///
/// Every device a test opens is booted by this, so the calling test is
/// counted among the tests holding a device until it ends ([`sole`]); it
/// waits here while another test holds the process's devices alone.
pub fn device_boot() -> DeviceBoot {
    let profiles = profiles().to_path_buf();
    open(false);
    let boot = DeviceBoot::default();
    crate::backend::asked_of(DeviceBoot {
        profiles: Some(profiles),
        // (a tab's road takes the matmul kernels each load times, which round
        // apart: untimed, two loads take the same)
        measure: match backend_gpu::plugins::tab_road() {
            true => engine::rates::Measuring::Skip,
            false => boot.measure,
        },
        ..boot
    })
}

/// `boot` for a load whose test fires the lanes and rows its budgets state
/// straight at the engine, as no runtime does: the load lays its fires to
/// those rows (`DeviceBoot::fires_stated`) in place of the fire-top rule's fire
/// top, which for a model with no weight to read is its narrowest rung (one
/// row, one lane), since every rung is then wholly efficient.
pub fn fires_stated(boot: DeviceBoot) -> DeviceBoot {
    DeviceBoot {
        fires_stated: true,
        ..boot
    }
}

/// The submit bound the process's rates step measures under ([`profiles`]):
/// the roomy one the bounded loads state (`runtime::fold`), so every key a
/// bounded load weighs by is measured, and no point is past it.
const MEASURED_UNDER: std::time::Duration = std::time::Duration::from_secs(2);

/// The profiles directory of this test process, fresh: what a load reads
/// from it is what this process measured, never what an earlier run left
/// (its kernel curves and picks, its rates), so a run answers as a clean
/// one does. The device's rates are measured into it once, as the first test
/// asks for them, with the process's devices held alone: a rates step timed
/// beside other tests' fires drops points past its bound and misses keys.
/// Each model's kernel curves are measured at its first load, and kept for
/// the process's later loads. Under the target's temp directory, a directory
/// a process; those of processes no longer running are removed (where `/proc`
/// says which run).
#[allow(
    clippy::disallowed_methods,
    reason = "the lock guards no state, so a holder that panicked left none half-written"
)]
pub fn profiles() -> &'static std::path::Path {
    static DIR: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();
    if let Some(dir) = DIR.get() {
        return dir;
    }
    // Held before the step's turn is taken: a test alone on the device
    // ([`sole`]) takes that turn while another waits here.
    let _alone = OPENED.with(|opened| match opened.borrow().as_ref() {
        Some(Opened::Sole(_)) => None,
        Some(Opened::Shared(_)) => {
            panic!("a test takes a load's boot before it opens a device or takes its share")
        }
        None => Some(
            DEVICES
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        ),
    });
    DIR.get_or_init(|| {
        // A suite built on another machine (a phone's) has no such path:
        // `PIE_SUITE_TMPDIR` states one.
        let root = std::env::var_os("PIE_SUITE_TMPDIR")
            .map_or_else(
                || env!("CARGO_TARGET_TMPDIR").into(),
                std::path::PathBuf::from,
            )
            .join(format!("pie-{}-profiles", crate::backend::NAME));
        #[cfg(target_os = "linux")]
        for entry in std::fs::read_dir(&root).into_iter().flatten().flatten() {
            let gone = entry
                .file_name()
                .to_str()
                .and_then(|pid| pid.parse::<u32>().ok())
                .is_some_and(|pid| !std::path::Path::new(&format!("/proc/{pid}")).exists());
            if gone {
                let _ = std::fs::remove_dir_all(entry.path());
            }
        }
        let dir = root.join(std::process::id().to_string());
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("the test process's profiles directory");
        let boot = DeviceBoot {
            profiles: Some(dir.clone()),
            submit_bound: Some(MEASURED_UNDER),
            ..DeviceBoot::default()
        };
        // No device: no rates, and no test that would read them runs.
        if let Err(why) =
            <crate::backend::Api as backend_gpu::serve::Serve>::open(&boot, ALLOWANCE, None)
        {
            eprintln!("the process's rates step: {why}");
        }
        dir
    })
}

/// How many parts the harness cuts the device into. A test that loads a
/// model takes one part, its share ([`share`]), and every load it makes
/// takes no more than that; one part is left to the kernel tests (a few
/// small buffers each) and the drivers. So at most `SHARES - 1` tests hold
/// a model at once, whatever the harness's thread count, and their loads
/// never collide: each sizes its pool within its share, not within what the
/// device has left when it loads (which a load beside it then takes).
pub const SHARES: u64 = 4;

/// The tests holding a share now, whether one of them holds the device
/// alone ([`alone`]), and the signal one gave its share back.
struct Holders {
    count: u64,
    alone: bool,
}

static HOLDERS: std::sync::Mutex<Holders> = std::sync::Mutex::new(Holders {
    count: 0,
    alone: false,
});
static FREED: std::sync::Condvar = std::sync::Condvar::new();

/// A test's share, held by its thread until the test ends; `alone` where
/// the test holds the whole device.
struct Held {
    alone: bool,
}

impl Drop for Held {
    #[allow(
        clippy::disallowed_methods,
        reason = "the counts change whole; a test that panicked holding them leaves the next one its run"
    )]
    fn drop(&mut self) {
        let mut holders = HOLDERS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        holders.count -= 1;
        holders.alone &= !self.alone;
        // Waiters wait on different conditions (a free share, an empty
        // device): each looks again.
        FREED.notify_all();
    }
}

thread_local! {
    static HELD: std::cell::RefCell<Option<Held>> = const { std::cell::RefCell::new(None) };
    static OPENED: std::cell::RefCell<Option<Opened>> = const { std::cell::RefCell::new(None) };
}

/// The process's devices: a test holding one (or a share, under which it
/// may open one) reads this gate until it ends; a test holding them all
/// alone ([`sole`]) writes it.
static DEVICES: std::sync::RwLock<()> = std::sync::RwLock::new(());

/// The calling test's hold on [`DEVICES`], kept by its thread until the
/// test ends.
enum Opened {
    Shared(#[allow(dead_code)] std::sync::RwLockReadGuard<'static, ()>),
    Sole(#[allow(dead_code)] std::sync::RwLockWriteGuard<'static, ()>),
}

/// Takes the calling test's hold on the process's devices, unless it holds
/// one already: shared, or where `sole` every device alone.
#[allow(
    clippy::disallowed_methods,
    reason = "the lock guards no state, so a holder that panicked left none half-written"
)]
fn open(sole: bool) {
    OPENED.with(|opened| {
        let mut opened = opened.borrow_mut();
        if let Some(held) = opened.as_ref() {
            assert!(
                matches!(held, Opened::Sole(_)) || !sole,
                "a test takes the process's devices alone before it opens one"
            );
            return;
        }
        *opened = Some(if sole {
            Opened::Sole(
                DEVICES
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner),
            )
        } else {
            Opened::Shared(
                DEVICES
                    .read()
                    .unwrap_or_else(std::sync::PoisonError::into_inner),
            )
        });
    });
}

/// The calling test holds every device of the process alone until it ends:
/// it waits until no other test holds a device (or a share, under which it
/// may open one), and no test opens one meanwhile. For a test that reads
/// what the driver holds for the process (`Context::outside`): the driver
/// reports its usage a process, every device of it summed, so another
/// test's device opening, building pipelines, reserving or closing beside
/// this one's would read as this one's. Call this first, before any load.
pub fn sole() {
    open(true);
}

/// Takes the calling test's share, once `free` says the holders leave room
/// for it, unless it holds one already.
#[allow(
    clippy::disallowed_methods,
    reason = "the counts change whole; a test that panicked holding them leaves the next one its run"
)]
fn take(alone: bool, free: impl Fn(&Holders) -> bool) {
    HELD.with(|held| {
        let mut held = held.borrow_mut();
        if let Some(held) = held.as_ref() {
            assert!(
                held.alone || !alone,
                "a test takes the device alone before any load takes its share"
            );
            return;
        }
        let mut holders = HOLDERS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while !free(&holders) {
            holders = FREED
                .wait(holders)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        holders.count += 1;
        holders.alone = alone;
        *held = Some(Held { alone });
    });
}

/// The bytes of one share: a [`SHARES`]th of what the device states it has
/// to a load that states no budget (read once, as the first share is
/// taken, before any model stands), no more than the harness states a
/// test's load takes (`ALLOWANCE`); `None` where neither is stated.
fn share_bytes() -> Option<u64> {
    static BYTES: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| {
        let read = Context::bind(&bare_boot(), engine::Allowance::WHOLE)
            .ok()
            .map(|device| backend_gpu::backend::Context::capacity(&device) / SHARES);
        match (read, ALLOWANCE.budget) {
            (Some(read), Some(stated)) => Some(read.min(stated)),
            (read, stated) => read.or(stated),
        }
    })
}

/// The device allowance of a load of the calling test: its share of the
/// device. The test takes its share (waiting while `SHARES - 1` other tests
/// hold theirs, or one holds the device [`alone`]) where it holds none yet, and holds it until it ends; every
/// load it makes then takes the same share. Take it before
/// `model_logits::loading`, which a test holding a share waits on.
pub fn share() -> engine::Allowance {
    open(false);
    take(false, |holders| {
        !holders.alone && holders.count < SHARES - 1
    });
    engine::Allowance {
        budget: share_bytes(),
    }
}

/// The variable that asked this run for a device: the Vulkan loader pointed
/// at a driver (`VK_ICD_FILENAMES`, `VK_DRIVER_FILES`), as our runs on a
/// card and CI's lavapipe jobs set it. `None` on a machine with nothing
/// asked of it.
pub fn asked() -> Option<&'static str> {
    ["VK_ICD_FILENAMES", "VK_DRIVER_FILES"]
        .into_iter()
        .find(|var| std::env::var_os(var).is_some_and(|v| !v.is_empty()))
}

/// The device `boot` binds; `None` where none comes up and none was
/// [`asked`] for (the test skips). A device asked for that does not come up
/// fails the test: a skip there would pass it unrun.
pub fn bound(boot: &DeviceBoot) -> Option<Context> {
    match Context::bind(boot, ALLOWANCE) {
        Ok(device) => Some(device),
        Err(why) => match asked() {
            Some(var) => panic!("a device was asked for (`{var}`), and none binds: {why}"),
            None => None,
        },
    }
}

pub struct Gpu {
    pub device: Context,
    handles: Handles,
    pipelines: Pipelines,
    held: Vec<Buffer>,
}

impl Gpu {
    pub fn open() -> Option<Gpu> {
        Gpu::booted(&bare_boot())
    }

    /// The device `boot` binds, as [`bound`] answers it.
    pub fn booted(boot: &DeviceBoot) -> Option<Gpu> {
        let device = bound(boot)?;
        Some(Gpu {
            device,
            handles: Handles::new(),
            pipelines: Pipelines::new(),
            held: Vec::new(),
        })
    }

    /// A device that gives a workgroup `bytes` of memory; `None` where the
    /// test skips.
    pub fn giving(bytes: u32) -> Option<Gpu> {
        Gpu::booted(&DeviceBoot {
            max_workgroup_bytes: Some(bytes),
            ..bare_boot()
        })
    }

    /// The narrowest subgroup the device runs (0 without subgroups).
    pub fn subgroup(&self) -> u32 {
        crate::backend::subgroup(&self.device)
    }

    /// Whether the device has cooperative matrices.
    pub fn coopmat(&self) -> bool {
        crate::backend::coopmat(&self.device)
    }

    /// Whether it multiplies cooperative matrices of bf16.
    pub fn coopmat_bf16(&self) -> bool {
        crate::backend::coopmat_bf16(&self.device)
    }

    /// `values` as bf16 rows; returns the buffer's handle and the values the
    /// device holds (rounded).
    pub fn up(&mut self, values: &[f32]) -> (u32, Vec<f32>) {
        let halves: Vec<u16> = values.iter().map(|v| bf16(*v)).collect();
        let bytes: Vec<u8> = halves.iter().flat_map(|h| h.to_le_bytes()).collect();
        let mut buf = Buffer::zeroed(
            &self.device,
            bytes.len() as u64,
            backend_gpu::books::owners::TEST,
        )
        .expect("a buffer");
        buf.write(0, &bytes).expect("written");
        let handle = self.handles.bind(&buf, 0, buf.bytes()).expect("bound");
        self.held.push(buf);
        (handle, halves.into_iter().map(widen).collect())
    }

    /// `values` as f32 rows.
    pub fn up_f32(&mut self, values: &[f32]) -> u32 {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut buf = Buffer::zeroed(
            &self.device,
            bytes.len() as u64,
            backend_gpu::books::owners::TEST,
        )
        .expect("a buffer");
        buf.write(0, &bytes).expect("written");
        let handle = self.handles.bind(&buf, 0, buf.bytes()).expect("bound");
        self.held.push(buf);
        handle
    }

    /// `values` as an i32 stream.
    pub fn up_i32(&mut self, values: &[i32]) -> u32 {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut buf = Buffer::zeroed(
            &self.device,
            bytes.len() as u64,
            backend_gpu::books::owners::TEST,
        )
        .expect("a buffer");
        buf.write(0, &bytes).expect("written");
        let handle = self.handles.bind(&buf, 0, buf.bytes()).expect("bound");
        self.held.push(buf);
        handle
    }

    /// `values` as raw 32-bit words.
    pub fn up_u32(&mut self, values: &[u32]) -> u32 {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut buf = Buffer::zeroed(
            &self.device,
            bytes.len() as u64,
            backend_gpu::books::owners::TEST,
        )
        .expect("a buffer");
        buf.write(0, &bytes).expect("written");
        let handle = self.handles.bind(&buf, 0, buf.bytes()).expect("bound");
        self.held.push(buf);
        handle
    }

    /// Whether this device lays its pool in one segment: a pool of planes
    /// of their own is then one buffer ([`backend_gpu::kernels_slang::KvPool::packed`]).
    pub fn one_segment(&self) -> bool {
        backend_gpu::backend::Context::pool_segments(&self.device) == 1
    }

    /// `n` bf16 elements of `handle`'s buffer from element `skip`: a window
    /// a test reads back on its own.
    pub fn window(&mut self, handle: u32, skip: usize, n: usize) -> u32 {
        self.handles
            .window(handle, (skip * 2) as u64, (n * 2) as u64)
            .expect("a window")
    }

    /// A pool's two planes of `keys` and `values` bf16 zeros: two buffers,
    /// or on a device of one segment one, the values a window past the keys
    /// ([`kv_planes`]).
    pub fn zeros_planes(&mut self, keys: usize, values: usize) -> (u32, u32) {
        if !self.one_segment() {
            return (self.zeros(keys), self.zeros(values));
        }
        let both = self.zeros(keys + values);
        (both, self.window(both, keys, values))
    }

    /// [`Gpu::zeros_planes`] holding `keys` and `values`, each as [`Gpu::up`]
    /// rounds it.
    pub fn up_planes(
        &mut self,
        keys: &[f32],
        values: &[f32],
    ) -> ((u32, Vec<f32>), (u32, Vec<f32>)) {
        if !self.one_segment() {
            return (self.up(keys), self.up(values));
        }
        let (both, rounded) = self.up(&[keys, values].concat());
        let window = self.window(both, keys.len(), values.len());
        let (k, v) = rounded.split_at(keys.len());
        ((both, k.to_vec()), (window, v.to_vec()))
    }

    pub fn zeros(&mut self, n: usize) -> u32 {
        let buf = Buffer::zeroed(
            &self.device,
            (n * 2) as u64,
            backend_gpu::books::owners::TEST,
        )
        .expect("a buffer");
        let handle = self.handles.bind(&buf, 0, buf.bytes()).expect("bound");
        self.held.push(buf);
        handle
    }

    pub fn run(&self, f: impl FnOnce(&Sink<'_>) -> Result<(), backend_gpu::kernels_slang::Error>) {
        self.fires(f).expect("the kernel fires");
    }

    /// [`Gpu::run`] of kernels over windows of values, bound first as a load's
    /// bind walk binds them where the backend has one: what a window past a
    /// value's first byte binds through is built there, never in a fire.
    pub fn run_windowed(
        &self,
        f: impl Fn(&Sink<'_>) -> Result<(), backend_gpu::kernels_slang::Error>,
    ) {
        use backend_gpu::serve::Serve;
        if <crate::backend::Api as Serve>::BINDS_AT_LOAD {
            let frame =
                <crate::backend::Api as Serve>::bind_frame(&self.device).expect("a bind frame");
            let sink = Sink::new(&self.device, &frame, &self.pipelines, &self.handles);
            f(&sink).expect("the kernel binds");
        }
        self.run(f);
    }

    /// [`Gpu::run`], a kernel's refusal answered in place of a panic.
    pub fn fires(
        &self,
        f: impl FnOnce(&Sink<'_>) -> Result<(), backend_gpu::kernels_slang::Error>,
    ) -> Result<(), backend_gpu::kernels_slang::Error> {
        let frame = self.device.frame().expect("a frame");
        {
            let sink = Sink::new(&self.device, &frame, &self.pipelines, &self.handles);
            f(&sink)?;
        }
        frame.commit().expect("the frame lands");
        Ok(())
    }

    pub fn down(&self, handle: u32, n: usize) -> Vec<f32> {
        let bytes = self
            .handles
            .read(handle, (n * 2) as u64)
            .expect("read back");
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| widen(u16::from_le_bytes(*c)))
            .collect()
    }
    /// Overwrites the buffer behind `handle` with `values`, raw 32-bit
    /// words from its first byte.
    pub fn write_u32(&self, handle: u32, values: &[u32]) {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let binding = self.handles.get(handle).expect("a bound handle");
        let mut buffer = binding.buffer().clone();
        let at = binding.offset();
        drop(binding);
        buffer.write(at, &bytes).expect("written");
    }

    /// A handle that names `weight`, as a weight the host streams has one.
    pub fn named(&mut self, weight: &str) -> u32 {
        let buf =
            Buffer::zeroed(&self.device, 256, backend_gpu::books::owners::TEST).expect("a buffer");
        let handle = (self.handles.name(&buf, 0, 256, weight)).expect("named");
        self.held.push(buf);
        handle
    }

    /// `n` raw 32-bit words.
    pub fn down_u32(&self, handle: u32, n: usize) -> Vec<u32> {
        let bytes = self
            .handles
            .read(handle, (n * 4) as u64)
            .expect("read back");
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect()
    }

    pub fn down_f32(&self, handle: u32, n: usize) -> Vec<f32> {
        let bytes = self
            .handles
            .read(handle, (n * 4) as u64)
            .expect("read back");
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    }
}

/// The tiers a kernel with a subgroup form is checked at: its subgroup form
/// is SPIR-V's.
/// A window's query CSR at int `at` of a table whose other ints are zero
/// (a scan blind to `at` reads empty requests there): `at` 0 is the CSR
/// alone, a later one a window's cut of the fire's packed table.
pub fn csr_at(gpu: &mut Gpu, indptr: &[i32], at: usize) -> backend_gpu::kernels_slang::ssm::Csr {
    let mut table = vec![0i32; at];
    table.extend_from_slice(indptr);
    table.extend_from_slice(&[0; 3]);
    let buf = gpu.up_i32(&table);
    backend_gpu::kernels_slang::ssm::Csr {
        table: backend_gpu::kernels_slang::Tensor::new(
            buf,
            table.len() as u32,
            1,
            poem_ir::Dtype::I32,
        ),
        at: at as u32,
        lanes: indptr.len() as u32 - 1,
    }
}

/// The ints a scan's CSR is placed at in the suite: alone, and as a
/// window's cut of a packed table.
pub const CSR_AT: [usize; 2] = [0, 5];

/// A fire's `rows` walked whole, and cut in two windows over the same
/// planes (the second from a third of the rows on), as a fire whose lanes
/// lie in two runs of a region takes them.
#[must_use]
pub fn row_cuts(rows: u32) -> Vec<Vec<backend_gpu::kernels_slang::ssm::RowSpan>> {
    let whole = backend_gpu::kernels_slang::ssm::RowSpan { row0: 0, rows };
    let cut = (rows / 3).max(1);
    let mut cuts = vec![vec![whole]];
    if rows > 1 {
        cuts.push(vec![
            backend_gpu::kernels_slang::ssm::RowSpan { row0: 0, rows: cut },
            backend_gpu::kernels_slang::ssm::RowSpan {
                row0: cut,
                rows: rows - cut,
            },
        ]);
    }
    cuts
}

/// A committed scan's dispatches over `lanes` lanes of a work plane holding
/// `batch` (the engine's `committed_batches`): each one's first lane, its
/// lanes, and the extended row its first lane starts at, past the rows the
/// lanes before it replay (`replay[lane0 + lane]`).
#[must_use]
pub fn committed_batches(
    lanes: u32,
    batch: u32,
    replay: &[i32],
    lane0: u32,
) -> Vec<(u32, u32, u32)> {
    let mut out = Vec::new();
    let (mut first, mut row0) = (0u32, 0u32);
    while first < lanes {
        let n = batch.min(lanes - first);
        out.push((first, n, row0));
        for lane in first..first + n {
            row0 += replay[(lane0 + lane) as usize].max(0) as u32;
        }
        first += n;
    }
    out
}

/// A fire's requests (`indptr`) walked whole, and cut in two windows at a
/// lane: each window's first row and its own CSR, rebased to it, as a
/// window states them.
#[must_use]
pub fn lane_cuts(indptr: &[i32]) -> Vec<Vec<(u32, Vec<i32>)>> {
    let lanes = indptr.len() - 1;
    let mut cuts = vec![vec![(0, indptr.to_vec())]];
    if lanes > 1 {
        let at = lanes / 2;
        let first = indptr[at];
        cuts.push(vec![
            (0, indptr[..=at].to_vec()),
            (
                first as u32,
                indptr[at..].iter().map(|&b| b - first).collect(),
            ),
        ]);
    }
    cuts
}

pub fn tiers() -> &'static [backend_gpu::kernels_slang::Tier] {
    if crate::backend::SPIRV {
        &[
            backend_gpu::kernels_slang::Tier::Baseline,
            backend_gpu::kernels_slang::Tier::Subgroup,
        ]
    } else {
        &[backend_gpu::kernels_slang::Tier::Baseline]
    }
}

pub fn close(got: &[f32], want: &[f64], what: &str) {
    let mut worst = 0.0f64;
    for (g, w) in got.iter().zip(want) {
        // An exact match, an empty reading's infinite LSE included.
        if f64::from(*g) == *w {
            continue;
        }
        // bf16 output: half an ulp of the value, plus a floor near zero.
        let tol = w.abs() * 2f64.powi(-8) + 1e-3;
        let err = (f64::from(*g) - w).abs();
        assert!(
            err <= tol * 2.0,
            "{what}: got {g}, want {w} (err {err}, tol {tol})"
        );
        worst = worst.max(err / tol);
    }
    eprintln!("{what}: worst {worst:.3} of tolerance");
}

/// The bf16 value nearest `v`, ties to even: an exact answer rounded once.
pub fn nearest(v: f64) -> f64 {
    let wide = |h: u16| f64::from(widen(h));
    let near = bf16(v as f32);
    // (by way of an f32 it may have rounded twice, one step off)
    [near.wrapping_sub(1), near.wrapping_add(1)]
        .into_iter()
        .filter(|&h| (wide(h) - v).abs() < (wide(near) - v).abs())
        .map(wide)
        .next()
        .unwrap_or(wide(near))
}

/// An answer's error over its row's rms: its rms and largest, its mean, its
/// mean by the answer's sign (below zero where answers fall short, as a
/// truncation's do), and the share of values one rounding of the exact answer
/// gives too.
#[derive(Clone, Copy, Debug)]
pub struct Apart {
    pub rms: f64,
    pub worst: f64,
    pub mean: f64,
    pub outward: f64,
    pub alike: f64,
}

impl std::fmt::Display for Apart {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "rms {:.3e} worst {:.3e} mean {:+.2e} outward {:+.2e} alike {:.2}%",
            self.rms,
            self.worst,
            self.mean,
            self.outward,
            100.0 * self.alike
        )
    }
}

/// `got` against the exact `want`, rows of `width` values.
pub fn apart(got: impl IntoIterator<Item = f64>, want: &[f64], width: usize) -> Apart {
    let mut got = got.into_iter();
    let mut all = Apart {
        rms: 0.0,
        worst: 0.0,
        mean: 0.0,
        outward: 0.0,
        alike: 0.0,
    };
    for row in want.chunks(width) {
        let size = (row.iter().map(|v| v * v).sum::<f64>() / row.len() as f64).sqrt();
        for &v in row {
            let g = got.next().expect("a value an answer");
            assert!(g.is_finite(), "{g} for {v}");
            if size == 0.0 {
                assert_eq!(g, 0.0, "an empty row");
            }
            let off = (g - v) / size.max(f64::MIN_POSITIVE);
            all.rms += off * off;
            all.worst = all.worst.max(off.abs());
            all.mean += off;
            all.outward += off * v.signum();
            all.alike += f64::from(u8::from(g == nearest(v)));
        }
    }
    let count = want.len() as f64;
    Apart {
        rms: (all.rms / count).sqrt(),
        worst: all.worst,
        mean: all.mean / count,
        outward: all.outward / count,
        alike: all.alike / count,
    }
}

/// Holds `got` to one rounding of the exact `want`: its rms error to `most`
/// times that rounding's, and its two means to `lean` of that rms past the
/// rounding's own. Says the figures of both.
pub fn held_to_one_rounding(
    what: &str,
    got: &[f32],
    want: &[f64],
    width: usize,
    [most, lean]: [f64; 2],
) {
    let once = apart(want.iter().map(|&v| nearest(v)), want, width);
    let own = apart(got.iter().map(|&v| f64::from(v)), want, width);
    eprintln!("{what}: {own}; one rounding: {once}");
    assert!(
        own.rms <= most * once.rms,
        "{what}: an rms error of {:.3} times one rounding's; the bound is {most}",
        own.rms / once.rms
    );
    for (mean, own, once_own) in [
        ("signed", own.mean, once.mean),
        ("outward", own.outward, once.outward),
    ] {
        let off = (own - once_own) / once.rms;
        assert!(
            off.abs() <= lean,
            "{what}: the {mean} mean is {off:+.3} of one rounding's rms off its own; the bound \
             is {lean}"
        );
    }
}

/// A landed output: its buffer, its element count, and whether it is f32.
pub type Out = (u32, usize, bool);

/// Fires a kernel into the outputs it is handed.
pub type Fires<'a> = &'a dyn Fn(&Gpu, &[Out]);

/// Run `fires` on the outputs `fresh` makes, and compare each landed output
/// with its reference.
pub fn landed(
    gpu: &mut Gpu,
    what: &str,
    fresh: &dyn Fn(&mut Gpu) -> Vec<Out>,
    want: &[Vec<f64>],
    fires: Fires<'_>,
) {
    let outs = fresh(gpu);
    fires(gpu, &outs);
    for ((buf, n, f32), want) in outs.iter().zip(want) {
        let got = if *f32 {
            gpu.down_f32(*buf, *n)
        } else {
            gpu.down(*buf, *n)
        };
        close(&got, want, what);
    }
}

/// A paged pool of two planes as this device holds them: two buffers
/// ([`backend_gpu::kernels_slang::KvPool::planes`]), or, on a device of one segment, one
/// ([`backend_gpu::kernels_slang::KvPool::packed`]) laid by [`Gpu::zeros_planes`] /
/// [`Gpu::up_planes`], the values past the keys.
#[allow(clippy::too_many_arguments)]
pub fn kv_planes(
    one_segment: bool,
    keys: backend_gpu::kernels_slang::Tensor,
    values: backend_gpu::kernels_slang::Tensor,
    page_indices: backend_gpu::kernels_slang::Tensor,
    page_indptr: backend_gpu::kernels_slang::Tensor,
    page_size: i32,
    seq_stride: u64,
    head_stride: u64,
) -> backend_gpu::kernels_slang::KvPool {
    if one_segment && keys.buf != values.buf {
        backend_gpu::kernels_slang::KvPool::packed(
            keys,
            values,
            backend_gpu::kernels_slang::words_of(keys),
            page_indices,
            page_indptr,
            page_size,
            seq_stride,
            head_stride,
        )
    } else {
        backend_gpu::kernels_slang::KvPool::planes(
            keys,
            values,
            page_indices,
            page_indptr,
            page_size,
            seq_stride,
            head_stride,
        )
    }
}
