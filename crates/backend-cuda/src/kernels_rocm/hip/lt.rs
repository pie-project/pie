//! The hipBLASLt matmul the dense projections take: bf16 operands, f32
//! accumulation, an optional bf16 bias folded into the epilogue. A problem's
//! descriptors and the heuristic's first algorithm are built once per
//! (device, shape, bias) and kept for the process: the planning is host
//! work, so a captured step replays only the launch.
#![allow(unsafe_code)]

use core::ffi::{c_int, c_void};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use super::sys::{self, Lt, LtDesc, LtHeuristic, LtLayout, LtStatus, Stream};

/// A failed hipBLASLt call: the entry it was, and what it answered.
#[derive(Clone, Debug)]
pub struct Refused {
    pub call: &'static str,
    pub status: LtStatus,
}

impl core::fmt::Display for Refused {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        if self.status == ABSENT {
            write!(
                f,
                "`{}` has no hipBLASLt to call: the library did not load",
                self.call
            )
        } else {
            write!(f, "`{}` answered {}", self.call, self.status)
        }
    }
}

/// The status a call is refused with where hipBLASLt did not load.
const ABSENT: LtStatus = -1;

/// hipBLASLt, which every dense product above a decode's few rows calls: a
/// box without it is refused by name, at the load ([`open`]) and at a call.
fn library(call: &'static str) -> Result<&'static sys::Hipblaslt, Refused> {
    sys::hipblaslt().map_err(|_| Refused {
        call,
        status: ABSENT,
    })
}

fn answered(call: &'static str, status: LtStatus) -> Result<(), Refused> {
    if status == sys::LT_SUCCESS {
        Ok(())
    } else {
        Err(Refused { call, status })
    }
}

/// The workspace a plan may ask for. On gfx950 (MI350) hipBLASLt's
/// heuristic still offers its best algorithm when that one needs more than
/// the cap, reporting a workspace of 0, and the launch then answers 6: a
/// bf16 prefill projection (M=1024 N=2560 K=10240) wants 40-63 MiB there,
/// so a 32 MiB cap refused every gemma-4 and Qwen3.6 prefill on the MI350X.
pub const WORKSPACE: usize = 128 << 20;

/// Row counts `1..=EXACT_M_CAP` (decode and small mixed-fire readouts) keep
/// exact-`m` plans so hipBLASLt selects exact small-`m` heuristics with zero
/// runtime layout creation. Larger `m` (arbitrary prefill token counts) key
/// their plan by a [`BUCKET_STEPS`]-step bucket between powers of two and
/// pass actual `m` in runtime matrix layouts while reusing the bucket's
/// pre-selected algorithm.
pub(crate) const EXACT_M_CAP: u32 = 32;

/// Buckets an octave `(p, 2p]` of prefill `m` splits into: a power-of-two
/// bucket ran a ~2050-row Qwen3.5 prefill on the algorithm hipBLASLt picks
/// for 4096 rows, 4% behind the exact-`m` choice.
const BUCKET_STEPS: u32 = 4;

/// Ranked heuristic algorithms retained per bucketed plan (`m > EXACT_M_CAP`)
/// so a mid-bucket runtime `m` can try the next pre-selected algorithm before
/// falling back to rocBLAS if the top bucket heuristic rejects that `m`.
const BUCKET_ALGOS: usize = 4;

/// Normalises `m` to its plan-cache key: exact for `m <= EXACT_M_CAP` and at
/// a power of two; else the upper edge of its `p / BUCKET_STEPS`-wide step
/// in the octave above the power of two `p` below it. The heuristic queried
/// at the upper edge ran a ~2050-row Qwen3.5 prefill level with the
/// exact-`m` choice; at the lower edge (2048) it ran 3.5% behind.
#[must_use]
pub(crate) fn plan_m(m: u32) -> u32 {
    if m <= EXACT_M_CAP || m.is_power_of_two() {
        return m;
    }
    let p = 1u32 << (31 - m.leading_zeros());
    let step = u64::from(p / BUCKET_STEPS);
    u32::try_from(u64::from(m).div_ceil(step) * step).unwrap_or(m)
}

/// Every plan key a prefill of `1..=max_rows` rows can take past
/// [`EXACT_M_CAP`]: each step edge of each octave up to `max_rows`, and
/// `max_rows`' own key.
#[must_use]
pub(crate) fn plan_rungs(max_rows: u32) -> Vec<u32> {
    let mut rungs = Vec::new();
    let mut p = EXACT_M_CAP.next_power_of_two();
    while p <= max_rows {
        let step = p / BUCKET_STEPS;
        for j in 0..=BUCKET_STEPS {
            match p.checked_add(j * step) {
                Some(edge) if edge <= max_rows => rungs.push(edge),
                _ => break,
            }
        }
        match p.checked_mul(2) {
            Some(next) => p = next,
            None => break,
        }
    }
    if max_rows > EXACT_M_CAP {
        rungs.push(max_rows);
    }
    rungs.sort_unstable();
    rungs.dedup();
    rungs
}

/// The cache key a [`Plan`] is built and looked up under for `s`.
#[must_use]
pub(crate) fn plan_shape(s: Shape) -> Shape {
    Shape {
        m: plan_m(s.m),
        ..s
    }
}

/// Row-major `y[m, n] = x[m, k] · w[n, k]ᵀ (+ bias[n])`; with `groups` > 1,
/// that for each group g of a row: `y[m, g·n..][n] = x[m, g·k..][k] ·
/// w[g][n, k]ᵀ`, x a [m, groups·k] and y a [m, groups·n] plane, w the
/// groups' [n, k] blocks one after another (one strided-batched launch).
/// `f32_out` lands y at f32 rather than bf16.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Shape {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub bias: bool,
    pub groups: u32,
    pub f32_out: bool,
}

struct Plan {
    desc: LtDesc,
    a: LtLayout,
    b: LtLayout,
    d: LtLayout,
    /// Ranked heuristic algorithms chosen at `plan_shape(s)`. `algos[0]` is
    /// hipBLASLt's #1 choice (used directly when `s.m == key.m` and tried
    /// first when `s.m < key.m`).
    algos: Vec<LtHeuristic>,
}

/// RAII guard for temporary host-side `b`/`d` matrix layouts created when a
/// bucketed plan runs at an unpadded runtime `s.m != plan_m(s.m)`.
struct RuntimeLayouts<'a> {
    lt: &'a sys::Hipblaslt,
    b: LtLayout,
    d: LtLayout,
}

impl<'a> RuntimeLayouts<'a> {
    unsafe fn create(lt: &'a sys::Hipblaslt, s: Shape) -> Result<Self, Refused> {
        let mut layouts = Self {
            lt,
            b: core::ptr::null_mut(),
            d: core::ptr::null_mut(),
        };
        let (m, n, k) = (u64::from(s.m), u64::from(s.n), u64::from(s.k));
        let g = u64::from(s.groups.max(1));
        // SAFETY: caller upholds `lt` is live; each call writes its local
        // out-pointer and any earlier layout is destroyed by `Drop` on error.
        unsafe {
            answered(
                "hipblasLtMatrixLayoutCreate",
                (lt.hipblasLtMatrixLayoutCreate)(
                    &raw mut layouts.b,
                    sys::LT_R_16BF,
                    k,
                    m,
                    (g * k) as i64,
                ),
            )?;
            answered(
                "hipblasLtMatrixLayoutCreate",
                (lt.hipblasLtMatrixLayoutCreate)(
                    &raw mut layouts.d,
                    if s.f32_out {
                        sys::LT_R_32F
                    } else {
                        sys::LT_R_16BF
                    },
                    n,
                    m,
                    (g * n) as i64,
                ),
            )?;
            if g > 1 {
                let count = g as i32;
                for (layout, stride) in [(layouts.b, k), (layouts.d, n)] {
                    let stride = stride as i64;
                    answered(
                        "hipblasLtMatrixLayoutSetAttribute",
                        (lt.hipblasLtMatrixLayoutSetAttribute)(
                            layout,
                            sys::LT_LAYOUT_BATCH_COUNT,
                            core::ptr::from_ref(&count).cast(),
                            4,
                        ),
                    )?;
                    answered(
                        "hipblasLtMatrixLayoutSetAttribute",
                        (lt.hipblasLtMatrixLayoutSetAttribute)(
                            layout,
                            sys::LT_LAYOUT_STRIDED_BATCH_OFFSET,
                            core::ptr::from_ref(&stride).cast(),
                            8,
                        ),
                    )?;
                }
            }
        }
        Ok(layouts)
    }
}

impl Drop for RuntimeLayouts<'_> {
    fn drop(&mut self) {
        for layout in [self.d, self.b] {
            if !layout.is_null() {
                // SAFETY: each non-null layout was created by
                // `RuntimeLayouts::create` for this guard alone.
                unsafe {
                    (self.lt.hipblasLtMatrixLayoutDestroy)(layout);
                }
            }
        }
    }
}

// SAFETY: a plan's descriptors are host objects hipBLASLt never mutates once
// built; they are read by any thread that launches the plan.
unsafe impl Send for Plan {}

struct Device {
    handle: Lt,
    plans: HashMap<Shape, Option<Plan>>,
}

// SAFETY: the handle is used under the registry's lock or read-only by
// `hipblasLtMatmul`, which hipBLASLt documents as safe across threads.
unsafe impl Send for Device {}

/// The device bytes hipBLASLt took on its own: its library's code on the
/// first handle, and what each handle keeps (about 26 MiB on gfx942). No
/// call hands that memory to the caller, so it is measured as the device's
/// free bytes before and after each create.
static HELD: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

/// The device bytes hipBLASLt took on its own since the process began.
#[must_use]
pub fn held_bytes() -> u64 {
    HELD.load(core::sync::atomic::Ordering::Relaxed)
}

/// Runs `create` and adds what the device has fewer free after it to
/// [`held_bytes`].
pub(crate) fn measured<T>(create: impl FnOnce() -> T) -> T {
    let free = || {
        let (mut free, mut total) = (0usize, 0usize);
        // SAFETY: two live locals the call writes.
        let _ =
            unsafe { crate::kernels_cuda::hip::rt::hipMemGetInfo(&raw mut free, &raw mut total) };
        free as u64
    };
    let before = free();
    let made = create();
    HELD.fetch_add(
        before.saturating_sub(free()),
        core::sync::atomic::Ordering::Relaxed,
    );
    made
}

fn registry() -> &'static Mutex<HashMap<c_int, Device>> {
    static DEVICES: OnceLock<Mutex<HashMap<c_int, Device>>> = OnceLock::new();
    DEVICES.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The current device's handle and plans, its handle created the first
/// time.
fn device_of<'a>(
    lt: &sys::Hipblaslt,
    devices: &'a mut HashMap<c_int, Device>,
) -> Result<&'a mut Device, Refused> {
    Ok(match devices.entry(current_device()) {
        std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
        std::collections::hash_map::Entry::Vacant(e) => {
            let mut handle: Lt = core::ptr::null_mut();
            answered(
                "hipblasLtCreate",
                // SAFETY: writes the handle.
                measured(|| unsafe { (lt.hipblasLtCreate)(&raw mut handle) }),
            )?;
            e.insert(Device {
                handle,
                plans: HashMap::new(),
            })
        }
    })
}

/// Creates the current device's hipBLASLt handle now (its device memory,
/// about 26 MiB, taken at create), so no product's first call takes it
/// after the load sized its pools. Refused where hipBLASLt does not load.
pub fn open() -> Result<(), Refused> {
    let lt = library("hipblasLtCreate")?;
    let mut devices = registry().lock().expect("lock poisoned");
    device_of(lt, &mut devices).map(|_| ())
}

fn current_device() -> c_int {
    let mut device: c_int = 0;
    // SAFETY: writes one int.
    unsafe { super::rt::hipGetDevice(&raw mut device) };
    device
}

impl Plan {
    /// Column-major, as hipBLASLt reads it: `yᵀ[n, m] = op_T(W)[n, k] · xᵀ[k, m]`
    /// with W as a k × n matrix (ld k) and x as k × m (ld k).
    fn build(lt: &sys::Hipblaslt, handle: Lt, s: Shape) -> Result<Option<Self>, Refused> {
        let (m, n, k) = (u64::from(s.m), u64::from(s.n), u64::from(s.k));
        let mut desc: LtDesc = core::ptr::null_mut();
        let mut a: LtLayout = core::ptr::null_mut();
        let mut b: LtLayout = core::ptr::null_mut();
        let mut d: LtLayout = core::ptr::null_mut();
        let mut pref: sys::LtPreference = core::ptr::null_mut();
        // SAFETY: each call writes the out-pointer it is handed; attribute
        // values point at locals sized as passed.
        unsafe {
            answered(
                "hipblasLtMatmulDescCreate",
                (lt.hipblasLtMatmulDescCreate)(&raw mut desc, sys::LT_COMPUTE_F32, sys::LT_R_32F),
            )?;
            let set = |attr: c_int, v: &c_int| {
                (lt.hipblasLtMatmulDescSetAttribute)(desc, attr, core::ptr::from_ref(v).cast(), 4)
            };
            answered(
                "hipblasLtMatmulDescSetAttribute",
                set(sys::LT_DESC_TRANSA, &sys::LT_OP_T),
            )?;
            answered(
                "hipblasLtMatmulDescSetAttribute",
                set(sys::LT_DESC_TRANSB, &sys::LT_OP_N),
            )?;
            if s.bias {
                answered(
                    "hipblasLtMatmulDescSetAttribute",
                    set(sys::LT_DESC_EPILOGUE, &sys::LT_EPILOGUE_BIAS),
                )?;
                answered(
                    "hipblasLtMatmulDescSetAttribute",
                    set(sys::LT_DESC_BIAS_DATA_TYPE, &sys::LT_R_16BF),
                )?;
            }
            let g = u64::from(s.groups.max(1));
            answered(
                "hipblasLtMatrixLayoutCreate",
                (lt.hipblasLtMatrixLayoutCreate)(&raw mut a, sys::LT_R_16BF, k, n, k as i64),
            )?;
            answered(
                "hipblasLtMatrixLayoutCreate",
                (lt.hipblasLtMatrixLayoutCreate)(&raw mut b, sys::LT_R_16BF, k, m, (g * k) as i64),
            )?;
            answered(
                "hipblasLtMatrixLayoutCreate",
                (lt.hipblasLtMatrixLayoutCreate)(
                    &raw mut d,
                    if s.f32_out {
                        sys::LT_R_32F
                    } else {
                        sys::LT_R_16BF
                    },
                    n,
                    m,
                    (g * n) as i64,
                ),
            )?;
            if g > 1 {
                // A group's weight block follows the last; its activation and
                // result columns sit k and n along their rows.
                let count = g as i32;
                for (layout, stride) in [(a, n * k), (b, k), (d, n)] {
                    let stride = stride as i64;
                    answered(
                        "hipblasLtMatrixLayoutSetAttribute",
                        (lt.hipblasLtMatrixLayoutSetAttribute)(
                            layout,
                            sys::LT_LAYOUT_BATCH_COUNT,
                            core::ptr::from_ref(&count).cast(),
                            4,
                        ),
                    )?;
                    answered(
                        "hipblasLtMatrixLayoutSetAttribute",
                        (lt.hipblasLtMatrixLayoutSetAttribute)(
                            layout,
                            sys::LT_LAYOUT_STRIDED_BATCH_OFFSET,
                            core::ptr::from_ref(&stride).cast(),
                            8,
                        ),
                    )?;
                }
            }
            answered(
                "hipblasLtMatmulPreferenceCreate",
                (lt.hipblasLtMatmulPreferenceCreate)(&raw mut pref),
            )?;
            let ws: u64 = WORKSPACE as u64;
            answered(
                "hipblasLtMatmulPreferenceSetAttribute",
                (lt.hipblasLtMatmulPreferenceSetAttribute)(
                    pref,
                    sys::LT_PREF_MAX_WORKSPACE_BYTES,
                    core::ptr::from_ref(&ws).cast(),
                    8,
                ),
            )?;
            let want = if s.m > EXACT_M_CAP { BUCKET_ALGOS } else { 1 };
            let mut buf = [LtHeuristic::default(); BUCKET_ALGOS];
            let mut returned: c_int = 0;
            let status = (lt.hipblasLtMatmulAlgoGetHeuristic)(
                handle,
                desc,
                a,
                b,
                d,
                d,
                pref,
                want as c_int,
                buf.as_mut_ptr(),
                &raw mut returned,
            );
            (lt.hipblasLtMatmulPreferenceDestroy)(pref);
            let algos: Vec<LtHeuristic> = if status == sys::LT_SUCCESS && returned > 0 {
                buf[..usize::try_from(returned).unwrap_or(0).min(want)]
                    .iter()
                    .copied()
                    .filter(|h| h.state == sys::LT_SUCCESS && h.workspace <= WORKSPACE)
                    .collect()
            } else {
                Vec::new()
            };
            if algos.is_empty() {
                (lt.hipblasLtMatmulDescDestroy)(desc);
                for layout in [a, b, d] {
                    (lt.hipblasLtMatrixLayoutDestroy)(layout);
                }
                // A heuristic that fails is a fault; one that answers no
                // algorithm says the shape is not hipBLASLt's.
                answered("hipblasLtMatmulAlgoGetHeuristic", status)?;
                return Ok(None);
            }
            Ok(Some(Self {
                desc,
                a,
                b,
                d,
                algos,
            }))
        }
    }
}

/// The waves the heuristic's first algorithm for `s` fills on the current
/// device: its workgroups (the tiles of the macro tile hipBLASLt's logic
/// states for that algorithm's solution, times its split of K) over those
/// the device holds at once (its compute units times the workgroups of that
/// kernel one holds, by HIP's occupancy calculator; [`super::lt_kernel`]).
/// hipBLASLt 1.4 states no `wavesCount` itself.
///
/// A solution that leaves its split of K to the launch (`globalSplitU` -1)
/// states no split, and hipBLASLt answers none: its split from a wave is
/// taken as one by inference, not stated. Of 24 launches traced with
/// rocprofv3 on gfx942, 23 launched exactly their tiles (256 to 1728) and
/// the one under a wave (96 tiles) three slices each. Below a wave the
/// waves are therefore not stated: `Ok(None)`, as where hipBLASLt offers no
/// algorithm. `Err` where the solution could
/// not be read, and why ([`super::lt_kernel::pricing`] states it).
pub fn waves(s: Shape) -> Result<Option<f64>, String> {
    const CALL: &str = "hipblasLtMatmulAlgoGetHeuristic";
    let lt = library(CALL).map_err(|e| e.to_string())?;
    let ordinal = current_device();
    let key = plan_shape(s);
    let mut algo = {
        let mut devices = registry().lock().expect("lock poisoned");
        let dev = device_of(lt, &mut devices).map_err(|e| e.to_string())?;
        let handle = dev.handle;
        let plan = match dev.plans.get(&key) {
            Some(plan) => plan,
            None => {
                let plan = Plan::build(lt, handle, key).map_err(|e| e.to_string())?;
                crate::kernels_cuda::tally::built_named(&format!(
                    "hipblasLt::Plan(m={} n={} k={} bias={} groups={} f32_out={})",
                    key.m, key.n, key.k, key.bias, key.groups, key.f32_out
                ));
                dev.plans.entry(key).or_insert(plan)
            }
        };
        match plan {
            Some(plan) => plan.algos[0].algo,
            None => return Ok(None),
        }
    };
    let super::lt_kernel::Stated { solution, resident } =
        super::lt_kernel::stated(ordinal, &mut algo)?;
    let [rows, cols] = solution.tile;
    let tiles =
        u64::from(s.n.div_ceil(rows)) * u64::from(s.m.div_ceil(cols)) * u64::from(s.groups.max(1));
    let cus = super::multiprocessors(ordinal.unsigned_abs()).map_err(|e| e.to_string())?;
    let held = u64::from(cus) * u64::from(resident);
    let slices = match solution.split {
        Some(split) => u64::from(split),
        None if tiles >= held => 1,
        None => return Ok(None),
    };
    Ok(Some((tiles * slices) as f64 / held as f64))
}

/// Enqueues `y = x · wᵀ (+ bias)` on `stream`. `Ok(false)` when hipBLASLt
/// offers no algorithm for the shape: the shape's route is then the
/// caller's other one (rocBLAS, the routed select), every fire of it alike.
/// Plans are keyed by [`plan_shape`] (exact `m` up to [`EXACT_M_CAP`], a
/// quarter-octave bucket above it) so every arbitrary prefill `m`
/// reuses a stated load-time plan and passes actual `m` in its runtime matrix
/// layouts without building a new plan mid-serve. A hipBLASLt that did not
/// load is refused.
///
/// # Safety
/// `x`, `w`, `y` (and `bias` when the shape has one) must be live device
/// ranges of [m, k], [n, k], [m, n] (and [n]) bf16, and `workspace` one of
/// [`WORKSPACE`] bytes no other stream uses until this launch completes.
pub unsafe fn matmul(
    s: Shape,
    x: u64,
    w: u64,
    bias: u64,
    y: u64,
    workspace: u64,
    stream: Stream,
) -> Result<bool, Refused> {
    const CALL: &str = "hipblasLtMatmul";
    if crate::kernels_cuda::jit::device::cardless() {
        crate::kernels_cuda::sizing::counted();
        return Ok(true);
    }
    let lt = library(CALL)?;
    let mut devices = registry().lock().expect("lock poisoned");
    let dev = device_of(lt, &mut devices)?;
    let handle = dev.handle;
    let key = plan_shape(s);
    let plan = match dev.plans.get(&key) {
        Some(plan) => plan,
        None => {
            let plan = Plan::build(lt, handle, key)?;
            crate::kernels_cuda::tally::built_named(&format!(
                "hipblasLt::Plan(m={} n={} k={} bias={} groups={} f32_out={})",
                key.m, key.n, key.k, key.bias, key.groups, key.f32_out
            ));
            dev.plans.entry(key).or_insert(plan)
        }
    };
    let Some(plan) = plan else {
        return Ok(false);
    };
    if s.bias {
        let p = bias as usize as *const c_void;
        // SAFETY: the descriptor is this shape's own; the pointer value is
        // read at the call below, under the registry's lock.
        answered("hipblasLtMatmulDescSetAttribute", unsafe {
            (lt.hipblasLtMatmulDescSetAttribute)(
                plan.desc,
                sys::LT_DESC_BIAS_POINTER,
                core::ptr::from_ref(&p).cast(),
                8,
            )
        })?;
    }
    // A size-only walk (`crate::kernels_cuda::sizing`) plans the product and runs none.
    if crate::kernels_cuda::sizing::active() {
        crate::kernels_cuda::sizing::counted();
        return Ok(true);
    }
    let (alpha, beta) = (1f32, 0f32);
    if s.m == key.m {
        // Exact match (`s.m <= EXACT_M_CAP`, or a bucket's own edge):
        // reuse the cached layouts and top heuristic directly.
        // SAFETY: the caller's ranges match the plan's shape; alpha and beta
        // are host f32 as the f32 scale type reads them.
        answered(CALL, unsafe {
            (lt.hipblasLtMatmul)(
                handle,
                plan.desc,
                core::ptr::from_ref(&alpha).cast(),
                w as usize as *const c_void,
                plan.a,
                x as usize as *const c_void,
                plan.b,
                core::ptr::from_ref(&beta).cast(),
                y as usize as *const c_void,
                plan.d,
                y as usize as *mut c_void,
                plan.d,
                plan.algos[0].algo.as_ptr().cast(),
                workspace as usize as *mut c_void,
                WORKSPACE,
                stream,
            )
        })?;
        return Ok(true);
    }
    // Mid-bucket prefill (`s.m < key.m`): construct lightweight host-side
    // `b`/`d` layouts for the actual runtime `s.m` and reuse the bucket's
    // pre-selected heuristic algorithm(s). If a bucketed algorithm declines
    // `s.m` (e.g. a tile/alignment predicate), try the remaining pre-selected
    // candidates and fall back cleanly to rocBLAS (`Ok(false)`) rather than
    // building a new plan mid-serve.
    // SAFETY: `lt` is live and `s` describes the caller's device ranges.
    let rt_layouts = unsafe { RuntimeLayouts::create(lt, s) }?;
    let mut last_status = sys::LT_SUCCESS;
    for candidate in &plan.algos {
        // SAFETY: `rt_layouts` matches `s.m`, `plan.a` depends only on `(n, k,
        // groups)`, `plan.desc` is held under the registry lock, and
        // `candidate.workspace <= WORKSPACE`.
        let status = unsafe {
            (lt.hipblasLtMatmul)(
                handle,
                plan.desc,
                core::ptr::from_ref(&alpha).cast(),
                w as usize as *const c_void,
                plan.a,
                x as usize as *const c_void,
                rt_layouts.b,
                core::ptr::from_ref(&beta).cast(),
                y as usize as *const c_void,
                rt_layouts.d,
                y as usize as *mut c_void,
                rt_layouts.d,
                candidate.algo.as_ptr().cast(),
                workspace as usize as *mut c_void,
                WORKSPACE,
                stream,
            )
        };
        if status == sys::LT_SUCCESS {
            return Ok(true);
        }
        last_status = status;
    }
    tracing::debug!(
        m = s.m,
        bucket_m = key.m,
        n = s.n,
        k = s.k,
        groups = s.groups,
        status = last_status,
        "bucketed hipblasLt algorithm declined runtime m; falling back to rocBLAS"
    );
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_m_keeps_small_m_exact_and_buckets_prefill_by_quarter_octaves() {
        for m in 0..=EXACT_M_CAP {
            assert_eq!(plan_m(m), m, "small m={m} must stay exact");
        }
        for (m, key) in [
            (EXACT_M_CAP + 1, 40),
            (48, 48),
            (49, 56),
            (64, 64),
            (65, 80),
            (2049, 2560),
            (2051, 2560),
            (2945, 3072),
            (4095, 4096),
            (4096, 4096),
            (4097, 5120),
            (6860, 7168),
            (8192, 8192),
            (u32::MAX, u32::MAX),
        ] {
            assert_eq!(plan_m(m), key, "m={m}");
        }
        // Every m up to a ragged ceiling keys a rung the load walks.
        let keys: Vec<u32> = plan_rungs(6860).into_iter().map(plan_m).collect();
        for m in EXACT_M_CAP + 1..=6860 {
            assert!(
                keys.contains(&plan_m(m)),
                "m={m} keys a plan no rung resolves"
            );
        }

        let gdn = Shape {
            m: 6860,
            n: 32,
            k: 1024,
            bias: false,
            groups: 1,
            f32_out: false,
        };
        assert_eq!(plan_shape(gdn), Shape { m: 7168, ..gdn });
    }
}
