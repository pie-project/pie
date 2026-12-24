//! The size-only walk: a thread that walks a fire's ops with sizing on
//! launches nothing and copies nothing, and every scratch slab a launcher
//! asks for is counted at the most asked of it, without allocating. A
//! caller walks the fires it will run this way and lays the slabs the walk
//! asked for ([`crate::kernels_cuda::jit::Slabs::place`]) before it runs any: no slab is
//! allocated by a take.
//!
//! The switch is the walking thread's alone: another engine of the same
//! process loading on its own thread launches as ever. A read of device
//! data back to the host has no answer in a walk, so it refuses.
use core::cell::{Cell, RefCell};
use std::collections::HashSet;

type RecordedCalls = (
    HashSet<(&'static str, usize, Vec<usize>)>,
    Vec<RecordedCall>,
);

thread_local! {
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
    static LAUNCHES: Cell<u64> = const { Cell::new(0) };
    static KERNELS: RefCell<(HashSet<usize>, Vec<&'static crate::kernels_cuda::jit::Kernel>)> =
        RefCell::new((HashSet::new(), Vec::new()));
    static CALLS: RefCell<RecordedCalls> = RefCell::new((HashSet::new(), Vec::new()));
    static FIRE_ROWS: RefCell<Option<Vec<u32>>> = const { RefCell::new(None) };
}

/// The row counts this walk's fires launch at (the load's buckets): a
/// launcher asking what a fire of fewer rows than its walk's takes asks it
/// of these alone. Unstated, every count may launch. [`end`] forgets them.
pub fn fire_rows(rows: impl IntoIterator<Item = u32>) {
    let mut rows: Vec<u32> = rows.into_iter().collect();
    rows.sort_unstable();
    rows.dedup();
    FIRE_ROWS.with(|cell| *cell.borrow_mut() = Some(rows));
}

/// The row counts up to `m` a fire of a walk at `m` rows may launch at,
/// ascending, `m` last: the stated [`fire_rows`] below it, or every count.
#[must_use]
pub fn rows_upto(m: u32) -> Vec<u32> {
    FIRE_ROWS.with(|cell| match &*cell.borrow() {
        Some(rows) => rows
            .iter()
            .copied()
            .filter(|&rows| rows > 0 && rows < m)
            .chain([m])
            .collect(),
        None => (1..=m).collect(),
    })
}

/// A deferred `(op, kernel, arg_widths)` launch site recorded during a
/// size-only walk so [`validate_footprint`] can batch-compile every kernel in
/// parallel and then verify every call's parameter ABI before arming.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecordedCall {
    pub op: &'static str,
    pub kernel: &'static crate::kernels_cuda::jit::Kernel,
    pub arg_widths: Vec<usize>,
}

/// Records a kernel and its argument widths touched during a size-only walk so
/// the caller can compile every unique kernel in one parallel chunked
/// [`crate::kernels_cuda::jit::load_batch`] and verify ABI arity/widths before arming.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn record_call(
    op: &'static str,
    kernel: &'static crate::kernels_cuda::jit::Kernel,
    arg_widths: Vec<usize>,
) {
    let ptr = std::ptr::from_ref(kernel) as usize;
    KERNELS.with(|cell| {
        let mut guard = cell.borrow_mut();
        if guard.0.insert(ptr) {
            guard.1.push(kernel);
        }
    });
    CALLS.with(|cell| {
        let mut guard = cell.borrow_mut();
        if guard.0.insert((op, ptr, arg_widths.clone())) {
            guard.1.push(RecordedCall {
                op,
                kernel,
                arg_widths,
            });
        }
    });
}

/// Batch-compiles every unique kernel recorded in `fp` via parallel chunked
/// [`crate::kernels_cuda::jit::load_batch`] and validates every recorded call's resolution
/// and parameter ABI widths, surfacing the exact `op` and kernel on failure.
pub fn validate_footprint(fp: &Footprint) -> Result<(), crate::kernels_cuda::Error> {
    if fp.kernels.is_empty() && fp.calls.is_empty() {
        return Ok(());
    }
    #[cfg(feature = "cuda")]
    {
        let batch_res = crate::kernels_cuda::jit::load_batch(&fp.kernels);
        for call in &fp.calls {
            let resolved = call.kernel.resolve().map_err(|why| {
                crate::kernels_cuda::jit::ctx::unfireable_pub(call.op, call.kernel, &why)
            })?;
            if let Some(why) =
                crate::kernels_cuda::jit::ctx::mismatch_widths(&resolved.params, &call.arg_widths)
            {
                return Err(crate::kernels_cuda::Error::Backend {
                    op: call.op,
                    detail: format!("`{}`: {why}", call.kernel.name),
                });
            }
        }
        batch_res
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = fp;
        Ok(())
    }
}

/// Lays the context's local memory for the most a thread of any kernel `fp`
/// resolved asks, before what is free is read for the pool and arming. A
/// kernel's launch past the context's reservation makes the driver grow it
/// for every thread the device runs at once, out of what is free and
/// counted by nothing (`gdn_chunked_fla`'s 1488 B a thread against the
/// 1024 B laid took 66 MiB at the first fire that scanned), so the most is
/// laid as the walk ends. `late`: a walk after the load read the card's
/// room, whose growth is taken unseen and said by name.
#[cfg(not(feature = "rocm"))]
pub fn reserve_local(fp: &Footprint, late: bool) -> crate::error::Result<()> {
    #[cfg(feature = "cuda")]
    {
        let mut needs = Vec::with_capacity(fp.kernels.len());
        for kernel in &fp.kernels {
            if let Some(Ok(resolved)) = kernel.try_resolved() {
                needs.push((
                    kernel.name,
                    crate::program::compile::function_local(resolved.function)?,
                ));
            }
        }
        reserve_most(needs, late)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (fp, late);
        Ok(())
    }
}

/// Grows the context's local memory to the most of `needs` (who asks, the
/// bytes a thread), where it is past what is laid; `late` says by name what
/// that took of what is free.
#[cfg(all(feature = "cuda", not(feature = "rocm")))]
pub(crate) fn reserve_most<'a>(
    needs: impl IntoIterator<Item = (&'a str, u64)>,
    late: bool,
) -> crate::error::Result<()> {
    let have = crate::program::compile::stack_reserved()?;
    let Some((who, need)) = crate::program::compile::most_local(needs, have) else {
        return Ok(());
    };
    let before = crate::device::free_bytes();
    crate::program::compile::reserve_spill(who, need)?;
    let taken = before
        .zip(crate::device::free_bytes())
        .map_or(0, |(before, after)| before.saturating_sub(after));
    if late {
        tracing::warn!(
            "`{who}` asks {need} B of local memory a thread, past the {have} B this load laid \
             before it sized its pool: the driver took {} MiB more of what is free, which \
             neither the pool nor arming counted",
            taken >> 20
        );
    } else {
        tracing::info!(
            "local memory laid for {need} B a thread (`{who}`, the most of the load's kernels; \
             {have} B before): {} MiB of the card",
            taken >> 20
        );
    }
    Ok(())
}

/// A launch a walk passed over (a kernel, a library's product): counted,
/// so a caller can read how many kernels a fire it walked launches.
pub fn counted() {
    LAUNCHES.with(|c| c.set(c.get() + 1));
}

/// The launches this thread's walks have passed over ([`counted`]).
#[must_use]
pub fn launches() -> u64 {
    LAUNCHES.with(Cell::get)
}

/// Whether this thread walks sizing only.
#[must_use]
pub fn active() -> bool {
    ACTIVE.with(Cell::get)
}

/// The slabs (and unique kernels) a walk asked for.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Footprint {
    /// By slab name, largest first: the most asked of each key, summed.
    pub slabs: Vec<(&'static str, usize)>,
    /// Every slab the walk asked for, by its key.
    pub keys: Vec<Sized>,
    /// Every unique device kernel touched during the walk, in first-seen order.
    pub kernels: Vec<&'static crate::kernels_cuda::jit::Kernel>,
    /// Unique `(op, kernel, arg_widths)` launch signatures recorded for ABI validation.
    pub calls: Vec<RecordedCall>,
}

impl Footprint {
    /// The footprint of `keys`, in key order.
    #[must_use]
    pub fn of(mut keys: Vec<Sized>) -> Footprint {
        keys.sort_by_key(|a| a.key);
        let mut by_name: std::collections::HashMap<&'static str, usize> =
            std::collections::HashMap::new();
        for slab in &keys {
            *by_name.entry(slab.key.name).or_insert(0) += slab.asked;
        }
        let mut slabs: Vec<(&'static str, usize)> = by_name.into_iter().collect();
        slabs.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
        Footprint {
            slabs,
            keys,
            kernels: Vec::new(),
            calls: Vec::new(),
        }
    }

    /// Each key and the bytes to lay it at, as [`crate::kernels_cuda::jit::Slabs::place`]
    /// takes them.
    #[must_use]
    pub fn placed(&self) -> Vec<(crate::kernels_cuda::jit::SlabKey, usize)> {
        self.keys
            .iter()
            .map(|slab| (slab.key, slab.asked))
            .collect()
    }
}

/// One slab of a walk: the most the walk asked of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sized {
    pub key: crate::kernels_cuda::jit::SlabKey,
    pub asked: usize,
}

/// Starts a walk on this thread.
pub fn begin() {
    crate::kernels_cuda::jit::device::sizing_reset();
    KERNELS.with(|cell| {
        let mut guard = cell.borrow_mut();
        guard.0.clear();
        guard.1.clear();
    });
    CALLS.with(|cell| {
        let mut guard = cell.borrow_mut();
        guard.0.clear();
        guard.1.clear();
    });
    ACTIVE.with(|active| active.set(true));
}

/// Ends this thread's walk: what it would have allocated, and every unique
/// kernel and launch signature it touched.
#[must_use]
pub fn end() -> Footprint {
    ACTIVE.with(|active| active.set(false));
    FIRE_ROWS.with(|cell| *cell.borrow_mut() = None);
    let mut fp = crate::kernels_cuda::jit::device::sizing_take();
    fp.kernels = KERNELS.with(|cell| {
        let mut guard = cell.borrow_mut();
        guard.0.clear();
        std::mem::take(&mut guard.1)
    });
    fp.calls = CALLS.with(|cell| {
        let mut guard = cell.borrow_mut();
        guard.0.clear();
        std::mem::take(&mut guard.1)
    });
    fp
}

/// The address a slab or an unbacked span names in a walk: never
/// dereferenced, as nothing launches and no copy touching it runs, but
/// non-null and aligned like a real allocation so a launcher's arithmetic
/// on it runs as it would.
pub const STAND_IN: usize = 0x7e00_0000_0000;

/// The stand-in span: every address a walk hands out lies in it.
const STAND_IN_SPAN: usize = 1 << 42;

/// Whether `at` is an address a walk handed out, not real memory.
#[must_use]
pub fn stands_in(at: usize) -> bool {
    (STAND_IN..STAND_IN + STAND_IN_SPAN).contains(&at)
}
