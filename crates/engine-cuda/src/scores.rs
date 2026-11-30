//! A capturing lane's attention score rows (`attn.scores`, its key row of
//! the load's context, and `attn.scores.pages`, that row summed a kv page,
//! right after it): state of the instance reading them, not the fire's. The
//! rows lie in the reader's `Instance` slots, after its own item
//! (`program::Plane::held`), so the pool holds them where the runtime holds
//! the instance: a bind, a park and an evacuation move them with it, and
//! nothing is backed for them at load or at bind. Each fire stages two
//! tables of one address a fire lane, in the fire's order, the key row's and
//! the page row's (0 for a lane that captures nothing, which no kernel
//! touches), and the score kernels write through them; the reader reads its
//! own rows.

use kernels_cuda::attn::score::CaptureRows;
use poem_compiler::CompiledModel;
use poem_ir::{Attn, ClassSet, Collective, Dim, Operation, Trace, Ty, ValueId};

use crate::device::Buffer;
use crate::error::{Fault, Result};
use crate::exports::Exports;

/// The names a trace's captured scores are read out by: the key row and
/// the page row.
pub const SCORES: &str = "attn.scores";
pub const SCORE_PAGES: &str = "attn.scores.pages";

#[cfg(all(feature = "device", not(feature = "rocm")))]
const SCORE_FILE: &str = "attn/score.cu";
#[cfg(all(feature = "device", feature = "rocm"))]
const SCORE_FILE: &str = "attn/score.hip";

#[cfg(not(feature = "rocm"))]
#[cfg_attr(not(feature = "device"), allow(dead_code))]
const SCORE_WARPS: u32 = 8;
#[cfg(feature = "rocm")]
#[cfg_attr(not(feature = "device"), allow(dead_code))]
const SCORE_WARPS: u32 = 4;

#[cfg_attr(not(feature = "device"), allow(dead_code))]
const SCORE_STAMPS: [u32; 4] = [64, 128, 256, 512];

#[cfg_attr(not(feature = "device"), allow(dead_code))]
fn stamp_for(head_dim: u32) -> Option<u32> {
    SCORE_STAMPS.into_iter().find(|&stamp| head_dim <= stamp)
}

#[cfg_attr(not(feature = "device"), allow(dead_code))]
fn score_capture_name(stamp: u32, hnd: bool) -> String {
    let layout = if hnd {
        "::pie::true_type::value"
    } else {
        "::pie::false_type::value"
    };
    format!("::pie::attn::score_capture<{stamp}, {SCORE_WARPS}, {layout}>")
}

/// The JIT kernel instantiations in `SCORE_FILE` that `trace` needs when
/// serving attention-score capture (deduplicated, preserving encounter order).
#[cfg_attr(not(feature = "device"), allow(dead_code))]
#[must_use]
pub(crate) fn score_kernel_names_for_trace(trace: &Trace, hnd: bool) -> Vec<String> {
    let mut names = Vec::new();
    let mut push_unique = |name: String| {
        if !names.contains(&name) {
            names.push(name);
        }
    };
    let mut has_pages = false;
    let mut has_stage_transfer = false;
    for node in &trace.nodes {
        match &node.op {
            Operation::Attn(Attn::ScoreCapture { head_dim, .. }) => {
                if let Some(stamp) = stamp_for(*head_dim) {
                    push_unique(score_capture_name(stamp, hnd));
                }
            }
            Operation::Attn(Attn::ScorePages { .. }) => {
                has_pages = true;
            }
            Operation::Collective(Collective::Send { x, .. }) if is_capturing_value(trace, *x) => {
                has_stage_transfer = true;
            }
            Operation::Collective(Collective::Recv { y, .. }) if is_capturing_value(trace, *y) => {
                has_stage_transfer = true;
            }
            Operation::Collective(Collective::AllReduce { buf, .. })
                if is_capturing_value(trace, *buf) =>
            {
                has_stage_transfer = true;
            }
            _ => {}
        }
    }
    if has_pages {
        push_unique("::pie::attn::score_pages".to_string());
    }
    if has_stage_transfer {
        push_unique("::pie::attn::score_gather".to_string());
        push_unique("::pie::attn::score_scatter".to_string());
    }
    names
}

/// Resolves the static JIT kernel handles for every score-capture kernel in
/// `trace`.
#[cfg(feature = "device")]
#[must_use]
pub(crate) fn score_kernels_for_trace(
    trace: &Trace,
    hnd: bool,
) -> Vec<&'static kernels_cuda::jit::Kernel> {
    score_kernel_names_for_trace(trace, hnd)
        .into_iter()
        .map(|name| kernels_cuda::jit::kernel(SCORE_FILE, &name))
        .collect()
}

/// Load-time helper that pre-compiles and loads `trace`'s score-capture
/// kernels into the on-disk code-object cache and process `OnceLock` while
/// weights transfer to the device. Always joined before sizing, arming, or
/// returning from load (including on error via `Drop`), so no background
/// thread survives load.
pub(crate) struct ScorePrewarm {
    handle: Option<std::thread::JoinHandle<()>>,
}

impl ScorePrewarm {
    /// Spawns the prewarm worker when `trace` uses score-capture kernels and a
    /// device runtime is built in; returns an already-finished guard otherwise.
    #[allow(unsafe_code)]
    pub(crate) fn spawn(ordinal: i32, trace: &Trace) -> Self {
        #[cfg(feature = "device")]
        {
            let kernels = score_kernels_for_trace(trace, false);
            if kernels.is_empty() {
                return Self { handle: None };
            }
            let handle = std::thread::Builder::new()
                .name("pie-score-prewarm".into())
                .spawn(move || {
                    // SAFETY: `ordinal` is the already-bound device for this load.
                    let status =
                        unsafe { crate::device::rt::cudaSetDevice(ordinal as core::ffi::c_int) };
                    if status != crate::device::rt::cudaError::cudaSuccess {
                        tracing::debug!(
                            ordinal,
                            ?status,
                            "score kernel prewarm skipped: device bind failed"
                        );
                        return;
                    }
                    for kernel in kernels {
                        if let Err(why) = kernel.load() {
                            tracing::debug!(
                                kernel = kernel.name,
                                "score kernel prewarm skipped: {why}"
                            );
                        }
                    }
                })
                .ok();
            Self { handle }
        }
        #[cfg(not(feature = "device"))]
        {
            let _ = (ordinal, trace);
            Self { handle: None }
        }
    }

    /// Waits for the prewarm thread to finish before any sizing or arming work
    /// begins.
    pub(crate) fn finish(mut self) {
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for ScorePrewarm {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Pre-populates the on-disk JIT code-object cache on `ordinal` with the
/// standard score-capture instantiations (`score_capture` across head-dim
/// stamps `64/128/256/512`, `score_pages`, `score_gather`, and `score_scatter`)
/// so serving boots hit warm code objects with zero cold JIT. Returns the
/// number of kernels ensured in the cache.
#[allow(unsafe_code)]
pub fn prewarm_score_kernels(ordinal: i32, cache_dir: Option<&std::path::Path>) -> Result<usize> {
    #[cfg(feature = "device")]
    {
        if !crate::device::present() {
            return Ok(0);
        }
        kernels_cuda::disk::install(cache_dir);
        let _device = crate::device::Context::bind(ordinal, None)?;
        let mut names: Vec<String> = SCORE_STAMPS
            .into_iter()
            .map(|stamp| score_capture_name(stamp, false))
            .collect();
        names.push("::pie::attn::score_pages".to_string());
        names.push("::pie::attn::score_gather".to_string());
        names.push("::pie::attn::score_scatter".to_string());
        for name in &names {
            kernels_cuda::jit::kernel(SCORE_FILE, name)
                .load()
                .map_err(|why| Fault::from(crate::error::kernel(why)))?;
        }
        Ok(names.len())
    }
    #[cfg(not(feature = "device"))]
    {
        let _ = (ordinal, cache_dir);
        Ok(0)
    }
}

/// Whether `name` is a capturing lane's row.
#[must_use]
pub fn captured(name: &str) -> bool {
    name == SCORES || name == SCORE_PAGES
}

fn is_capturing_value(trace: &Trace, id: ValueId) -> bool {
    matches!(
        &trace.values[id.0 as usize].ty,
        Ty::Tensor { shape, .. } if shape.first() == Some(&Dim::Capturing)
    )
}

/// The load's capture rows: their widths, the classes that compute them
/// (a lane of one captures), and the fire's two row tables.
#[derive(Debug)]
pub struct CaptureLayout {
    context: u32,
    page_size: u32,
    classes: ClassSet,
    /// The key rows' table, then the page rows': a run of the activation's
    /// span laid with the staged inputs (`Shell::staged_runs`).
    tables: Buffer,
    lanes: u32,
    /// Whether the tables name a row: a fire with none stages them only to
    /// clear what an earlier one named.
    named: bool,
    /// True on non-Eta PP stages (`s < P-1`) that accumulate partial attention
    /// scores into `staged` and forward them to Stage `s+1` without a local
    /// guest reader attached.
    intermediate: bool,
    /// Contiguous `[lanes, context]` `f32` device buffer allocated ONLY when
    /// the trace sends or receives `Dim::Capturing` score rows across PP stages.
    /// `None` on `P=1` loads so single-stage activation/device memory is untouched.
    staged: Option<Buffer>,
}

impl CaptureLayout {
    /// The capture rows of a load whose trace captures or forwards attention
    /// scores, tables of `lanes` lanes; `None` where it captures none.
    pub(crate) fn of(
        exports: &Exports,
        trace: &Trace,
        compiled: &CompiledModel,
        context: u32,
        page_size: u32,
        lanes: u32,
    ) -> Result<Option<CaptureLayout>> {
        let mut classes = ClassSet::default();
        for out in exports
            .outputs
            .iter()
            .filter(|out| captured(&out.decl.name))
        {
            for class in out.classes.iter() {
                classes.insert(class);
            }
        }
        let needs_staging = trace.nodes.iter().any(|n| match &n.op {
            Operation::Collective(Collective::Send { x, .. }) => is_capturing_value(trace, *x),
            Operation::Collective(Collective::Recv { y, .. }) => is_capturing_value(trace, *y),
            Operation::Collective(Collective::AllReduce { buf, .. }) => {
                is_capturing_value(trace, *buf)
            }
            _ => false,
        });
        let intermediate = classes.is_empty();
        if intermediate {
            let pp_classes = poem_exec::feeds::classes_running(trace, compiled, |op| match op {
                Operation::Attn(Attn::ScoreCapture { .. }) => true,
                Operation::Collective(Collective::Send { x, .. }) => is_capturing_value(trace, *x),
                Operation::Collective(Collective::Recv { y, .. }) => is_capturing_value(trace, *y),
                Operation::Collective(Collective::AllReduce { buf, .. }) => {
                    is_capturing_value(trace, *buf)
                }
                _ => false,
            });
            for class in pp_classes.iter() {
                classes.insert(class);
            }
        }
        if classes.is_empty() {
            return Ok(None);
        }
        let staged = if needs_staging {
            let bytes = (lanes as usize)
                .saturating_mul(context as usize)
                .saturating_mul(size_of::<f32>());
            Some(Buffer::zeroed(bytes.max(4))?)
        } else {
            None
        };
        Ok(Some(CaptureLayout {
            context,
            page_size: page_size.max(1),
            classes,
            tables: Buffer::lent(2 * lanes as usize * size_of::<u64>()),
            lanes,
            named: false,
            intermediate,
            staged,
        }))
    }

    /// True when this stage is a non-Eta PP stage accumulating partial scores
    /// into its staging buffer rather than a local guest reader's rows.
    #[must_use]
    pub fn is_intermediate(&self) -> bool {
        self.intermediate
    }

    /// Device pointer to the contiguous `[lanes, context]` `f32` cross-PP
    /// score staging buffer, or `0` on `P=1` loads.
    #[must_use]
    pub fn staged_ptr(&self) -> u64 {
        self.staged.as_ref().map_or(0, Buffer::ptr)
    }

    /// Device pointer for fire lane `lane`'s key row in the cross-PP staging buffer.
    #[must_use]
    pub fn stage_lane_ptr(&self, lane: usize) -> u64 {
        let base = self.staged_ptr();
        if base == 0 {
            0
        } else {
            base + (lane as u64) * self.key_bytes()
        }
    }

    /// A capturing lane's rows, its key row and its page row together
    /// (`engine::load::armed::capture_row_bytes`).
    #[must_use]
    pub fn row_bytes(&self) -> u64 {
        engine::load::armed::capture_row_bytes(self.context, self.page_size)
    }

    /// Where a lane's page row starts past its key row.
    #[must_use]
    pub fn key_bytes(&self) -> u64 {
        u64::from(self.context) * size_of::<f32>() as u64
    }

    /// The floats of the key row and of the page row.
    #[must_use]
    pub fn widths(&self) -> (u32, u32) {
        (self.context, self.context.div_ceil(self.page_size))
    }

    /// Whether a lane of `class` captures.
    #[must_use]
    pub fn captures(&self, class: usize) -> bool {
        self.classes.contains(class)
    }

    /// The tables' bytes, a run of the activation's span.
    #[must_use]
    pub fn table_bytes(&self) -> usize {
        self.tables.bytes()
    }

    /// The tables lie at `ptr` from here on.
    pub fn lay(&mut self, ptr: u64) {
        self.tables.lay(ptr);
    }

    /// What a fire's score kernels read.
    #[must_use]
    pub fn seat(&self) -> CaptureRows {
        CaptureRows {
            keys: self.tables.ptr(),
            pages: self.tables.ptr() + u64::from(self.lanes) * 8,
            lanes: self.lanes,
            context: self.context,
            page_size: self.page_size,
        }
    }

    /// True when the current fire staged at least one capturing lane's score row.
    #[must_use]
    pub fn has_capturing_lanes(&self) -> bool {
        self.named
    }

    /// Stages the fire's tables on `stream`: `keys_at[lane]`, the key row of
    /// the fire's lane `lane` (in the fire's order), 0 where it captures
    /// nothing; its page row right after it.
    pub fn stage(&mut self, stream: *mut core::ffi::c_void, keys_at: &[u64]) -> Result<()> {
        if keys_at.len() > self.lanes as usize {
            return Err(Fault::Ceiling {
                what: "lanes of the score row tables",
                need: keys_at.len() as u64,
                have: u64::from(self.lanes),
            });
        }
        let named = keys_at.iter().any(|&row| row != 0);
        if !named && !self.named {
            return Ok(());
        }
        self.named = named;
        let key_bytes = self.key_bytes();
        let mut bytes = vec![0u8; self.tables.bytes()];
        let pages = self.lanes as usize * 8;
        for (at, &row) in keys_at.iter().enumerate() {
            let page = if row == 0 { 0 } else { row + key_bytes };
            bytes[at * 8..at * 8 + 8].copy_from_slice(&row.to_le_bytes());
            bytes[pages + at * 8..pages + at * 8 + 8].copy_from_slice(&page.to_le_bytes());
        }
        self.tables.stage(stream, 0, &bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use poem_ir::{Def, Dtype, Facts, Guard, Node, Platform, ValueDecl, ValueId};

    fn empty_trace(name: &str) -> Trace {
        Trace {
            name: name.to_string(),
            platform: Platform::Cuda,
            params: Vec::new(),
            caches: Vec::new(),
            values: Vec::new(),
            nodes: Vec::new(),
            outputs: Vec::new(),
            drafter: None,
            facts: Facts::default(),
            inputs: Vec::new(),
        }
    }

    #[test]
    fn score_kernel_names_for_trace_dedups_stamps_and_adds_helpers() {
        let mut trace = empty_trace("score-test");
        let q = ValueId(0);
        let plan = ValueId(1);
        let cache = ValueId(2);
        let out = ValueId(3);
        let pages = ValueId(4);
        let capturing_ty = Ty::Tensor {
            dtype: Dtype::F32,
            shape: vec![Dim::Capturing, Dim::Const(128)],
        };
        for _ in 0..5 {
            trace.values.push(ValueDecl {
                ty: capturing_ty.clone(),
                def: Def::Op(0),
            });
        }
        trace.nodes.push(Node {
            op: Operation::Attn(Attn::ScoreCapture {
                q,
                plan,
                cache,
                head_dim: 128,
                kv_heads: 8,
                q_heads: 16,
                sm_scale: 0.125,
                observe: 1,
                into: None,
                scores: out,
            }),
            guard: Guard::Always,
            layer: Some(0),
        });
        // Duplicate head_dim=128 should deduplicate to one stamp.
        trace.nodes.push(Node {
            op: Operation::Attn(Attn::ScoreCapture {
                q,
                plan,
                cache,
                head_dim: 128,
                kv_heads: 8,
                q_heads: 16,
                sm_scale: 0.125,
                observe: 1,
                into: Some(out),
                scores: out,
            }),
            guard: Guard::Always,
            layer: Some(1),
        });
        // Different head_dim=64 adds a second stamp.
        trace.nodes.push(Node {
            op: Operation::Attn(Attn::ScoreCapture {
                q,
                plan,
                cache,
                head_dim: 64,
                kv_heads: 8,
                q_heads: 16,
                sm_scale: 0.125,
                observe: 1,
                into: Some(out),
                scores: out,
            }),
            guard: Guard::Always,
            layer: Some(2),
        });
        trace.nodes.push(Node {
            op: Operation::Attn(Attn::ScorePages { keys: out, pages }),
            guard: Guard::Always,
            layer: None,
        });

        let names = score_kernel_names_for_trace(&trace, false);
        assert_eq!(
            names,
            vec![
                score_capture_name(128, false),
                score_capture_name(64, false),
                "::pie::attn::score_pages".to_string(),
            ]
        );
    }

    #[test]
    fn score_kernel_names_empty_for_plain_trace() {
        let trace = empty_trace("plain");
        assert!(score_kernel_names_for_trace(&trace, false).is_empty());
    }
}
