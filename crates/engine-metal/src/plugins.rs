//! Tier-1 `.poem` `configure(call, dev)` launcher and MSL dispatch bridge for
//! `engine-metal` (v6).
//!
//! Evaluates `KernelImpl::PoemConfigure` specs from `kernels/metal/**/*.poem`
//! once per `(symbol, bucket_rows)` shape, caches materialized
//! [`ConcreteLaunchPlan`]s, and lowers each [`LaunchPass`] directly into
//! [`crate::kernels_metal::encode::Fire`] (preserving `threadgroup_mem_bytes`,
//! `function_constants`, and `lanes`/`group` geometry) + `ArgValue` marshalling
//! through `dyn Encode`.

use std::collections::HashMap;
use std::sync::{LazyLock, Mutex};

use poem::star::pattern::{CallSnapshot, DevSnapshot, eval_configure_variants};
use poem_exec::KernelError;
use poem_ir::{
    Binding, BoundAttr, BoundCall, ConcreteLaunchPlan, KernelImpl, KernelSpec, LaunchArg,
    LaunchPass, PassOp, PatternSpec, PoemConfigureSpec, Realization, ValueId,
};

use crate::kernels_metal::encode::{ArgValue, Fire};
use crate::run::Run;

#[derive(Debug, Clone, Default)]
struct SlotNames {
    ins: Vec<String>,
    outs: Vec<String>,
    attrs: Vec<String>,
}

/// Interned `'static str` pool for dynamic `.poem` kernel file & entrypoint names
/// passed to [`Fire`]. Bounded by the tiny finite set of built-in/overlaid Metal
/// kernel filenames and entrypoints.
fn intern_static(s: &str) -> &'static str {
    static POOL: LazyLock<Mutex<HashMap<String, &'static str>>> =
        LazyLock::new(|| Mutex::new(HashMap::new()));
    let mut guard = POOL.lock().expect("metal string intern lock");
    if let Some(&existing) = guard.get(s) {
        return existing;
    }
    let leaked: &'static str = Box::leak(s.to_owned().into_boxed_str());
    guard.insert(s.to_owned(), leaked);
    leaked
}

/// Static Metal device snapshot fed into `.poem` `configure(call, dev)`.
#[must_use]
pub fn metal_dev_snapshot() -> DevSnapshot {
    DevSnapshot {
        target: "metal".to_owned(),
        sm_major: 0,
        sm_minor: 0,
        sm_count: 16,
        max_smem: 32 * 1024,
        max_smem_optin: 32 * 1024,
        ipc_p2p: false,
        max_storage_buffers: 31,
        launch_ns: None,
        cached_gbps: None,
        rows_vec: false,
    }
}

/// Runtime cache of evaluated Metal `PoemConfigure` specs & slot metadata.
pub struct LoadedMetalPacks {
    specs: Vec<KernelSpec>,
    slots: HashMap<String, SlotNames>,
    /// Plans by [`plan_key`]: one per call site's shapes and attributes, never
    /// one per spec (two norms of one symbol run different plans).
    plans: Mutex<HashMap<u64, Option<ConcreteLaunchPlan>>>,
    dev: DevSnapshot,
}

impl LoadedMetalPacks {
    /// Builds a [`LoadedMetalPacks`] over the built-in Metal catalog.
    #[must_use]
    pub fn builtin() -> Self {
        Self::new(
            poem_compiler::kernels::builtin_patterns(),
            poem_compiler::kernels::builtin_specs("metal"),
            metal_dev_snapshot(),
        )
    }

    /// Builds a [`LoadedMetalPacks`] from explicit patterns, specs, and device metadata.
    #[must_use]
    pub fn new(patterns: &[PatternSpec], specs: &[KernelSpec], dev: DevSnapshot) -> Self {
        let mut slots = HashMap::new();
        for p in patterns {
            slots.entry(p.symbol.clone()).or_insert_with(|| SlotNames {
                ins: p.ins.clone(),
                outs: p.outs.clone(),
                attrs: p.attrs.clone(),
            });
        }
        Self {
            specs: specs.to_vec(),
            slots,
            plans: Mutex::new(HashMap::new()),
            dev,
        }
    }

    /// Deterministic 32-byte BLAKE3 consensus digest of this Metal kernel catalog.
    #[must_use]
    pub fn catalog_digest(&self) -> [u8; 32] {
        poem_compiler::kernels::catalog_consensus_digest("metal", &self.specs)
    }

    /// Dispatches `cand` through `KernelImpl::PoemConfigure` if `cand.binding`
    /// points to a `PoemConfigure` spec whose `configure(call, dev)` matches.
    /// Returns `Ok(false)` when no matching plan exists so the caller falls back
    /// cleanly to legacy dispatch or Layer-0 Reference Floor leaves.
    pub fn try_dispatch(
        &self,
        run: &mut Run<'_>,
        cand: &Realization,
        rows: u32,
    ) -> Result<bool, KernelError> {
        let Binding::Pack(bid) = cand.binding else {
            return Ok(false);
        };
        let Some(call) = cand.call.as_ref() else {
            return Ok(false);
        };
        let spec_idx = bid.0 as usize;
        let Some(spec) = self.specs.get(spec_idx) else {
            return Ok(false);
        };
        let KernelImpl::PoemConfigure(cfg) = &spec.impl_ else {
            return Ok(false);
        };
        // On a recurrent window the gate prep lands over the extended rows,
        // or hands itself to the scan that reads it (`DispatchFused`'s arm):
        // a launch over the window's own rows would do neither, and the scan
        // would find no extended gates.
        if spec.symbol == "fused.gdn_gates" && run.rs_seat().is_some() {
            return Ok(false);
        }

        let fan = call_fan(run, call);
        let tensor_rows = call
            .outs
            .iter()
            .chain(call.ins.iter())
            .flatten()
            .find_map(|&vid| run.tensor(vid).ok().map(|t| t.rows));
        if tensor_rows == Some(0) {
            return Ok(false);
        }
        let bucket_rows = tensor_rows
            .map(|r| (r / fan).max(1))
            .unwrap_or_else(|| rows.max(1));
        let cache_key = plan_key(run, call, spec_idx, bucket_rows);
        let cached = self
            .plans
            .lock()
            .ok()
            .and_then(|g| g.get(&cache_key).cloned());
        let plan_opt = match cached {
            Some(existing) => existing,
            None => {
                let slots = self.slots.get(&call.symbol);
                let call_snap = build_call_snapshot_from_run(run, call, slots, bucket_rows)?;
                let computed =
                    eval_configure_variants(cfg, &call_snap, &self.dev).map_err(|e| {
                        KernelError::Backend {
                            op: "metal_poem_configure",
                            detail: format!("configure() failed for `{}`: {e}", call.symbol),
                        }
                    })?;
                if let Ok(mut g) = self.plans.lock() {
                    g.insert(cache_key, computed.clone());
                }
                computed
            }
        };
        let Some(plan) = plan_opt else {
            return Ok(false);
        };
        // A kernel that updates its output in place reads it as the input it
        // declares it may share: where the plan did not admit that alias (the
        // input is held, or read past the match), the output is its own
        // memory and starts as a copy of the input, as the Rust arms copy it.
        let slots = self.slots.get(&call.symbol);
        for (out_slot, in_slot) in &spec.inplace {
            let (Some(out_v), Some(in_v)) = (
                find_out_slot(call, slots, out_slot),
                find_in_slot(call, slots, in_slot),
            ) else {
                continue;
            };
            if !run.resolvable(out_v) {
                return Ok(false);
            }
            let src = run.tensor(in_v).map_err(crate::error::kernel)?;
            let dst = run.tensor(out_v).map_err(crate::error::kernel)?;
            if !run.same_rows(src, dst) {
                let copied = crate::kernels_metal::gather::concat_cols(run.ctx(), &[src], dst);
                run.settled(copied).map_err(crate::error::kernel)?;
            }
        }
        self.execute_plan(run, call, cfg, &plan, bucket_rows)
    }

    fn execute_plan(
        &self,
        run: &mut Run<'_>,
        call: &BoundCall,
        cfg: &PoemConfigureSpec,
        plan: &ConcreteLaunchPlan,
        live_rows: u32,
    ) -> Result<bool, KernelError> {
        let slots = self.slots.get(&call.symbol);
        if let Some(prep) = &plan.step_prepare {
            self.fire_pass(run, call, cfg, slots, &prep.pass, live_rows)?;
        }
        for op in &plan.passes {
            match op {
                PassOp::Launch(pass) => {
                    self.fire_pass(run, call, cfg, slots, pass, live_rows)?;
                }
                PassOp::BlasGemm(bg) => {
                    let (Some(a_id), Some(b_id), Some(out_id)) = (
                        find_in_slot(call, slots, &bg.a),
                        find_in_slot(call, slots, &bg.b),
                        find_out_slot(call, slots, &bg.out),
                    ) else {
                        return Ok(false);
                    };
                    let a = run.tensor(a_id).map_err(crate::error::kernel)?;
                    let b = run.tensor(b_id).map_err(crate::error::kernel)?;
                    let out = run.tensor(out_id).map_err(crate::error::kernel)?;
                    let r = crate::kernels_metal::linear::gemm::matmul(
                        run.ctx(),
                        run.tuning(),
                        a,
                        b,
                        out,
                    );
                    run.settled(r).map_err(crate::error::kernel)?;
                }
            }
        }
        Ok(true)
    }

    fn fire_pass(
        &self,
        run: &mut Run<'_>,
        call: &BoundCall,
        cfg: &PoemConfigureSpec,
        slots: Option<&SlotNames>,
        pass: &LaunchPass,
        live_rows: u32,
    ) -> Result<(), KernelError> {
        let mut fire = launch_pass_to_metal_fire(pass);
        fire.file = intern_static(&metal_source_key(cfg, &pass.source));
        let mut args = Vec::with_capacity(pass.args.len());
        for arg in &pass.args {
            args.push(eval_metal_arg(arg, run, call, slots, live_rows)?);
        }
        let r = run.ctx().fire(fire, &args);
        run.settled(r).map_err(crate::error::kernel)
    }
}

/// Function-constant pairs as a launch states them, and as interned.
type Constants = Vec<(u32, crate::kernels_metal::encode::FunctionConst)>;
type Interned = &'static [(u32, crate::kernels_metal::encode::FunctionConst)];

/// Interns a Metal `[[function_constant(n)]]` list into a deduplicated `'static` slice.
fn intern_constants(
    constants: &[(u32, poem_ir::ConstantValue)],
) -> &'static [(u32, crate::kernels_metal::encode::FunctionConst)] {
    use crate::kernels_metal::encode::FunctionConst;
    if constants.is_empty() {
        return &[];
    }
    let converted: Vec<(u32, FunctionConst)> = constants
        .iter()
        .map(|&(idx, ref val)| {
            let fc = match *val {
                poem_ir::ConstantValue::Bool(b) => FunctionConst::Bool(b),
                poem_ir::ConstantValue::U32(u) => FunctionConst::U32(u),
                poem_ir::ConstantValue::I32(i) => FunctionConst::I32(i),
                poem_ir::ConstantValue::F32(f) => FunctionConst::F32Bits(f.to_bits()),
                poem_ir::ConstantValue::U64(u) => FunctionConst::U64(u),
            };
            (idx, fc)
        })
        .collect();
    static TABLE: std::sync::OnceLock<Mutex<HashMap<Constants, Interned>>> =
        std::sync::OnceLock::new();
    let table = TABLE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = table.lock().expect("the function-constant table's lock");
    if let Some(&existing) = guard.get(&converted) {
        return existing;
    }
    let leaked: &'static [(u32, FunctionConst)] = Box::leak(converted.clone().into_boxed_slice());
    guard.insert(converted, leaked);
    leaked
}

/// The key [`crate::kernels_metal::resolve`] knows a manifest's `source` by:
/// its path under `kernels/metal/` (`"elemwise/norm.metal"`).
#[must_use]
pub fn metal_source_key(cfg: &PoemConfigureSpec, source: &str) -> String {
    let key = cfg.source_key(source);
    match key.strip_prefix("metal/") {
        Some(rest) => rest.to_owned(),
        None => key,
    }
}

/// Converts a materialized [`LaunchPass`] into a Metal [`Fire`] descriptor
/// preserving `function_constants`, `threadgroup_mem_bytes`, `lanes = grid * block`,
/// and `group = block`.
#[must_use]
pub fn launch_pass_to_metal_fire(pass: &LaunchPass) -> Fire {
    let bx = pass.block[0].max(1);
    let by = pass.block[1].max(1);
    let bz = pass.block[2].max(1);
    let lanes = [
        pass.grid[0].max(1).saturating_mul(bx),
        pass.grid[1].max(1).saturating_mul(by),
        pass.grid[2].max(1).saturating_mul(bz),
    ];
    let threadgroup_bytes = pass
        .threadgroup_mem
        .iter()
        .copied()
        .sum::<u32>()
        .max(pass.shared_mem_bytes);
    let function_constants = intern_constants(&pass.constants);
    Fire {
        file: intern_static(&pass.source),
        entrypoint: intern_static(&pass.entry),
        stamp: "",
        lanes,
        group: [bx, by, bz],
        indirect: None,
        page_strides: None,
        function_constants,
        threadgroup_bytes,
    }
}

fn eval_metal_arg(
    arg: &LaunchArg,
    run: &Run<'_>,
    call: &BoundCall,
    slots: Option<&SlotNames>,
    live_rows: u32,
) -> Result<ArgValue, KernelError> {
    match arg {
        LaunchArg::InPtr { slot, .. } | LaunchArg::InWidePtr { slot } => {
            let Some(vid) = find_in_slot(call, slots, slot) else {
                return run.ctx().absent().map_err(crate::error::kernel);
            };
            Ok(run.tensor(vid).map_err(crate::error::kernel)?.arg())
        }
        LaunchArg::InAuxPtr { slot, index } => {
            let Some(vid) = find_in_slot(call, slots, slot) else {
                return run.ctx().absent().map_err(crate::error::kernel);
            };
            if let Ok(pool) = run.pool(vid) {
                return match index {
                    0 => Ok(pool.keys.arg()),
                    1 => Ok(pool.values.arg()),
                    2 => Ok(pool.page_indices.arg()),
                    3 => Ok(pool.page_indptr.arg()),
                    _ => run.ctx().absent().map_err(crate::error::kernel),
                };
            }
            if let Ok(Some(bank)) = run.banked(vid) {
                return match index {
                    0 => Ok(bank.scales.arg()),
                    1 => match bank.biases {
                        Some(b) => Ok(b.arg()),
                        None => run.ctx().absent().map_err(crate::error::kernel),
                    },
                    _ => run.ctx().absent().map_err(crate::error::kernel),
                };
            }
            run.ctx().absent().map_err(crate::error::kernel)
        }
        LaunchArg::OutPtr { slot, .. } | LaunchArg::OutWidePtr { slot } => {
            let Some(vid) = find_out_slot(call, slots, slot) else {
                return run.ctx().absent().map_err(crate::error::kernel);
            };
            Ok(run.tensor(vid).map_err(crate::error::kernel)?.arg_mut())
        }
        LaunchArg::KvPages { slot, plane } => {
            let Some(vid) = find_in_slot(call, slots, slot) else {
                return run.ctx().absent().map_err(crate::error::kernel);
            };
            let pool = run.pool(vid).map_err(crate::error::kernel)?;
            match plane {
                0 => Ok(pool.keys.arg()),
                1 => Ok(pool.values.arg()),
                2 => Ok(pool.page_indices.arg()),
                3 => Ok(pool.page_indptr.arg()),
                _ => run.ctx().absent().map_err(crate::error::kernel),
            }
        }
        LaunchArg::SeqKvMeta => {
            for vid in call.ins.iter().flatten() {
                if let Ok(pool) = run.pool(*vid) {
                    return Ok(pool.page_indptr.arg());
                }
            }
            run.ctx().absent().map_err(crate::error::kernel)
        }
        LaunchArg::DeviceWindowPtr => {
            let rows = run.window().map(|w| w.span.rows).unwrap_or(live_rows);
            Ok(ArgValue::U32(rows))
        }
        LaunchArg::LiveRows | LaunchArg::BucketRows => Ok(ArgValue::U32(live_rows)),
        LaunchArg::Cols { slot } | LaunchArg::Stride { slot } => {
            let w = match find_any_slot(call, slots, slot) {
                Some(vid) => run.tensor(vid).map_err(crate::error::kernel)?.width,
                None => 0,
            };
            Ok(ArgValue::U32(w))
        }
        LaunchArg::ConstU32(v) => Ok(ArgValue::U32(*v)),
        LaunchArg::ConstI32(v) => Ok(ArgValue::I32(*v)),
        LaunchArg::ConstF32(v) => Ok(ArgValue::F32(*v)),
        LaunchArg::ConstU64(v) => Ok(ArgValue::Usize(*v)),
        LaunchArg::Attr { name } => match find_attr(call, slots, name) {
            Some(BoundAttr::U32(v)) => Ok(ArgValue::U32(*v)),
            Some(BoundAttr::I32(v)) => Ok(ArgValue::I32(*v)),
            Some(BoundAttr::F32(v)) => Ok(ArgValue::F32(*v)),
            Some(BoundAttr::Bool(b)) => Ok(ArgValue::U32(u32::from(*b))),
            _ => Ok(ArgValue::U32(0)),
        },
        LaunchArg::GridBase { .. } => Ok(ArgValue::U32(0)),
        LaunchArg::StepPlan
        | LaunchArg::ScratchPtr
        | LaunchArg::ZeroedScratchPtr
        | LaunchArg::NullPtr
        | LaunchArg::StateRows { .. }
        | LaunchArg::RaggedIndptr { .. }
        | LaunchArg::ExpertTable { .. }
        | LaunchArg::TmaMap { .. } => run.ctx().absent().map_err(crate::error::kernel),
    }
}

fn build_call_snapshot_from_run(
    run: &Run<'_>,
    call: &BoundCall,
    slots: Option<&SlotNames>,
    bucket_rows: u32,
) -> Result<CallSnapshot, KernelError> {
    let mut snap = CallSnapshot {
        symbol: call.symbol.clone(),
        bucket_rows: bucket_rows.max(1),
        fan: call_fan(run, call),
        ..Default::default()
    };
    for (idx, opt_vid) in call.ins.iter().enumerate() {
        let Some(vid) = opt_vid else { continue };
        let name = slots
            .and_then(|s| s.ins.get(idx))
            .cloned()
            .unwrap_or_else(|| idx.to_string());
        if let Ok(t) = run.tensor(*vid) {
            let cols = if t.width == 1 && t.rows > 1 {
                t.rows
            } else {
                t.width
            };
            snap.dtypes.insert(name.clone(), t.dtype);
            snap.cols.insert(name.clone(), cols);
            snap.strides.insert(name, cols);
        }
    }
    for (idx, opt_vid) in call.outs.iter().enumerate() {
        let Some(vid) = opt_vid else { continue };
        let name = slots
            .and_then(|s| s.outs.get(idx))
            .cloned()
            .unwrap_or_else(|| format!("out{idx}"));
        if let Ok(t) = run.tensor(*vid) {
            snap.dtypes.entry(name.clone()).or_insert(t.dtype);
            snap.cols.entry(name.clone()).or_insert(t.width);
            snap.strides.entry(name).or_insert(t.width);
        }
    }
    for (idx, val) in call.attrs.iter().enumerate() {
        let name = slots
            .and_then(|s| s.attrs.get(idx))
            .cloned()
            .unwrap_or_else(|| format!("attr{idx}"));
        snap.attrs.insert(name, val.clone());
    }
    Ok(snap)
}

/// How many rows of the call's first output one token takes: a value laid
/// `k` rows a token (an expert select's routes) fans `k` (`call.fan`), as
/// CUDA's `plane_fan` reads it.
fn call_fan(run: &Run<'_>, call: &BoundCall) -> u32 {
    let Some(out) = call.outs.iter().flatten().next() else {
        return 1;
    };
    match run.values().get(out.0 as usize).map(|decl| &decl.ty) {
        Some(poem_ir::Ty::Tensor { shape, .. }) => match shape.first() {
            Some(poem_ir::Dim::TokensTimes(k)) => (*k).max(1),
            _ => 1,
        },
        _ => 1,
    }
}

/// What `configure(call, dev)` reads of a call, hashed: the spec, the bucket,
/// the fan, each operand's id, width (or rows, for a column), and dtype, and
/// every attribute. Every input of [`build_call_snapshot_from_run`] is in it, so a
/// cached plan is the plan this call would configure.
fn plan_key(run: &Run<'_>, call: &BoundCall, spec_idx: usize, bucket_rows: u32) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    spec_idx.hash(&mut h);
    bucket_rows.hash(&mut h);
    call_fan(run, call).hash(&mut h);
    call.symbol.hash(&mut h);
    for vid in call.ins.iter().chain(call.outs.iter()) {
        vid.hash(&mut h);
        if let Some(t) = vid.and_then(|vid| run.tensor(vid).ok()) {
            let cols = if t.width == 1 && t.rows > 1 {
                t.rows
            } else {
                t.width
            };
            cols.hash(&mut h);
            t.dtype.hash(&mut h);
        }
    }
    for attr in &call.attrs {
        match attr {
            BoundAttr::None => 0u8.hash(&mut h),
            BoundAttr::Bool(v) => (1u8, *v).hash(&mut h),
            BoundAttr::U32(v) => (2u8, *v).hash(&mut h),
            BoundAttr::I32(v) => (3u8, *v).hash(&mut h),
            BoundAttr::F32(v) => (4u8, v.to_bits()).hash(&mut h),
            BoundAttr::Str(v) => (5u8, v).hash(&mut h),
        }
    }
    h.finish()
}

fn find_in_slot(call: &BoundCall, slots: Option<&SlotNames>, name: &str) -> Option<ValueId> {
    let idx = slots
        .and_then(|s| s.ins.iter().position(|n| n == name))
        .or_else(|| name.parse::<usize>().ok())?;
    call.ins.get(idx).copied().flatten()
}

fn find_out_slot(call: &BoundCall, slots: Option<&SlotNames>, name: &str) -> Option<ValueId> {
    let idx = slots
        .and_then(|s| s.outs.iter().position(|n| n == name))
        .or_else(|| name.parse::<usize>().ok())?;
    call.outs.get(idx).copied().flatten()
}

fn find_any_slot(call: &BoundCall, slots: Option<&SlotNames>, name: &str) -> Option<ValueId> {
    find_in_slot(call, slots, name).or_else(|| find_out_slot(call, slots, name))
}

fn find_attr<'a>(
    call: &'a BoundCall,
    slots: Option<&SlotNames>,
    name: &str,
) -> Option<&'a BoundAttr> {
    let idx = slots
        .and_then(|s| s.attrs.iter().position(|n| n == name))
        .or_else(|| name.parse::<usize>().ok())?;
    call.attrs.get(idx)
}

/// Resolves a Metal kernel `(file, entrypoint)` registered in `kernels/metal/**/*.poem`
/// via `PoemConfigure` (no hardcoded `.metal` file paths at call sites), memoized by
/// `(symbol, slot, dtype)`.
pub(crate) fn resolve_manifest_fire(
    symbol: &'static str,
    slot: &'static str,
    dtype: ::dtype::Dtype,
) -> Result<Fire, crate::kernels_metal::error::Error> {
    type ManifestKey = (&'static str, &'static str, ::dtype::Dtype);
    type ManifestCache = HashMap<ManifestKey, (&'static str, &'static str)>;
    static CACHE: LazyLock<Mutex<ManifestCache>> = LazyLock::new(|| Mutex::new(HashMap::new()));
    if let Some(&(file, entry)) = CACHE
        .lock()
        .expect("metal manifest cache lock")
        .get(&(symbol, slot, dtype))
    {
        return Ok(Fire::at(file, entry));
    }

    let specs = poem_compiler::kernels::builtin_specs("metal");
    let spec = specs
        .iter()
        .find(|s| s.symbol == symbol)
        .ok_or(crate::kernels_metal::error::Error::Unsupported { op: symbol })?;
    let KernelImpl::PoemConfigure(cfg) = &spec.impl_ else {
        return Err(crate::kernels_metal::error::Error::Unsupported { op: symbol });
    };
    let mut call = CallSnapshot {
        symbol: symbol.to_owned(),
        bucket_rows: 1,
        ..Default::default()
    };
    call.dtypes.insert(slot.to_owned(), dtype);
    call.cols.insert(slot.to_owned(), 1);
    let dev = metal_dev_snapshot();
    let plan = eval_configure_variants(cfg, &call, &dev)
        .map_err(|_| crate::kernels_metal::error::Error::Unsupported { op: symbol })?
        .ok_or(crate::kernels_metal::error::Error::DtypeUnsupported { op: symbol, dtype })?;
    let Some(PassOp::Launch(pass)) = plan.passes.first() else {
        return Err(crate::kernels_metal::error::Error::Unsupported { op: symbol });
    };
    let canonical_file = crate::kernels_metal::sources::SOURCES
        .iter()
        .map(|(name, _)| *name)
        .find(|&name| name == pass.source || name.ends_with(&format!("/{}", pass.source)))
        .unwrap_or_else(|| intern_static(&pass.source));
    let entry = intern_static(&pass.entry);
    CACHE
        .lock()
        .expect("metal manifest cache lock")
        .insert((symbol, slot, dtype), (canonical_file, entry));
    Ok(Fire::at(canonical_file, entry))
}

#[cfg(test)]
mod tests {
    use super::*;
    use poem_ir::Dtype;

    /// The covers `kernels/metal/arms.poem` declares for engine-metal's Rust
    /// arms (a configure that launches nothing): a stopgap each real manifest
    /// replaces, so the list changes only by an edit here.
    #[test]
    fn the_rust_arm_declarations_are_the_pinned_list() {
        let mut declared: Vec<&str> = crate::specs()
            .iter()
            .filter(|spec| {
                matches!(&spec.impl_, KernelImpl::PoemConfigure(cfg)
                    if cfg.variants.iter().any(|v| v.configure_fn == "_metal_arm"))
            })
            .map(|spec| spec.symbol.as_str())
            .collect();
        declared.sort_unstable();
        assert_eq!(
            declared,
            [
                "fused.hadamard",
                "fused.hc_collapse",
                "fused.hc_fold",
                "fused.hc_gates",
                "fused.index_layernorm_rope",
                "fused.index_rope",
                "fused.matmul_swiglu_matmul",
                "fused.mla_latents_rope",
                "fused.moe_bias_sum",
                "fused.moe_sigmoid_gate_add",
                "fused.norm_gate",
            ]
        );
        // Each is one an arm fires.
        for symbol in declared {
            assert!(
                crate::dispatch::fires_symbol(symbol),
                "{symbol} is declared for a Rust arm none has"
            );
        }
    }

    /// Every `.metal` file a built-in Metal manifest names (as `source = ...`
    /// or bound to a name first) resolves, with its includes, through the key
    /// a launch fires it by: Linux CI only compiles this crate, so a manifest
    /// naming a file the crate does not ship fails here, not at boot.
    #[test]
    fn every_metal_manifest_source_resolves() {
        let packs = LoadedMetalPacks::builtin();
        let mut named = 0;
        let mut missing = Vec::new();
        for spec in &packs.specs {
            let KernelImpl::PoemConfigure(cfg) = &spec.impl_ else {
                continue;
            };
            for source in cfg
                .manifest_source
                .split('"')
                .skip(1)
                .step_by(2)
                .filter(|s| s.ends_with(".metal"))
            {
                named += 1;
                let key = metal_source_key(cfg, source);
                if let Err(file) = crate::kernels_metal::resolve(&key) {
                    missing.push(format!(
                        "{} names `{source}` (key `{key}`): `{file}` is not shipped",
                        cfg.manifest_path
                    ));
                }
            }
        }
        assert!(named > 0, "no Metal manifest names a source");
        assert!(missing.is_empty(), "{missing:#?}");
    }

    #[test]
    fn metal_poem_configure_specs_lower_to_metal_fire_with_threadgroup_and_constants() {
        let packs = LoadedMetalPacks::builtin();
        assert_ne!(packs.catalog_digest(), [0u8; 32]);
        let dev = metal_dev_snapshot();

        let mut call = CallSnapshot {
            symbol: "fused.rmsnorm".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        call.dtypes.insert("x".into(), Dtype::Bf16);
        call.dtypes.insert("weight".into(), Dtype::Bf16);
        call.cols.insert("x".into(), 128);
        call.cols.insert("weight".into(), 128);
        call.attrs.insert("eps".into(), BoundAttr::F32(1e-5));

        let rms_spec = packs
            .specs
            .iter()
            .find(|s| s.symbol == "fused.rmsnorm")
            .expect("metal fused.rmsnorm spec");
        let KernelImpl::PoemConfigure(cfg) = &rms_spec.impl_ else {
            panic!("metal fused.rmsnorm must be PoemConfigure");
        };
        let plan = eval_configure_variants(cfg, &call, &dev)
            .expect("eval metal fused.rmsnorm")
            .expect("metal fused.rmsnorm must match");
        assert!(!plan.passes.is_empty());
        let PassOp::Launch(first) = &plan.passes[0] else {
            panic!("expected launch pass");
        };
        assert_eq!(first.args.len(), 8);
        let fire = launch_pass_to_metal_fire(first);
        assert!(!fire.file.is_empty() && !fire.entrypoint.is_empty());
        assert!(fire.lanes[0] > 0 && fire.group[0] > 0);

        // Also verify `launch_pass_to_metal_fire` preserves `threadgroup_mem` and `constants`.
        let mut custom = first.clone();
        custom.threadgroup_mem = vec![16384, 512];
        custom.constants = vec![
            (0, poem_ir::ConstantValue::U32(128)),
            (1, poem_ir::ConstantValue::U32(4)),
            (2, poem_ir::ConstantValue::Bool(true)),
        ];
        let custom_fire = launch_pass_to_metal_fire(&custom);
        assert_eq!(custom_fire.threadgroup_bytes, 16384 + 512);
        assert_eq!(
            custom_fire.function_constants,
            &[
                (0, crate::kernels_metal::encode::FunctionConst::U32(128)),
                (1, crate::kernels_metal::encode::FunctionConst::U32(4)),
                (2, crate::kernels_metal::encode::FunctionConst::Bool(true)),
            ]
        );
    }

    #[test]
    fn metal_tp_and_embed_vocab_shard_resolve_via_manifest() {
        let f_copy =
            resolve_manifest_fire("collective.tp_copy", "x", Dtype::Bf16).expect("tp_copy bf16");
        assert_eq!(f_copy.file, "tp/exchange.metal");
        assert_eq!(f_copy.entrypoint, "tp_copy_bfloat16");

        let f_sum =
            resolve_manifest_fire("collective.tp_sum", "x", Dtype::F32).expect("tp_sum f32");
        assert_eq!(f_sum.file, "tp/exchange.metal");
        assert_eq!(f_sum.entrypoint, "tp_sum_float32");

        let f_gather =
            resolve_manifest_fire("collective.tp_gather", "x", Dtype::U32).expect("tp_gather u32");
        assert_eq!(f_gather.file, "tp/exchange.metal");
        assert_eq!(f_gather.entrypoint, "tp_gather_uint32");

        let f_rows = resolve_manifest_fire("collective.tp_gather_rows", "x", Dtype::F16)
            .expect("tp_gather_rows f16");
        assert_eq!(f_rows.file, "tp/exchange.metal");
        assert_eq!(f_rows.entrypoint, "tp_gather_rows_float16");

        let f_embed = resolve_manifest_fire("gather.embed_vocab_shard", "x", Dtype::Bf16)
            .expect("embed_vocab_shard bf16");
        assert_eq!(f_embed.file, "gather/embed.metal");
        assert_eq!(f_embed.entrypoint, "embed_vocab_shard_bfloat16");
    }
}
