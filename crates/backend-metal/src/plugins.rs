//! Tier-1 `.poem` `configure(call, dev)` launcher and MSL dispatch bridge for
//! `backend-metal` (v6).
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
use crate::run::{Run, StructSlot};

/// The gated unit a `blas_gemm(kind = "glu")` call binds: its `act`, `param`,
/// `up_cap` and `limit` attrs, in `fused.glu`'s order (`fuse::bound`'s
/// `glu_attrs`).
fn glu_of(call: &BoundCall) -> Option<crate::kernels_metal::linear::gemm::Glu> {
    let act = match call.attr(0).as_opt_str()? {
        "swiglu" => poem_ir::GluAct::Swiglu,
        "swiglu_alpha" => poem_ir::GluAct::SwigluAlpha {
            alpha: call.attr(1).as_opt_f32()?,
        },
        "geglu_tanh" => poem_ir::GluAct::GegluTanh,
        "situ" => poem_ir::GluAct::Situ {
            beta: call.attr(1).as_opt_f32()?,
            up_cap: call.attr(2).as_opt_f32(),
        },
        _ => return None,
    };
    crate::kernels_metal::linear::gemm::Glu::of(act, call.attr(3).as_opt_f32())
}

/// Per-call metadata passed by primitive dispatchers when runtime context
/// beyond `BoundCall` slots/attrs is needed (e.g. window clip grid bases,
/// runtime-table buffers like `request_of_token`).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PrimitiveMeta {
    pub grid_bases: [u32; 2],
    pub extra_buf: Option<ArgValue>,
}

fn dtype_tag(dt: poem_ir::Dtype) -> &'static str {
    match dt {
        poem_ir::Dtype::Bf16 => "bf16",
        poem_ir::Dtype::F16 => "f16",
        poem_ir::Dtype::F32 => "f32",
        poem_ir::Dtype::I32 => "i32",
        poem_ir::Dtype::U32 => "u32",
        poem_ir::Dtype::U8 => "u8",
        poem_ir::Dtype::U16 => "u16",
        poem_ir::Dtype::U64 => "u64",
        poem_ir::Dtype::I8 => "i8",
        poem_ir::Dtype::KvU4 => "kv_u4",
        poem_ir::Dtype::Ptq1_0 => "ptq1_0",
        _ => "other",
    }
}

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
        ..Default::default()
    }
}

/// Runtime cache of evaluated Metal `PoemConfigure` specs & slot metadata.
pub struct LoadedMetalPacks {
    specs: Vec<KernelSpec>,
    /// Index into `self.specs` for every non-`fused.*` primitive `PoemConfigure` spec.
    primitive_specs: HashMap<String, usize>,
    /// Index into `self.specs` of each symbol's first spec: what a cover's
    /// call names (see [`Self::spec_of`]).
    by_symbol: HashMap<String, usize>,
    slots: HashMap<String, SlotNames>,
    /// Plans by [`plan_key`]: one per call site's shapes and attributes, never
    /// one per spec (two norms of one symbol run different plans).
    plans: Mutex<HashMap<u64, Option<ConcreteLaunchPlan>>>,
    dev: DevSnapshot,
}

/// Process-wide built-in Metal kernel catalog shared across all `dispatch/*.rs` modules.
pub(crate) fn builtin_packs() -> &'static LoadedMetalPacks {
    static PACKS: LazyLock<LoadedMetalPacks> = LazyLock::new(LoadedMetalPacks::builtin);
    &PACKS
}

impl LoadedMetalPacks {
    /// Builds a [`LoadedMetalPacks`] over the built-in Metal catalog.
    #[must_use]
    pub fn builtin() -> Self {
        Self::new(
            poem_compiler::kernels::builtin_patterns("metal"),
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
        let mut primitive_specs = HashMap::new();
        let mut by_symbol = HashMap::new();
        for (idx, spec) in specs.iter().enumerate() {
            by_symbol.entry(spec.symbol.clone()).or_insert(idx);
            if !spec.ins.is_empty() || !spec.outs.is_empty() || !spec.attrs.is_empty() {
                let entry = slots.entry(spec.symbol.clone()).or_default();
                if !spec.ins.is_empty() {
                    entry.ins = spec.ins.clone();
                }
                if !spec.outs.is_empty() {
                    entry.outs = spec.outs.clone();
                }
                if !spec.attrs.is_empty() {
                    entry.attrs = spec.attrs.clone();
                }
            }
            if !spec.symbol.starts_with("fused.")
                && matches!(spec.impl_, KernelImpl::PoemConfigure(_))
            {
                primitive_specs.entry(spec.symbol.clone()).or_insert(idx);
            }
        }
        Self {
            specs: specs.to_vec(),
            primitive_specs,
            by_symbol,
            slots,
            plans: Mutex::new(HashMap::new()),
            dev,
        }
    }

    /// Returns whether a non-`fused.*` primitive `.poem` spec is loaded for `symbol`.
    #[must_use]
    pub(crate) fn has_primitive(&self, symbol: &str) -> bool {
        self.primitive_specs.contains_key(symbol)
    }

    /// Dispatches a direct primitive op (non-`fused.*`) through its registered
    /// Tier-1 `.poem` `PoemConfigure` spec. Returns `Ok(false)` when no spec is
    /// registered or `configure(call, dev)` declines, so the caller falls back cleanly.
    pub(crate) fn try_dispatch_primitive(
        &self,
        run: &mut Run<'_>,
        call: &BoundCall,
        rows: u32,
    ) -> Result<bool, KernelError> {
        self.try_dispatch_primitive_meta(run, call, rows, PrimitiveMeta::default())
    }

    /// Dispatches a direct primitive op with per-call runtime metadata (such as
    /// per-window clip grid bases for `conv.*` and `attn.voxel`).
    pub(crate) fn try_dispatch_primitive_meta(
        &self,
        run: &mut Run<'_>,
        call: &BoundCall,
        rows: u32,
        meta: PrimitiveMeta,
    ) -> Result<bool, KernelError> {
        let Some(&spec_idx) = self.primitive_specs.get(call.symbol.as_str()) else {
            return Ok(false);
        };
        let Some(spec) = self.specs.get(spec_idx) else {
            return Ok(false);
        };
        let KernelImpl::PoemConfigure(cfg) = &spec.impl_ else {
            return Ok(false);
        };
        self.dispatch_spec(run, spec_idx, spec, cfg, call, rows, meta)
    }

    /// Deterministic 32-byte BLAKE3 consensus digest of this Metal kernel catalog.
    #[must_use]
    pub fn catalog_digest(&self) -> [u8; 32] {
        poem_compiler::kernels::catalog_consensus_digest("metal", &self.specs)
    }

    /// Dispatches `cand` through `KernelImpl::PoemConfigure` if `cand.binding`
    /// points to a `PoemConfigure` spec whose `configure(call, dev)` matches.
    /// Returns `Ok(false)` when no matching plan exists so the caller falls back
    /// to its symbol arms or Layer-0 Reference Floor leaves.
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
        let Some(spec_idx) = self.spec_of(bid, call) else {
            return Ok(false);
        };
        let spec = &self.specs[spec_idx];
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
        // A routed MLP's activation between a chained gate-up and down is the
        // chain's (`DispatchFused`'s arm): the gate-up left its rows sorted in
        // the routed scratch, or the register tiles landed the activation, so
        // a launch over the gate-up's own output would read rows never written.
        if spec.symbol == "fused.glu"
            && let (Some(packed), Some(y)) = (call.opt_in(0), call.opt_out(0))
            && run.glu_in_chain(packed, y)
        {
            return Ok(false);
        }
        // When a routed MLP's shared expert rides along on the register tiles,
        // `DispatchFused`'s arm lands the combined sum from the tile rooms.
        if spec.symbol == "fused.moe_sigmoid_gate_add"
            && call.opt_out(0).is_some_and(|y| run.tiles_is_gated(y))
        {
            return Ok(false);
        }
        self.dispatch_spec(
            run,
            spec_idx,
            spec,
            cfg,
            call,
            rows,
            PrimitiveMeta::default(),
        )
    }

    /// The spec of this catalog a cover bound to `bid` runs: `bid` indexes
    /// the catalog the trace was annotated against (`CompiledCatalog::specs`),
    /// which a load filters (its chip's `fuse.*` flags) or overlays, so it
    /// names a spec here only where the symbols agree; else the call's
    /// symbol does. A foreign index read as this catalog's would launch
    /// another kernel's configure over the call's operands.
    fn spec_of(&self, bid: poem_ir::BindingId, call: &BoundCall) -> Option<usize> {
        let at = bid.0 as usize;
        if self
            .specs
            .get(at)
            .is_some_and(|spec| spec.symbol == call.symbol)
        {
            return Some(at);
        }
        self.by_symbol.get(call.symbol.as_str()).copied()
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_spec(
        &self,
        run: &mut Run<'_>,
        spec_idx: usize,
        spec: &KernelSpec,
        cfg: &PoemConfigureSpec,
        call: &BoundCall,
        rows: u32,
        meta: PrimitiveMeta,
    ) -> Result<bool, KernelError> {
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
        // Decline cleanly before mutating any in-place output if ephemeral scratch
        // was requested by the plan but is not reserved/large enough for this load.
        if plan.scratch_bytes > 0 {
            match run
                .ephemeral_scratch(0, plan.scratch_bytes)
                .map_err(crate::error::kernel)?
            {
                Some(_) => {}
                None => return Ok(false),
            }
        }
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
        self.execute_plan(run, call, cfg, &plan, bucket_rows, meta)
    }

    fn execute_plan(
        &self,
        run: &mut Run<'_>,
        call: &BoundCall,
        cfg: &PoemConfigureSpec,
        plan: &ConcreteLaunchPlan,
        live_rows: u32,
        meta: PrimitiveMeta,
    ) -> Result<bool, KernelError> {
        let slots = self.slots.get(&call.symbol);
        if let Some(prep) = &plan.step_prepare {
            self.fire_pass(
                run,
                call,
                cfg,
                slots,
                &prep.pass,
                live_rows,
                meta,
                plan.scratch_bytes,
            )?;
        }
        for op in &plan.passes {
            match op {
                PassOp::Launch(pass) => {
                    self.fire_pass(
                        run,
                        call,
                        cfg,
                        slots,
                        pass,
                        live_rows,
                        meta,
                        plan.scratch_bytes,
                    )?;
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
                    let r = match bg.kind {
                        // The gated unit in place of its `[gate | up]` plane,
                        // which no fire lays: its cover is unconditional, so a
                        // unit no launch lands is refused, never declined.
                        poem_ir::kernel::BlasGemmKind::Glu => {
                            let unit = glu_of(call).ok_or_else(|| KernelError::Backend {
                                op: "linear.matmul_glu",
                                detail: format!(
                                    "`{}` binds a gated unit no packed launch lands",
                                    call.symbol
                                ),
                            })?;
                            crate::kernels_metal::linear::gemm::matmul_glu(
                                run.ctx(),
                                run.tuning(),
                                a,
                                b,
                                out,
                                unit,
                            )
                        }
                        _ => crate::kernels_metal::linear::gemm::matmul(
                            run.ctx(),
                            run.tuning(),
                            a,
                            b,
                            out,
                        ),
                    };
                    run.settled(r).map_err(crate::error::kernel)?;
                }
                PassOp::MemsetZero(_) => return Ok(false),
            }
        }
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn fire_pass(
        &self,
        run: &mut Run<'_>,
        call: &BoundCall,
        cfg: &PoemConfigureSpec,
        slots: Option<&SlotNames>,
        pass: &LaunchPass,
        live_rows: u32,
        meta: PrimitiveMeta,
        scratch_bytes: u64,
    ) -> Result<(), KernelError> {
        let mut fire = launch_pass_to_metal_fire(pass);
        fire.file = intern_static(&metal_source_key(cfg, &pass.source));
        if let Some(slot) = &pass.page_strides_slot
            && let Some(vid) = find_in_slot(call, slots, slot)
            && let Ok(pool) = run.pool(vid)
        {
            fire.page_strides = Some(pool.page_stride);
        }
        let mut args = Vec::with_capacity(pass.args.len());
        for arg in &pass.args {
            args.push(eval_metal_arg(
                arg,
                run,
                call,
                slots,
                live_rows,
                meta,
                scratch_bytes,
            )?);
        }
        let r = run.ctx().fire(fire, &args);
        run.settled(r).map_err(crate::error::kernel)
    }
}

/// Function-constant pairs as a launch states them, and as interned.
type Constants = Vec<(u32, crate::kernels_metal::encode::FunctionConst)>;
type Interned = &'static [(u32, crate::kernels_metal::encode::FunctionConst)];

/// Interns a Metal `[[function_constant(n)]]` list into a deduplicated `'static` slice.
pub(crate) fn intern_constants(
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
    meta: PrimitiveMeta,
    scratch_bytes: u64,
) -> Result<ArgValue, KernelError> {
    match arg {
        LaunchArg::RsWrite { .. } => Err(KernelError::Backend {
            op: "poem_launch",
            detail: "RS_WRITE is not served on Metal".to_owned(),
        }),
        LaunchArg::Tickets { .. } => Err(KernelError::Backend {
            op: "poem_launch",
            detail: "TICKETS is not served on Metal".to_owned(),
        }),
        LaunchArg::InPtr { slot, .. } => {
            let Some(vid) = find_in_slot(call, slots, slot) else {
                return run.ctx().absent().map_err(crate::error::kernel);
            };
            if let Ok(t) = run.tensor(vid) {
                return Ok(t.arg());
            }
            if let Ok(Some(bank)) = run.banked(vid) {
                return Ok(bank.codes.arg());
            }
            if let Ok(pool) = run.recurrent(vid) {
                return Ok(pool.state.arg());
            }
            Err(crate::error::kernel(
                run.tensor(vid).expect_err("tensor failed"),
            ))
        }
        LaunchArg::InWidePtr { slot } => {
            let Some(vid) = find_in_slot(call, slots, slot) else {
                return run.ctx().absent().map_err(crate::error::kernel);
            };
            Ok(run.uncut(vid).map_err(crate::error::kernel)?.arg())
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
                    4 => Ok(ArgValue::Usize(pool.page_stride[0])),
                    5 => Ok(ArgValue::Usize(pool.page_stride[1])),
                    6 | 7 => Ok(ArgValue::Usize(
                        crate::kernels_metal::tensor::PLANE_AT_BINDING,
                    )),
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
                    2 => match bank.mpp_codes {
                        Some(m) => Ok(m.arg()),
                        None => run.ctx().absent().map_err(crate::error::kernel),
                    },
                    _ => run.ctx().absent().map_err(crate::error::kernel),
                };
            }
            if let Ok(pool) = run.recurrent(vid) {
                return match index {
                    0 => Ok(pool.conv_state.arg()),
                    1 => Ok(pool.new_conv_state.arg_mut()),
                    2 => Ok(pool.slots.arg()),
                    3 => Ok(pool.segments.arg()),
                    4 => Ok(pool.state.arg_mut()),
                    _ => run.ctx().absent().map_err(crate::error::kernel),
                };
            }
            if let Some(slot_val) = run.slot(vid) {
                return match (slot_val, index) {
                    (StructSlot::Decode(d), 0) => Ok(d.positions.arg()),
                    (StructSlot::Decode(d), 1) => Ok(d.request_of_token.arg()),
                    (StructSlot::Decode(d), 2) => Ok(d.mask.arg()),
                    (StructSlot::Decode(d), 3) => Ok(d.mask_enabled.arg()),
                    (StructSlot::Decode(d), 4) => Ok(ArgValue::U32(d.mask_stride)),
                    (StructSlot::Prefill(p), 0) => Ok(p.positions.arg()),
                    (StructSlot::Prefill(p), 1) => Ok(p.request_of_token.arg()),
                    (StructSlot::Prefill(p), 2) => Ok(p.mask.arg()),
                    (StructSlot::Prefill(p), 3) => Ok(p.mask_enabled.arg()),
                    (StructSlot::Prefill(p), 4) => Ok(ArgValue::U32(p.mask_stride)),
                    (StructSlot::Prefill(p), 5) => Ok(p.last_page_len.arg()),
                    _ => run.ctx().absent().map_err(crate::error::kernel),
                };
            }
            run.ctx().absent().map_err(crate::error::kernel)
        }
        LaunchArg::OutPtr { slot, .. } => {
            let Some(vid) = find_out_slot(call, slots, slot) else {
                return run.ctx().absent().map_err(crate::error::kernel);
            };
            if let Ok(t) = run.tensor(vid) {
                return Ok(t.arg_mut());
            }
            if let Ok(pool) = run.recurrent(vid) {
                return Ok(pool.state.arg_mut());
            }
            Err(crate::error::kernel(
                run.tensor(vid).expect_err("tensor failed"),
            ))
        }
        LaunchArg::OutWidePtr { slot } => {
            let Some(vid) = find_out_slot(call, slots, slot) else {
                return run.ctx().absent().map_err(crate::error::kernel);
            };
            Ok(run.uncut(vid).map_err(crate::error::kernel)?.arg_mut())
        }
        LaunchArg::KvPages {
            slot,
            plane,
            mutable,
        } => {
            let Some(vid) = find_in_slot(call, slots, slot) else {
                return run.ctx().absent().map_err(crate::error::kernel);
            };
            let pool = run.pool(vid).map_err(crate::error::kernel)?;
            match plane {
                0 => Ok(if *mutable {
                    pool.keys.arg_mut()
                } else {
                    pool.keys.arg()
                }),
                1 => Ok(if *mutable {
                    pool.values.arg_mut()
                } else {
                    pool.values.arg()
                }),
                2 => Ok(pool.page_indices.arg()),
                3 => Ok(pool.page_indptr.arg()),
                4 => Ok(ArgValue::Usize(pool.page_stride[0])),
                5 => Ok(ArgValue::Usize(pool.page_stride[1])),
                6 | 7 => Ok(ArgValue::Usize(
                    crate::kernels_metal::tensor::PLANE_AT_BINDING,
                )),
                _ => run.ctx().absent().map_err(crate::error::kernel),
            }
        }
        LaunchArg::PoolSegments { slot, mutable } => {
            let Some(vid) = find_in_slot(call, slots, slot) else {
                return run.ctx().absent().map_err(crate::error::kernel);
            };
            if let Ok(pool) = run.recurrent(vid) {
                return Ok(if *mutable {
                    pool.segments.arg_mut()
                } else {
                    pool.segments.arg()
                });
            }
            run.ctx().absent().map_err(crate::error::kernel)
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
        LaunchArg::GridBase { index } => Ok(ArgValue::U32(
            meta.grid_bases.get(*index as usize).copied().unwrap_or(0),
        )),
        LaunchArg::RaggedIndptr { slot } => {
            if let Some(vid) = find_in_slot(call, slots, slot)
                && let Ok(r) = run.ragged(vid)
            {
                return Ok(r.indptr.arg());
            }
            Ok(run.qo_indptr().map_err(crate::error::kernel)?.arg())
        }
        LaunchArg::ScratchPtr => {
            let Some(buf) = run
                .ephemeral_scratch(0, scratch_bytes)
                .map_err(crate::error::kernel)?
            else {
                return Err(KernelError::Backend {
                    op: "metal_poem_scratch",
                    detail: format!(
                        "ephemeral scratch of {scratch_bytes} bytes is unavailable for `{}`",
                        call.symbol
                    ),
                });
            };
            Ok(ArgValue::BufferMut(buf))
        }
        LaunchArg::ScratchPtrOffset(off) => {
            let len = scratch_bytes.saturating_sub(*off);
            let Some(buf) = run
                .ephemeral_scratch(*off, len)
                .map_err(crate::error::kernel)?
            else {
                return Err(KernelError::Backend {
                    op: "metal_poem_scratch",
                    detail: format!(
                        "ephemeral scratch at +{off} ({len} bytes) is unavailable for `{}`",
                        call.symbol
                    ),
                });
            };
            Ok(ArgValue::BufferMut(buf))
        }
        LaunchArg::ExtraPtr => match meta.extra_buf {
            Some(buf) => Ok(buf),
            None => run.ctx().absent().map_err(crate::error::kernel),
        },
        LaunchArg::StepPlan
        | LaunchArg::ZeroedScratchPtr
        | LaunchArg::NullPtr
        | LaunchArg::StateRows { .. }
        | LaunchArg::ExpertTable { .. }
        | LaunchArg::ExpertWindowBase { .. }
        | LaunchArg::TmaMap { .. }
        | LaunchArg::TmaNull => run.ctx().absent().map_err(crate::error::kernel),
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
            let is_weight = matches!(
                run.values().get(vid.0 as usize).map(|d| &d.def),
                Some(poem_ir::Def::Weight(_))
            );
            let (rows, cols) = if is_weight && t.width == 1 && t.rows > 1 {
                (1, t.rows)
            } else {
                (t.rows, t.width)
            };
            snap.dtypes.insert(name.clone(), t.dtype);
            snap.rows.insert(name.clone(), rows);
            snap.cols.insert(name.clone(), cols);
            snap.strides.insert(name, cols);
        } else if let Ok(Some(bank)) = run.banked(*vid) {
            snap.dtypes.insert(name.clone(), bank.codes.dtype);
            snap.rows.insert(name.clone(), bank.codes.rows);
            snap.cols.insert(name.clone(), bank.codes.width);
            snap.strides.insert(name, bank.ld);
            snap.tuning
                .insert("bank_bits".into(), BoundAttr::U32(bank.bits));
            snap.tuning
                .insert("bank_group".into(), BoundAttr::U32(bank.group));
            snap.tuning
                .insert("bank_affine".into(), BoundAttr::Bool(bank.affine()));
            snap.tuning
                .insert("bank_ld".into(), BoundAttr::U32(bank.ld));
            // The vector kernels split a contraction by how full its
            // outputs keep the GPU's cores (`qmv::qmv_split`).
            if let Some(cores) = run.tuning().cores() {
                snap.tuning
                    .insert("gpu_cores".into(), BoundAttr::U32(cores));
            }
            snap.tuning.insert(
                "bank_has_mpp".into(),
                BoundAttr::Bool(bank.mpp_codes.is_some()),
            );
            snap.tuning.insert(
                "bank_scales_dtype".into(),
                BoundAttr::Str(dtype_tag(bank.scales.dtype).to_owned()),
            );
            snap.tuning.insert(
                "bank_codes_dtype".into(),
                BoundAttr::Str(dtype_tag(bank.codes.dtype).to_owned()),
            );
        } else if let Ok(pool) = run.pool(*vid) {
            snap.dtypes.insert(name.clone(), pool.keys.dtype);
            snap.rows.insert(name.clone(), pool.keys.rows);
            snap.cols.insert(name.clone(), pool.keys.width);
            snap.strides.insert(name, pool.keys.width);
            snap.tuning.insert(
                "kv_page_size".into(),
                BoundAttr::U32(pool.page_size.unsigned_abs()),
            );
            snap.tuning.insert("kv_q8".into(), BoundAttr::Bool(pool.q8));
            snap.tuning.insert(
                "kv_page_stride".into(),
                BoundAttr::U32(u32::try_from(pool.page_stride[0]).unwrap_or(u32::MAX)),
            );
            snap.tuning.insert(
                "kv_page_stride_v".into(),
                BoundAttr::U32(u32::try_from(pool.page_stride[1]).unwrap_or(u32::MAX)),
            );
            snap.tuning.insert(
                "kv_seq_stride".into(),
                BoundAttr::U32(u32::try_from(pool.seq_stride).unwrap_or(u32::MAX)),
            );
            snap.tuning.insert(
                "kv_head_stride".into(),
                BoundAttr::U32(u32::try_from(pool.head_stride).unwrap_or(u32::MAX)),
            );
            snap.tuning.insert(
                "kv_keys_dtype".into(),
                BoundAttr::Str(dtype_tag(pool.keys.dtype).to_owned()),
            );
            snap.tuning.insert(
                "kv_values_dtype".into(),
                BoundAttr::Str(dtype_tag(pool.values.dtype).to_owned()),
            );
            snap.tuning
                .insert("kv_keys_width".into(), BoundAttr::U32(pool.keys.width));
            snap.tuning
                .insert("kv_values_width".into(), BoundAttr::U32(pool.values.width));
        } else if let Ok(pool) = run.recurrent(*vid) {
            snap.dtypes.insert(name.clone(), pool.state.dtype);
            snap.rows.insert(name.clone(), pool.state.rows);
            snap.cols.insert(name.clone(), pool.state.width);
            snap.strides.insert(name, pool.state.width);
            snap.tuning.insert(
                "ssm_state_dtype".into(),
                BoundAttr::Str(dtype_tag(pool.state.dtype).to_owned()),
            );
            snap.tuning.insert(
                "ssm_conv_dtype".into(),
                BoundAttr::Str(dtype_tag(pool.conv_state.dtype).to_owned()),
            );
            snap.tuning
                .insert("ssm_slots_rows".into(), BoundAttr::U32(pool.slots.rows));
            snap.tuning
                .insert("ssm_slots_cols".into(), BoundAttr::U32(pool.slots.width));
        } else if let Some(slot_val) = run.slot(*vid) {
            match slot_val {
                StructSlot::Decode(d) => {
                    snap.tuning
                        .insert("plan_is_decode".into(), BoundAttr::Bool(true));
                    snap.tuning
                        .insert("plan_mask_stride".into(), BoundAttr::U32(d.mask_stride));
                    snap.tuning.insert(
                        "plan_positions_rows".into(),
                        BoundAttr::U32(d.positions.rows),
                    );
                }
                StructSlot::Prefill(p) => {
                    snap.tuning
                        .insert("plan_is_decode".into(), BoundAttr::Bool(false));
                    snap.tuning
                        .insert("plan_mask_stride".into(), BoundAttr::U32(p.mask_stride));
                    snap.tuning.insert(
                        "plan_positions_rows".into(),
                        BoundAttr::U32(p.positions.rows),
                    );
                }
                StructSlot::Mla(_) => {}
            }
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
            snap.rows.entry(name.clone()).or_insert(t.rows);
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
        if let Some(vid) = *vid {
            if let Ok(t) = run.tensor(vid) {
                (1u8, t.rows, t.width, t.dtype).hash(&mut h);
            } else if let Ok(Some(bank)) = run.banked(vid) {
                (
                    2u8,
                    bank.codes.rows,
                    bank.codes.width,
                    bank.codes.dtype,
                    bank.scales.dtype,
                    bank.bits,
                    bank.group,
                    bank.affine(),
                    bank.ld,
                    bank.mpp_codes.is_some(),
                )
                    .hash(&mut h);
            } else if let Ok(pool) = run.pool(vid) {
                (
                    3u8,
                    pool.keys.rows,
                    pool.keys.width,
                    pool.keys.dtype,
                    pool.values.width,
                    pool.values.dtype,
                    pool.page_size,
                    pool.q8,
                    pool.page_stride,
                    pool.seq_stride,
                    pool.head_stride,
                )
                    .hash(&mut h);
            } else if let Ok(pool) = run.recurrent(vid) {
                (
                    4u8,
                    pool.state.rows,
                    pool.state.width,
                    pool.state.dtype,
                    pool.conv_state.dtype,
                    pool.slots.rows,
                    pool.slots.width,
                )
                    .hash(&mut h);
            } else if let Some(slot_val) = run.slot(vid) {
                match slot_val {
                    StructSlot::Decode(d) => (5u8, d.mask_stride, d.positions.rows).hash(&mut h),
                    StructSlot::Prefill(p) => (6u8, p.mask_stride, p.positions.rows).hash(&mut h),
                    StructSlot::Mla(_) => 7u8.hash(&mut h),
                }
            }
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

    #[test]
    fn a_cover_bound_against_a_filtered_catalog_runs_its_own_kernel() {
        use poem::ops::elemwise;
        use poem::pattern::template;
        let packs = LoadedMetalPacks::builtin();
        let trace = template(|p| {
            let streams = p.rows("streams", 4 * 64);
            let mixes = p.value(
                "mixes",
                poem_ir::Ty::Tensor {
                    shape: vec![poem_ir::Dim::Tokens, poem_ir::Dim::Const(24)],
                    dtype: Dtype::F32,
                },
            );
            let scale = poem::Weight::sym("scale", [3], Dtype::F32);
            let base = poem::Weight::sym("base", [24], Dtype::F32);
            elemwise::hc_gates(&mixes, &streams, &scale, &base, 4, 1e-6, 2.0, 20);
        })
        .trace;
        // Every fused kernel but the one this trace takes dropped, as a
        // chip's `fuse.*` flags may drop them.
        let catalog = crate::catalog()
            .filtered(|spec| !spec.symbol.starts_with("fused.") || spec.symbol == "fused.hc_gates");
        let fused = poem_compiler::fuse::select::annotate_specs(
            trace,
            &catalog,
            &std::collections::BTreeMap::new(),
        );
        let cand = fused
            .covers
            .iter()
            .flat_map(|cover| cover.candidates.iter())
            .find(|cand| {
                cand.call
                    .as_ref()
                    .is_some_and(|call| call.symbol == "fused.hc_gates")
            })
            .expect("the gates are covered");
        let (Binding::Pack(bid), Some(call)) = (cand.binding, cand.call.as_ref()) else {
            panic!("a pack binding with its call");
        };
        assert_ne!(
            packs.specs[bid.0 as usize].symbol, call.symbol,
            "the filtered catalog renumbers the spec"
        );
        let at = packs.spec_of(bid, call).expect("the pack holds the symbol");
        assert_eq!(packs.specs[at].symbol, "fused.hc_gates");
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

    /// The first launch `symbol`'s manifest configures for `call`.
    fn launched(symbol: &str, mut call: CallSnapshot) -> Fire {
        let packs = LoadedMetalPacks::builtin();
        let spec = (packs.specs.iter())
            .find(|spec| spec.symbol == symbol)
            .expect("the symbol's spec");
        let KernelImpl::PoemConfigure(cfg) = &spec.impl_ else {
            panic!("{symbol} is configured by its manifest");
        };
        call.symbol = symbol.into();
        let plan = eval_configure_variants(cfg, &call, &metal_dev_snapshot())
            .expect("it evaluates")
            .expect("it matches");
        let PassOp::Launch(first) = &plan.passes[0] else {
            panic!("a launch");
        };
        launch_pass_to_metal_fire(first)
    }

    /// The modulation's vectors are read in the element they ride.
    #[test]
    fn a_modulation_is_read_at_its_own_dtype() {
        for (m, entry) in [
            (Dtype::F32, "modulate_bfloat16_f32"),
            (Dtype::Bf16, "modulate_bfloat16"),
        ] {
            let mut call = CallSnapshot::default();
            call.dtypes.insert("x".into(), Dtype::Bf16);
            call.dtypes.insert("m".into(), m);
            call.cols.insert("x".into(), 128);
            assert_eq!(launched("fused.modulate", call).entrypoint, entry);
        }
    }

    /// A ragged attention reads the fire's whole planes, so it runs every row
    /// of them, whichever window fires it.
    #[test]
    fn a_ragged_attention_runs_the_fires_rows_not_its_windows() {
        let mut call = CallSnapshot::default();
        for slot in ["q", "k", "v", "o"] {
            call.dtypes.insert(slot.into(), Dtype::Bf16);
            call.cols.insert(slot.into(), 256);
            call.rows.insert(slot.into(), 256);
        }
        for (name, attr) in [
            ("head_dim", BoundAttr::U32(128)),
            ("kv_heads", BoundAttr::U32(2)),
            ("sm_scale", BoundAttr::F32(1.0)),
            ("fire_rows", BoundAttr::U32(288)),
        ] {
            call.attrs.insert(name.into(), attr);
        }
        assert_eq!(launched("attn.ragged", call).lanes[1], 288 / 32);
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
