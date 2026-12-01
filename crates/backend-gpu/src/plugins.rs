//! Layer-1 `.wgsl` / `.spv` drop-in kernel validation and WebGPU storage-buffer
//! admission gate (N6.1c).
//!
//! Enforces the WebGPU `max_storage_buffers_per_shader_stage` limit (default 8)
//! *before* `CoverSelect` / Arena carving so exceeding kernels cleanly decline
//! to the next candidate or primitive Reference Floor instead of failing at
//! pipeline creation time.

use poem_ir::{GenericLaunchSpec, KernelImpl, KernelSpec, LaunchArg, LaunchPass};

/// Conservative WebGPU v1 baseline (`maxStorageBuffersPerShaderStage = 8`).
pub const WEBGPU_DEFAULT_MAX_STORAGE_BUFFERS: u32 = 8;

/// SPIR-V little-endian magic number (`0x07230203`).
pub const SPIRV_MAGIC: u32 = 0x0723_0203;

/// Shader binary format detected from a Layer-1 `GenericLaunchSpec`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShaderFormat {
    Wgsl,
    SpirV,
}

/// Counts the number of storage buffer bindings required by one Layer-1 compute
/// shader pass (`InPtr`, `OutPtr`, `NullPtr`, `ScratchPtr`, `ZeroedScratchPtr`).
#[must_use]
pub fn count_storage_buffers(pass: &LaunchPass) -> u32 {
    pass.args
        .iter()
        .filter(|a| {
            matches!(
                a,
                LaunchArg::InPtr { .. }
                    | LaunchArg::InWidePtr { .. }
                    | LaunchArg::InAuxPtr { .. }
                    | LaunchArg::OutPtr { .. }
                    | LaunchArg::OutWidePtr { .. }
                    | LaunchArg::KvPages { .. }
                    | LaunchArg::SeqKvMeta
                    | LaunchArg::StateRows { .. }
                    | LaunchArg::RaggedIndptr { .. }
                    | LaunchArg::ExpertTable { .. }
                    | LaunchArg::NullPtr
                    | LaunchArg::ScratchPtr
                    | LaunchArg::ScratchPtrOffset(_)
                    | LaunchArg::ZeroedScratchPtr
                    | LaunchArg::ExtraPtr
            )
        })
        .count() as u32
}

/// Detects whether `spec`'s payload is SPIR-V bytecode or UTF-8 WGSL source.
pub fn detect_shader_format(spec: &GenericLaunchSpec) -> Result<ShaderFormat, String> {
    if spec.binary_bytes.len() >= 4 {
        let magic = u32::from_le_bytes([
            spec.binary_bytes[0],
            spec.binary_bytes[1],
            spec.binary_bytes[2],
            spec.binary_bytes[3],
        ]);
        if magic == SPIRV_MAGIC {
            if !spec.binary_bytes.len().is_multiple_of(4) {
                return Err(format!(
                    "SPIR-V binary `{}` byte length {} is not a multiple of 4",
                    spec.binary,
                    spec.binary_bytes.len()
                ));
            }
            return Ok(ShaderFormat::SpirV);
        }
    }
    if spec.binary.ends_with(".spv") {
        return Err(format!(
            "binary `{}` has `.spv` extension but invalid SPIR-V magic",
            spec.binary
        ));
    }
    std::str::from_utf8(&spec.binary_bytes)
        .map_err(|e| format!("WGSL shader `{}` is not valid UTF-8: {e}", spec.binary))?;
    Ok(ShaderFormat::Wgsl)
}

/// Validates that every compute pass inside `spec` fits within the device's
/// `max_storage_buffers_per_shader_stage` limit.
pub fn validate_webgpu_storage_buffer_limit(
    spec: &KernelSpec,
    max_storage_buffers: u32,
) -> Result<(), String> {
    validate_impl_limit(&spec.symbol, &spec.impl_, max_storage_buffers)
}

fn validate_impl_limit(
    symbol: &str,
    kimpl: &KernelImpl,
    max_storage_buffers: u32,
) -> Result<(), String> {
    match kimpl {
        KernelImpl::GpuLaunch(g) => {
            for pass in &g.passes {
                let n = count_storage_buffers(pass);
                if n > max_storage_buffers {
                    return Err(format!(
                        "GPU kernel `{symbol}` pass `{}` binds {n} storage buffers, exceeding \
                         device limit max_storage_buffers_per_shader_stage={max_storage_buffers}",
                        pass.entry
                    ));
                }
            }
            Ok(())
        }
        KernelImpl::ByBucketRows(arms) => {
            for arm in arms {
                validate_impl_limit(symbol, &arm.impl_, max_storage_buffers)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Pre-Arena spec filter dropping any `GpuLaunch` spec that exceeds the device's
/// `max_storage_buffers_per_shader_stage` limit.
#[must_use]
pub fn filter_specs_for_gpu_limits(
    specs: Vec<KernelSpec>,
    max_storage_buffers: u32,
) -> Vec<KernelSpec> {
    specs
        .into_iter()
        .filter(|s| {
            if let Err(msg) = validate_webgpu_storage_buffer_limit(s, max_storage_buffers) {
                tracing::warn!("{msg}; falling back before Arena carving");
                false
            } else {
                true
            }
        })
        .collect()
}

/// Interned `'static str` pool for `.poem` Slang/SPIR-V/WGSL file & entry names.
fn intern_static(s: &str) -> &'static str {
    use std::collections::HashMap;
    use std::sync::{LazyLock, Mutex};
    static POOL: LazyLock<Mutex<HashMap<String, &'static str>>> =
        LazyLock::new(|| Mutex::new(HashMap::new()));
    let mut guard = POOL.lock().expect("gpu string intern lock");
    if let Some(&existing) = guard.get(s) {
        return existing;
    }
    let leaked: &'static str = Box::leak(s.to_owned().into_boxed_str());
    guard.insert(s.to_owned(), leaked);
    leaked
}

/// Converts a materialized [`LaunchPass`] into a portable GPU [`crate::kernels_slang::encode::Fire`].
#[must_use]
pub fn launch_pass_to_gpu_fire(pass: &LaunchPass) -> crate::kernels_slang::encode::Fire {
    let rel = pass
        .source
        .split_once("slang_common/")
        .map_or(pass.source.as_str(), |(_, rest)| rest);
    crate::kernels_slang::encode::Fire {
        file: intern_static(rel),
        entrypoint: intern_static(&pass.entry),
        tier: crate::kernels_slang::encode::Tier::Baseline,
        groups: [
            pass.grid[0].max(1),
            pass.grid[1].max(1),
            pass.grid[2].max(1),
        ],
        group: [
            pass.block[0].max(1),
            pass.block[1].max(1),
            pass.block[2].max(1),
        ],
    }
}

#[cfg(not(target_arch = "wasm32"))]
type SlotNames = (Vec<String>, Vec<String>, Vec<String>);

/// Runtime Tier-1 `.poem` `configure(call, dev)` launcher for `backend-vulkan`
/// and `backend-wgpu` (zero Starlark runtime on `wasm32`).
pub struct LoadedGpuPacks {
    target: &'static str,
    specs: Vec<KernelSpec>,
    #[cfg(not(target_arch = "wasm32"))]
    primitive_specs: std::collections::HashMap<String, usize>,
    #[cfg(not(target_arch = "wasm32"))]
    slots: std::collections::HashMap<String, SlotNames>,
    #[cfg(not(target_arch = "wasm32"))]
    plans: std::sync::Mutex<
        std::collections::HashMap<(usize, u32, u64), Option<poem_ir::ConcreteLaunchPlan>>,
    >,
    #[allow(dead_code)]
    max_storage_buffers: u32,
    #[allow(dead_code)]
    max_workgroup_mem: u32,
}

/// Process-wide built-in Vulkan/WGPU kernel catalog shared across `dispatch/*.rs`.
pub(crate) fn builtin_packs(is_vulkan: bool) -> &'static LoadedGpuPacks {
    static VK_PACKS: std::sync::LazyLock<LoadedGpuPacks> =
        std::sync::LazyLock::new(|| LoadedGpuPacks::builtin("vulkan", 16, 49152));
    static WG_PACKS: std::sync::LazyLock<LoadedGpuPacks> = std::sync::LazyLock::new(|| {
        LoadedGpuPacks::builtin("wgpu", WEBGPU_DEFAULT_MAX_STORAGE_BUFFERS, 16384)
    });
    if is_vulkan { &VK_PACKS } else { &WG_PACKS }
}

impl LoadedGpuPacks {
    /// Builds a [`LoadedGpuPacks`] for `target` (`"vulkan"` or `"wgpu"`).
    #[must_use]
    pub fn builtin(target: &'static str, max_storage_buffers: u32, max_workgroup_mem: u32) -> Self {
        let specs = poem_compiler::kernels::builtin_specs(target).to_vec();
        #[cfg(not(target_arch = "wasm32"))]
        let (slots, primitive_specs) = {
            let mut m = std::collections::HashMap::new();
            for p in poem_compiler::kernels::builtin_patterns() {
                m.entry(p.symbol.clone())
                    .or_insert_with(|| (p.ins.clone(), p.outs.clone(), p.attrs.clone()));
            }
            let mut prim = std::collections::HashMap::new();
            for (idx, spec) in specs.iter().enumerate() {
                if !spec.ins.is_empty() || !spec.outs.is_empty() || !spec.attrs.is_empty() {
                    m.entry(spec.symbol.clone()).or_insert_with(|| {
                        (spec.ins.clone(), spec.outs.clone(), spec.attrs.clone())
                    });
                }
                if !spec.symbol.starts_with("fused.")
                    && matches!(spec.impl_, KernelImpl::PoemConfigure(_))
                {
                    prim.entry(spec.symbol.clone()).or_insert(idx);
                }
            }
            (m, prim)
        };
        Self {
            target,
            specs,
            #[cfg(not(target_arch = "wasm32"))]
            primitive_specs,
            #[cfg(not(target_arch = "wasm32"))]
            slots,
            #[cfg(not(target_arch = "wasm32"))]
            plans: std::sync::Mutex::new(std::collections::HashMap::new()),
            max_storage_buffers,
            max_workgroup_mem,
        }
    }

    /// Returns whether a non-`fused.*` primitive `.poem` spec is loaded for `symbol`.
    #[must_use]
    pub(crate) fn has_primitive(&self, symbol: &str) -> bool {
        #[cfg(target_arch = "wasm32")]
        {
            let _ = symbol;
            false
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.primitive_specs.contains_key(symbol)
        }
    }

    /// Dispatches a direct primitive op (non-`fused.*`) through its registered
    /// Tier-1 `.poem` `PoemConfigure` spec (enforcing WebGPU storage-buffer &
    /// workgroup-memory caps before dispatch). Returns `Ok(false)` on `wasm32`
    /// or when declined.
    pub(crate) fn try_dispatch_primitive<B: crate::backend::GpuApi>(
        &self,
        run: &mut crate::run::Run<'_, B>,
        call: &poem_ir::BoundCall,
        rows: u32,
    ) -> Result<bool, poem_exec::KernelError> {
        #[cfg(target_arch = "wasm32")]
        {
            let _ = (run, call, rows);
            Ok(false)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let Some(&spec_idx) = self.primitive_specs.get(call.symbol.as_str()) else {
                return Ok(false);
            };
            let Some(spec) = self.specs.get(spec_idx) else {
                return Ok(false);
            };
            let KernelImpl::PoemConfigure(cfg) = &spec.impl_ else {
                return Ok(false);
            };
            self.dispatch_spec(run, spec_idx, spec, cfg, call, rows)
        }
    }

    /// Deterministic 32-byte BLAKE3 consensus digest of this GPU kernel catalog.
    #[must_use]
    pub fn catalog_digest(&self) -> [u8; 32] {
        poem_compiler::kernels::catalog_consensus_digest(self.target, &self.specs)
    }

    /// Attempts to dispatch a `Binding::Pack` realization through Tier-1 `.poem`
    /// `configure(call, dev)` (enforcing WebGPU storage-buffer & workgroup-memory
    /// caps before dispatch). Returns `Ok(false)` on `wasm32` or when declined.
    pub fn try_dispatch<B: crate::backend::GpuApi>(
        &self,
        run: &mut crate::run::Run<'_, B>,
        cand: &poem_ir::Realization,
        rows: u32,
    ) -> Result<bool, poem_exec::KernelError> {
        #[cfg(target_arch = "wasm32")]
        {
            let _ = (run, cand, rows);
            Ok(false)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let poem_ir::Binding::Pack(bid) = cand.binding else {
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
            self.dispatch_spec(run, spec_idx, spec, cfg, call, rows)
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn dispatch_spec<B: crate::backend::GpuApi>(
        &self,
        run: &mut crate::run::Run<'_, B>,
        spec_idx: usize,
        spec: &KernelSpec,
        cfg: &poem_ir::PoemConfigureSpec,
        call: &poem_ir::BoundCall,
        rows: u32,
    ) -> Result<bool, poem_exec::KernelError> {
        let fan = gpu_call_fan(run, call);
        let tensor_rows = call
            .outs
            .iter()
            .chain(call.ins.iter())
            .flatten()
            .next()
            .map(|&vid| run.tensor(vid).rows);
        if tensor_rows == Some(0) {
            return Ok(false);
        }
        let bucket_rows = tensor_rows
            .map(|r| (r / fan).max(1))
            .unwrap_or_else(|| rows.max(1));
        let slots = self.slots.get(&call.symbol);
        let find_in = |name: &str| {
            let idx = slots
                .and_then(|s| s.0.iter().position(|n| n == name))
                .or_else(|| name.parse::<usize>().ok())?;
            call.ins.get(idx).copied().flatten()
        };
        let find_out = |name: &str| {
            let idx = slots
                .and_then(|s| s.1.iter().position(|n| n == name))
                .or_else(|| name.parse::<usize>().ok())?;
            call.outs.get(idx).copied().flatten()
        };
        // In-place Slang shaders mutate the output buffer directly; if the
        // arena did not alias `out_slot` onto `in_slot` (because `in_slot`
        // has another consumer), decline so the caller copies first.
        for (out_slot, in_slot) in &spec.inplace {
            if let (Some(o_vid), Some(i_vid)) = (find_out(out_slot), find_in(in_slot))
                && run.tensor(o_vid).buf != run.tensor(i_vid).buf
            {
                return Ok(false);
            }
        }

        let call_snap = build_gpu_call_snapshot(run, call, slots, bucket_rows);
        let snap_key = fingerprint_call_snapshot(&call_snap);
        let cache_key = (spec_idx, bucket_rows, snap_key);
        let cached = self
            .plans
            .lock()
            .ok()
            .and_then(|g| g.get(&cache_key).cloned());
        let plan_opt = match cached {
            Some(existing) => existing,
            None => {
                let dev_snap = poem::star::pattern::DevSnapshot {
                    target: self.target.to_owned(),
                    max_smem: self.max_workgroup_mem,
                    max_smem_optin: self.max_workgroup_mem,
                    max_storage_buffers: self.max_storage_buffers,
                    ..Default::default()
                };
                let computed =
                    poem::star::pattern::eval_configure_variants(cfg, &call_snap, &dev_snap)
                        .map_err(|e| poem_exec::KernelError::Backend {
                            op: "gpu_poem_configure",
                            detail: format!("configure() failed for `{}`: {e}", call.symbol),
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

        // Enforce storage buffer and workgroup memory caps on every pass before firing.
        for op in &plan.passes {
            if let poem_ir::PassOp::Launch(pass) = op
                && (count_storage_buffers(pass) > self.max_storage_buffers
                    || pass.shared_mem_bytes > self.max_workgroup_mem)
            {
                return Ok(false);
            }
        }

        for op in &plan.passes {
            match op {
                poem_ir::PassOp::Launch(pass) => {
                    let fire = launch_pass_to_gpu_fire(pass);
                    let mut args = Vec::with_capacity(pass.args.len());
                    for arg in &pass.args {
                        args.push(eval_gpu_arg(arg, run, call, slots, bucket_rows)?);
                    }
                    run.ctx.fire(fire, &args).map_err(crate::error::kernel)?;
                }
                poem_ir::PassOp::BlasGemm(bg) => {
                    let (Some(a_id), Some(b_id), Some(out_id)) =
                        (find_in(&bg.a), find_in(&bg.b), find_out(&bg.out))
                    else {
                        return Ok(false);
                    };
                    if run.banked(b_id).is_some() || run.maybe_stored(b_id).is_some() {
                        return Ok(false);
                    }
                    run.gemm(a_id, b_id, |tactic| {
                        let ([act, y], window) = run.windowed([a_id, out_id]);
                        crate::kernels_slang::linear::gemm::matmul(
                            run.ctx,
                            tactic,
                            act,
                            run.tensor(b_id),
                            y,
                            window,
                        )
                    })
                    .map_err(crate::error::kernel)?;
                }
            }
        }
        Ok(true)
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn gpu_call_fan<B: crate::backend::GpuApi>(
    run: &crate::run::Run<'_, B>,
    call: &poem_ir::BoundCall,
) -> u32 {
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

#[cfg(not(target_arch = "wasm32"))]
fn build_gpu_call_snapshot<B: crate::backend::GpuApi>(
    run: &crate::run::Run<'_, B>,
    call: &poem_ir::BoundCall,
    slots: Option<&SlotNames>,
    bucket_rows: u32,
) -> poem::star::pattern::CallSnapshot {
    let mut snap = poem::star::pattern::CallSnapshot {
        symbol: call.symbol.clone(),
        bucket_rows: bucket_rows.max(1),
        fan: gpu_call_fan(run, call),
        ..Default::default()
    };
    for (idx, opt_vid) in call.ins.iter().enumerate() {
        let Some(vid) = opt_vid else { continue };
        let name = slots
            .and_then(|s| s.0.get(idx))
            .cloned()
            .unwrap_or_else(|| idx.to_string());
        let t = run.tensor(*vid);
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
    }
    for (idx, opt_vid) in call.outs.iter().enumerate() {
        let Some(vid) = opt_vid else { continue };
        let name = slots
            .and_then(|s| s.1.get(idx))
            .cloned()
            .unwrap_or_else(|| format!("out{idx}"));
        let t = run.tensor(*vid);
        snap.dtypes.entry(name.clone()).or_insert(t.dtype);
        snap.rows.entry(name.clone()).or_insert(t.rows);
        snap.cols.entry(name.clone()).or_insert(t.width);
        snap.strides.entry(name).or_insert(t.width);
    }
    for (idx, val) in call.attrs.iter().enumerate() {
        let name = slots
            .and_then(|s| s.2.get(idx))
            .cloned()
            .unwrap_or_else(|| format!("attr{idx}"));
        snap.attrs.insert(name, val.clone());
    }
    snap
}

#[cfg(not(target_arch = "wasm32"))]
fn fingerprint_call_snapshot(snap: &poem::star::pattern::CallSnapshot) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    snap.symbol.hash(&mut h);
    snap.bucket_rows.hash(&mut h);
    snap.fan.hash(&mut h);
    for (k, v) in &snap.dtypes {
        k.hash(&mut h);
        core::mem::discriminant(v).hash(&mut h);
    }
    for (k, v) in &snap.rows {
        k.hash(&mut h);
        v.hash(&mut h);
    }
    for (k, v) in &snap.cols {
        k.hash(&mut h);
        v.hash(&mut h);
    }
    for (k, v) in &snap.attrs {
        k.hash(&mut h);
        match v {
            poem_ir::BoundAttr::None => 0u8.hash(&mut h),
            poem_ir::BoundAttr::Bool(b) => {
                1u8.hash(&mut h);
                b.hash(&mut h);
            }
            poem_ir::BoundAttr::U32(u) => {
                2u8.hash(&mut h);
                u.hash(&mut h);
            }
            poem_ir::BoundAttr::I32(i) => {
                3u8.hash(&mut h);
                i.hash(&mut h);
            }
            poem_ir::BoundAttr::F32(f) => {
                4u8.hash(&mut h);
                f.to_bits().hash(&mut h);
            }
            poem_ir::BoundAttr::Str(s) => {
                5u8.hash(&mut h);
                s.hash(&mut h);
            }
        }
    }
    h.finish()
}

#[cfg(not(target_arch = "wasm32"))]
fn eval_gpu_arg<B: crate::backend::GpuApi>(
    arg: &LaunchArg,
    run: &crate::run::Run<'_, B>,
    call: &poem_ir::BoundCall,
    slots: Option<&SlotNames>,
    live_rows: u32,
) -> Result<crate::kernels_slang::encode::ArgValue, poem_exec::KernelError> {
    use crate::kernels_slang::encode::ArgValue;
    let find_in = |name: &str| {
        let idx = slots
            .and_then(|s| s.0.iter().position(|n| n == name))
            .or_else(|| name.parse::<usize>().ok())?;
        call.ins.get(idx).copied().flatten()
    };
    let find_out = |name: &str| {
        let idx = slots
            .and_then(|s| s.1.iter().position(|n| n == name))
            .or_else(|| name.parse::<usize>().ok())?;
        call.outs.get(idx).copied().flatten()
    };
    let find_attr = |name: &str| {
        let idx = slots
            .and_then(|s| s.2.iter().position(|n| n == name))
            .or_else(|| name.parse::<usize>().ok())?;
        call.attrs.get(idx)
    };
    match arg {
        LaunchArg::InPtr {
            slot,
            offset_by_window,
        } => match find_in(slot) {
            Some(vid) if *offset_by_window => Ok(run.tensor(vid).arg()),
            Some(vid) => Ok(run.uncut(vid).arg()),
            None => run.ctx.absent().map_err(crate::error::kernel),
        },
        LaunchArg::InAuxPtr { slot, index } => match find_in(slot) {
            Some(vid) => {
                if let Some(bank) = run.banked(vid) {
                    return match index {
                        0 => Ok(bank.scales.arg()),
                        1 => match bank.biases {
                            Some(b) => Ok(b.arg()),
                            None => run.ctx.absent().map_err(crate::error::kernel),
                        },
                        _ => run.ctx.absent().map_err(crate::error::kernel),
                    };
                }
                if run.is_kv_cache(vid) {
                    let pool = run.pool(vid);
                    return match index {
                        0 => Ok(pool.keys.arg()),
                        1 => Ok(pool.values.arg()),
                        2 => Ok(pool.page_indices.arg()),
                        3 => Ok(pool.page_indptr.arg()),
                        _ => run.ctx.absent().map_err(crate::error::kernel),
                    };
                }
                run.ctx.absent().map_err(crate::error::kernel)
            }
            None => run.ctx.absent().map_err(crate::error::kernel),
        },
        LaunchArg::InWidePtr { slot } => match find_in(slot) {
            Some(vid) => Ok(run.uncut(vid).arg()),
            None => run.ctx.absent().map_err(crate::error::kernel),
        },
        LaunchArg::OutPtr { slot, .. } => match find_out(slot) {
            Some(vid) => Ok(run.tensor(vid).arg_mut()),
            None => run.ctx.absent().map_err(crate::error::kernel),
        },
        LaunchArg::OutWidePtr { slot } => match find_out(slot) {
            Some(vid) => Ok(run.uncut(vid).arg_mut()),
            None => run.ctx.absent().map_err(crate::error::kernel),
        },
        LaunchArg::KvPages { slot, plane } => match find_in(slot) {
            Some(vid) if run.is_kv_cache(vid) => {
                let pool = run.pool(vid);
                match plane {
                    0 => Ok(pool.keys.arg()),
                    1 => Ok(pool.values.arg()),
                    2 => Ok(pool.page_indices.arg()),
                    3 => Ok(pool.page_indptr.arg()),
                    _ => run.ctx.absent().map_err(crate::error::kernel),
                }
            }
            _ => run.ctx.absent().map_err(crate::error::kernel),
        },
        LaunchArg::SeqKvMeta => {
            for vid in call.ins.iter().flatten() {
                if run.is_kv_cache(*vid) {
                    return Ok(run.pool(*vid).page_indptr.arg());
                }
            }
            run.ctx.absent().map_err(crate::error::kernel)
        }
        LaunchArg::DeviceWindowPtr => Ok(ArgValue::U32(0)),
        LaunchArg::LiveRows | LaunchArg::BucketRows => Ok(ArgValue::U32(live_rows)),
        LaunchArg::Cols { slot } | LaunchArg::Stride { slot } => {
            let w = find_in(slot)
                .or_else(|| find_out(slot))
                .map_or(0, |vid| run.tensor(vid).width);
            Ok(ArgValue::U32(w))
        }
        LaunchArg::ConstU32(v) => Ok(ArgValue::U32(*v)),
        LaunchArg::ConstI32(v) => Ok(ArgValue::I32(*v)),
        LaunchArg::ConstF32(v) => Ok(ArgValue::F32(*v)),
        LaunchArg::ConstU64(v) => Ok(ArgValue::U32(*v as u32)),
        LaunchArg::Attr { name } => match find_attr(name) {
            Some(poem_ir::BoundAttr::U32(v)) => Ok(ArgValue::U32(*v)),
            Some(poem_ir::BoundAttr::I32(v)) => Ok(ArgValue::I32(*v)),
            Some(poem_ir::BoundAttr::F32(v)) => Ok(ArgValue::F32(*v)),
            Some(poem_ir::BoundAttr::Bool(b)) => Ok(ArgValue::U32(u32::from(*b))),
            _ => Ok(ArgValue::U32(0)),
        },
        LaunchArg::GridBase { .. } => Ok(ArgValue::U32(0)),
        LaunchArg::StepPlan
        | LaunchArg::ScratchPtr
        | LaunchArg::ScratchPtrOffset(_)
        | LaunchArg::ZeroedScratchPtr
        | LaunchArg::ExtraPtr
        | LaunchArg::NullPtr
        | LaunchArg::StateRows { .. }
        | LaunchArg::RaggedIndptr { .. }
        | LaunchArg::ExpertTable { .. }
        | LaunchArg::TmaMap { .. } => run.ctx.absent().map_err(crate::error::kernel),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use poem_ir::{LaunchPass, ScratchSpec};

    #[test]
    fn webgpu_storage_buffer_limit_rejects_oversized_wgsl_kernel_before_arena() {
        let mut spec = KernelSpec::builtin("wgpu", "acme.wide_fusion", "");
        let mut args: Vec<LaunchArg> = (0..9)
            .map(|i| LaunchArg::InPtr {
                slot: format!("in{i}"),
                offset_by_window: true,
            })
            .collect();
        args.push(LaunchArg::LiveRows);
        let launch = GenericLaunchSpec {
            binary: "wide.wgsl".into(),
            binary_bytes: b"@compute @workgroup_size(64) fn main() {}".to_vec(),
            step_prepare: None,
            passes: vec![LaunchPass {
                source: "wide.wgsl".into(),
                entry: "main".into(),
                grid: [1, 1, 1],
                block: [64, 1, 1],
                max_dynamic_smem: 0,
                shared_mem_bytes: 0,
                cluster: 0,
                cooperative: false,
                arch_accelerated: false,
                programmatic: false,
                constants: Vec::new(),
                threadgroup_mem: Vec::new(),
                args,
            }],
            scratch: ScratchSpec::default(),
        };
        assert_eq!(detect_shader_format(&launch).unwrap(), ShaderFormat::Wgsl);
        spec.impl_ = KernelImpl::GpuLaunch(launch);

        // 9 storage buffers > WebGPU default limit of 8 -> rejected!
        assert!(
            validate_webgpu_storage_buffer_limit(&spec, WEBGPU_DEFAULT_MAX_STORAGE_BUFFERS)
                .is_err()
        );
        assert!(filter_specs_for_gpu_limits(vec![spec.clone()], 8).is_empty());

        // Vulkan / high-limit device (16 storage buffers) -> admitted!
        assert!(validate_webgpu_storage_buffer_limit(&spec, 16).is_ok());
        assert_eq!(filter_specs_for_gpu_limits(vec![spec], 16).len(), 1);
    }

    #[test]
    fn spirv_magic_detection_accepts_valid_and_rejects_corrupt_spv() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&SPIRV_MAGIC.to_le_bytes());
        bytes.extend_from_slice(&0x0001_0500u32.to_le_bytes());
        let ok = GenericLaunchSpec {
            binary: "norm.spv".into(),
            binary_bytes: bytes,
            step_prepare: None,
            passes: vec![],
            scratch: ScratchSpec::default(),
        };
        assert_eq!(detect_shader_format(&ok).unwrap(), ShaderFormat::SpirV);

        let bad = GenericLaunchSpec {
            binary: "norm.spv".into(),
            binary_bytes: b"not spirv".to_vec(),
            step_prepare: None,
            passes: vec![],
            scratch: ScratchSpec::default(),
        };
        assert!(detect_shader_format(&bad).is_err());
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn gpu_poem_configure_lowers_for_vulkan_and_enforces_wgpu_storage_buffer_cap() {
        let vk = LoadedGpuPacks::builtin("vulkan", 16, 49152);
        let wg = LoadedGpuPacks::builtin("wgpu", WEBGPU_DEFAULT_MAX_STORAGE_BUFFERS, 16384);
        assert_ne!(vk.catalog_digest(), [0u8; 32]);
        assert_ne!(wg.catalog_digest(), [0u8; 32]);

        let spec = wg
            .specs
            .iter()
            .find(|s| s.symbol == "fused.rmsnorm")
            .expect("wgpu fused.rmsnorm");
        let KernelImpl::PoemConfigure(cfg) = &spec.impl_ else {
            panic!("wgpu fused.rmsnorm must be PoemConfigure");
        };
        let mut call = poem::star::pattern::CallSnapshot {
            symbol: "fused.rmsnorm".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        call.dtypes.insert("x".into(), poem_ir::Dtype::Bf16);
        call.cols.insert("x".into(), 128);
        let dev = poem::star::pattern::DevSnapshot {
            target: "wgpu".into(),
            max_smem: 16384,
            max_storage_buffers: 8,
            ..Default::default()
        };
        let plan = poem::star::pattern::eval_configure_variants(cfg, &call, &dev)
            .expect("eval wgpu rmsnorm")
            .expect("wgpu rmsnorm matches");
        let poem_ir::PassOp::Launch(pass) = &plan.passes[0] else {
            panic!("expected launch pass");
        };
        assert!(count_storage_buffers(pass) <= WEBGPU_DEFAULT_MAX_STORAGE_BUFFERS);
        let fire = launch_pass_to_gpu_fire(pass);
        assert!(!fire.file.is_empty() && !fire.entrypoint.is_empty());
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn vulkan_and_wgpu_primitive_manifests_evaluate_and_respect_wgpu_caps() {
        use poem::star::pattern::{CallSnapshot, DevSnapshot, eval_configure_variants};
        use poem_ir::{BoundAttr, ConcreteLaunchPlan, Dtype, PassOp};

        let vk = LoadedGpuPacks::builtin("vulkan", 16, 49152);
        let wg = LoadedGpuPacks::builtin("wgpu", WEBGPU_DEFAULT_MAX_STORAGE_BUFFERS, 16384);
        let vk_dev = DevSnapshot {
            target: "vulkan".into(),
            max_smem: 49152,
            max_storage_buffers: 16,
            ..Default::default()
        };
        let wg_dev = DevSnapshot {
            target: "wgpu".into(),
            max_smem: 16384,
            max_storage_buffers: WEBGPU_DEFAULT_MAX_STORAGE_BUFFERS,
            ..Default::default()
        };

        let set_slot = |c: &mut CallSnapshot, name: &str, dt: Dtype, rows: u32, cols: u32| {
            c.dtypes.insert(name.into(), dt);
            c.rows.insert(name.into(), rows);
            c.cols.insert(name.into(), cols);
            c.strides.insert(name.into(), cols);
        };

        let eval_both = |symbol: &str,
                         call: &CallSnapshot|
         -> (ConcreteLaunchPlan, ConcreteLaunchPlan) {
            assert!(vk.has_primitive(symbol), "vulkan missing `{symbol}`");
            assert!(wg.has_primitive(symbol), "wgpu missing `{symbol}`");
            let eval_one = |packs: &LoadedGpuPacks, dev: &DevSnapshot| -> ConcreteLaunchPlan {
                let idx = packs.primitive_specs[symbol];
                let KernelImpl::PoemConfigure(cfg) = &packs.specs[idx].impl_ else {
                    panic!("`{symbol}` must be PoemConfigure");
                };
                let plan = eval_configure_variants(cfg, call, dev)
                    .unwrap_or_else(|e| panic!("[{}] `{symbol}` errored: {e}", dev.target))
                    .unwrap_or_else(|| panic!("[{}] `{symbol}` declined", dev.target));
                assert!(!plan.passes.is_empty());
                for op in &plan.passes {
                    if let PassOp::Launch(pass) = op {
                        if dev.target == "wgpu" {
                            assert!(
                                count_storage_buffers(pass) <= WEBGPU_DEFAULT_MAX_STORAGE_BUFFERS,
                                "wgpu `{symbol}` exceeded 8 storage buffers"
                            );
                            assert!(pass.shared_mem_bytes <= 16384);
                        }
                        let fire = launch_pass_to_gpu_fire(pass);
                        assert!(
                            crate::kernels_slang::sources::key(
                                fire.entrypoint,
                                crate::kernels_slang::encode::Tier::Baseline
                            )
                            .is_some(),
                            "[{}] `{symbol}` entrypoint `{}` missing from kernels_slang",
                            dev.target,
                            fire.entrypoint
                        );
                    }
                }
                plan
            };
            (eval_one(&vk, &vk_dev), eval_one(&wg, &wg_dev))
        };

        fn first_pass(plan: &ConcreteLaunchPlan) -> LaunchPass {
            let PassOp::Launch(p) = &plan.passes[0] else {
                panic!("expected launch pass");
            };
            p.clone()
        }

        // 1. sampling.argmax
        let mut c = CallSnapshot {
            symbol: "sampling.argmax".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        set_slot(&mut c, "x", Dtype::Bf16, 8, 128);
        set_slot(&mut c, "y", Dtype::I32, 8, 4);
        c.attrs.insert("column".into(), BoundAttr::U32(0));
        let (vp, wp) = eval_both("sampling.argmax", &c);
        assert_eq!(first_pass(&vp).entry, "sampling_argmax_bf16");
        assert_eq!(first_pass(&wp).entry, "sampling_argmax_bf16");
        assert_eq!(count_storage_buffers(&first_pass(&wp)), 2);

        // 2. elemwise.unary
        let mut c = CallSnapshot {
            symbol: "elemwise.unary".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        set_slot(&mut c, "x", Dtype::Bf16, 8, 128);
        set_slot(&mut c, "y", Dtype::Bf16, 8, 128);
        c.attrs.insert("op".into(), BoundAttr::Str("silu".into()));
        let (vp, _) = eval_both("elemwise.unary", &c);
        assert_eq!(first_pass(&vp).entry, "elemwise_pointwise_silu_scaled_bf16");

        // 3. elemwise.binary (distinct + same=true WebGPU no-aliasing via NullPtr)
        let mut c = CallSnapshot {
            symbol: "elemwise.binary".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        set_slot(&mut c, "x", Dtype::Bf16, 8, 128);
        set_slot(&mut c, "y", Dtype::Bf16, 8, 128);
        set_slot(&mut c, "z", Dtype::Bf16, 8, 128);
        c.attrs.insert("op".into(), BoundAttr::Str("mul".into()));
        c.attrs.insert("same".into(), BoundAttr::Bool(false));
        let (_, wp) = eval_both("elemwise.binary", &c);
        assert_eq!(first_pass(&wp).entry, "elemwise_pointwise_mul_bf16");
        assert!(!matches!(first_pass(&wp).args[1], LaunchArg::NullPtr));
        c.attrs.insert("same".into(), BoundAttr::Bool(true));
        let (_, wp_same) = eval_both("elemwise.binary", &c);
        assert!(matches!(first_pass(&wp_same).args[1], LaunchArg::NullPtr));

        // 4. elemwise.cast (same-dtype + f32->bf16)
        let mut c = CallSnapshot {
            symbol: "elemwise.cast".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        set_slot(&mut c, "x", Dtype::Bf16, 8, 128);
        set_slot(&mut c, "y", Dtype::Bf16, 8, 128);
        let (vp, _) = eval_both("elemwise.cast", &c);
        assert_eq!(first_pass(&vp).entry, "gather_rows_place_words");
        set_slot(&mut c, "x", Dtype::F32, 8, 128);
        let (vp, _) = eval_both("elemwise.cast", &c);
        assert_eq!(first_pass(&vp).entry, "elemwise_pointwise_cast_f32_to_bf16");

        // 5. elemwise.rope
        let mut c = CallSnapshot {
            symbol: "elemwise.rope".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        set_slot(&mut c, "q", Dtype::Bf16, 8, 256);
        set_slot(&mut c, "k", Dtype::Bf16, 8, 128);
        set_slot(&mut c, "positions", Dtype::I32, 8, 1);
        set_slot(&mut c, "q_out", Dtype::Bf16, 8, 256);
        set_slot(&mut c, "k_out", Dtype::Bf16, 8, 128);
        c.attrs.insert("mode".into(), BoundAttr::Str("full".into()));
        c.attrs.insert("head_dim".into(), BoundAttr::U32(64));
        c.attrs.insert("rotary_dim".into(), BoundAttr::U32(64));
        c.attrs.insert("span".into(), BoundAttr::U32(32));
        c.attrs.insert("theta".into(), BoundAttr::F32(10000.0));
        c.attrs.insert("interleaved".into(), BoundAttr::Bool(false));
        let (vp, _) = eval_both("elemwise.rope", &c);
        assert_eq!(vp.passes.len(), 2);
        assert_eq!(first_pass(&vp).entry, "elemwise_rope_neox_bf16");
        assert_eq!(first_pass(&vp).block, [64, 1, 1]);

        // 6. elemwise.rope_axes
        let mut c = CallSnapshot {
            symbol: "elemwise.rope_axes".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        set_slot(&mut c, "x", Dtype::Bf16, 8, 128);
        set_slot(&mut c, "positions", Dtype::F32, 8, 2);
        set_slot(&mut c, "y", Dtype::Bf16, 8, 128);
        c.attrs.insert("d0".into(), BoundAttr::U32(32));
        c.attrs.insert("d1".into(), BoundAttr::U32(32));
        c.attrs.insert("d2".into(), BoundAttr::U32(0));
        c.attrs.insert("d3".into(), BoundAttr::U32(0));
        c.attrs.insert("t0".into(), BoundAttr::F32(10000.0));
        c.attrs.insert("t1".into(), BoundAttr::F32(10000.0));
        c.attrs.insert("t2".into(), BoundAttr::F32(10000.0));
        c.attrs.insert("t3".into(), BoundAttr::F32(10000.0));
        c.attrs.insert("form".into(), BoundAttr::U32(0));
        c.attrs.insert("rotary_dim".into(), BoundAttr::U32(64));
        c.attrs.insert("head_dim".into(), BoundAttr::U32(64));
        let (vp, _) = eval_both("elemwise.rope_axes", &c);
        assert_eq!(first_pass(&vp).entry, "elemwise_rope_axes_bf16");

        // 7. gather.rows
        let mut c = CallSnapshot {
            symbol: "gather.rows".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        set_slot(&mut c, "x", Dtype::Bf16, 32, 128);
        set_slot(&mut c, "rows", Dtype::I32, 8, 1);
        set_slot(&mut c, "y", Dtype::Bf16, 8, 128);
        let (vp, _) = eval_both("gather.rows", &c);
        assert_eq!(first_pass(&vp).entry, "gather_rows_words");

        // 8. gather.slice
        let mut c = CallSnapshot {
            symbol: "gather.slice".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        set_slot(&mut c, "x", Dtype::Bf16, 8, 128);
        set_slot(&mut c, "y", Dtype::Bf16, 8, 64);
        c.attrs.insert("offset".into(), BoundAttr::U32(32));
        c.attrs.insert("width".into(), BoundAttr::U32(64));
        let (vp, _) = eval_both("gather.slice", &c);
        assert_eq!(first_pass(&vp).entry, "gather_rows_select_words");

        // 9. gather.split_heads (equal + asymmetric)
        let mut c = CallSnapshot {
            symbol: "gather.split_heads".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        set_slot(&mut c, "x", Dtype::Bf16, 8, 256);
        set_slot(&mut c, "left", Dtype::Bf16, 8, 128);
        set_slot(&mut c, "right", Dtype::Bf16, 8, 128);
        c.attrs.insert("heads".into(), BoundAttr::U32(2));
        c.attrs.insert("left_dim".into(), BoundAttr::U32(64));
        c.attrs.insert("right_dim".into(), BoundAttr::U32(64));
        let (vp, _) = eval_both("gather.split_heads", &c);
        assert_eq!(first_pass(&vp).entry, "gather_rows_split_q_gate_words");
        set_slot(&mut c, "x", Dtype::Bf16, 8, 384);
        set_slot(&mut c, "left", Dtype::Bf16, 8, 256);
        set_slot(&mut c, "right", Dtype::Bf16, 8, 128);
        c.attrs.insert("left_dim".into(), BoundAttr::U32(128));
        c.attrs.insert("right_dim".into(), BoundAttr::U32(64));
        let (vp, _) = eval_both("gather.split_heads", &c);
        assert_eq!(first_pass(&vp).entry, "attn_mla_split_q_b_bf16");

        // 10. gather.pool_rows & 11. gather.merge_rows
        let mut c = CallSnapshot {
            symbol: "gather.pool_rows".into(),
            bucket_rows: 4,
            ..Default::default()
        };
        set_slot(&mut c, "x", Dtype::Bf16, 16, 128);
        set_slot(&mut c, "y", Dtype::Bf16, 4, 128);
        c.attrs.insert("side".into(), BoundAttr::U32(2));
        let (vp, _) = eval_both("gather.pool_rows", &c);
        assert_eq!(first_pass(&vp).entry, "gather_rows_pool_bf16");

        c.symbol = "gather.merge_rows".into();
        set_slot(&mut c, "y", Dtype::Bf16, 4, 512);
        let (vp, _) = eval_both("gather.merge_rows", &c);
        assert_eq!(first_pass(&vp).entry, "gather_rows_copy_words");

        // 12. gather.scatter_live_rows
        let mut c = CallSnapshot {
            symbol: "gather.scatter_live_rows".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        set_slot(&mut c, "src", Dtype::Bf16, 8, 128);
        set_slot(&mut c, "routes", Dtype::I32, 8, 1);
        set_slot(&mut c, "y", Dtype::Bf16, 32, 128);
        let (vp, _) = eval_both("gather.scatter_live_rows", &c);
        assert_eq!(first_pass(&vp).entry, "gather_rows_scatter_live_words");

        // 13. gather.pixels
        let mut c = CallSnapshot {
            symbol: "gather.pixels".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        set_slot(&mut c, "x", Dtype::U8, 8, 12);
        set_slot(&mut c, "y", Dtype::Bf16, 8, 24);
        c.attrs.insert("patch".into(), BoundAttr::U32(2));
        c.attrs.insert("order".into(), BoundAttr::U32(0));
        c.attrs.insert("temporal".into(), BoundAttr::U32(2));
        for k in ["mean0", "mean1", "mean2", "std0", "std1", "std2"] {
            c.attrs.insert(k.into(), BoundAttr::F32(0.5));
        }
        let (vp, _) = eval_both("gather.pixels", &c);
        assert_eq!(first_pass(&vp).entry, "gather_pixels_bf16");

        // 14. gather.embed (dense + concat)
        let mut c = CallSnapshot {
            symbol: "gather.embed".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        set_slot(&mut c, "ids", Dtype::I32, 8, 1);
        set_slot(&mut c, "table", Dtype::Bf16, 128, 128);
        set_slot(&mut c, "y", Dtype::Bf16, 8, 128);
        c.attrs.insert("mode".into(), BoundAttr::U32(0));
        c.attrs.insert("vocab".into(), BoundAttr::U32(128));
        c.attrs.insert("concat".into(), BoundAttr::Bool(false));
        let (vp, _) = eval_both("gather.embed", &c);
        assert_eq!(first_pass(&vp).entry, "gather_embed_bf16");
        set_slot(&mut c, "ids", Dtype::I32, 8, 2);
        set_slot(&mut c, "y", Dtype::Bf16, 8, 256);
        c.attrs.insert("concat".into(), BoundAttr::Bool(true));
        let (vp, _) = eval_both("gather.embed", &c);
        assert_eq!(first_pass(&vp).entry, "gather_embed_concat_bf16");

        // 15. linear.moe_combine
        let mut c = CallSnapshot {
            symbol: "linear.moe_combine".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        set_slot(&mut c, "routed", Dtype::Bf16, 32, 128);
        set_slot(&mut c, "weights", Dtype::F32, 8, 4);
        set_slot(&mut c, "y", Dtype::Bf16, 8, 128);
        let (vp, _) = eval_both("linear.moe_combine", &c);
        assert_eq!(
            first_pass(&vp).entry,
            "linear_moe_combine_weighted_sum_bf16"
        );

        // 16. linear.group_routes
        let mut c = CallSnapshot {
            symbol: "linear.group_routes".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        set_slot(&mut c, "routes", Dtype::I32, 8, 4);
        c.attrs.insert("groups".into(), BoundAttr::U32(4));
        let (vp, _) = eval_both("linear.group_routes", &c);
        assert_eq!(first_pass(&vp).entry, "linear_moe_route_group_routes");

        // Verify WGPU declines when max_storage_buffers is below the kernel's need.
        let tight_wgpu = DevSnapshot {
            target: "wgpu".into(),
            max_smem: 16384,
            max_storage_buffers: 2,
            ..Default::default()
        };
        let embed_idx = wg.primitive_specs["gather.embed"];
        let KernelImpl::PoemConfigure(embed_cfg) = &wg.specs[embed_idx].impl_ else {
            panic!("expected PoemConfigure");
        };
        let mut embed_c = CallSnapshot {
            symbol: "gather.embed".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        set_slot(&mut embed_c, "ids", Dtype::I32, 8, 1);
        set_slot(&mut embed_c, "table", Dtype::Bf16, 128, 128);
        set_slot(&mut embed_c, "y", Dtype::Bf16, 8, 128);
        embed_c.attrs.insert("mode".into(), BoundAttr::U32(0));
        embed_c.attrs.insert("vocab".into(), BoundAttr::U32(128));
        embed_c
            .attrs
            .insert("concat".into(), BoundAttr::Bool(false));
        assert!(
            eval_configure_variants(embed_cfg, &embed_c, &tight_wgpu)
                .expect("eval tight wgpu")
                .is_none(),
            "wgpu must decline 3-buffer gather.embed when max_storage_buffers == 2"
        );
    }
}
