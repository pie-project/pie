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
/// shader pass, accounting for WebGPU one-segment (`.s1`) pool builds where
/// `LaunchArg::PoolSegments` binds 1 segment instead of 4.
#[must_use]
pub fn count_storage_buffers_for(pass: &LaunchPass, one_segment: bool) -> u32 {
    pass.args
        .iter()
        .map(|a| match a {
            LaunchArg::PoolSegments { .. } => {
                if one_segment {
                    1
                } else {
                    4
                }
            }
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
            | LaunchArg::ExtraPtr => 1,
            _ => 0,
        })
        .sum()
}

/// Counts the number of storage buffer bindings required by one Layer-1 compute
/// shader pass in default 4-segment mode (`PoolSegments` counts as 4).
#[must_use]
pub fn count_storage_buffers(pass: &LaunchPass) -> u32 {
    count_storage_buffers_for(pass, false)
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
        .strip_prefix("vulkan/")
        .or_else(|| pass.source.strip_prefix("wgpu/"))
        .unwrap_or(pass.source.as_str());
    let tier = match pass.tier {
        1 => crate::kernels_slang::encode::Tier::Subgroup,
        2 => crate::kernels_slang::encode::Tier::Fp16,
        3 => crate::kernels_slang::encode::Tier::Coopmat,
        _ => crate::kernels_slang::encode::Tier::Baseline,
    };
    crate::kernels_slang::encode::Fire {
        file: intern_static(rel),
        entrypoint: intern_static(&pass.entry),
        tier,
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

/// The plan each spec of a pack took for a call, by the pack, the spec
/// and the hash of the call's snapshot ([`served_key`]).
#[cfg(not(target_arch = "wasm32"))]
type ServedPlans = rustc_hash::FxHashMap<(usize, usize, u64), Option<std::rc::Rc<Served>>>;

#[cfg(not(target_arch = "wasm32"))]
thread_local! {
    /// The plans a walk on this thread took: a walk that fires a call
    /// again lays no snapshot, and walks on two threads share no lock.
    static SERVED: std::cell::RefCell<ServedPlans> =
        const { std::cell::RefCell::new(ServedPlans::with_hasher(rustc_hash::FxBuildHasher)) };
}

/// A plan a spec took for a call, with what each launch pass reads of the
/// plan resolved once: its fire and each argument's slot.
#[cfg(not(target_arch = "wasm32"))]
struct Served {
    plan: poem_ir::ConcreteLaunchPlan,
    passes: Vec<Option<Recipe>>,
}

/// A launch pass as a walk fires it.
#[cfg(not(target_arch = "wasm32"))]
struct Recipe {
    fire: crate::kernels_slang::encode::Fire,
    has_out: bool,
    has_scratch_offset: bool,
    windowed: bool,
    /// Each argument's slot among the call's inputs, outputs and attributes.
    slots: Vec<ArgSlot>,
}

/// Where an argument's named slot lies among a call's inputs, outputs and
/// attributes, as a [`SlotNames`] names them (or a slot named by its index).
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy, Default)]
struct ArgSlot {
    input: Option<usize>,
    output: Option<usize>,
    attr: Option<usize>,
}

#[cfg(not(target_arch = "wasm32"))]
impl ArgSlot {
    fn of(slots: Option<&SlotNames>, arg: &LaunchArg) -> ArgSlot {
        let at = |names: Option<&Vec<String>>, name: &str| {
            names
                .and_then(|n| n.iter().position(|n| n == name))
                .or_else(|| name.parse::<usize>().ok())
        };
        let name = match arg {
            LaunchArg::PoolSegments { slot, .. }
            | LaunchArg::InPtr { slot, .. }
            | LaunchArg::InAuxPtr { slot, .. }
            | LaunchArg::InWidePtr { slot }
            | LaunchArg::OutPtr { slot, .. }
            | LaunchArg::OutWidePtr { slot }
            | LaunchArg::KvPages { slot, .. }
            | LaunchArg::RaggedIndptr { slot }
            | LaunchArg::Cols { slot }
            | LaunchArg::Stride { slot } => slot.as_str(),
            LaunchArg::Attr { name } => name.as_str(),
            _ => return ArgSlot::default(),
        };
        ArgSlot {
            input: at(slots.map(|s| &s.0), name),
            output: at(slots.map(|s| &s.1), name),
            attr: at(slots.map(|s| &s.2), name),
        }
    }

    fn input(self, call: &poem_ir::BoundCall) -> Option<poem_ir::ValueId> {
        call.ins.get(self.input?).copied().flatten()
    }

    fn output(self, call: &poem_ir::BoundCall) -> Option<poem_ir::ValueId> {
        call.outs.get(self.output?).copied().flatten()
    }

    fn attr(self, call: &poem_ir::BoundCall) -> Option<&poem_ir::BoundAttr> {
        call.attrs.get(self.attr?)
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Served {
    fn of(plan: poem_ir::ConcreteLaunchPlan, slots: Option<&SlotNames>) -> Served {
        let passes = plan
            .passes
            .iter()
            .map(|op| match op {
                poem_ir::PassOp::Launch(pass) => Some(Recipe {
                    fire: launch_pass_to_gpu_fire(pass),
                    has_out: pass.args.iter().any(|a| {
                        matches!(a, LaunchArg::OutPtr { .. } | LaunchArg::OutWidePtr { .. })
                    }),
                    has_scratch_offset: pass
                        .args
                        .iter()
                        .any(|a| matches!(a, LaunchArg::ScratchPtrOffset(_))),
                    windowed: pass
                        .args
                        .iter()
                        .any(|a| matches!(a, LaunchArg::DeviceWindowPtr)),
                    slots: pass.args.iter().map(|a| ArgSlot::of(slots, a)).collect(),
                }),
                _ => None,
            })
            .collect();
        Served { plan, passes }
    }
}

/// Runtime Tier-1 `.poem` `configure(call, dev)` launcher for `backend-vulkan`
/// and `backend-wgpu` (zero Starlark runtime on `wasm32`).
pub struct LoadedGpuPacks {
    target: &'static str,
    specs: Vec<KernelSpec>,
    #[cfg(not(target_arch = "wasm32"))]
    primitive_specs: rustc_hash::FxHashMap<String, usize>,
    #[cfg(not(target_arch = "wasm32"))]
    slots: rustc_hash::FxHashMap<String, SlotNames>,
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
            let mut m = rustc_hash::FxHashMap::default();
            for p in poem_compiler::kernels::builtin_patterns(target) {
                m.entry(p.symbol.clone())
                    .or_insert_with(|| (p.ins.clone(), p.outs.clone(), p.attrs.clone()));
            }
            let mut prim = rustc_hash::FxHashMap::default();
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
            .find(|&&vid| {
                !matches!(
                    run.values().get(vid.0 as usize).map(|d| &d.def),
                    Some(poem_ir::Def::Cache(_))
                ) && (!matches!(
                    run.values().get(vid.0 as usize).map(|d| &d.def),
                    Some(poem_ir::Def::Weight(_))
                ) || run.banked(vid).is_none())
            })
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
        // arena did not place `out_slot` on `in_slot` (because `in_slot`
        // has another consumer), decline so the caller copies first.
        for (out_slot, in_slot) in &spec.inplace {
            if let (Some(o_vid), Some(i_vid)) = (find_out(out_slot), find_in(in_slot))
                && !run
                    .handles()
                    .same_place(run.tensor(o_vid).buf, run.tensor(i_vid).buf)
            {
                return Ok(false);
            }
        }

        let one_segment = self.target == "wgpu"
            && self.max_storage_buffers
                < crate::kernels_slang::POOL_OWN_MAX + crate::kernels_slang::SEGMENTS as u32;

        let eval_plan = |snap: &poem::star::pattern::CallSnapshot| -> Result<
            Option<poem_ir::ConcreteLaunchPlan>,
            poem_exec::KernelError,
        > {
            let snap_key = fingerprint_call_snapshot(snap);
            let cache_key = (spec_idx, snap.bucket_rows, snap_key);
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
                        poem::star::pattern::eval_configure_variants(cfg, snap, &dev_snap)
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
                return Ok(None);
            };
            // Enforce storage buffer (accounting for WGPU `.s1` one-segment pool builds)
            // and workgroup memory caps on every pass before firing.
            for op in &plan.passes {
                if let poem_ir::PassOp::Launch(pass) = op
                    && (count_storage_buffers_for(pass, one_segment) > self.max_storage_buffers
                        || pass.shared_mem_bytes > self.max_workgroup_mem)
                {
                    return Ok(None);
                }
            }
            Ok(Some(plan))
        };

        // During load-time arming (`ctx.naming().is_some()`), probe every
        // representative row count up to `names.most_rows()` so every pipeline
        // that any serving rung may launch is pre-compiled at load (`built_in_fire == 0`).
        if let Some(names) = run.ctx.naming() {
            use crate::backend::Tactics as _;
            use crate::kernels_slang::Tier;

            let call_snap =
                build_gpu_call_snapshot(run, call, slots, fan, bucket_rows, one_segment);

            let most_rows = names.most_rows().max(bucket_rows);
            let mut probes: Vec<u32> = [1u32, 2, 4, 8, 16, 32, 64, 128, 256, most_rows]
                .into_iter()
                .filter(|&r| r >= 1 && r <= most_rows)
                .collect();
            probes.push(bucket_rows);
            probes.sort_unstable();
            probes.dedup();

            // Dynamic row slots (non-weight, non-cache slots carrying `tensor_rows`).
            let dynamic_row_slots: Vec<String> = if let Some(tr) = tensor_rows {
                let mut names_vec = Vec::new();
                for (idx, opt_vid) in call.ins.iter().enumerate() {
                    let Some(vid) = opt_vid else { continue };
                    let def = run.values().get(vid.0 as usize).map(|d| &d.def);
                    if matches!(def, Some(poem_ir::Def::Weight(_) | poem_ir::Def::Cache(_))) {
                        continue;
                    }
                    let slot_name = slots
                        .and_then(|s| s.0.get(idx))
                        .cloned()
                        .unwrap_or_else(|| idx.to_string());
                    if call_snap.rows.get(&slot_name) == Some(&tr) {
                        names_vec.push(slot_name);
                    }
                }
                for (idx, opt_vid) in call.outs.iter().enumerate() {
                    let Some(vid) = opt_vid else { continue };
                    let _ = vid;
                    let slot_name = slots
                        .and_then(|s| s.1.get(idx))
                        .cloned()
                        .unwrap_or_else(|| format!("out{idx}"));
                    if call_snap.rows.get(&slot_name) == Some(&tr)
                        && !names_vec.contains(&slot_name)
                    {
                        names_vec.push(slot_name);
                    }
                }
                names_vec
            } else {
                Vec::new()
            };

            let dev_tier = run.tier();
            let mut plans_for_naming: Vec<poem_ir::ConcreteLaunchPlan> = Vec::new();
            let mut any_declined = false;
            for &r in &probes {
                let mut probe = call_snap.clone();
                probe.bucket_rows = r;
                let scaled_rows = r.saturating_mul(fan);
                for slot_name in &dynamic_row_slots {
                    probe.rows.insert(slot_name.clone(), scaled_rows);
                }
                let coopmat = matches!(dev_tier, Tier::Coopmat)
                    || matches!(run.tuning().gemm(dev_tier, r).tier, Tier::Coopmat);
                probe
                    .tuning
                    .insert("has_coopmat".into(), poem_ir::BoundAttr::Bool(coopmat));
                match eval_plan(&probe)? {
                    Some(plan) => {
                        if !plans_for_naming.contains(&plan) {
                            plans_for_naming.push(plan);
                        }
                    }
                    None => {
                        any_declined = true;
                    }
                }
            }

            if !plans_for_naming.is_empty() {
                names.fork();
                for (way, plan) in plans_for_naming.iter().enumerate() {
                    if way > 0 {
                        names.or();
                    }
                    for op in &plan.passes {
                        match op {
                            poem_ir::PassOp::Launch(pass) => {
                                let fire = launch_pass_to_gpu_fire(pass);
                                names.either(&[fire]).map_err(crate::error::kernel)?;
                            }
                            poem_ir::PassOp::BlasGemm(bg) => {
                                if let (Some(a_id), Some(b_id), Some(out_id)) =
                                    (find_in(&bg.a), find_in(&bg.b), find_out(&bg.out))
                                    && run.banked(b_id).is_none()
                                    && run.maybe_stored(b_id).is_none()
                                {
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
                            poem_ir::PassOp::MemsetZero(_) => {}
                        }
                    }
                }
                names.join();
            }
            return Ok(!plans_for_naming.is_empty() && !any_declined);
        }

        let key = (
            spec_idx,
            served_key(run, call, slots, spec_idx, fan, bucket_rows, one_segment),
        );
        let key = (std::ptr::from_ref(self) as usize, key.0, key.1);
        let served = SERVED.with(|cache| cache.borrow().get(&key).cloned());
        let plan = match served {
            Some(plan) => plan,
            None => {
                let snap = build_gpu_call_snapshot(run, call, slots, fan, bucket_rows, one_segment);
                let plan = eval_plan(&snap)?.map(|plan| std::rc::Rc::new(Served::of(plan, slots)));
                SERVED.with(|cache| cache.borrow_mut().insert(key, plan.clone()));
                plan
            }
        };
        let Some(served) = plan else {
            return Ok(false);
        };
        let plan = &served.plan;

        // Resolve per-dispatch spatial scratch planes if the plan requests scratch.
        let scratch_planes: Option<(crate::kernels_slang::Tensor, crate::kernels_slang::Tensor)> =
            if plan.scratch_bytes > 0 {
                if call.symbol == "conv.group_norm" {
                    let Some(grid_vid) = find_in("grid") else {
                        return Ok(false);
                    };
                    let groups = slots
                        .and_then(|s| s.2.iter().position(|n| n == "groups"))
                        .and_then(|at| call.attrs.get(at))
                        .and_then(|a| match a {
                            poem_ir::BoundAttr::U32(g) => Some(*g),
                            poem_ir::BoundAttr::I32(g) => u32::try_from(*g).ok(),
                            _ => None,
                        })
                        .unwrap_or(0);
                    let clips = run.tensor(grid_vid).rows;
                    let Some(pair) = run.spatial_moments(clips, groups) else {
                        return Ok(false);
                    };
                    Some(pair)
                } else {
                    return Ok(false);
                }
            } else {
                None
            };

        for (op, recipe) in plan.passes.iter().zip(&served.passes) {
            match op {
                poem_ir::PassOp::Launch(pass) => {
                    let recipe = recipe.as_ref().expect("a launch pass has its recipe");
                    let pass_window = if recipe.windowed {
                        let mut first_row0: Option<u32> = None;
                        let mut uniform = true;
                        for (a, at) in pass.args.iter().zip(&recipe.slots) {
                            let vid = match a {
                                LaunchArg::InPtr {
                                    offset_by_window: true,
                                    ..
                                } => at.input(call).filter(|&v| {
                                    !matches!(
                                        run.values().get(v.0 as usize).map(|d| &d.def),
                                        Some(poem_ir::Def::Weight(_) | poem_ir::Def::Cache(_))
                                    )
                                }),
                                LaunchArg::OutPtr {
                                    offset_by_window: true,
                                    ..
                                } => at.output(call),
                                _ => None,
                            };
                            if let Some(v) = vid {
                                let (_, r0, _) = run.rowed(v);
                                match first_row0 {
                                    None => first_row0 = Some(r0),
                                    Some(prev) if prev == r0 => {}
                                    Some(_) => {
                                        uniform = false;
                                        break;
                                    }
                                }
                            }
                        }
                        if uniform { first_row0 } else { None }
                    } else {
                        None
                    };
                    let mut args = Vec::with_capacity(pass.args.len() + 4);
                    for (arg, &at) in pass.args.iter().zip(&recipe.slots) {
                        push_gpu_arg(
                            arg,
                            at,
                            run,
                            call,
                            slots,
                            bucket_rows,
                            scratch_planes,
                            recipe.has_out,
                            recipe.has_scratch_offset,
                            pass_window,
                            &mut args,
                        )?;
                    }
                    run.ctx
                        .fire(recipe.fire, &args)
                        .map_err(crate::error::kernel)?;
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
                poem_ir::PassOp::MemsetZero(_) => return Ok(false),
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

/// A tuning entry of a call's snapshot.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy)]
enum Tune {
    Bool(bool),
    U32(u32),
    Str(&'static str),
}

/// What a call's snapshot is made of, as [`visit_gpu_call`] reads it: its
/// tuning entries, each input's and output's element, rows and columns, and
/// its attributes. [`Snapshot`] lays them in a [`CallSnapshot`]; [`Keyed`]
/// hashes them, so a walk finds the plan a call took before without laying
/// its snapshot again.
#[cfg(not(target_arch = "wasm32"))]
trait SnapSink {
    fn tuning(&mut self, key: &'static str, value: Tune);
    /// Input `idx` (`out` false, the last one laid under its name wins) or
    /// output `idx` (`out` true, laid only where no input took its name).
    fn slot(&mut self, out: bool, idx: usize, dtype: poem_ir::Dtype, rows: u32, cols: u32);
    fn attr(&mut self, idx: usize, value: &poem_ir::BoundAttr);
}

#[cfg(not(target_arch = "wasm32"))]
struct Snapshot<'a> {
    snap: poem::star::pattern::CallSnapshot,
    slots: Option<&'a SlotNames>,
}

#[cfg(not(target_arch = "wasm32"))]
impl SnapSink for Snapshot<'_> {
    fn tuning(&mut self, key: &'static str, value: Tune) {
        let value = match value {
            Tune::Bool(b) => poem_ir::BoundAttr::Bool(b),
            Tune::U32(u) => poem_ir::BoundAttr::U32(u),
            Tune::Str(s) => poem_ir::BoundAttr::Str(s.into()),
        };
        self.snap.tuning.insert(key.into(), value);
    }

    fn slot(&mut self, out: bool, idx: usize, dtype: poem_ir::Dtype, rows: u32, cols: u32) {
        let snap = &mut self.snap;
        if out {
            let name = self
                .slots
                .and_then(|s| s.1.get(idx))
                .cloned()
                .unwrap_or_else(|| format!("out{idx}"));
            snap.dtypes.entry(name.clone()).or_insert(dtype);
            snap.rows.entry(name.clone()).or_insert(rows);
            snap.cols.entry(name.clone()).or_insert(cols);
            snap.strides.entry(name).or_insert(cols);
        } else {
            let name = self
                .slots
                .and_then(|s| s.0.get(idx))
                .cloned()
                .unwrap_or_else(|| idx.to_string());
            snap.dtypes.insert(name.clone(), dtype);
            snap.rows.insert(name.clone(), rows);
            snap.cols.insert(name.clone(), cols);
            snap.strides.insert(name, cols);
        }
    }

    fn attr(&mut self, idx: usize, value: &poem_ir::BoundAttr) {
        let name = self
            .slots
            .and_then(|s| s.2.get(idx))
            .cloned()
            .unwrap_or_else(|| format!("attr{idx}"));
        self.snap.attrs.insert(name, value.clone());
    }
}

/// Every part of a call's snapshot hashed in the order it is read: two
/// calls of one spec that hash alike lay one snapshot, so take one plan.
/// A tuning entry hashes its name by where the name lies, a walk's every
/// read of it from one place in [`visit_gpu_call`].
#[cfg(not(target_arch = "wasm32"))]
struct Keyed(rustc_hash::FxHasher);

#[cfg(not(target_arch = "wasm32"))]
impl SnapSink for Keyed {
    fn tuning(&mut self, key: &'static str, value: Tune) {
        use std::hash::Hash;
        (key.as_ptr(), key.len()).hash(&mut self.0);
        match value {
            Tune::Bool(b) => (0u8, u32::from(b)).hash(&mut self.0),
            Tune::U32(u) => (1u8, u).hash(&mut self.0),
            Tune::Str(s) => (2u8, s.as_ptr(), s.len()).hash(&mut self.0),
        }
    }

    fn slot(&mut self, out: bool, idx: usize, dtype: poem_ir::Dtype, rows: u32, cols: u32) {
        use std::hash::Hash;
        (out, idx, core::mem::discriminant(&dtype), rows, cols).hash(&mut self.0);
    }

    fn attr(&mut self, idx: usize, value: &poem_ir::BoundAttr) {
        use std::hash::Hash;
        idx.hash(&mut self.0);
        hash_bound_attr(value, &mut self.0);
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn build_gpu_call_snapshot<B: crate::backend::GpuApi>(
    run: &crate::run::Run<'_, B>,
    call: &poem_ir::BoundCall,
    slots: Option<&SlotNames>,
    fan: u32,
    bucket_rows: u32,
    one_segment: bool,
) -> poem::star::pattern::CallSnapshot {
    let mut sink = Snapshot {
        snap: poem::star::pattern::CallSnapshot {
            symbol: call.symbol.clone(),
            bucket_rows: bucket_rows.max(1),
            fan,
            ..Default::default()
        },
        slots,
    };
    visit_gpu_call(run, call, slots, bucket_rows, one_segment, &mut sink);
    sink.snap
}

/// The key of the plan spec `spec_idx` lays for `call` at `bucket_rows`:
/// the hash of what [`build_gpu_call_snapshot`] would lay.
#[cfg(not(target_arch = "wasm32"))]
fn served_key<B: crate::backend::GpuApi>(
    run: &crate::run::Run<'_, B>,
    call: &poem_ir::BoundCall,
    slots: Option<&SlotNames>,
    spec_idx: usize,
    fan: u32,
    bucket_rows: u32,
    one_segment: bool,
) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut sink = Keyed(rustc_hash::FxHasher::default());
    (spec_idx, bucket_rows.max(1), fan).hash(&mut sink.0);
    visit_gpu_call(run, call, slots, bucket_rows, one_segment, &mut sink);
    sink.0.finish()
}

#[cfg(not(target_arch = "wasm32"))]
fn visit_gpu_call<B: crate::backend::GpuApi>(
    run: &crate::run::Run<'_, B>,
    call: &poem_ir::BoundCall,
    slots: Option<&SlotNames>,
    bucket_rows: u32,
    one_segment: bool,
    sink: &mut impl SnapSink,
) {
    use crate::backend::Tactics as _;
    use crate::kernels_slang::Tier;

    let dev_tier = run.tier();
    let tier_str = match dev_tier {
        Tier::Baseline => "baseline",
        Tier::Subgroup => "subgroup",
        Tier::Fp16 => "fp16",
        Tier::Coopmat => "coopmat",
    };
    sink.tuning("device_tier", Tune::Str(tier_str));
    sink.tuning(
        "has_subgroup",
        Tune::Bool(!matches!(dev_tier, Tier::Baseline)),
    );
    let gemm_tactic = run.tuning().gemm(dev_tier, bucket_rows);
    sink.tuning(
        "has_coopmat",
        Tune::Bool(matches!(dev_tier, Tier::Coopmat) || matches!(gemm_tactic.tier, Tier::Coopmat)),
    );
    sink.tuning("one_segment", Tune::Bool(one_segment));
    sink.tuning("binds_overlap", Tune::Bool(run.ctx.binds_overlap()));
    sink.tuning("fixed_rows", Tune::Bool(run.ctx.fixed_rows()));
    sink.tuning("is_step_window", Tune::Bool(run.is_step_window()));
    let kq = run.tuning().kquant();
    sink.tuning("kquant_slices", Tune::U32(kq.slices));
    sink.tuning(
        "kquant_subgroup",
        Tune::Bool(matches!(kq.tier, Tier::Subgroup)),
    );
    sink.tuning(
        "lora_subgroup",
        Tune::Bool(matches!(run.tuning().lora_tier(), Tier::Subgroup)),
    );
    let rec = run.tuning().recurrent();
    sink.tuning(
        "recurrent_subgroup",
        Tune::Bool(matches!(rec.tier, Tier::Subgroup)),
    );
    sink.tuning(
        "recurrent_register_min_rows",
        Tune::U32(rec.register_min_rows),
    );

    let mut act_k: Option<u32> = None;
    let mut stored_w: Option<crate::kernels_slang::Tensor> = None;
    for (idx, opt_vid) in call.ins.iter().enumerate() {
        let Some(vid) = opt_vid else { continue };
        let def = run.values().get(vid.0 as usize).map(|d| &d.def);
        if matches!(def, Some(poem_ir::Def::Cache(_))) {
            if run.is_kv_cache(*vid) {
                let pool = run.pool(*vid);
                sink.slot(false, idx, pool.keys.dtype, pool.keys.rows, pool.keys.width);
                sink.tuning("pool_words", Tune::U32(pool.pool.words));
                sink.tuning("pool_origin0", Tune::U32(pool.origin[0]));
                sink.tuning("pool_origin1", Tune::U32(pool.origin[1]));
                sink.tuning("pool_page_stride0", Tune::U32(pool.page_stride[0]));
                sink.tuning("pool_page_stride1", Tune::U32(pool.page_stride[1]));
                sink.tuning(
                    "kv_page_size",
                    Tune::U32(u32::try_from(pool.page_size).unwrap_or(0)),
                );
                sink.tuning(
                    "kv_head_stride",
                    Tune::U32(u32::try_from(pool.head_stride).unwrap_or(0)),
                );
                sink.tuning(
                    "kv_seq_stride",
                    Tune::U32(u32::try_from(pool.seq_stride).unwrap_or(0)),
                );
            } else {
                let pool = run.recurrent(*vid);
                sink.slot(
                    false,
                    idx,
                    pool.state.dtype,
                    pool.state.rows,
                    pool.state.width,
                );
                sink.tuning("pool_words", Tune::U32(pool.pool.words));
                sink.tuning("state_origin", Tune::U32(pool.origin));
                sink.tuning("state_slot_stride", Tune::U32(pool.slot_stride));
                sink.tuning("state_pieces", Tune::U32(pool.pieces));
                sink.tuning("state_piece_first", Tune::U32(pool.piece_first));
                sink.tuning("state_piece_atoms", Tune::U32(pool.piece_atoms));
                sink.tuning(
                    "state_has_snapshots",
                    Tune::Bool(run.rs_snapshots().is_some()),
                );
            }
            continue;
        }
        let is_weight = matches!(def, Some(poem_ir::Def::Weight(_)));
        if is_weight {
            if let Some(bank) = run.banked(*vid) {
                sink.slot(
                    false,
                    idx,
                    poem_ir::Dtype::U8,
                    bank.codes.rows,
                    bank.codes.width,
                );
                sink.tuning("bank_bits", Tune::U32(bank.bits));
                sink.tuning("bank_group", Tune::U32(bank.group));
                sink.tuning("bank_has_biases", Tune::Bool(bank.biases.is_some()));
                sink.tuning(
                    "bank_pieces_empty",
                    Tune::Bool(run.bank_pieces(*vid).is_empty()),
                );
                continue;
            }
            if let Some(stored) = run.maybe_stored(*vid) {
                sink.slot(false, idx, poem_ir::Dtype::U8, stored.rows, stored.width);
                sink.tuning("stored_row_bytes", Tune::U32(stored.width));
                stored_w = Some(stored);
                continue;
            }
        }
        let t = run.tensor(*vid);
        if slots.and_then(|s| s.0.get(idx)).map(String::as_str) == Some("act") {
            act_k = Some(t.width);
        }
        let (rows, cols) = if is_weight && t.width == 1 && t.rows > 1 {
            (1, t.rows)
        } else {
            (t.rows, t.width)
        };
        sink.slot(false, idx, t.dtype, rows, cols);
    }

    if let (Some(stored), Some(k)) = (stored_w, act_k)
        && k.is_multiple_of(256)
        && let Ok(scheme) =
            crate::kernels_slang::linear::kquant::scheme("linear.matmul", k, stored.width)
    {
        let tag = match scheme {
            crate::kernels_slang::linear::kquant::Scheme::Q2K => "q2k",
            crate::kernels_slang::linear::kquant::Scheme::Q3K => "q3k",
            crate::kernels_slang::linear::kquant::Scheme::Q4K => "q4k",
            crate::kernels_slang::linear::kquant::Scheme::Q5K => "q5k",
            crate::kernels_slang::linear::kquant::Scheme::Q6K => "q6k",
        };
        sink.tuning("stored_scheme", Tune::Str(tag));
    }

    for (idx, opt_vid) in call.outs.iter().enumerate() {
        let Some(vid) = opt_vid else { continue };
        let t = run.tensor(*vid);
        sink.slot(true, idx, t.dtype, t.rows, t.width);
    }
    for (idx, val) in call.attrs.iter().enumerate() {
        sink.attr(idx, val);
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn hash_bound_attr(v: &poem_ir::BoundAttr, h: &mut impl std::hash::Hasher) {
    use std::hash::Hash;
    match v {
        poem_ir::BoundAttr::None => 0u8.hash(h),
        poem_ir::BoundAttr::Bool(b) => {
            1u8.hash(h);
            b.hash(h);
        }
        poem_ir::BoundAttr::U32(u) => {
            2u8.hash(h);
            u.hash(h);
        }
        poem_ir::BoundAttr::I32(i) => {
            3u8.hash(h);
            i.hash(h);
        }
        poem_ir::BoundAttr::F32(f) => {
            4u8.hash(h);
            f.to_bits().hash(h);
        }
        poem_ir::BoundAttr::Str(s) => {
            5u8.hash(h);
            s.hash(h);
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn fingerprint_call_snapshot(snap: &poem::star::pattern::CallSnapshot) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    snap.symbol.hash(&mut h);
    snap.bucket_rows.hash(&mut h);
    snap.fan.hash(&mut h);
    let mut dtypes: Vec<_> = snap.dtypes.iter().collect();
    dtypes.sort_unstable_by_key(|(k, _)| *k);
    for (k, v) in dtypes {
        k.hash(&mut h);
        core::mem::discriminant(v).hash(&mut h);
    }
    let mut rows: Vec<_> = snap.rows.iter().collect();
    rows.sort_unstable_by_key(|(k, _)| *k);
    for (k, v) in rows {
        k.hash(&mut h);
        v.hash(&mut h);
    }
    let mut cols: Vec<_> = snap.cols.iter().collect();
    cols.sort_unstable_by_key(|(k, _)| *k);
    for (k, v) in cols {
        k.hash(&mut h);
        v.hash(&mut h);
    }
    let mut attrs: Vec<_> = snap.attrs.iter().collect();
    attrs.sort_unstable_by_key(|(k, _)| *k);
    for (k, v) in attrs {
        k.hash(&mut h);
        hash_bound_attr(v, &mut h);
    }
    let mut tuning: Vec<_> = snap.tuning.iter().collect();
    tuning.sort_unstable_by_key(|(k, _)| *k);
    for (k, v) in tuning {
        k.hash(&mut h);
        hash_bound_attr(v, &mut h);
    }
    h.finish()
}

#[cfg(not(target_arch = "wasm32"))]
#[allow(clippy::too_many_arguments)]
fn push_gpu_arg<B: crate::backend::GpuApi>(
    arg: &LaunchArg,
    at: ArgSlot,
    run: &crate::run::Run<'_, B>,
    call: &poem_ir::BoundCall,
    slots: Option<&SlotNames>,
    live_rows: u32,
    scratch_planes: Option<(crate::kernels_slang::Tensor, crate::kernels_slang::Tensor)>,
    has_out: bool,
    has_scratch_offset: bool,
    pass_window: Option<u32>,
    out: &mut Vec<crate::kernels_slang::encode::ArgValue>,
) -> Result<(), poem_exec::KernelError> {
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
    match arg {
        LaunchArg::RsWrite { .. } => Err(poem_exec::KernelError::Backend {
            op: "poem_launch",
            detail: "RS_WRITE is not served on the GPU (Vulkan/WGPU) engine".to_owned(),
        }),
        LaunchArg::Tickets { .. } => Err(poem_exec::KernelError::Backend {
            op: "poem_launch",
            detail: "TICKETS is not served on the GPU (Vulkan/WGPU) engine".to_owned(),
        }),
        LaunchArg::PoolSegments { mutable, .. } => {
            if let Some(vid) = at.input(call)
                && matches!(
                    run.values().get(vid.0 as usize).map(|d| &d.def),
                    Some(poem_ir::Def::Cache(_))
                )
            {
                let segs = if run.is_kv_cache(vid) {
                    run.pool(vid).pool.args(*mutable)
                } else {
                    run.recurrent(vid).pool.args(*mutable)
                };
                out.extend(segs);
                return Ok(());
            }
            for _ in 0..crate::kernels_slang::SEGMENTS {
                out.push(run.ctx.absent().map_err(crate::error::kernel)?);
            }
            Ok(())
        }
        LaunchArg::InPtr {
            offset_by_window, ..
        } => {
            let v = match at.input(call) {
                Some(vid) => {
                    let is_weight = matches!(
                        run.values().get(vid.0 as usize).map(|d| &d.def),
                        Some(poem_ir::Def::Weight(_))
                    );
                    if is_weight {
                        if let Some(bank) = run.banked(vid) {
                            bank.codes.arg()
                        } else if let Some(stored) = run.maybe_stored(vid) {
                            stored.arg()
                        } else if *offset_by_window {
                            run.tensor(vid).arg()
                        } else {
                            run.uncut(vid).arg()
                        }
                    } else if *offset_by_window {
                        if pass_window.is_some() {
                            run.rowed(vid).0.arg()
                        } else {
                            run.tensor(vid).arg()
                        }
                    } else {
                        run.uncut(vid).arg()
                    }
                }
                None => run.ctx.absent().map_err(crate::error::kernel)?,
            };
            out.push(v);
            Ok(())
        }
        LaunchArg::InAuxPtr { index, .. } => {
            let v = match at.input(call) {
                Some(vid) => {
                    let def = run.values().get(vid.0 as usize).map(|d| &d.def);
                    if matches!(def, Some(poem_ir::Def::Weight(_)))
                        && let Some(bank) = run.banked(vid)
                    {
                        match index {
                            0 => bank.scales.arg(),
                            1 => match bank.biases {
                                Some(b) => b.arg(),
                                None => run.ctx.absent().map_err(crate::error::kernel)?,
                            },
                            _ => run.ctx.absent().map_err(crate::error::kernel)?,
                        }
                    } else if run.is_kv_cache(vid) {
                        let pool = run.pool(vid);
                        match index {
                            0 => pool.keys.arg(),
                            1 => pool.values.arg(),
                            2 => pool.page_indices.arg(),
                            3 => pool.page_indptr.arg(),
                            _ => run.ctx.absent().map_err(crate::error::kernel)?,
                        }
                    } else if matches!(def, Some(poem_ir::Def::Cache(_))) {
                        let pool = run.recurrent(vid);
                        match index {
                            0 => pool.slots.arg(),
                            _ => run.ctx.absent().map_err(crate::error::kernel)?,
                        }
                    } else {
                        run.ctx.absent().map_err(crate::error::kernel)?
                    }
                }
                None => run.ctx.absent().map_err(crate::error::kernel)?,
            };
            out.push(v);
            Ok(())
        }
        LaunchArg::InWidePtr { .. } => {
            let v = match at.input(call) {
                Some(vid) => run.uncut(vid).arg(),
                None => run.ctx.absent().map_err(crate::error::kernel)?,
            };
            out.push(v);
            Ok(())
        }
        LaunchArg::OutPtr {
            offset_by_window, ..
        } => {
            let v = match at.output(call) {
                Some(vid) => {
                    if !*offset_by_window {
                        run.uncut(vid).arg_mut()
                    } else if pass_window.is_some() {
                        run.rowed(vid).0.arg_mut()
                    } else {
                        run.tensor(vid).arg_mut()
                    }
                }
                None => run.ctx.absent().map_err(crate::error::kernel)?,
            };
            out.push(v);
            Ok(())
        }
        LaunchArg::OutWidePtr { .. } => {
            let v = match at.output(call) {
                Some(vid) => run.uncut(vid).arg_mut(),
                None => run.ctx.absent().map_err(crate::error::kernel)?,
            };
            out.push(v);
            Ok(())
        }
        LaunchArg::KvPages { plane, .. } => {
            let v = match at.input(call) {
                Some(vid) if run.is_kv_cache(vid) => {
                    let pool = run.pool(vid);
                    match plane {
                        0 => pool.keys.arg(),
                        1 => pool.values.arg(),
                        2 => pool.page_indices.arg(),
                        3 => pool.page_indptr.arg(),
                        _ => run.ctx.absent().map_err(crate::error::kernel)?,
                    }
                }
                _ => run.ctx.absent().map_err(crate::error::kernel)?,
            };
            out.push(v);
            Ok(())
        }
        LaunchArg::SeqKvMeta => {
            for vid in call.ins.iter().flatten() {
                if run.is_kv_cache(*vid) {
                    out.push(run.pool(*vid).page_indptr.arg());
                    return Ok(());
                }
            }
            out.push(run.ctx.absent().map_err(crate::error::kernel)?);
            Ok(())
        }
        LaunchArg::RaggedIndptr { slot } => {
            let v = if slot == "csr" {
                run.csr().table.arg()
            } else if slot == "request_of_token" {
                run.cut_rows(run.bindings().tables.request_of_token).arg()
            } else if slot == "positions" {
                run.cut_rows(run.bindings().positions).arg()
            } else if slot == "qo_indptr" {
                run.qo_indptr().arg()
            } else if let Some(vid) = at.input(call) {
                run.ragged(vid).indptr.arg()
            } else {
                run.ctx.absent().map_err(crate::error::kernel)?
            };
            out.push(v);
            Ok(())
        }
        LaunchArg::DeviceWindowPtr => {
            out.push(ArgValue::U32(pass_window.unwrap_or(0)));
            Ok(())
        }
        LaunchArg::GridBase { index } => {
            let base = match index {
                0 => find_in("grid")
                    .or_else(|| find_in("tgrid"))
                    .and_then(|g| {
                        find_in("x")
                            .or_else(|| find_in("q"))
                            .or_else(|| find_out("y"))
                            .map(|d| run.grid_base(g, d))
                    })
                    .unwrap_or(0),
                1 => find_in("y_grid")
                    .or_else(|| find_out("y_grid"))
                    .or_else(|| find_in("tgrid"))
                    .and_then(|g| find_out("y").map(|d| run.grid_base(g, d)))
                    .unwrap_or(0),
                _ => 0,
            };
            out.push(ArgValue::U32(base));
            Ok(())
        }
        LaunchArg::ScratchPtr => {
            let v = match scratch_planes {
                Some((partials, _)) => {
                    if !has_out && !has_scratch_offset {
                        partials.arg_mut()
                    } else {
                        partials.arg()
                    }
                }
                None => run.ctx.absent().map_err(crate::error::kernel)?,
            };
            out.push(v);
            Ok(())
        }
        LaunchArg::ScratchPtrOffset(off) => {
            let v = match scratch_planes {
                Some((partials, stats)) => {
                    let plane = if *off == 0 { partials } else { stats };
                    if !has_out {
                        plane.arg_mut()
                    } else {
                        plane.arg()
                    }
                }
                None => run.ctx.absent().map_err(crate::error::kernel)?,
            };
            out.push(v);
            Ok(())
        }
        LaunchArg::LiveRows | LaunchArg::BucketRows => {
            out.push(ArgValue::U32(live_rows));
            Ok(())
        }
        LaunchArg::Cols { .. } | LaunchArg::Stride { .. } => {
            let w = at
                .input(call)
                .or_else(|| at.output(call))
                .map_or(0, |vid| run.tensor(vid).width);
            out.push(ArgValue::U32(w));
            Ok(())
        }
        LaunchArg::ConstU32(v) => {
            out.push(ArgValue::U32(*v));
            Ok(())
        }
        LaunchArg::ConstI32(v) => {
            out.push(ArgValue::I32(*v));
            Ok(())
        }
        LaunchArg::ConstF32(v) => {
            out.push(ArgValue::F32(*v));
            Ok(())
        }
        LaunchArg::ConstU64(v) => {
            out.push(ArgValue::U32(*v as u32));
            Ok(())
        }
        LaunchArg::Attr { .. } => {
            let v = match at.attr(call) {
                Some(poem_ir::BoundAttr::U32(v)) => ArgValue::U32(*v),
                Some(poem_ir::BoundAttr::I32(v)) => ArgValue::I32(*v),
                Some(poem_ir::BoundAttr::F32(v)) => ArgValue::F32(*v),
                Some(poem_ir::BoundAttr::Bool(b)) => ArgValue::U32(u32::from(*b)),
                _ => ArgValue::U32(0),
            };
            out.push(v);
            Ok(())
        }
        LaunchArg::StepPlan
        | LaunchArg::ZeroedScratchPtr
        | LaunchArg::ExtraPtr
        | LaunchArg::NullPtr
        | LaunchArg::StateRows { .. }
        | LaunchArg::ExpertTable { .. }
        | LaunchArg::ExpertWindowBase { .. }
        | LaunchArg::TmaMap { .. }
        | LaunchArg::TmaNull => {
            out.push(run.ctx.absent().map_err(crate::error::kernel)?);
            Ok(())
        }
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
                tier: 0,
                page_strides_slot: None,
                args,
                native: None,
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

        // 2. elemwise.unary (out-of-place generic + in-place silu fast path)
        let mut c = CallSnapshot {
            symbol: "elemwise.unary".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        set_slot(&mut c, "x", Dtype::Bf16, 8, 128);
        set_slot(&mut c, "y", Dtype::Bf16, 8, 128);
        c.attrs.insert("op".into(), BoundAttr::Str("silu".into()));
        let (vp, _) = eval_both("elemwise.unary", &c);
        assert_eq!(first_pass(&vp).entry, "elemwise_pointwise_unary_op_bf16");
        c.attrs.insert("in_place".into(), BoundAttr::Bool(true));
        let (vp_ip, _) = eval_both("elemwise.unary", &c);
        assert_eq!(
            first_pass(&vp_ip).entry,
            "elemwise_pointwise_silu_scaled_bf16"
        );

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
            symbol: "linear.weighted_sum".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        set_slot(&mut c, "routed", Dtype::Bf16, 32, 128);
        set_slot(&mut c, "weights", Dtype::F32, 8, 4);
        set_slot(&mut c, "y", Dtype::Bf16, 8, 128);
        let (vp, _) = eval_both("linear.weighted_sum", &c);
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

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn track_b2_vulkan_and_wgpu_manifests_cover_all_leaf_conv_gather_linear_attn_ssm_and_tiers() {
        use crate::kernels_slang::encode::Tier;
        use poem::star::pattern::{CallSnapshot, DevSnapshot, eval_configure_variants};
        use poem_ir::{BoundAttr, ConcreteLaunchPlan, Dtype, LaunchArg, LaunchPass, PassOp};

        let vk = LoadedGpuPacks::builtin("vulkan", u32::MAX, 49152);
        let wg = LoadedGpuPacks::builtin("wgpu", WEBGPU_DEFAULT_MAX_STORAGE_BUFFERS, 16384);
        let vk_dev = DevSnapshot {
            target: "vulkan".into(),
            max_smem: 49152,
            max_smem_optin: 49152,
            max_storage_buffers: u32::MAX,
            ..Default::default()
        };
        let wg_dev = DevSnapshot {
            target: "wgpu".into(),
            max_smem: 16384,
            max_smem_optin: 16384,
            max_storage_buffers: WEBGPU_DEFAULT_MAX_STORAGE_BUFFERS,
            ..Default::default()
        };

        let set_slot = |c: &mut CallSnapshot, name: &str, dt: Dtype, rows: u32, cols: u32| {
            c.dtypes.insert(name.into(), dt);
            c.rows.insert(name.into(), rows);
            c.cols.insert(name.into(), cols);
        };

        let eval_spec = |packs: &LoadedGpuPacks,
                         dev: &DevSnapshot,
                         symbol: &str,
                         call: &CallSnapshot|
         -> ConcreteLaunchPlan {
            let idx = packs
                .primitive_specs
                .get(symbol)
                .copied()
                .or_else(|| packs.specs.iter().position(|s| s.symbol == symbol))
                .unwrap_or_else(|| panic!("[{}] missing `{symbol}`", dev.target));
            let KernelImpl::PoemConfigure(cfg) = &packs.specs[idx].impl_ else {
                panic!("[{}] `{symbol}` must be PoemConfigure", dev.target);
            };
            let plan = eval_configure_variants(cfg, call, dev)
                .unwrap_or_else(|e| panic!("[{}] `{symbol}` errored: {e}", dev.target))
                .unwrap_or_else(|| panic!("[{}] `{symbol}` declined", dev.target));
            assert!(!plan.passes.is_empty());
            for op in &plan.passes {
                if let PassOp::Launch(pass) = op {
                    let has_pool = pass
                        .args
                        .iter()
                        .any(|a| matches!(a, LaunchArg::PoolSegments { .. }));
                    if dev.target == "wgpu" {
                        let bufs_s1 = count_storage_buffers_for(pass, true);
                        assert!(
                            bufs_s1 <= WEBGPU_DEFAULT_MAX_STORAGE_BUFFERS,
                            "wgpu `{symbol}` entry `{}` exceeded 8 storage buffers in .s1 mode: {bufs_s1}",
                            pass.entry
                        );
                        if has_pool {
                            assert_eq!(
                                count_storage_buffers_for(pass, false),
                                bufs_s1 + 3,
                                "PoolSegments must account for 4 buffers vs 1 in .s1 mode"
                            );
                        }
                        assert!(
                            pass.shared_mem_bytes <= 16384,
                            "wgpu `{symbol}` entry `{}` exceeded 16KB smem: {}",
                            pass.entry,
                            pass.shared_mem_bytes
                        );
                    }
                    let fire = launch_pass_to_gpu_fire(pass);
                    let _key = crate::kernels_slang::sources::key(fire.entrypoint, fire.tier)
                            .unwrap_or_else(|| {
                                panic!(
                                    "[{}] `{symbol}` entrypoint `{}` (tier {:?}) missing from kernels_slang",
                                    dev.target, fire.entrypoint, fire.tier
                                )
                            });
                    #[cfg(feature = "spirv")]
                    if dev.target == "vulkan" {
                        assert!(
                            crate::kernels_slang::sources::spirv(_key).is_some(),
                            "vulkan `{symbol}` entry `{}` (tier {:?}) missing SPIR-V binary",
                            fire.entrypoint,
                            fire.tier
                        );
                    }
                    #[cfg(feature = "wgsl")]
                    if dev.target == "wgpu" {
                        if has_pool {
                            assert!(
                                crate::kernels_slang::sources::wgsl_one_segment(_key).is_some(),
                                "wgpu `{symbol}` entry `{}` uses PoolSegments without `.s1` WGSL build",
                                fire.entrypoint
                            );
                        } else {
                            assert!(
                                crate::kernels_slang::sources::wgsl(_key).is_some(),
                                "wgpu `{symbol}` entry `{}` (tier {:?}) missing WGSL source",
                                fire.entrypoint,
                                fire.tier
                            );
                        }
                    }
                }
            }
            plan
        };

        let eval_both =
            |symbol: &str, call: &CallSnapshot| -> (ConcreteLaunchPlan, ConcreteLaunchPlan) {
                (
                    eval_spec(&vk, &vk_dev, symbol, call),
                    eval_spec(&wg, &wg_dev, symbol, call),
                )
            };

        fn first_launch(plan: &ConcreteLaunchPlan) -> LaunchPass {
            let PassOp::Launch(p) = &plan.passes[0] else {
                panic!("expected launch pass");
            };
            p.clone()
        }

        // --- Priority 1: Full leaf elemwise floor on BOTH Vulkan & WGPU ---
        for op in [
            "exp",
            "log",
            "recip",
            "sin",
            "cos",
            "sqrt",
            "rsqrt",
            "tanh",
            "erf",
            "floor",
            "neg",
            "abs",
            "sign",
            "sigmoid",
            "silu",
            "gelu",
            "gelu_tanh",
        ] {
            for dt in [Dtype::F32, Dtype::Bf16] {
                let mut c = CallSnapshot {
                    symbol: "elemwise.unary".into(),
                    bucket_rows: 8,
                    ..Default::default()
                };
                set_slot(&mut c, "x", dt, 8, 64);
                set_slot(&mut c, "y", dt, 8, 64);
                c.attrs.insert("op".into(), BoundAttr::Str(op.into()));
                c.attrs.insert("in_place".into(), BoundAttr::Bool(false));
                eval_both("elemwise.unary", &c);
            }
        }

        for op in [
            "add", "sub", "mul", "div", "mod", "max", "min", "pow", "gt", "ge", "eq", "ne", "lt",
            "le",
        ] {
            for (xd, yd, zd) in [
                (Dtype::F32, Dtype::F32, Dtype::F32),
                (Dtype::Bf16, Dtype::Bf16, Dtype::Bf16),
                (Dtype::F32, Dtype::Bf16, Dtype::F32),
                (Dtype::Bf16, Dtype::F32, Dtype::F32),
                (Dtype::Bf16, Dtype::Bf16, Dtype::F32),
                (Dtype::F32, Dtype::F32, Dtype::Bf16),
            ] {
                let mut c = CallSnapshot {
                    symbol: "elemwise.binary".into(),
                    bucket_rows: 8,
                    ..Default::default()
                };
                set_slot(&mut c, "x", xd, 8, 64);
                set_slot(&mut c, "y", yd, 1, 1); // broadcast!
                set_slot(&mut c, "z", zd, 8, 64);
                c.attrs.insert("op".into(), BoundAttr::Str(op.into()));
                c.attrs.insert("same".into(), BoundAttr::Bool(false));
                let (vp, _) = eval_both("elemwise.binary", &c);
                assert!(
                    first_launch(&vp)
                        .entry
                        .starts_with("elemwise_pointwise_binary_broadcast_")
                );
            }
        }

        for (src, dst, want) in [
            (
                Dtype::F32,
                Dtype::Bf16,
                "elemwise_pointwise_cast_f32_to_bf16",
            ),
            (
                Dtype::Bf16,
                Dtype::F32,
                "elemwise_pointwise_cast_bf16_to_f32",
            ),
            (Dtype::I32, Dtype::F32, "elemwise_pointwise_cast_i32_to_f32"),
            (Dtype::F32, Dtype::I32, "elemwise_pointwise_cast_f32_to_i32"),
        ] {
            let mut c = CallSnapshot {
                symbol: "elemwise.cast".into(),
                bucket_rows: 8,
                ..Default::default()
            };
            set_slot(&mut c, "x", src, 8, 64);
            set_slot(&mut c, "y", dst, 8, 64);
            let (vp, _) = eval_both("elemwise.cast", &c);
            assert_eq!(first_launch(&vp).entry, want);
        }

        for (cd, vd) in [
            (Dtype::F32, Dtype::F32),
            (Dtype::Bf16, Dtype::Bf16),
            (Dtype::F32, Dtype::Bf16),
            (Dtype::Bf16, Dtype::F32),
        ] {
            let mut c = CallSnapshot {
                symbol: "elemwise.select".into(),
                bucket_rows: 8,
                ..Default::default()
            };
            set_slot(&mut c, "cond", cd, 8, 1);
            set_slot(&mut c, "a", vd, 8, 64);
            set_slot(&mut c, "b", vd, 1, 64);
            set_slot(&mut c, "y", vd, 8, 64);
            eval_both("elemwise.select", &c);
        }

        for dt in [Dtype::F32, Dtype::Bf16] {
            for (op, axis, span) in [("sum", 0u32, 0u32), ("max", 1, 16), ("min", 2, 8)] {
                let mut c = CallSnapshot {
                    symbol: "elemwise.reduce".into(),
                    bucket_rows: 8,
                    ..Default::default()
                };
                set_slot(&mut c, "x", dt, 8, 64);
                let out_w = if axis == 0 {
                    1
                } else if axis == 1 {
                    64 / span
                } else {
                    span
                };
                set_slot(&mut c, "y", Dtype::F32, 8, out_w);
                c.attrs.insert("op".into(), BoundAttr::Str(op.into()));
                c.attrs.insert("axis".into(), BoundAttr::U32(axis));
                c.attrs.insert("span".into(), BoundAttr::U32(span));
                eval_both("elemwise.reduce", &c);
            }
        }

        for dt in [Dtype::F32, Dtype::Bf16] {
            let mut c = CallSnapshot {
                symbol: "elemwise.fill".into(),
                bucket_rows: 8,
                ..Default::default()
            };
            set_slot(&mut c, "y", dt, 8, 64);
            c.attrs.insert("value".into(), BoundAttr::F32(1.5));
            eval_both("elemwise.fill", &c);
        }

        let mut c = CallSnapshot {
            symbol: "elemwise.iota".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        set_slot(&mut c, "y", Dtype::F32, 8, 64);
        eval_both("elemwise.iota", &c);

        for dt in [Dtype::F32, Dtype::Bf16] {
            let mut c = CallSnapshot {
                symbol: "elemwise.peer".into(),
                bucket_rows: 8,
                ..Default::default()
            };
            set_slot(&mut c, "x", dt, 8, 64);
            set_slot(&mut c, "at", Dtype::F32, 8, 32);
            set_slot(&mut c, "y", dt, 8, 32);
            eval_both("elemwise.peer", &c);
        }

        // --- Priority 1b: Newly-closed WGPU fused covers + shared Vulkan/WGPU fused covers ---
        let mut c = CallSnapshot {
            symbol: "fused.standardize".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        set_slot(&mut c, "x", Dtype::Bf16, 8, 128);
        set_slot(&mut c, "y", Dtype::Bf16, 8, 128);
        c.attrs.insert("eps".into(), BoundAttr::F32(1e-5));
        eval_both("fused.standardize", &c);

        let mut c = CallSnapshot {
            symbol: "fused.snake".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        set_slot(&mut c, "x", Dtype::Bf16, 8, 128);
        set_slot(&mut c, "alpha", Dtype::F32, 1, 128);
        set_slot(&mut c, "beta", Dtype::F32, 1, 128);
        set_slot(&mut c, "y", Dtype::Bf16, 8, 128);
        eval_both("fused.snake", &c);

        let mut c = CallSnapshot {
            symbol: "fused.modulate".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        set_slot(&mut c, "x", Dtype::Bf16, 8, 128);
        set_slot(&mut c, "m", Dtype::Bf16, 8, 256);
        set_slot(&mut c, "y", Dtype::Bf16, 8, 128);
        c.attrs
            .insert("form".into(), BoundAttr::Str("scale_shift".into()));
        eval_both("fused.modulate", &c);

        let mut c = CallSnapshot {
            symbol: "fused.hc_gates".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        set_slot(&mut c, "mixes", Dtype::F32, 8, 24);
        set_slot(&mut c, "scale", Dtype::F32, 1, 24);
        set_slot(&mut c, "base", Dtype::F32, 1, 24);
        set_slot(&mut c, "streams", Dtype::Bf16, 8, 512);
        set_slot(&mut c, "post", Dtype::F32, 8, 4);
        set_slot(&mut c, "comb", Dtype::F32, 8, 16);
        set_slot(&mut c, "x", Dtype::Bf16, 8, 128);
        c.attrs.insert("streams".into(), BoundAttr::U32(4));
        c.attrs.insert("hidden".into(), BoundAttr::U32(128));
        eval_both("fused.hc_gates", &c);

        let mut c = CallSnapshot {
            symbol: "fused.mla_latents_rope".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        set_slot(&mut c, "kv_a", Dtype::Bf16, 8, 576);
        set_slot(&mut c, "positions", Dtype::I32, 8, 1);
        set_slot(&mut c, "weight", Dtype::Bf16, 1, 512);
        set_slot(&mut c, "kv_c", Dtype::Bf16, 8, 512);
        set_slot(&mut c, "k_pe", Dtype::Bf16, 8, 64);
        c.attrs.insert("kv_lora_rank".into(), BoundAttr::U32(512));
        c.attrs.insert("eps".into(), BoundAttr::F32(1e-6));
        c.attrs.insert("rope_dim".into(), BoundAttr::U32(64));
        c.attrs.insert("theta".into(), BoundAttr::F32(10000.0));
        let (vp, wp) = eval_both("fused.mla_latents_rope", &c);
        assert_eq!(vp.passes.len(), 2);
        assert_eq!(wp.passes.len(), 2);

        // --- Priority 2: All 10 conv.* ops (including 3-pass conv.group_norm with scratch) ---
        let mut c = CallSnapshot {
            symbol: "conv.grid".into(),
            bucket_rows: 2,
            ..Default::default()
        };
        set_slot(&mut c, "grid", Dtype::I32, 2, 4);
        set_slot(&mut c, "y", Dtype::I32, 2, 4);
        for (k, v) in [
            ("kind", 0u32),
            ("a0", 3),
            ("a1", 3),
            ("a2", 3),
            ("b0", 1),
            ("b1", 1),
            ("b2", 1),
            ("c0", 1),
            ("c1", 1),
            ("c2", 1),
            ("d0", 1),
            ("d1", 1),
            ("d2", 1),
            ("flag", 0),
        ] {
            c.attrs.insert(k.into(), BoundAttr::U32(v));
        }
        eval_both("conv.grid", &c);

        let mut c = CallSnapshot {
            symbol: "conv.group_norm".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut c, "x", Dtype::Bf16, 16, 64);
        set_slot(&mut c, "grid", Dtype::I32, 2, 4);
        set_slot(&mut c, "weight", Dtype::F32, 1, 64);
        set_slot(&mut c, "bias", Dtype::F32, 1, 64);
        set_slot(&mut c, "y", Dtype::Bf16, 16, 64);
        c.attrs.insert("groups".into(), BoundAttr::U32(8));
        c.attrs.insert("eps".into(), BoundAttr::F32(1e-5));
        c.attrs.insert("silu".into(), BoundAttr::Bool(true));
        let (vp, wp) = eval_both("conv.group_norm", &c);
        assert_eq!(vp.passes.len(), 3);
        assert_eq!(wp.passes.len(), 3);
        assert!(vp.scratch_bytes > 0 && wp.scratch_bytes > 0);

        let mut c = CallSnapshot {
            symbol: "conv.conv3d".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut c, "x", Dtype::Bf16, 16, 16);
        set_slot(&mut c, "grid", Dtype::I32, 2, 4);
        set_slot(&mut c, "w", Dtype::Bf16, 32, 16);
        set_slot(&mut c, "bias", Dtype::F32, 1, 32);
        set_slot(&mut c, "y_grid", Dtype::I32, 2, 4);
        set_slot(&mut c, "y", Dtype::Bf16, 16, 32);
        for (k, v) in [
            ("kt", 1u32),
            ("kh", 1),
            ("kw", 1),
            ("st", 1),
            ("sh", 1),
            ("sw", 1),
            ("pt", 0),
            ("ph", 0),
            ("pw", 0),
            ("dt", 1),
            ("dh", 1),
            ("dw", 1),
        ] {
            c.attrs.insert(k.into(), BoundAttr::U32(v));
        }
        c.attrs.insert("causal".into(), BoundAttr::Bool(false));
        c.attrs.insert("replicate".into(), BoundAttr::Bool(false));
        c.attrs.insert("depthwise".into(), BoundAttr::Bool(false));
        eval_both("conv.conv3d", &c);

        // --- Priority 2: Linear (dense, affine, kquant, moe_route, lora_shrink_expand + Tier) ---
        let mut c = CallSnapshot {
            symbol: "fused.lora_shrink_expand".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        set_slot(&mut c, "x", Dtype::Bf16, 8, 256);
        set_slot(&mut c, "bank_a", Dtype::Bf16, 16, 256);
        set_slot(&mut c, "bank_b", Dtype::Bf16, 128, 16);
        set_slot(&mut c, "routes", Dtype::I32, 8, 1);
        set_slot(&mut c, "y", Dtype::Bf16, 8, 128);
        set_slot(&mut c, "y_out", Dtype::Bf16, 8, 128);
        c.attrs.insert("scaling".into(), BoundAttr::F32(1.0));
        c.tuning
            .insert("lora_subgroup".into(), BoundAttr::Bool(true));
        let (vp, wp) = eval_both("fused.lora_shrink_expand", &c);
        assert_eq!(
            launch_pass_to_gpu_fire(&first_launch(&vp)).tier,
            Tier::Subgroup
        );
        assert_eq!(
            launch_pass_to_gpu_fire(&first_launch(&wp)).tier,
            Tier::Baseline
        );

        // linear.matmul: dense + coopmat tier on VK, pairs_gemv_subgroup on WGPU, affine qmv_row + qmm_quad, kquant
        let mut c = CallSnapshot {
            symbol: "linear.matmul".into(),
            bucket_rows: 32,
            ..Default::default()
        };
        set_slot(&mut c, "act", Dtype::Bf16, 32, 256);
        set_slot(&mut c, "w", Dtype::Bf16, 128, 256);
        set_slot(&mut c, "y", Dtype::Bf16, 32, 128);
        c.tuning.insert("has_coopmat".into(), BoundAttr::Bool(true));
        let (vp, wp) = eval_both("linear.matmul", &c);
        assert_eq!(
            launch_pass_to_gpu_fire(&first_launch(&vp)).tier,
            Tier::Coopmat
        );
        assert_eq!(
            launch_pass_to_gpu_fire(&first_launch(&wp)).tier,
            Tier::Baseline
        );

        // Affine quantized linear.matmul (m=1 subgroup qmv_row on VK, qmv on WGPU; m=16 qmm_tiled / qmm_quad)
        let mut c = CallSnapshot {
            symbol: "linear.matmul".into(),
            bucket_rows: 1,
            ..Default::default()
        };
        set_slot(&mut c, "act", Dtype::Bf16, 1, 256);
        set_slot(&mut c, "w", Dtype::U8, 128, 128);
        set_slot(&mut c, "y", Dtype::Bf16, 1, 128);
        c.tuning.insert("bank_bits".into(), BoundAttr::U32(4));
        c.tuning.insert("bank_group".into(), BoundAttr::U32(64));
        c.tuning
            .insert("bank_has_biases".into(), BoundAttr::Bool(true));
        c.tuning
            .insert("has_subgroup".into(), BoundAttr::Bool(true));
        let (vp, wp) = eval_both("linear.matmul", &c);
        assert_eq!(first_launch(&vp).entry, "linear_qmv_row_bf16_gs_64_b_4");
        assert_eq!(
            launch_pass_to_gpu_fire(&first_launch(&vp)).tier,
            Tier::Subgroup
        );
        assert_eq!(first_launch(&wp).entry, "linear_qmv_bf16_gs_64_b_4_v1");

        // K-quant linear.matmul
        let mut c = CallSnapshot {
            symbol: "linear.matmul".into(),
            bucket_rows: 4,
            ..Default::default()
        };
        set_slot(&mut c, "act", Dtype::Bf16, 4, 256);
        set_slot(&mut c, "w", Dtype::U8, 128, 144);
        set_slot(&mut c, "y", Dtype::Bf16, 4, 128);
        c.tuning
            .insert("stored_scheme".into(), BoundAttr::Str("q4k".into()));
        c.tuning.insert("kquant_slices".into(), BoundAttr::U32(2));
        c.tuning
            .insert("kquant_subgroup".into(), BoundAttr::Bool(true));
        let (vp, wp) = eval_both("linear.matmul", &c);
        assert_eq!(first_launch(&vp).entry, "linear_kquant_q4k_bf16");
        assert_eq!(
            launch_pass_to_gpu_fire(&first_launch(&vp)).tier,
            Tier::Subgroup
        );
        assert_eq!(
            launch_pass_to_gpu_fire(&first_launch(&wp)).tier,
            Tier::Baseline
        );

        // --- Priority 2: Attn (POOL_SEGMENTS + .s1 accounting + mla_paged on VK) ---
        let mut c = CallSnapshot {
            symbol: "attn.kv_append".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        set_slot(&mut c, "k", Dtype::Bf16, 8, 512);
        set_slot(&mut c, "v", Dtype::Bf16, 8, 512);
        set_slot(&mut c, "write_page", Dtype::U32, 8, 1);
        set_slot(&mut c, "write_offset", Dtype::U32, 8, 1);
        c.tuning.insert("kv_page_size".into(), BoundAttr::U32(16));
        c.tuning
            .insert("kv_head_stride".into(), BoundAttr::U32(128));
        c.tuning.insert("kv_seq_stride".into(), BoundAttr::U32(512));
        c.tuning.insert("pool_origin0".into(), BoundAttr::U32(128));
        c.tuning.insert("pool_origin1".into(), BoundAttr::U32(4224));
        c.tuning
            .insert("pool_page_stride0".into(), BoundAttr::U32(4096));
        c.tuning
            .insert("pool_page_stride1".into(), BoundAttr::U32(4096));
        let (vp, wp) = eval_both("attn.kv_append", &c);
        assert_eq!(count_storage_buffers_for(&first_launch(&vp), false), 8);
        assert_eq!(count_storage_buffers_for(&first_launch(&wp), true), 5);
        // Verify shared-plane (k == v) form under `!binds_overlap` emits `attn_kv_append_shared_bf16`.
        let mut c_shared = c.clone();
        c_shared
            .attrs
            .insert("shared".into(), BoundAttr::Bool(true));
        c_shared
            .tuning
            .insert("binds_overlap".into(), BoundAttr::Bool(false));
        let (vp_s, wp_s) = eval_both("attn.kv_append", &c_shared);
        assert_eq!(first_launch(&vp_s).entry, "attn_kv_append_shared_bf16");
        assert_eq!(first_launch(&wp_s).entry, "attn_kv_append_shared_bf16");

        let mut c = CallSnapshot {
            symbol: "attn.mla_absorb_q".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        set_slot(&mut c, "q_nope", Dtype::Bf16, 8, 16 * 128);
        set_slot(&mut c, "kv_b", Dtype::Bf16, 16 * 256, 512);
        set_slot(&mut c, "q_latent", Dtype::Bf16, 8, 16 * 512);
        c.attrs.insert("heads".into(), BoundAttr::U32(16));
        c.attrs.insert("kv_lora_rank".into(), BoundAttr::U32(512));
        c.attrs.insert("nope_dim".into(), BoundAttr::U32(128));
        c.attrs.insert("v_head_dim".into(), BoundAttr::U32(128));
        eval_both("attn.mla_absorb_q", &c);

        let mut c = CallSnapshot {
            symbol: "attn.mla_absorb_out".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        set_slot(&mut c, "latent", Dtype::Bf16, 8, 16 * 512);
        set_slot(&mut c, "kv_b", Dtype::Bf16, 16 * 256, 512);
        set_slot(&mut c, "o", Dtype::Bf16, 8, 16 * 128);
        c.attrs.insert("heads".into(), BoundAttr::U32(16));
        c.attrs.insert("kv_lora_rank".into(), BoundAttr::U32(512));
        c.attrs.insert("v_head_dim".into(), BoundAttr::U32(128));
        c.attrs.insert("nope_dim".into(), BoundAttr::U32(128));
        eval_both("attn.mla_absorb_out", &c);

        let mut c = CallSnapshot {
            symbol: "attn.ragged".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        set_slot(&mut c, "q", Dtype::Bf16, 8, 256);
        set_slot(&mut c, "k", Dtype::Bf16, 8, 128);
        set_slot(&mut c, "v", Dtype::Bf16, 8, 128);
        set_slot(&mut c, "q_indptr", Dtype::I32, 3, 1);
        set_slot(&mut c, "kv_indptr", Dtype::I32, 3, 1);
        set_slot(&mut c, "o", Dtype::Bf16, 8, 256);
        c.attrs.insert("head_dim".into(), BoundAttr::U32(64));
        c.attrs.insert("kv_heads".into(), BoundAttr::U32(2));
        c.attrs.insert("sm_scale".into(), BoundAttr::F32(0.125));
        c.attrs.insert("self_kv".into(), BoundAttr::Bool(true));
        c.attrs.insert("has_mask".into(), BoundAttr::Bool(false));
        eval_both("attn.ragged", &c);

        let mut c = CallSnapshot {
            symbol: "attn.mla_paged".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        set_slot(&mut c, "q", Dtype::Bf16, 8, 16 * 512);
        set_slot(&mut c, "q_pe", Dtype::Bf16, 8, 16 * 64);
        set_slot(&mut c, "o", Dtype::Bf16, 8, 16 * 512);
        c.attrs.insert("heads".into(), BoundAttr::U32(16));
        c.attrs.insert("kv_lora_rank".into(), BoundAttr::U32(512));
        c.attrs.insert("sm_scale".into(), BoundAttr::F32(0.125));
        c.attrs.insert("window".into(), BoundAttr::U32(0));
        c.tuning.insert("kv_page_size".into(), BoundAttr::U32(16));
        let vp = eval_spec(&vk, &vk_dev, "attn.mla_paged", &c);
        assert_eq!(first_launch(&vp).entry, "attn_mla_paged_bf16");

        // --- Priority 2: SSM (POOL_SEGMENTS + .s1 accounting + subgroup tier on VK) ---
        let mut c = CallSnapshot {
            symbol: "ssm.causal_conv1d".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        set_slot(&mut c, "x", Dtype::Bf16, 8, 128);
        set_slot(&mut c, "weight", Dtype::Bf16, 128, 4);
        set_slot(&mut c, "y", Dtype::Bf16, 8, 128);
        c.attrs.insert("conv_width".into(), BoundAttr::U32(4));
        c.attrs.insert("dilation".into(), BoundAttr::U32(1));
        c.attrs.insert("residual".into(), BoundAttr::Bool(false));
        c.attrs.insert("chunked".into(), BoundAttr::Bool(false));
        eval_both("ssm.causal_conv1d", &c);
        c.attrs.insert("chunked".into(), BoundAttr::Bool(true));
        c.attrs.insert("lanes".into(), BoundAttr::U32(2));
        c.attrs.insert("csr_at".into(), BoundAttr::U32(0));
        eval_both("ssm.causal_conv1d", &c);

        let mut c = CallSnapshot {
            symbol: "ssm.gated_delta".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        set_slot(&mut c, "qkv", Dtype::Bf16, 8, 512);
        set_slot(&mut c, "gates", Dtype::F32, 8, 4);
        set_slot(&mut c, "y", Dtype::F32, 8, 256);
        c.attrs.insert("k_heads".into(), BoundAttr::U32(1));
        c.attrs.insert("v_heads".into(), BoundAttr::U32(2));
        c.attrs.insert("k_dim".into(), BoundAttr::U32(128));
        c.attrs.insert("v_dim".into(), BoundAttr::U32(128));
        c.attrs.insert("chunked".into(), BoundAttr::Bool(false));
        c.tuning
            .insert("recurrent_subgroup".into(), BoundAttr::Bool(true));
        let (vp, wp) = eval_both("ssm.gated_delta", &c);
        assert_eq!(first_launch(&vp).entry, "ssm_gdn_recurrent_r128_bf16");
        assert_eq!(
            launch_pass_to_gpu_fire(&first_launch(&vp)).tier,
            Tier::Subgroup
        );
        assert_eq!(
            launch_pass_to_gpu_fire(&first_launch(&wp)).tier,
            Tier::Baseline
        );

        let mut c = CallSnapshot {
            symbol: "ssm.kda".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        set_slot(&mut c, "mixed", Dtype::Bf16, 8, 768);
        set_slot(&mut c, "f", Dtype::Bf16, 8, 256);
        set_slot(&mut c, "b", Dtype::Bf16, 8, 2);
        set_slot(&mut c, "dt_bias", Dtype::F32, 1, 256);
        set_slot(&mut c, "a_log", Dtype::F32, 1, 2);
        set_slot(&mut c, "y", Dtype::F32, 8, 256);
        c.attrs.insert("heads".into(), BoundAttr::U32(2));
        c.attrs.insert("head_dim".into(), BoundAttr::U32(128));
        c.attrs.insert("norm_eps".into(), BoundAttr::F32(1e-5));
        c.attrs.insert("gate_floor".into(), BoundAttr::F32(0.0));
        c.attrs.insert("chunked".into(), BoundAttr::Bool(false));
        c.tuning
            .insert("recurrent_subgroup".into(), BoundAttr::Bool(true));
        let (vp, wp) = eval_both("ssm.kda", &c);
        assert_eq!(count_storage_buffers_for(&first_launch(&vp), false), 11);
        assert_eq!(count_storage_buffers_for(&first_launch(&wp), true), 8);
        assert_eq!(
            launch_pass_to_gpu_fire(&first_launch(&vp)).tier,
            Tier::Subgroup
        );
        assert_eq!(
            launch_pass_to_gpu_fire(&first_launch(&wp)).tier,
            Tier::Baseline
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn a_constant_mul_or_silu_is_one_out_of_place_pass_with_the_scalar_stated() {
        use poem::star::pattern::{CallSnapshot, DevSnapshot, eval_configure_variants};
        use poem_ir::{BoundAttr, Dtype, LaunchArg, PassOp};

        for (target, bufs, smem) in [
            ("vulkan", 16, 49152),
            ("wgpu", WEBGPU_DEFAULT_MAX_STORAGE_BUFFERS, 16384),
        ] {
            let packs = LoadedGpuPacks::builtin(target, bufs, smem);
            let dev = DevSnapshot {
                target: target.into(),
                max_smem: smem,
                max_smem_optin: smem,
                max_storage_buffers: bufs,
                ..Default::default()
            };
            for (symbol, stem) in [
                ("fused.mul_scalar", "mul_scalar_stated"),
                ("fused.silu_scaled", "silu_scaled_stated"),
            ] {
                for (dt, suf) in [(Dtype::Bf16, "bf16"), (Dtype::F32, "f32")] {
                    let mut c = CallSnapshot {
                        symbol: symbol.into(),
                        bucket_rows: 8,
                        ..Default::default()
                    };
                    for slot in ["x", "y"] {
                        c.dtypes.insert(slot.into(), dt);
                        c.rows.insert(slot.into(), 8);
                        c.cols.insert(slot.into(), 1536);
                        c.strides.insert(slot.into(), 1536);
                    }
                    c.attrs.insert("s".into(), BoundAttr::F32(39.191836));
                    let idx = packs
                        .specs
                        .iter()
                        .position(|s| s.symbol == symbol)
                        .unwrap_or_else(|| panic!("[{target}] missing `{symbol}`"));
                    let KernelImpl::PoemConfigure(cfg) = &packs.specs[idx].impl_ else {
                        panic!("[{target}] `{symbol}` must be PoemConfigure");
                    };
                    let plan = eval_configure_variants(cfg, &c, &dev)
                        .unwrap_or_else(|e| panic!("[{target}] `{symbol}` errored: {e}"))
                        .unwrap_or_else(|| panic!("[{target}] `{symbol}` {suf} declined"));
                    assert_eq!(plan.passes.len(), 1, "[{target}] `{symbol}` is one pass");
                    let PassOp::Launch(pass) = &plan.passes[0] else {
                        panic!("[{target}] `{symbol}` must launch");
                    };
                    assert_eq!(pass.entry, format!("elemwise_pointwise_{stem}_{suf}"));
                    assert!(matches!(pass.args[0], LaunchArg::InPtr { .. }));
                    assert!(matches!(pass.args[1], LaunchArg::OutPtr { .. }));
                    assert!(
                        matches!(pass.args[2], LaunchArg::ConstF32(s) if s == 39.191836),
                        "[{target}] `{symbol}` states `s` unrounded: {:?}",
                        pass.args[2]
                    );
                    assert!(matches!(pass.args[3], LaunchArg::ConstU32(n) if n == 8 * 1536));
                    // A pair of elements a lane, 256 lanes a group.
                    assert_eq!(pass.grid[0], (8u32 * 1536 / 2).div_ceil(256));
                    let fire = launch_pass_to_gpu_fire(pass);
                    assert!(
                        crate::kernels_slang::sources::key(
                            fire.entrypoint,
                            crate::kernels_slang::encode::Tier::Baseline
                        )
                        .is_some(),
                        "[{target}] `{}` missing from kernels_slang",
                        fire.entrypoint
                    );
                }
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn every_vulkan_and_wgpu_poem_spec_matches_and_verifies_slang_abi() {
        use poem::star::pattern::{CallSnapshot, DevSnapshot, eval_configure_variants};
        use poem_ir::{BoundAttr, Dtype, LaunchArg, LaunchPass, PassOp};
        use std::collections::HashMap;
        use std::path::Path;
        use std::process::Command;

        let slangc = crate::kernels_slang::synth::slangc_path();
        let kernels_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../kernels");

        fn pass_gpu_abi(pass: &LaunchPass) -> (usize, usize) {
            let mut storage = 0usize;
            let mut scalar_bytes = 0usize;
            for arg in &pass.args {
                match arg {
                    LaunchArg::PoolSegments { .. } => storage += 4,
                    LaunchArg::RsWrite { .. } | LaunchArg::Tickets { .. } => storage += 1,
                    LaunchArg::InPtr { .. }
                    | LaunchArg::InWidePtr { .. }
                    | LaunchArg::InAuxPtr { .. }
                    | LaunchArg::OutPtr { .. }
                    | LaunchArg::OutWidePtr { .. }
                    | LaunchArg::KvPages { .. }
                    | LaunchArg::SeqKvMeta
                    | LaunchArg::StepPlan
                    | LaunchArg::RaggedIndptr { .. }
                    | LaunchArg::ExpertTable { .. }
                    | LaunchArg::ExpertWindowBase { .. }
                    | LaunchArg::TmaMap { .. }
                    | LaunchArg::TmaNull
                    | LaunchArg::ScratchPtr
                    | LaunchArg::ScratchPtrOffset(_)
                    | LaunchArg::ExtraPtr
                    | LaunchArg::ZeroedScratchPtr
                    | LaunchArg::NullPtr => storage += 1,
                    LaunchArg::StateRows { .. } => scalar_bytes += 56,
                    LaunchArg::DeviceWindowPtr
                    | LaunchArg::GridBase { .. }
                    | LaunchArg::LiveRows
                    | LaunchArg::BucketRows
                    | LaunchArg::Cols { .. }
                    | LaunchArg::Stride { .. }
                    | LaunchArg::ConstU32(_)
                    | LaunchArg::ConstI32(_)
                    | LaunchArg::ConstF32(_)
                    | LaunchArg::ConstU64(_)
                    | LaunchArg::Attr { .. } => scalar_bytes += 4,
                }
            }
            (storage, scalar_bytes)
        }

        fn slang_defines_for_entry(
            slang_src: &str,
            entry: &str,
            target: &str,
            tier: u8,
        ) -> Option<Vec<(String, String)>> {
            let want_tier: Option<&str> = match tier {
                0 => None,
                1 => Some("subgroup"),
                2 => Some("fp16"),
                3 => Some("coopmat"),
                _ => return None,
            };
            let want_target = if target == "wgpu" { "wgsl" } else { "spirv" };
            for line in slang_src.lines() {
                let Some(rest) = line.trim().strip_prefix("// pie:instantiate ") else {
                    continue;
                };
                let mut words = rest.split_whitespace();
                let name = words.next()?;
                if name != entry {
                    continue;
                }
                let mut defines = Vec::new();
                let mut line_tier: Option<String> = None;
                let mut line_target: Option<String> = None;
                for w in words {
                    let (k, v) = w.split_once('=')?;
                    if k == "PIE_TIER" {
                        line_tier = Some(v.to_owned());
                    } else if k == "PIE_TARGET" {
                        line_target = Some(v.to_owned());
                    } else {
                        defines.push((k.to_owned(), v.to_owned()));
                    }
                }
                if line_tier.as_deref() != want_tier {
                    continue;
                }
                if let Some(ref lt) = line_target
                    && lt != want_target
                {
                    continue;
                }
                match want_tier {
                    Some("subgroup") => defines.push(("PIE_SUBGROUP".to_owned(), "1".to_owned())),
                    Some("fp16") => defines.push(("PIE_FP16".to_owned(), "1".to_owned())),
                    Some("coopmat") => defines.push(("PIE_COOPMAT".to_owned(), "1".to_owned())),
                    _ => {}
                }
                return Some(defines);
            }
            None
        }

        fn parse_refl(json: &str) -> (usize, usize, [u32; 3]) {
            let mut storage = 0usize;
            let mut params_bytes = 0usize;
            let mut threads = [1u32, 1, 1];
            let mut in_top_params = false;
            let mut in_fields = false;
            let mut done_fields = false;
            let mut field_depth = 0i32;
            for line in json.lines() {
                if line == "    \"parameters\": [" {
                    in_top_params = true;
                    continue;
                }
                if in_top_params && line == "    ]," {
                    in_top_params = false;
                }
                let t = line.trim();
                if in_top_params {
                    if t.contains("\"baseShape\": \"structuredBuffer\"") {
                        storage += 1;
                    }
                    if !done_fields && !in_fields && t.starts_with("\"fields\": [") {
                        in_fields = true;
                        field_depth = 1;
                    } else if in_fields {
                        for ch in t.chars() {
                            match ch {
                                '[' => field_depth += 1,
                                ']' => field_depth -= 1,
                                _ => {}
                            }
                        }
                        if t.contains("\"kind\": \"uniform\"")
                            && let Some(off_i) = t.find("\"offset\": ")
                            && let Some(sz_i) = t.find("\"size\": ")
                        {
                            let off_s = &t[off_i + 10..];
                            let sz_s = &t[sz_i + 8..];
                            let off = off_s
                                .split(|c: char| !c.is_ascii_digit())
                                .next()
                                .and_then(|s| s.parse::<usize>().ok());
                            let sz = sz_s
                                .split(|c: char| !c.is_ascii_digit())
                                .next()
                                .and_then(|s| s.parse::<usize>().ok());
                            if let (Some(o), Some(s)) = (off, sz) {
                                params_bytes = params_bytes.max(o + s);
                            }
                        }
                        if field_depth <= 0 {
                            in_fields = false;
                            done_fields = true;
                        }
                    }
                }
                if let Some(rest) = t.strip_prefix("\"threadGroupSize\": [")
                    && let Some(inner) = rest.split(']').next()
                {
                    let nums: Vec<u32> = inner
                        .split(',')
                        .filter_map(|s| s.trim().parse::<u32>().ok())
                        .collect();
                    if nums.len() == 3 {
                        threads = [nums[0], nums[1], nums[2]];
                    }
                }
            }
            (storage, params_bytes, threads)
        }

        let set_slot = |c: &mut CallSnapshot, name: &str, dt: Dtype, rows: u32, cols: u32| {
            c.dtypes.insert(name.into(), dt);
            c.rows.insert(name.into(), rows);
            c.cols.insert(name.into(), cols);
        };

        let make_snapshot = |symbol: &str| -> CallSnapshot {
            let mut c = CallSnapshot {
                symbol: symbol.into(),
                bucket_rows: 16,
                ..Default::default()
            };
            for slot in [
                "x", "y", "y_out", "out", "weight", "bias", "scale", "alpha", "beta", "gate",
                "packed", "up", "routed", "shared", "act", "w", "q", "kv", "o1", "o2", "o", "lse",
                "streams", "normed", "gates", "hyper", "key", "query", "value", "m", "ba",
                "dt_bias", "a_log", "kv_a", "kv_c", "k_pe", "q_nope", "q_pe", "base_y", "lora_y",
                "weights", "peer0", "peer1", "peer2", "qg", "k", "v", "q_norm", "k_norm", "q_out",
                "z", "gate_up", "down",
            ] {
                set_slot(&mut c, slot, Dtype::Bf16, 16, 128);
            }
            set_slot(&mut c, "lse1", Dtype::F32, 16, 4);
            set_slot(&mut c, "lse2", Dtype::F32, 16, 4);
            set_slot(&mut c, "alpha", Dtype::F32, 1, 128);
            set_slot(&mut c, "beta", Dtype::F32, 1, 128);
            set_slot(&mut c, "a_log", Dtype::F32, 1, 128);
            set_slot(&mut c, "gates", Dtype::F32, 16, 128);
            c.cols.insert("packed".into(), 768);
            c.cols.insert("kv_a".into(), 576);
            c.cols.insert("k_pe".into(), 64);
            c.cols.insert("normed".into(), 512);
            c.attrs.insert("head_dim".into(), BoundAttr::U32(64));
            c.attrs.insert("kv_heads".into(), BoundAttr::U32(2));
            c.attrs.insert("heads".into(), BoundAttr::U32(2));
            c.attrs.insert("streams".into(), BoundAttr::U32(4));
            c.attrs.insert("hidden".into(), BoundAttr::U32(128));
            c.attrs.insert("kv_lora_rank".into(), BoundAttr::U32(512));
            c.attrs.insert("theta".into(), BoundAttr::F32(10000.0));
            c.attrs.insert("eps".into(), BoundAttr::F32(1e-5));
            c.attrs.insert("cap".into(), BoundAttr::F32(30.0));
            c.attrs.insert("lo".into(), BoundAttr::F32(-5.0));
            c.attrs.insert("hi".into(), BoundAttr::F32(5.0));
            c.attrs.insert("intermediate".into(), BoundAttr::U32(128));
            c.attrs
                .insert("act".into(), BoundAttr::Str("swiglu".into()));
            c.attrs
                .insert("form".into(), BoundAttr::Str("scale_shift".into()));
            c.attrs.insert("sm_scale".into(), BoundAttr::F32(0.125));
            c.attrs.insert("kv_page_size".into(), BoundAttr::U32(16));
            match symbol {
                "fused.rmsnorm_gated" => {
                    set_slot(&mut c, "x", Dtype::F32, 16, 128);
                    set_slot(&mut c, "weight", Dtype::F32, 1, 128);
                }
                "fused.moe_sigmoid_gate_add" => {
                    c.cols.insert("gate".into(), 1);
                }
                "fused.glu" => {
                    c.dtypes.remove("weights");
                    c.cols.remove("weights");
                    c.rows.remove("weights");
                }
                "fused.gate_sigmoid_mul" => {
                    c.attrs.insert("per_head".into(), BoundAttr::Bool(false));
                }
                "fused.hc_collapse" => {
                    set_slot(&mut c, "mixes", Dtype::F32, 16, 4);
                    set_slot(&mut c, "scale", Dtype::F32, 1, 4);
                    set_slot(&mut c, "base", Dtype::F32, 1, 4);
                    set_slot(&mut c, "streams", Dtype::Bf16, 16, 512);
                    set_slot(&mut c, "y", Dtype::Bf16, 16, 128);
                }
                "fused.hc_fold" => {
                    set_slot(&mut c, "x", Dtype::Bf16, 16, 128);
                    set_slot(&mut c, "streams", Dtype::Bf16, 16, 512);
                    set_slot(&mut c, "post_mix", Dtype::F32, 16, 4);
                    set_slot(&mut c, "comb_mix", Dtype::F32, 16, 16);
                    set_slot(&mut c, "y", Dtype::Bf16, 16, 512);
                }
                "fused.hc_gates" => {
                    set_slot(&mut c, "mixes", Dtype::F32, 16, 24);
                    set_slot(&mut c, "scale", Dtype::F32, 1, 24);
                    set_slot(&mut c, "base", Dtype::F32, 1, 24);
                    set_slot(&mut c, "streams", Dtype::Bf16, 16, 512);
                    set_slot(&mut c, "post", Dtype::F32, 16, 4);
                    set_slot(&mut c, "comb", Dtype::F32, 16, 16);
                    set_slot(&mut c, "x", Dtype::Bf16, 16, 128);
                }
                "fused.res_blend" => {
                    for s in ["prefix", "norm", "proj", "b0"] {
                        set_slot(&mut c, s, Dtype::Bf16, 16, 128);
                    }
                }
                "fused.index_rope" => {
                    set_slot(&mut c, "q", Dtype::Bf16, 16, 256);
                    set_slot(&mut c, "positions", Dtype::I32, 16, 1);
                    set_slot(&mut c, "q_out", Dtype::Bf16, 16, 256);
                    c.attrs.insert("head_dim".into(), BoundAttr::U32(64));
                    c.attrs.insert("rope_dim".into(), BoundAttr::U32(64));
                }
                "fused.index_layernorm_rope" => {
                    set_slot(&mut c, "k", Dtype::Bf16, 16, 128);
                    set_slot(&mut c, "positions", Dtype::I32, 16, 1);
                    set_slot(&mut c, "weight", Dtype::Bf16, 1, 128);
                    set_slot(&mut c, "bias", Dtype::Bf16, 1, 128);
                    set_slot(&mut c, "k_out", Dtype::Bf16, 16, 128);
                    c.attrs.insert("rope_dim".into(), BoundAttr::U32(64));
                }
                "fused.mla_latents_rope" => {
                    set_slot(&mut c, "positions", Dtype::I32, 16, 1);
                    c.attrs.insert("rope_dim".into(), BoundAttr::U32(64));
                }
                "elemwise.unary" => {
                    c.attrs.insert("op".into(), BoundAttr::Str("gelu".into()));
                }
                "elemwise.binary" => {
                    c.attrs.insert("op".into(), BoundAttr::Str("add".into()));
                }
                "elemwise.select" => {
                    set_slot(&mut c, "cond", Dtype::F32, 16, 1);
                    set_slot(&mut c, "a", Dtype::Bf16, 16, 128);
                    set_slot(&mut c, "b", Dtype::Bf16, 1, 128);
                    set_slot(&mut c, "y", Dtype::Bf16, 16, 128);
                }
                "elemwise.reduce" => {
                    set_slot(&mut c, "x", Dtype::Bf16, 16, 128);
                    set_slot(&mut c, "y", Dtype::F32, 16, 1);
                    c.attrs.insert("op".into(), BoundAttr::Str("sum".into()));
                    c.attrs.insert("axis".into(), BoundAttr::U32(0));
                    c.attrs.insert("span".into(), BoundAttr::U32(0));
                }
                "elemwise.fill" => {
                    set_slot(&mut c, "y", Dtype::Bf16, 16, 128);
                    c.attrs.insert("value".into(), BoundAttr::F32(1.0));
                }
                "elemwise.iota" => {
                    set_slot(&mut c, "y", Dtype::F32, 16, 128);
                }
                "elemwise.peer" => {
                    set_slot(&mut c, "x", Dtype::Bf16, 16, 128);
                    set_slot(&mut c, "at", Dtype::F32, 16, 64);
                    set_slot(&mut c, "y", Dtype::Bf16, 16, 64);
                }
                "elemwise.rope" => {
                    set_slot(&mut c, "q", Dtype::Bf16, 16, 256);
                    set_slot(&mut c, "k", Dtype::Bf16, 16, 128);
                    set_slot(&mut c, "positions", Dtype::I32, 16, 1);
                    set_slot(&mut c, "q_out", Dtype::Bf16, 16, 256);
                    set_slot(&mut c, "k_out", Dtype::Bf16, 16, 128);
                    c.attrs.insert("mode".into(), BoundAttr::Str("full".into()));
                    c.attrs.insert("head_dim".into(), BoundAttr::U32(64));
                    c.attrs.insert("rotary_dim".into(), BoundAttr::U32(64));
                    c.attrs.insert("span".into(), BoundAttr::U32(32));
                }
                "elemwise.rope_axes" => {
                    set_slot(&mut c, "positions", Dtype::F32, 16, 2);
                    c.attrs.insert("d0".into(), BoundAttr::U32(32));
                    c.attrs.insert("d1".into(), BoundAttr::U32(32));
                    c.attrs.insert("d2".into(), BoundAttr::U32(0));
                    c.attrs.insert("d3".into(), BoundAttr::U32(0));
                    for k in ["t0", "t1", "t2", "t3"] {
                        c.attrs.insert(k.into(), BoundAttr::F32(10000.0));
                    }
                    c.attrs.insert("form".into(), BoundAttr::U32(0));
                    c.attrs.insert("rotary_dim".into(), BoundAttr::U32(64));
                    c.attrs.insert("head_dim".into(), BoundAttr::U32(64));
                }
                "sampling.argmax" => {
                    set_slot(&mut c, "y", Dtype::I32, 16, 4);
                    c.attrs.insert("column".into(), BoundAttr::U32(0));
                }
                "conv.grid" => {
                    set_slot(&mut c, "grid", Dtype::I32, 2, 4);
                    set_slot(&mut c, "y", Dtype::I32, 2, 4);
                    for (k, v) in [
                        ("kind", 0u32),
                        ("a0", 3),
                        ("a1", 3),
                        ("a2", 3),
                        ("b0", 1),
                        ("b1", 1),
                        ("b2", 1),
                        ("c0", 1),
                        ("c1", 1),
                        ("c2", 1),
                        ("d0", 1),
                        ("d1", 1),
                        ("d2", 1),
                        ("flag", 0),
                    ] {
                        c.attrs.insert(k.into(), BoundAttr::U32(v));
                    }
                }
                "conv.cells" => {
                    set_slot(&mut c, "tgrid", Dtype::I32, 2, 4);
                    set_slot(&mut c, "positions", Dtype::I32, 16, 1);
                    set_slot(&mut c, "y", Dtype::F32, 16, 6);
                    c.attrs.insert("axis".into(), BoundAttr::U32(0));
                }
                "conv.upsample"
                | "conv.pixel_shuffle"
                | "conv.unpatchify"
                | "conv.pixel_unshuffle"
                | "conv.patchify"
                | "conv.avg_down" => {
                    set_slot(&mut c, "x", Dtype::Bf16, 16, 64);
                    set_slot(&mut c, "grid", Dtype::I32, 2, 4);
                    set_slot(&mut c, "y_grid", Dtype::I32, 2, 4);
                    set_slot(&mut c, "tgrid", Dtype::I32, 2, 4);
                    let yw = match symbol {
                        "conv.pixel_shuffle" | "conv.unpatchify" => 16,
                        "conv.pixel_unshuffle" | "conv.patchify" => 256,
                        "conv.avg_down" => 128,
                        _ => 64,
                    };
                    set_slot(&mut c, "y", Dtype::Bf16, 16, yw);
                    for (k, v) in [
                        ("ft", 1u32),
                        ("fh", 2),
                        ("fw", 2),
                        ("rt", 2),
                        ("rh", 2),
                        ("rw", 2),
                        ("trim_t", 0),
                        ("r1", 1),
                        ("r2", 2),
                        ("r3", 2),
                        ("group", 2),
                    ] {
                        c.attrs.insert(k.into(), BoundAttr::U32(v));
                    }
                    c.attrs
                        .insert("keep_first_frame".into(), BoundAttr::Bool(false));
                }
                "conv.group_norm" => {
                    set_slot(&mut c, "x", Dtype::Bf16, 16, 64);
                    set_slot(&mut c, "grid", Dtype::I32, 2, 4);
                    set_slot(&mut c, "weight", Dtype::F32, 1, 64);
                    set_slot(&mut c, "bias", Dtype::F32, 1, 64);
                    set_slot(&mut c, "y", Dtype::Bf16, 16, 64);
                    c.attrs.insert("groups".into(), BoundAttr::U32(8));
                    c.attrs.insert("silu".into(), BoundAttr::Bool(true));
                }
                "conv.conv3d" => {
                    set_slot(&mut c, "x", Dtype::Bf16, 16, 16);
                    set_slot(&mut c, "grid", Dtype::I32, 2, 4);
                    set_slot(&mut c, "w", Dtype::Bf16, 32, 16);
                    set_slot(&mut c, "bias", Dtype::F32, 1, 32);
                    set_slot(&mut c, "y_grid", Dtype::I32, 2, 4);
                    set_slot(&mut c, "y", Dtype::Bf16, 16, 32);
                    for (k, v) in [
                        ("kt", 1u32),
                        ("kh", 1),
                        ("kw", 1),
                        ("st", 1),
                        ("sh", 1),
                        ("sw", 1),
                        ("pt", 0),
                        ("ph", 0),
                        ("pw", 0),
                        ("dt", 1),
                        ("dh", 1),
                        ("dw", 1),
                    ] {
                        c.attrs.insert(k.into(), BoundAttr::U32(v));
                    }
                    c.attrs.insert("causal".into(), BoundAttr::Bool(false));
                    c.attrs.insert("replicate".into(), BoundAttr::Bool(false));
                    c.attrs.insert("depthwise".into(), BoundAttr::Bool(false));
                }
                "gather.rows" => {
                    set_slot(&mut c, "x", Dtype::Bf16, 32, 128);
                    set_slot(&mut c, "rows", Dtype::I32, 16, 1);
                }
                "gather.slice" => {
                    set_slot(&mut c, "y", Dtype::Bf16, 16, 64);
                    c.attrs.insert("offset".into(), BoundAttr::U32(0));
                    c.attrs.insert("width".into(), BoundAttr::U32(64));
                }
                "gather.split_heads" => {
                    set_slot(&mut c, "x", Dtype::Bf16, 16, 256);
                    set_slot(&mut c, "left", Dtype::Bf16, 16, 128);
                    set_slot(&mut c, "right", Dtype::Bf16, 16, 128);
                    c.attrs.insert("heads".into(), BoundAttr::U32(2));
                    c.attrs.insert("left_dim".into(), BoundAttr::U32(64));
                    c.attrs.insert("right_dim".into(), BoundAttr::U32(64));
                }
                "gather.split_cols" => {
                    set_slot(&mut c, "x", Dtype::Bf16, 16, 384);
                    set_slot(&mut c, "o0", Dtype::Bf16, 16, 128);
                    set_slot(&mut c, "o1", Dtype::Bf16, 16, 128);
                    set_slot(&mut c, "o2", Dtype::Bf16, 16, 128);
                    c.attrs.insert("n".into(), BoundAttr::U32(3));
                    c.attrs.insert("w0".into(), BoundAttr::U32(128));
                    c.attrs.insert("w1".into(), BoundAttr::U32(128));
                    c.attrs.insert("w2".into(), BoundAttr::U32(128));
                }
                "gather.pool_rows" => {
                    set_slot(&mut c, "y", Dtype::Bf16, 4, 128);
                    c.attrs.insert("side".into(), BoundAttr::U32(2));
                }
                "gather.merge_rows" => {
                    set_slot(&mut c, "y", Dtype::Bf16, 4, 512);
                    c.attrs.insert("side".into(), BoundAttr::U32(2));
                }
                "gather.scatter_live_rows" => {
                    set_slot(&mut c, "src", Dtype::Bf16, 16, 128);
                    set_slot(&mut c, "routes", Dtype::I32, 16, 1);
                    set_slot(&mut c, "y", Dtype::Bf16, 32, 128);
                }
                "gather.pixels" => {
                    set_slot(&mut c, "x", Dtype::U8, 16, 12);
                    set_slot(&mut c, "y", Dtype::Bf16, 16, 24);
                    c.attrs.insert("patch".into(), BoundAttr::U32(2));
                    c.attrs.insert("order".into(), BoundAttr::U32(0));
                    c.attrs.insert("temporal".into(), BoundAttr::U32(2));
                    for k in ["mean0", "mean1", "mean2", "std0", "std1", "std2"] {
                        c.attrs.insert(k.into(), BoundAttr::F32(0.5));
                    }
                }
                "gather.embed" => {
                    set_slot(&mut c, "ids", Dtype::I32, 16, 1);
                    set_slot(&mut c, "table", Dtype::Bf16, 128, 128);
                    c.dtypes.remove("weights");
                    c.rows.remove("weights");
                    c.cols.remove("weights");
                    c.attrs.insert("mode".into(), BoundAttr::U32(0));
                    c.attrs.insert("vocab".into(), BoundAttr::U32(128));
                    c.attrs.insert("concat".into(), BoundAttr::Bool(false));
                }
                "gather.grid_taps" => {
                    set_slot(&mut c, "positions", Dtype::I32, 16, 3);
                    set_slot(&mut c, "grids", Dtype::I32, 2, 3);
                    set_slot(&mut c, "segments", Dtype::I32, 3, 1);
                    set_slot(&mut c, "ids", Dtype::I32, 16, 4);
                    set_slot(&mut c, "weights", Dtype::F32, 16, 4);
                    c.attrs.insert("bilinear".into(), BoundAttr::Bool(true));
                    c.attrs.insert("side".into(), BoundAttr::U32(16));
                }
                "gather.pack_rows" => {
                    set_slot(&mut c, "x", Dtype::Bf16, 32, 128);
                    set_slot(&mut c, "perm", Dtype::I32, 16, 1);
                    set_slot(&mut c, "y", Dtype::Bf16, 16, 128);
                }
                "gather.unpack_rows" => {
                    set_slot(&mut c, "x", Dtype::Bf16, 16, 128);
                    set_slot(&mut c, "perm", Dtype::I32, 16, 1);
                    set_slot(&mut c, "y", Dtype::Bf16, 32, 128);
                }
                "gather.group_first" => {
                    set_slot(&mut c, "x", Dtype::F32, 8, 4);
                    set_slot(&mut c, "csr", Dtype::I32, 5, 1);
                    set_slot(&mut c, "groups", Dtype::I32, 4, 1);
                    set_slot(&mut c, "lanes", Dtype::I32, 16, 1);
                    set_slot(&mut c, "y", Dtype::F32, 16, 4);
                }
                "gather.segment_pool" => {
                    set_slot(&mut c, "x", Dtype::Bf16, 16, 128);
                    set_slot(&mut c, "csr", Dtype::I32, 5, 1);
                    set_slot(&mut c, "y", Dtype::F32, 4, 128);
                    c.attrs.insert("pooling".into(), BoundAttr::U32(2));
                }
                "gather.group_rows" => {
                    set_slot(&mut c, "csr", Dtype::I32, 5, 1);
                    set_slot(&mut c, "groups", Dtype::I32, 4, 1);
                    set_slot(&mut c, "lanes", Dtype::I32, 16, 1);
                    set_slot(&mut c, "y", Dtype::F32, 16, 1);
                }
                "linear.weighted_sum" => {
                    c.dtypes.remove("shared");
                    c.rows.remove("shared");
                    c.cols.remove("shared");
                    set_slot(&mut c, "routed", Dtype::Bf16, 64, 128);
                    set_slot(&mut c, "weights", Dtype::F32, 16, 4);
                }
                "linear.group_routes" => {
                    set_slot(&mut c, "routes", Dtype::I32, 16, 4);
                    c.attrs.insert("groups".into(), BoundAttr::U32(4));
                }
                "linear.moe_route" => {
                    for k in ["bias", "scale", "ids", "table"] {
                        c.dtypes.remove(k);
                        c.rows.remove(k);
                        c.cols.remove(k);
                    }
                    set_slot(&mut c, "logits", Dtype::Bf16, 16, 64);
                    set_slot(&mut c, "routes", Dtype::I32, 16, 4);
                    set_slot(&mut c, "weights", Dtype::F32, 16, 4);
                    c.attrs
                        .insert("score_kind".into(), BoundAttr::Str("softmax".into()));
                    c.attrs.insert("experts".into(), BoundAttr::U32(64));
                    c.attrs.insert("top_k".into(), BoundAttr::U32(4));
                }
                "fused.lora_shrink_expand" => {
                    set_slot(&mut c, "x", Dtype::Bf16, 8, 256);
                    set_slot(&mut c, "bank_a", Dtype::Bf16, 16, 256);
                    set_slot(&mut c, "bank_b", Dtype::Bf16, 128, 16);
                    set_slot(&mut c, "routes", Dtype::I32, 8, 1);
                    set_slot(&mut c, "y", Dtype::Bf16, 8, 128);
                    set_slot(&mut c, "y_out", Dtype::Bf16, 8, 128);
                    c.attrs.insert("scaling".into(), BoundAttr::F32(1.0));
                }
                "attn.mla_absorb_q" => {
                    set_slot(&mut c, "q_nope", Dtype::Bf16, 16, 16 * 128);
                    set_slot(&mut c, "kv_b", Dtype::Bf16, 16 * 256, 512);
                    set_slot(&mut c, "q_latent", Dtype::Bf16, 16, 16 * 512);
                    c.attrs.insert("heads".into(), BoundAttr::U32(16));
                    c.attrs.insert("nope_dim".into(), BoundAttr::U32(128));
                    c.attrs.insert("v_head_dim".into(), BoundAttr::U32(128));
                }
                "attn.mla_absorb_out" => {
                    set_slot(&mut c, "latent", Dtype::Bf16, 16, 16 * 512);
                    set_slot(&mut c, "kv_b", Dtype::Bf16, 16 * 256, 512);
                    set_slot(&mut c, "o", Dtype::Bf16, 16, 16 * 128);
                    c.attrs.insert("heads".into(), BoundAttr::U32(16));
                    c.attrs.insert("v_head_dim".into(), BoundAttr::U32(128));
                    c.attrs.insert("nope_dim".into(), BoundAttr::U32(128));
                }
                "attn.dense" => {
                    set_slot(&mut c, "q", Dtype::Bf16, 16, 512);
                    set_slot(&mut c, "k", Dtype::Bf16, 16, 256);
                    set_slot(&mut c, "v", Dtype::Bf16, 16, 256);
                    set_slot(&mut c, "segments", Dtype::I32, 3, 1);
                    set_slot(&mut c, "o", Dtype::Bf16, 16, 512);
                    c.attrs.insert("head_dim".into(), BoundAttr::U32(64));
                }
                "attn.ragged" => {
                    set_slot(&mut c, "q", Dtype::Bf16, 16, 256);
                    set_slot(&mut c, "k", Dtype::Bf16, 16, 128);
                    set_slot(&mut c, "v", Dtype::Bf16, 16, 128);
                    set_slot(&mut c, "q_indptr", Dtype::I32, 3, 1);
                    set_slot(&mut c, "kv_indptr", Dtype::I32, 3, 1);
                    set_slot(&mut c, "o", Dtype::Bf16, 16, 256);
                    c.attrs.insert("head_dim".into(), BoundAttr::U32(64));
                    c.attrs.insert("kv_heads".into(), BoundAttr::U32(2));
                    c.attrs.insert("self_kv".into(), BoundAttr::Bool(true));
                    c.attrs.insert("has_mask".into(), BoundAttr::Bool(false));
                }
                "attn.voxel" => {
                    set_slot(&mut c, "q", Dtype::Bf16, 16, 256);
                    set_slot(&mut c, "k", Dtype::Bf16, 16, 256);
                    set_slot(&mut c, "v", Dtype::Bf16, 16, 256);
                    set_slot(&mut c, "grid", Dtype::I32, 2, 4);
                    set_slot(&mut c, "o", Dtype::Bf16, 16, 256);
                    c.attrs.insert("seg_frames".into(), BoundAttr::I32(0));
                }
                "attn.pool_boundary" => {
                    set_slot(&mut c, "positions", Dtype::I32, 16, 1);
                    set_slot(&mut c, "row_valid", Dtype::U8, 16, 1);
                    set_slot(&mut c, "boundary_pos", Dtype::I32, 16, 1);
                    set_slot(&mut c, "boundary_req", Dtype::I32, 16, 1);
                    set_slot(&mut c, "boundary_rope", Dtype::I32, 16, 1);
                    c.attrs.insert("ratio".into(), BoundAttr::U32(4));
                }
                "attn.kv_append" => {
                    set_slot(&mut c, "k", Dtype::Bf16, 16, 512);
                    set_slot(&mut c, "v", Dtype::Bf16, 16, 512);
                    set_slot(&mut c, "write_page", Dtype::U32, 16, 1);
                    set_slot(&mut c, "write_offset", Dtype::U32, 16, 1);
                    c.attrs.insert("kv_head_stride".into(), BoundAttr::U32(128));
                    c.attrs.insert("kv_seq_stride".into(), BoundAttr::U32(512));
                }
                "attn.mla_kv_append" => {
                    set_slot(&mut c, "kv_c", Dtype::Bf16, 16, 512);
                    set_slot(&mut c, "k_pe", Dtype::Bf16, 16, 64);
                }
                "attn.index_block_mean" => {
                    set_slot(&mut c, "boundary_pos", Dtype::I32, 16, 1);
                    set_slot(&mut c, "boundary_req", Dtype::I32, 16, 1);
                    set_slot(&mut c, "entries", Dtype::Bf16, 16, 128);
                    c.attrs.insert("head_dim".into(), BoundAttr::U32(128));
                    c.attrs.insert("ratio".into(), BoundAttr::U32(4));
                }
                "attn.mla_paged" => {
                    set_slot(&mut c, "q", Dtype::Bf16, 16, 16 * 512);
                    set_slot(&mut c, "q_pe", Dtype::Bf16, 16, 16 * 64);
                    set_slot(&mut c, "o", Dtype::Bf16, 16, 16 * 512);
                    c.attrs.insert("heads".into(), BoundAttr::U32(16));
                    c.attrs.insert("window".into(), BoundAttr::U32(0));
                }
                "ssm.causal_conv1d" => {
                    set_slot(&mut c, "x", Dtype::Bf16, 16, 128);
                    set_slot(&mut c, "weight", Dtype::Bf16, 128, 4);
                    set_slot(&mut c, "y", Dtype::Bf16, 16, 128);
                    c.attrs.insert("conv_width".into(), BoundAttr::U32(4));
                    c.attrs.insert("dilation".into(), BoundAttr::U32(1));
                    c.attrs.insert("residual".into(), BoundAttr::Bool(false));
                    c.attrs.insert("chunked".into(), BoundAttr::Bool(false));
                }
                "ssm.gated_delta" => {
                    set_slot(&mut c, "qkv", Dtype::Bf16, 16, 512);
                    set_slot(&mut c, "gates", Dtype::F32, 16, 4);
                    set_slot(&mut c, "y", Dtype::F32, 16, 256);
                    c.attrs.insert("k_heads".into(), BoundAttr::U32(1));
                    c.attrs.insert("v_heads".into(), BoundAttr::U32(2));
                    c.attrs.insert("k_dim".into(), BoundAttr::U32(128));
                    c.attrs.insert("v_dim".into(), BoundAttr::U32(128));
                    c.attrs.insert("chunked".into(), BoundAttr::Bool(false));
                }
                "ssm.kda" => {
                    set_slot(&mut c, "mixed", Dtype::Bf16, 16, 768);
                    set_slot(&mut c, "f", Dtype::Bf16, 16, 256);
                    set_slot(&mut c, "b", Dtype::Bf16, 16, 2);
                    set_slot(&mut c, "dt_bias", Dtype::F32, 1, 256);
                    set_slot(&mut c, "a_log", Dtype::F32, 1, 2);
                    set_slot(&mut c, "y", Dtype::F32, 16, 256);
                    c.attrs.insert("heads".into(), BoundAttr::U32(2));
                    c.attrs.insert("head_dim".into(), BoundAttr::U32(128));
                    c.attrs.insert("norm_eps".into(), BoundAttr::F32(1e-5));
                    c.attrs.insert("gate_floor".into(), BoundAttr::F32(0.0));
                    c.attrs.insert("chunked".into(), BoundAttr::Bool(false));
                }
                _ => {}
            }
            c
        };

        type ReflKey = (String, String, String, u8);
        type ReflVal = (usize, usize, [u32; 3]);
        let mut refl_cache: HashMap<ReflKey, ReflVal> = HashMap::new();
        let tmp_dir = std::env::temp_dir().join(format!("pie-gpu-abi-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp_dir);

        for (target, max_bufs, max_smem) in [
            ("vulkan", u32::MAX, 49152u32),
            ("wgpu", WEBGPU_DEFAULT_MAX_STORAGE_BUFFERS, 16384u32),
        ] {
            let packs = LoadedGpuPacks::builtin(target, max_bufs, max_smem);
            let dev = DevSnapshot {
                target: target.into(),
                max_smem,
                max_smem_optin: max_smem,
                max_storage_buffers: max_bufs,
                ..Default::default()
            };
            assert!(
                packs.specs.len() >= 79,
                "[{target}] expected >= 79 specs, got {}",
                packs.specs.len()
            );
            for spec in &packs.specs {
                let KernelImpl::PoemConfigure(cfg) = &spec.impl_ else {
                    continue;
                };
                let call = make_snapshot(&spec.symbol);
                let plan = eval_configure_variants(cfg, &call, &dev)
                    .unwrap_or_else(|e| panic!("[{target}] `{}` errored: {e}", spec.symbol))
                    .unwrap_or_else(|| panic!("[{target}] `{}` declined", spec.symbol));
                assert!(!plan.passes.is_empty());
                for op in &plan.passes {
                    let PassOp::Launch(pass) = op else { continue };
                    if target == "wgpu" {
                        assert!(
                            count_storage_buffers_for(pass, true)
                                <= WEBGPU_DEFAULT_MAX_STORAGE_BUFFERS,
                            "[wgpu] `{}` entry `{}` exceeded 8 storage buffers in .s1 mode",
                            spec.symbol,
                            pass.entry
                        );
                        assert!(pass.shared_mem_bytes <= 16384);
                    }
                    let fire = launch_pass_to_gpu_fire(pass);
                    assert!(
                        crate::kernels_slang::sources::key(fire.entrypoint, fire.tier).is_some(),
                        "[{target}] `{}` missing compiled key `{}` ({:?})",
                        spec.symbol,
                        fire.entrypoint,
                        fire.tier
                    );
                    if let Some(ref sc) = slangc {
                        let slang_root = kernels_root.join(target);
                        let rel = pass
                            .source
                            .strip_prefix("vulkan/")
                            .or_else(|| pass.source.strip_prefix("wgpu/"))
                            .unwrap_or(pass.source.as_str());
                        let key = (
                            target.to_owned(),
                            rel.to_owned(),
                            pass.entry.clone(),
                            pass.tier,
                        );
                        let (exp_storage, exp_params, exp_threads) =
                            *refl_cache.entry(key).or_insert_with(|| {
                                let slang_file = slang_root.join(rel);
                                let src = std::fs::read_to_string(&slang_file)
                                    .unwrap_or_else(|e| panic!("read {}: {e}", slang_file.display()));
                                let defines = slang_defines_for_entry(&src, &pass.entry, target, pass.tier)
                                    .unwrap_or_else(|| {
                                        panic!(
                                            "[{target}] `{}` no // pie:instantiate for `{}` tier={} in {}",
                                            spec.symbol, pass.entry, pass.tier, rel
                                        )
                                    });
                                let out_bin = tmp_dir.join(format!("{}.out", pass.entry));
                                let refl_json = tmp_dir.join(format!("{}.json", pass.entry));
                                let mut cmd = Command::new(sc);
                                cmd.arg("-target")
                                    .arg(if target == "wgpu" { "wgsl" } else { "spirv" })
                                    .arg("-stage")
                                    .arg("compute")
                                    .arg("-entry")
                                    .arg("main")
                                    .arg("-I")
                                    .arg(&slang_root)
                                    .arg("-o")
                                    .arg(&out_bin)
                                    .arg("-reflection-json")
                                    .arg(&refl_json);
                                if target == "wgpu" {
                                    cmd.arg("-DPIE_WGSL=1");
                                } else {
                                    cmd.arg("-emit-spirv-directly").arg("-allow-glsl");
                                }
                                for (k, v) in &defines {
                                    cmd.arg(format!("-D{k}={v}"));
                                }
                                cmd.arg(&slang_file);
                                let out = cmd.output().expect("spawn slangc");
                                assert!(
                                    out.status.success(),
                                    "[{target}] slangc failed for `{}` ({}): {}",
                                    spec.symbol,
                                    pass.entry,
                                    String::from_utf8_lossy(&out.stderr)
                                );
                                let json = std::fs::read_to_string(&refl_json).expect("read refl");
                                parse_refl(&json)
                            });
                        let (got_storage, got_params) = pass_gpu_abi(pass);
                        assert_eq!(
                            got_storage, exp_storage,
                            "[{target}] `{}` entry `{}` storage_bindings mismatch (poem={got_storage}, slang={exp_storage})",
                            spec.symbol, pass.entry
                        );
                        assert_eq!(
                            got_params, exp_params,
                            "[{target}] `{}` entry `{}` params_bytes mismatch (poem={got_params}, slang={exp_params})",
                            spec.symbol, pass.entry
                        );
                        assert_eq!(
                            pass.block, exp_threads,
                            "[{target}] `{}` entry `{}` threads mismatch (poem={:?}, slang={:?})",
                            spec.symbol, pass.entry, pass.block, exp_threads
                        );
                    }
                }
            }
        }
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}
