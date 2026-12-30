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
        4 => crate::kernels_slang::encode::Tier::Bf16Matrix,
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
    /// Whether each argument binds a slot the launch takes the first element
    /// of ([`LaunchArg::FirstElement`]): whole, not cut to the window.
    placed: Vec<bool>,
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
            | LaunchArg::FirstElement { slot }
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
                    placed: (pass.args.iter())
                        .map(|a| match a {
                            LaunchArg::InPtr { slot, .. } | LaunchArg::OutPtr { slot, .. } => pass
                                .args
                                .iter()
                                .any(|b| matches!(b, LaunchArg::FirstElement { slot: of } if of == slot)),
                            _ => false,
                        })
                        .collect(),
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
    #[cfg(not(target_arch = "wasm32"))]
    target: &'static str,
    #[cfg(not(target_arch = "wasm32"))]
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
        #[cfg(target_arch = "wasm32")]
        let _ = target;
        #[cfg(not(target_arch = "wasm32"))]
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
            #[cfg(not(target_arch = "wasm32"))]
            target,
            #[cfg(not(target_arch = "wasm32"))]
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
            // and workgroup memory caps on every pass before firing, and the
            // workgroups one axis launches (a picture's rows may pass them).
            for op in &plan.passes {
                if let poem_ir::PassOp::Launch(pass) = op
                    && (count_storage_buffers_for(pass, one_segment) > self.max_storage_buffers
                        || pass.shared_mem_bytes > self.max_workgroup_mem
                        || pass.grid.iter().any(|&groups| groups > crate::run::GROUPS_AN_AXIS))
                {
                    return Ok(None);
                }
            }
            Ok(Some(plan))
        };

        // The spatial scratch planes a plan asks for (none where it asks for
        // none); no answer where this call has none to give.
        let scratch_of = |plan: &poem_ir::ConcreteLaunchPlan| {
            if plan.scratch_bytes == 0 {
                return Some(None);
            }
            if call.symbol != "conv.group_norm" {
                return None;
            }
            let groups = slots
                .and_then(|s| s.2.iter().position(|n| n == "groups"))
                .and_then(|at| call.attrs.get(at))
                .and_then(|a| match a {
                    poem_ir::BoundAttr::U32(g) => Some(*g),
                    poem_ir::BoundAttr::I32(g) => u32::try_from(*g).ok(),
                    _ => None,
                })
                .unwrap_or(0);
            let clips = run.tensor(find_in("grid")?).rows;
            run.spatial_moments(clips, groups).map(Some)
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
            // A voxel op's rows are its clips', past any token rung: where
            // its plan launches a group a row, the kernels it falls to.
            let voxels = call.ins.iter().chain(&call.outs).flatten().any(|vid| {
                matches!(
                    run.values().get(vid.0 as usize).map(|decl| &decl.ty),
                    Some(poem_ir::Ty::Tensor { shape, .. })
                        if shape.first().is_some_and(|dim| dim.axis() == Some(poem_ir::RowAxis::Voxels))
                )
            });
            if voxels {
                probes.push(crate::run::GROUPS_AN_AXIS + 1);
            }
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

            // (every tactic of the load at every count: a plan may turn on the
            // rows between a tactic's first row and the next count)
            let dev_tier = run.tier();
            let widest = probes.last().copied().unwrap_or(most_rows);
            let tactics = run.tuning().gemm_tactics(dev_tier, widest);
            let mut plans_for_naming: Vec<poem_ir::ConcreteLaunchPlan> = Vec::new();
            let mut any_declined = false;
            for (&r, tactic) in probes
                .iter()
                .flat_map(|r| tactics.iter().map(move |tactic| (r, tactic)))
            {
                let tier = tactic.tier;
                let mut probe = call_snap.clone();
                probe.bucket_rows = r;
                let scaled_rows = r.saturating_mul(fan);
                for slot_name in &dynamic_row_slots {
                    probe.rows.insert(slot_name.clone(), scaled_rows);
                }
                for (has, held) in [
                    ("has_coopmat", dev_tier.multiplies() || tier.multiplies()),
                    ("has_bf16_matrix", tier == Tier::Bf16Matrix),
                ] {
                    let held = poem_ir::BoundAttr::Bool(held);
                    probe.tuning.insert(has.into(), held);
                }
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
                    let scratch = scratch_of(plan).flatten();
                    let served = Served::of(plan.clone(), slots);
                    for (op, recipe) in plan.passes.iter().zip(&served.passes) {
                        match op {
                            poem_ir::PassOp::Launch(pass) => {
                                let recipe = recipe.as_ref().expect("a launch pass has its recipe");
                                let mut args = Vec::with_capacity(pass.args.len() + 4);
                                for ((arg, &at), &placed) in
                                    pass.args.iter().zip(&recipe.slots).zip(&recipe.placed)
                                {
                                    push_gpu_arg(
                                        arg,
                                        at,
                                        placed,
                                        run,
                                        call,
                                        slots,
                                        bucket_rows,
                                        scratch,
                                        recipe.has_out,
                                        recipe.has_scratch_offset,
                                        None,
                                        &mut args,
                                    )?;
                                }
                                names
                                    .either(&[recipe.fire], &args)
                                    .map_err(crate::error::kernel)?;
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

        let Some(scratch_planes) = scratch_of(plan) else {
            return Ok(false);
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
                    for ((arg, &at), &placed) in
                        pass.args.iter().zip(&recipe.slots).zip(&recipe.placed)
                    {
                        push_gpu_arg(
                            arg,
                            at,
                            placed,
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
        Tier::Bf16Matrix => "bf16matrix",
    };
    sink.tuning("device_tier", Tune::Str(tier_str));
    sink.tuning(
        "has_subgroup",
        Tune::Bool(!matches!(dev_tier, Tier::Baseline)),
    );
    let gemm_tactic = run.tuning().gemm(dev_tier, bucket_rows);
    sink.tuning(
        "has_coopmat",
        Tune::Bool(dev_tier.multiplies() || gemm_tactic.tier.multiplies()),
    );
    sink.tuning(
        "has_bf16_matrix",
        Tune::Bool(gemm_tactic.tier == Tier::Bf16Matrix),
    );
    sink.tuning(
        "dense_attention_bf16_matrix",
        Tune::Bool(run.tuning().dense_attention() == Tier::Bf16Matrix),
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
                    Tune::Bool(run.row_pieces(*vid).is_empty()),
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
    placed: bool,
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
                        if placed {
                            run.placed(vid).arg()
                        } else if pass_window.is_some() {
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
                    } else if placed {
                        run.placed(vid).arg_mut()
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
            // (whole beside values bound whole from the window's first row)
            let seated = |table| match pass_window {
                Some(_) => run.attended_rows(table),
                None => run.cut_rows(table),
            };
            let v = if slot == "csr" {
                run.csr().table.arg()
            } else if slot == "request_of_token" {
                seated(run.bindings().tables.request_of_token).arg()
            } else if slot == "positions" {
                seated(run.bindings().positions).arg()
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
                0 => match find_in("grid").or_else(|| find_in("tgrid")) {
                    Some(g) => {
                        let rows = (find_in("x").or_else(|| find_in("q")))
                            .or_else(|| find_out("y"))
                            .unwrap_or(g);
                        run.grid_base(g, rows).map_err(crate::error::kernel)?
                    }
                    // A segment table counts `q`'s rows (the dispatch
                    // refused one it cannot place).
                    None => match (find_in("segments"), find_in("q")) {
                        (Some(s), Some(q)) => run.segments_base(s, q).unwrap_or(0),
                        _ => 0,
                    },
                },
                1 => {
                    let grid = (find_in("y_grid").or_else(|| find_out("y_grid")))
                        .or_else(|| find_in("tgrid"))
                        // (a grid rule's own table)
                        .or_else(|| find_out("y").filter(|_| call.symbol == "conv.grid"));
                    match (grid, find_out("y")) {
                        (Some(g), Some(d)) => run.grid_base(g, d).map_err(crate::error::kernel)?,
                        _ => 0,
                    }
                }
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
        LaunchArg::FirstElement { .. } => {
            let vid = at.output(call).or_else(|| at.input(call));
            out.push(ArgValue::U32(vid.map_or(0, |vid| run.placed(vid).at)));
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

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn gpu_poem_configure_enforces_wgpu_storage_buffer_cap() {
        let wg = LoadedGpuPacks::builtin("wgpu", WEBGPU_DEFAULT_MAX_STORAGE_BUFFERS, 16384);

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
                    // A pair of elements a lane, 256 lanes a group, and one
                    // lane more for rows that start at a pair's second.
                    assert_eq!(pass.grid[0], (8u32 * 1536 / 2 + 1).div_ceil(256));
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

    /// The kernels a catalog declares for their pattern alone, each declining
    /// every call: the op reads a bank the weight cache streams, which a
    /// launch would bind as a plane, so the engine's dispatch fires it through
    /// the expert table.
    #[cfg(not(target_arch = "wasm32"))]
    const HOST_FIRED: &[&str] = &["fused.moe_bias_sum"];

    /// The entries no made-up call of
    /// [`every_vulkan_and_wgpu_poem_spec_matches_and_verifies_slang_abi`]
    /// reaches, by target: each is named here, never passed over in silence.
    #[cfg(not(target_arch = "wasm32"))]
    const UNREACHED: &[(&str, &str)] = &[
        // Vulkan binds overlapping views, so its append never leaves the values
        // a slot of their own: the module is wgpu's alone.
        ("vulkan", "attn_kv_append_shared_bf16"),
    ];

    /// The names and words a kernel's `configure` asks its call about, read
    /// off its source: the slots it reads, the attributes and tunings, and
    /// the strings it compares with.
    #[cfg(not(target_arch = "wasm32"))]
    struct Asked {
        slots: Vec<String>,
        attrs: Vec<String>,
        tunings: Vec<String>,
        words: Vec<String>,
    }

    #[cfg(not(target_arch = "wasm32"))]
    impl Asked {
        fn of(spec: &poem_ir::PoemConfigureSpec) -> Asked {
            let source = &spec.manifest_source;
            let body_of = |name: &str| {
                let (_, body) = source.split_once(format!("def {name}(").as_str())?;
                let end = body
                    .find("\nkernel(")
                    .into_iter()
                    .chain(body.find("\ndef "));
                Some(&body[..end.min().unwrap_or(body.len())])
            };
            let mut body = String::new();
            for variant in &spec.variants {
                let own = body_of(&variant.configure_fn).unwrap_or_default();
                body += own;
                // (a helper it hands its call to)
                for called in own.split("(call,").filter_map(|before| {
                    before
                        .rsplit(|c: char| !c.is_alphanumeric() && c != '_')
                        .next()
                }) {
                    body += body_of(called).unwrap_or_default();
                }
            }
            let after = |leads: &[&str]| {
                let mut names: Vec<String> = (leads.iter())
                    .flat_map(|lead| body.split(lead).skip(1))
                    .filter_map(|rest| Some(rest.split('"').next()?.to_string()))
                    .collect();
                names.sort();
                names.dedup();
                names
            };
            Asked {
                slots: after(&[
                    "call.dtype(\"",
                    "call.has(\"",
                    "call.rows(\"",
                    "call.cols(\"",
                ]),
                attrs: after(&["call.attr(\""]),
                tunings: after(&["call.tuning(\""]),
                words: after(&["== \"", "in [\"", "in (\""]),
            }
        }
    }

    /// Calls around `base`: one thing `asked` of it changed at a time (a
    /// slot's element, width or rows, or whether it is there; an attribute's
    /// or a tuning's value; the rows), every slot at one element, and two
    /// things at a time but for sizes, since a kind of call asks inputs and
    /// elements of its own.
    #[cfg(not(target_arch = "wasm32"))]
    fn spread(
        base: &poem::star::pattern::CallSnapshot,
        asked: &Asked,
    ) -> Vec<poem::star::pattern::CallSnapshot> {
        use poem::star::pattern::CallSnapshot;
        use poem_ir::{BoundAttr, Dtype};
        type Edit = Box<dyn Fn(&mut CallSnapshot)>;
        let lands = |slot: &str, dtype: Dtype| -> Edit {
            let slot = slot.to_string();
            Box::new(move |call| {
                call.dtypes.insert(slot.clone(), dtype);
                call.rows.entry(slot.clone()).or_insert(16);
                call.cols.entry(slot.clone()).or_insert(64);
            })
        };
        let (mut kinds, mut sizes): (Vec<Edit>, Vec<Edit>) = (Vec::new(), Vec::new());
        // Each thing asked, as the run of `kinds` that change it.
        let mut alike: Vec<std::ops::Range<usize>> = Vec::new();
        for slot in &asked.slots {
            let of = kinds.len();
            for dtype in [Dtype::Bf16, Dtype::F32, Dtype::I32] {
                kinds.push(lands(slot, dtype));
            }
            let gone = slot.clone();
            kinds.push(Box::new(move |call| {
                call.dtypes.remove(&gone);
                call.rows.remove(&gone);
                call.cols.remove(&gone);
            }));
            alike.push(of..kinds.len());
            for n in [1, 4, 32, 64, 128, 256] {
                let (rows, cols) = (slot.clone(), slot.clone());
                sizes.push(Box::new(move |call| {
                    call.rows.insert(rows.clone(), n);
                }));
                sizes.push(Box::new(move |call| {
                    call.cols.insert(cols.clone(), n);
                }));
            }
        }
        for dtype in [Dtype::Bf16, Dtype::F32] {
            let all: Vec<Edit> = asked.slots.iter().map(|slot| lands(slot, dtype)).collect();
            kinds.push(Box::new(move |call| all.iter().for_each(|edit| edit(call))));
        }
        // (a value of the kind the kernel's own call states it at, any where
        // it states none)
        let values = |stated: Option<&BoundAttr>| -> Vec<BoundAttr> {
            let numbers = [0u32, 1, 2, 4, 64].map(BoundAttr::U32);
            let flags = [true, false].map(BoundAttr::Bool);
            let words = asked.words.iter().cloned().map(BoundAttr::Str);
            (numbers
                .into_iter()
                .chain(flags)
                .chain([BoundAttr::F32(0.5)]))
            .chain(words)
            .filter(|value| {
                stated.is_none_or(|stated| {
                    std::mem::discriminant(stated) == std::mem::discriminant(value)
                })
            })
            .collect()
        };
        for name in &asked.attrs {
            let of = kinds.len();
            for value in values(base.attrs.get(name)) {
                let name = name.clone();
                kinds.push(Box::new(move |call| {
                    call.attrs.insert(name.clone(), value.clone());
                }));
            }
            alike.push(of..kinds.len());
        }
        for name in &asked.tunings {
            let of = kinds.len();
            for value in values(base.tuning.get(name)) {
                if matches!(value, BoundAttr::Str(_)) {
                    continue;
                }
                let name = name.clone();
                kinds.push(Box::new(move |call| {
                    call.tuning.insert(name.clone(), value.clone());
                }));
            }
            alike.push(of..kinds.len());
        }
        for rows in [1, 4095, 100_000] {
            sizes.push(Box::new(move |call| call.bucket_rows = rows));
        }
        let with = |edits: &[&Edit]| {
            let mut call = base.clone();
            edits.iter().for_each(|edit| edit(&mut call));
            call
        };
        let mut calls: Vec<CallSnapshot> = Vec::new();
        calls.extend(sizes.iter().chain(&kinds).map(|edit| with(&[edit])));
        for (at, first) in alike.iter().enumerate() {
            for second in &alike[at + 1..] {
                for one in &kinds[first.clone()] {
                    calls.extend(kinds[second.clone()].iter().map(|two| with(&[one, two])));
                }
            }
        }
        calls
    }

    /// What a load states where the device multiplies bf16 matrices.
    #[cfg(not(target_arch = "wasm32"))]
    const BF16_MATRICES: [(&str, poem_ir::BoundAttr); 2] = [
        ("has_coopmat", poem_ir::BoundAttr::Bool(true)),
        ("has_bf16_matrix", poem_ir::BoundAttr::Bool(true)),
    ];

    /// A product of bf16 matrices walks its shorter side first, by the
    /// catalog and by the host's own route alike: the entry and the grid of
    /// each side of the rule.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn a_product_of_bf16_matrices_walks_its_shorter_side_first() {
        use crate::kernels_slang::linear::gemm;
        use poem::star::pattern::{CallSnapshot, DevSnapshot, eval_configure_variants};
        let packs = LoadedGpuPacks::builtin("vulkan", u32::MAX, 49152);
        let spec = (packs.specs.iter()).find(|spec| spec.symbol == "linear.matmul");
        let KernelImpl::PoemConfigure(plan) = &spec.expect("the catalog's product").impl_ else {
            panic!("the product states a plan");
        };
        let dev = DevSnapshot {
            target: "vulkan".into(),
            max_smem: 49152,
            max_smem_optin: 49152,
            max_storage_buffers: u32::MAX,
            ..Default::default()
        };
        let tactic = gemm::Tactic {
            tier: crate::kernels_slang::Tier::Bf16Matrix,
            vector: 0,
            wide: false,
        };
        let (rows, columns) = (
            "linear_gemm_tiled_bm_64_rows_bf16",
            "linear_gemm_tiled_bm_64_bf16",
        );
        for (m, n, entry, grid) in [
            (100, 300, rows, [2, 5, 1]),
            (300, 100, columns, [2, 5, 1]),
            (128, 128, columns, [2, 2, 1]),
            (30, 60, columns, [1, 1, 1]),
        ] {
            let mut call = CallSnapshot {
                symbol: "linear.matmul".into(),
                bucket_rows: m,
                ..Default::default()
            };
            for (slot, r, c) in [("act", m, 256), ("w", n, 256), ("y", m, n)] {
                call.dtypes.insert(slot.into(), poem_ir::Dtype::Bf16);
                call.rows.insert(slot.into(), r);
                call.cols.insert(slot.into(), c);
            }
            let stated = BF16_MATRICES.map(|(name, value)| (name.to_owned(), value));
            call.tuning.extend(stated);
            let plan = eval_configure_variants(plan, &call, &dev);
            let plan = plan.expect("it evaluates").expect("it is taken");
            let [poem_ir::PassOp::Launch(pass)] = &plan.passes[..] else {
                panic!("{m} x {n}: one launch");
            };
            let fires = [
                launch_pass_to_gpu_fire(pass),
                gemm::kernel(
                    crate::kernels_slang::Target::Spirv,
                    tactic,
                    "linear.matmul",
                    m,
                    n,
                    256,
                )
                .expect("a kernel"),
            ];
            for fire in fires {
                assert_eq!(
                    (fire.entrypoint, fire.tier, fire.groups),
                    (entry, tactic.tier, grid),
                    "{m} rows by {n} columns"
                );
            }
        }
    }

    /// The calls of `symbol` that reach the entries [`spread`] does not, each
    /// asking more than two things of a call at once: `(slots, attributes,
    /// tunings)` laid over the kernel's own call.
    #[cfg(not(target_arch = "wasm32"))]
    fn made_up(
        symbol: &str,
        base: &poem::star::pattern::CallSnapshot,
    ) -> Vec<poem::star::pattern::CallSnapshot> {
        use poem_ir::BoundAttr::{self, Bool, F32, Str, U32};
        use poem_ir::Dtype::{self, Bf16, F32 as Float, I32};
        type Slots<'a> = &'a [(&'a str, Dtype, u32, u32)];
        type Values<'a> = &'a [(&'a str, BoundAttr)];
        let call = |slots: Slots<'_>, attrs: Values<'_>, tunings: Values<'_>| {
            let mut call = base.clone();
            for &(slot, dtype, rows, cols) in slots {
                call.dtypes.insert(slot.into(), dtype);
                call.rows.insert(slot.into(), rows);
                call.cols.insert(slot.into(), cols);
            }
            let named = |(name, value): &(&str, BoundAttr)| (name.to_string(), value.clone());
            call.attrs.extend(attrs.iter().map(named));
            call.tuning.extend(tunings.iter().map(named));
            call
        };
        let matmul = |m: u32, n: u32, dtype: Dtype, tunings: Values<'_>| {
            let slots = [
                ("act", dtype, m, 256),
                ("w", dtype, n, 256),
                ("y", dtype, m, n),
            ];
            call(&slots, &[], tunings)
        };
        match symbol {
            "conv.conv3d" => [33, 64]
                .map(|out| {
                    let slots = [
                        ("w", Bf16, out, 16),
                        ("bias", Float, 1, out),
                        ("y", Bf16, 16, out),
                    ];
                    call(&slots, &[], &[])
                })
                .into(),
            "elemwise.rope" => {
                let kinds = ["interleaved", "blocked", "split", "sections"];
                let at = [("s0", U32(16)), ("s1", U32(8)), ("s2", U32(8))];
                (kinds.into_iter())
                    .map(|kind| {
                        let mut attrs = at.to_vec();
                        attrs.push(("mode", Str(format!("mrope_{kind}"))));
                        call(&[("positions", I32, 16, 3)], &attrs, &[])
                    })
                    .collect()
            }
            "fused.clamp" | "fused.clamp_learned" => {
                let mut bound = call(&[("lo", Bf16, 1, 1), ("hi", Bf16, 1, 1)], &[], &[]);
                bound.attrs.remove("lo");
                bound.attrs.remove("hi");
                vec![bound]
            }
            "attn.dense" | "attn.ragged" => {
                let slots = ["q", "k", "v", "o"].map(|slot| (slot, Bf16, 64, 256));
                let matrices = [("dense_attention_bf16_matrix", Bool(true))];
                let at = |head: u32| {
                    let attrs = [
                        ("head_dim", U32(head)),
                        ("kv_heads", U32(256 / head)),
                        ("fire_rows", U32(64)),
                    ];
                    call(&slots, &attrs, &matrices)
                };
                // Rows enough for WGSL's block kernel, which folds by subgroups.
                let long = ["q", "k", "v", "o"].map(|slot| (slot, Bf16, 64, 256));
                let blocks = [64, 128].into_iter().map(|head: u32| {
                    let attrs = [
                        ("head_dim", U32(head)),
                        ("kv_heads", U32(256 / head)),
                        ("fire_rows", U32(64)),
                    ];
                    call(&long, &attrs, &[("has_subgroup", Bool(true))])
                });
                [at(64), at(128)].into_iter().chain(blocks).collect()
            }
            "gather.embed" => vec![call(
                &[
                    ("ids", I32, 16, 2),
                    ("weights", Float, 16, 2),
                    ("table", Bf16, 64, 128),
                    ("y", Bf16, 16, 128),
                ],
                &[("mode", U32(1)), ("vocab", U32(64))],
                &[],
            )],
            "gather.split_cols" => {
                let slots = [
                    ("x", Bf16, 16, 128),
                    ("o0", Bf16, 16, 64),
                    ("o1", Bf16, 16, 64),
                ];
                let mut two = call(&slots, &[], &[]);
                two.dtypes.remove("o2");
                two.rows.remove("o2");
                two.cols.remove("o2");
                vec![two]
            }
            "gather.split_heads" => {
                let slots = [
                    ("x", Bf16, 16, 2 * 96),
                    ("left", Bf16, 16, 2 * 64),
                    ("right", Bf16, 16, 2 * 32),
                ];
                let attrs = [("left_dim", U32(64)), ("right_dim", U32(32))];
                let mut attrs = attrs.to_vec();
                attrs.push(("heads", U32(2)));
                vec![call(&slots, &attrs, &[])]
            }
            "linear.matmul" => vec![
                matmul(8, 128, Bf16, &[]),
                matmul(64, 32, Bf16, &[]),
                matmul(64, 48, Bf16, &[]),
                matmul(64, 128, Bf16, &[("has_coopmat", Bool(true))]),
                matmul(64, 128, Bf16, &BF16_MATRICES),
                matmul(128, 64, Bf16, &BF16_MATRICES),
                matmul(16, 8, Float, &[]),
            ],
            "linear.moe_route" => vec![call(
                &[("ids", I32, 16, 1), ("table", I32, 64, 8)],
                &[
                    ("score_kind", Str("hash".into())),
                    ("vocab", U32(64)),
                    ("scaling", F32(1.0)),
                ],
                &[],
            )],
            "ssm.gated_delta" => vec![call(
                &[],
                &[
                    ("chunked", Bool(true)),
                    ("lanes", U32(1)),
                    ("k_dim", U32(64)),
                ],
                &[],
            )],
            _ => Vec::new(),
        }
    }

    /// Every kernel the two catalogs hold lays launches whose buffers, scalar
    /// bytes and threads are its module's, over a call of its own and a
    /// spread around it ([`spread`], [`made_up`]); and every entry a catalog names is
    /// launched by one of them, or stands in [`UNREACHED`].
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn every_vulkan_and_wgpu_poem_spec_matches_and_verifies_slang_abi() {
        use poem::star::pattern::{CallSnapshot, DevSnapshot, eval_configure_variants};
        use poem_ir::{BoundAttr, Dtype, LaunchArg, LaunchPass, PassOp};
        use std::collections::HashMap;
        use std::path::Path;
        use std::process::Command;

        let slangc = std::env::var_os("PIE_SLANGC").map(std::path::PathBuf::from);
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
                    | LaunchArg::FirstElement { .. }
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

        fn slang_sources(root: &Path) -> Vec<String> {
            let mut dirs = vec![root.to_path_buf()];
            let mut sources = Vec::new();
            while let Some(dir) = dirs.pop() {
                for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
                    let path = entry.path();
                    if path.is_dir() {
                        dirs.push(path);
                    } else if path.extension().is_some_and(|ext| ext == "slang") {
                        sources.push(std::fs::read_to_string(path).expect("a kernel's source"));
                    }
                }
            }
            sources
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
                4 => Some("bf16matrix"),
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
                    Some("bf16matrix") => {
                        defines.push(("PIE_BF16_MATRIX".to_owned(), "1".to_owned()))
                    }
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
                    c.attrs.insert("replicate".into(), BoundAttr::U32(0));
                    c.attrs.insert("reflect".into(), BoundAttr::U32(0));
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
                    c.attrs.insert("kind".into(), BoundAttr::U32(0));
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
                "gather.group_rows" => {
                    set_slot(&mut c, "csr", Dtype::I32, 5, 1);
                    set_slot(&mut c, "groups", Dtype::I32, 4, 1);
                    set_slot(&mut c, "lanes", Dtype::I32, 16, 1);
                    set_slot(&mut c, "y", Dtype::F32, 16, 1);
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
                    c.attrs.insert("groups".into(), BoundAttr::U32(0));
                    c.attrs.insert("sinks".into(), BoundAttr::U32(0));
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
                    c.attrs.insert("fire_rows".into(), BoundAttr::U32(16));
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
        let mut faults: Vec<String> = Vec::new();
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
            // The entries the catalog's files name.
            let mut text = String::new();
            for family in std::fs::read_dir(kernels_root.join(target)).expect("the catalog") {
                let dir = family.expect("a family").path();
                for file in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
                    if file.path().extension().is_some_and(|ext| ext == "poem") {
                        text += &std::fs::read_to_string(file.path()).expect("a catalog file");
                    }
                }
            }
            let quoted: Vec<&str> = (text.lines())
                .filter(|line| !line.trim_start().starts_with('#'))
                .flat_map(|line| line.split('"').skip(1).step_by(2))
                .collect();
            // (an entry's module for this target, as the catalog's own
            // sources instantiate it)
            let sources = slang_sources(&kernels_root.join(target));
            let keyed = |entry: &str, tier: u8| {
                (sources.iter())
                    .any(|src| slang_defines_for_entry(src, entry, target, tier).is_some())
            };
            let excused = |entry: &str| UNREACHED.contains(&(target, entry));
            let mut named: Vec<&str> = (quoted.iter().copied())
                .filter(|entry| {
                    let line = format!("// pie:instantiate {entry} ");
                    sources.iter().any(|src| src.contains(&line))
                })
                .collect();
            named.sort_unstable();
            named.dedup();
            let mut launched: std::collections::BTreeSet<String> = Default::default();
            for spec in &packs.specs {
                let KernelImpl::PoemConfigure(cfg) = &spec.impl_ else {
                    continue;
                };
                let base = make_snapshot(&spec.symbol);
                let own = eval_configure_variants(cfg, &base, &dev)
                    .unwrap_or_else(|e| panic!("[{target}] `{}` errored: {e}", spec.symbol));
                if HOST_FIRED.contains(&spec.symbol.as_str()) {
                    assert!(own.is_none(), "[{target}] `{}` launches", spec.symbol);
                    continue;
                }
                let own = own.unwrap_or_else(|| panic!("[{target}] `{}` declined", spec.symbol));
                assert!(!own.passes.is_empty());
                // (a call no trace makes may err or be declined: neither
                // launches)
                let mut calls = made_up(&spec.symbol, &base);
                calls.extend(spread(&base, &Asked::of(cfg)));
                let plans = std::iter::once(own).chain(
                    (calls.iter())
                        .filter_map(|call| eval_configure_variants(cfg, call, &dev).ok()?),
                );
                let mut seen: std::collections::HashSet<(String, usize, usize, [u32; 3])> =
                    Default::default();
                for plan in plans {
                    for op in &plan.passes {
                        let PassOp::Launch(pass) = op else { continue };
                        if excused(&pass.entry) && !keyed(&pass.entry, pass.tier) {
                            continue;
                        }
                        launched.insert(pass.entry.clone());
                        let (buffers, scalars) = pass_gpu_abi(pass);
                        if !seen.insert((pass.entry.clone(), buffers, scalars, pass.block)) {
                            continue;
                        }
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
                            crate::kernels_slang::sources::key(fire.entrypoint, fire.tier)
                                .is_some(),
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
                            let at = format!("[{target}] `{}` entry `{}`", spec.symbol, pass.entry);
                            // (a slot the launch leaves open may be one its
                            // module does not bind)
                            let open = (pass.args.iter())
                                .filter(|arg| matches!(arg, LaunchArg::NullPtr))
                                .count();
                            if !(buffers - open..=buffers).contains(&exp_storage) {
                                faults.push(format!(
                                    "{at} binds {buffers} buffers, its module {exp_storage}"
                                ));
                            }
                            if scalars != exp_params {
                                faults.push(format!(
                                    "{at} passes {scalars} bytes of scalars, its module declares \
                                 {exp_params}"
                                ));
                            }
                            if pass.block != exp_threads {
                                faults.push(format!(
                                    "{at} states threads {:?}, its module {exp_threads:?}",
                                    pass.block
                                ));
                            }
                        }
                    }
                }
            }
            for entry in named {
                match (launched.contains(entry), excused(entry)) {
                    (false, false) => faults.push(format!(
                        "[{target}] no call here launches `{entry}`, which the catalog names"
                    )),
                    (true, true) => faults.push(format!(
                        "[{target}] `{entry}` is launched, and need not stand in `UNREACHED`"
                    )),
                    _ => {}
                }
            }
        }
        let _ = std::fs::remove_dir_all(&tmp_dir);
        faults.sort();
        faults.dedup();
        assert!(
            faults.is_empty(),
            "{} faults:\n{}",
            faults.len(),
            faults.join("\n")
        );
    }
}
