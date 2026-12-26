//! Universal Loop Floor emitter for Slang (Vulkan SPIR-V + WebGPU WGSL):
//! translates any [`poem_loop::Region`] into a portable Slang compute shader
//! (`[shader("compute")] [numthreads(TG, 1, 1)]`) respecting WebGPU/Vulkan
//! storage rules:
//! - `Bf16` buffers are stored packed two-per-u32 (`prim/bf16.slang`),
//!   with even/odd writes serialized cleanly via pair-stride loops on `Bf16`
//!   outputs (eliminating word-level data races on WGSL/SPIR-V);
//! - `F32` buffers use `StructuredBuffer<float>` / `RWStructuredBuffer<float>`;
//! - Workgroup reductions use `groupshared float wg_red[TG]` (no subgroup
//!   non-uniformity pitfalls under WebGPU);
//! - Supports arbitrary `width` (including odd scalar tails and 262k-wide
//!   softcap), `Unary::Erf` (A&S 7.1.26), `Unary::Floor`, `Reduce`,
//!   `ReduceHeads`, `Column`, `Peer`, and uniform `(rows, row_offset)`.

use std::fmt::Write as _;

use dtype::Dtype;
use poem_loop::{
    Binary, Elem, Literal, Op, Reduce, Region, Shape, ShapeStem, SpecScalar, Unary, ValueId,
};

use crate::kernels_slang::encode::refuse;
use crate::kernels_slang::error::Error;

const OP: &str = "elemwise.synth";
const TG_SIZE: u32 = 256;
/// WebGPU per-stage storage-buffer limit (WGSL / WebGPU baseline spec).
pub const WEBGPU_MAX_STORAGE_BUFFERS: usize = 8;

/// How a synthesized Slang kernel reads one parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum In {
    Rows(Dtype),
    Shared(Dtype),
    One(Dtype),
}

/// How a synthesized Slang kernel writes one result.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Out {
    Rows(Dtype),
}

/// Generated Slang compute shader source + dispatch metadata for a [`Region`].
#[derive(Clone, Debug, PartialEq)]
pub struct SlangKernel {
    pub entry: String,
    pub source: String,
    pub workgroup_size: u32,
    pub width: u32,
    /// Tier 1 compile-time structural stem (`ShapeStem`, Axiom 3.2).
    pub stem: ShapeStem,
    /// Tier 2 specialization scalars (`[SpecializationConstant]` / WGSL `override`).
    pub specs: Vec<SpecScalar>,
}

fn slang_buf_ty(dt: Dtype) -> Result<&'static str, Error> {
    match dt {
        Dtype::Bf16 => Ok("uint"),
        Dtype::F32 => Ok("float"),
        other => Err(Error::DtypeUnsupported {
            op: OP,
            dtype: other,
        }),
    }
}

fn slang_elem(e: Elem) -> &'static str {
    match e {
        Elem::F32 => "float",
        Elem::Bool => "bool",
        Elem::U32 => "uint",
    }
}

fn format_f32(v: f32) -> String {
    format!("asfloat({:#010x}u)", v.to_bits())
}

/// Emits a portable Slang compute shader implementing `region`, hoisting
/// Tier 2 [`SpecScalar`]s into `[SpecializationConstant]` (SPIR-V
/// `OpSpecConstant` / WGSL `override`) so differing `eps`/`scale`/`softcap`
/// values share one compiled shader module with zero recompiles and never
/// size any `groupshared` array (WGSL §7.3.2).
pub fn emit_slang(region: &Region, ins: &[In], outs: &[Out]) -> Result<SlangKernel, Error> {
    emit_slang_for(region, ins, outs, false)
}

/// [`emit_slang`] with optional WebGPU browser-target storage buffer budget
/// enforcement (`ins.len() + outs.len() <= WEBGPU_MAX_STORAGE_BUFFERS`).
pub fn emit_slang_for(
    region: &Region,
    ins: &[In],
    outs: &[Out],
    webgpu_limits: bool,
) -> Result<SlangKernel, Error> {
    if webgpu_limits && ins.len() + outs.len() > WEBGPU_MAX_STORAGE_BUFFERS {
        return Err(refuse(
            OP,
            format!(
                "WebGPU stage limit exceeded: {} storage buffers (max {WEBGPU_MAX_STORAGE_BUFFERS})",
                ins.len() + outs.len()
            ),
        ));
    }
    let (canonical, stem, specs) = region.hoist_spec_scalars();
    let region = &canonical;
    let types = region
        .types()
        .map_err(|e| refuse(OP, format!("invalid region: {e}")))?;
    if ins.len() != region.params.len() {
        return Err(refuse(
            OP,
            format!("expected {} inputs, got {}", region.params.len(), ins.len()),
        ));
    }
    if outs.len() != region.results.len() {
        return Err(refuse(
            OP,
            format!(
                "expected {} outputs, got {}",
                region.results.len(),
                outs.len()
            ),
        ));
    }
    let has_peer = region
        .ops
        .iter()
        .any(|op| matches!(op, Op::Peer(..) | Op::CodebookLut { .. }));
    if has_peer && region.width > 4096 {
        return Err(refuse(
            OP,
            format!(
                "Peer gather exceeds WebGPU groupshared limit (width={})",
                region.width
            ),
        ));
    }
    let has_bf16_out = outs.iter().any(|o| matches!(o, Out::Rows(Dtype::Bf16)));
    if has_bf16_out && !region.width.is_multiple_of(2) {
        return Err(refuse(
            OP,
            format!(
                "packed bf16 output requires even row width, got {}",
                region.width
            ),
        ));
    }
    let needs_row_buf = region.ops.iter().any(|op| {
        matches!(
            op,
            Op::Reduce(..) | Op::ReduceHeads(..) | Op::Peer(..) | Op::CodebookLut { .. }
        )
    });

    let entry = format!("pie_synth_{:016x}", stem.stem_hash);
    let mut s = String::with_capacity(2048);
    s.push_str("#include \"prim/bf16.slang\"\n#include \"prim/params.slang\"\n\n");
    // Tier 2 SpecScalars as specialization constants (SPIR-V OpSpecConstant / WGSL override).
    // Default initializers are zero so the emitted source is invariant to scalar values.
    for (k, spec) in specs.iter().enumerate() {
        match spec {
            SpecScalar::F32(_) => {
                let _ = writeln!(s, "[SpecializationConstant] const float spec_{k} = 0.0f;");
            }
            SpecScalar::U32(_) => {
                let _ = writeln!(s, "[SpecializationConstant] const uint spec_{k} = 0u;");
            }
            SpecScalar::Bool(_) => {
                let _ = writeln!(s, "[SpecializationConstant] const bool spec_{k} = false;");
            }
        }
    }
    if !specs.is_empty() {
        s.push('\n');
    }
    s.push_str(
        "float pie_erf(float x) {\n\
         \x20   float t = 1.0 / (1.0 + 0.3275911 * abs(x));\n\
         \x20   float y = 1.0 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t\n\
         \x20                     - 0.284496736) * t + 0.254829592) * t * exp(-x * x);\n\
         \x20   return x < 0.0 ? -y : y;\n\
         }\n\n",
    );
    if (region.ops.iter()).any(|op| matches!(op, Op::Unary(Unary::Atan, _))) {
        // (`atan1` of elemwise/pointwise.slang)
        s.push_str(
            "float pie_atan(float v) {\n\
             \x20   float a = abs(v);\n\
             \x20   float base = 0.0;\n\
             \x20   float x = a;\n\
             \x20   if (a > 2.414213562373095) {\n\
             \x20       base = 1.5707963267948966;\n\
             \x20       x = -1.0 / a;\n\
             \x20   } else if (a > 0.4142135623730950) {\n\
             \x20       base = 0.7853981633974483;\n\
             \x20       x = (a - 1.0) / (a + 1.0);\n\
             \x20   }\n\
             \x20   float z = x * x;\n\
             \x20   float r = base + ((((8.05374449538e-2 * z - 1.38776856032e-1) * z\n\
             \x20                      + 1.99777106478e-1) * z - 3.33329491539e-1) * z * x + x);\n\
             \x20   return v < 0.0 ? -r : r;\n\
             }\n\n",
        );
    }

    // Resource bindings
    let mut binding = 0usize;
    for (k, &form) in ins.iter().enumerate() {
        let dt = match form {
            In::Rows(d) | In::Shared(d) | In::One(d) => d,
        };
        let ty = slang_buf_ty(dt)?;
        let _ = writeln!(
            s,
            "[[vk::binding({binding})]] StructuredBuffer<{ty}> in{k};"
        );
        binding += 1;
    }
    for (k, &Out::Rows(dt)) in outs.iter().enumerate() {
        let ty = slang_buf_ty(dt)?;
        let _ = writeln!(
            s,
            "[[vk::binding({binding})]] RWStructuredBuffer<{ty}> out{k};"
        );
        binding += 1;
    }
    s.push_str(
        "struct SynthParams {\n\
         \x20   uint rows;\n\
         \x20   uint row_offset;\n\
         };\n",
    );
    let _ = writeln!(s, "PIE_PARAMS_FIRED({binding}, SynthParams, params);\n");

    if needs_row_buf {
        let _ = writeln!(s, "groupshared float wg_red[{TG_SIZE}u];");
    }
    if has_peer {
        let _ = writeln!(s, "groupshared float peer_row[{}u];", region.width);
    }
    let n_params = region.params.len() as u32;
    let mut head_vars: Vec<(ValueId, u32)> = Vec::new();
    for (at, op) in region.ops.iter().enumerate() {
        let vid = n_params + at as u32;
        if let Op::ReduceHeads(_, _, h) = *op {
            let heads = region.width / h;
            let _ = writeln!(s, "groupshared float head_{vid}[{heads}u];");
            head_vars.push((vid, h));
        }
    }

    s.push_str("\n[shader(\"compute\")]\n");
    let _ = writeln!(s, "[numthreads({TG_SIZE}u, 1, 1)]");
    let _ = writeln!(
        s,
        "void {entry}(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {{"
    );
    let _ = writeln!(s, "    const uint WIDTH = {}u;", region.width);
    let _ = writeln!(s, "    const uint TG = {TG_SIZE}u;");
    s.push_str(
        "    uint tid = gtid.x;\n\
         \x20   uint row_idx = gid.x;\n\
         \x20   if (row_idx >= PIE_FIRE(rows)) return;\n\
         \x20   uint row_base = (params.row_offset + row_idx) * WIDTH;\n",
    );

    let mut scalar_vars: Vec<ValueId> = Vec::new();
    let mut row_ops: Vec<(ValueId, &Op)> = Vec::new();

    if needs_row_buf {
        for (at, op) in region.ops.iter().enumerate() {
            let vid = n_params + at as u32;
            match *op {
                Op::Reduce(red, input) => {
                    let (init, combine) = match red {
                        Reduce::Sum => ("0.0", "acc + val"),
                        Reduce::Max => ("-3.402823466e+38", "max(acc, val)"),
                        Reduce::Min => ("3.402823466e+38", "min(acc, val)"),
                    };
                    let _ = writeln!(s, "    float acc_{vid} = {init};");
                    s.push_str("    for (uint col = tid; col < WIDTH; col += TG) {\n");
                    emit_param_loads(&mut s, ins, "        ");
                    for &(pv, pop) in &row_ops {
                        if !scalar_vars.contains(&pv) && !head_vars.iter().any(|(hv, _)| *hv == pv)
                        {
                            emit_op_slang(&mut s, region, &types, pv, pop, "        ");
                        }
                    }
                    let _ = writeln!(s, "        float val = v{input};");
                    let _ = writeln!(
                        s,
                        "        acc_{vid} = {};",
                        combine.replace("acc", &format!("acc_{vid}"))
                    );
                    s.push_str("    }\n");
                    let _ = writeln!(s, "    wg_red[tid] = acc_{vid};");
                    s.push_str("    GroupMemoryBarrierWithGroupSync();\n");
                    s.push_str("    for (uint stride = TG >> 1; stride > 0u; stride >>= 1) {\n");
                    s.push_str("        if (tid < stride) {\n");
                    let _ = writeln!(
                        s,
                        "            float acc = wg_red[tid]; float val = wg_red[tid + stride]; wg_red[tid] = {combine};"
                    );
                    s.push_str("        }\n");
                    s.push_str("        GroupMemoryBarrierWithGroupSync();\n");
                    s.push_str("    }\n");
                    let _ = writeln!(s, "    float v{vid} = wg_red[0];");
                    s.push_str("    GroupMemoryBarrierWithGroupSync();\n");
                    scalar_vars.push(vid);
                }
                Op::ReduceHeads(red, input, head_size) => {
                    let heads = region.width / head_size;
                    let (init, combine) = match red {
                        Reduce::Sum => ("0.0", "acc + val"),
                        Reduce::Max => ("-3.402823466e+38", "max(acc, val)"),
                        Reduce::Min => ("3.402823466e+38", "min(acc, val)"),
                    };
                    let _ = writeln!(s, "    for (uint h = tid; h < {heads}u; h += TG) {{");
                    let _ = writeln!(s, "        float acc = {init};");
                    let _ = writeln!(s, "        for (uint j = 0u; j < {head_size}u; ++j) {{");
                    let _ = writeln!(s, "            uint col = h * {head_size}u + j;");
                    emit_param_loads(&mut s, ins, "            ");
                    for &(pv, pop) in &row_ops {
                        if !scalar_vars.contains(&pv) && !head_vars.iter().any(|(hv, _)| *hv == pv)
                        {
                            emit_op_slang(&mut s, region, &types, pv, pop, "            ");
                        }
                    }
                    let _ = writeln!(s, "            float val = v{input};");
                    let _ = writeln!(s, "            acc = {combine};");
                    s.push_str("        }\n");
                    let _ = writeln!(s, "        head_{vid}[h] = acc;");
                    s.push_str("    }\n");
                    s.push_str("    GroupMemoryBarrierWithGroupSync();\n");
                }
                Op::Peer(src, _) | Op::CodebookLut { table: src, .. } => {
                    s.push_str("    for (uint col = tid; col < WIDTH; col += TG) {\n");
                    emit_param_loads(&mut s, ins, "        ");
                    for &(pv, pop) in &row_ops {
                        if !scalar_vars.contains(&pv) && !head_vars.iter().any(|(hv, _)| *hv == pv)
                        {
                            emit_op_slang(&mut s, region, &types, pv, pop, "        ");
                        }
                    }
                    let _ = writeln!(s, "        peer_row[col] = v{src};");
                    s.push_str("    }\n");
                    s.push_str("    GroupMemoryBarrierWithGroupSync();\n");
                    row_ops.push((vid, op));
                }
                _ => {
                    if types[vid as usize].0 == Shape::Scalar
                        && op.args().iter().all(|a| {
                            scalar_vars.contains(a)
                                || matches!(region.params.get(*a as usize), Some(Shape::Scalar))
                        })
                    {
                        emit_op_slang(&mut s, region, &types, vid, op, "    ");
                        scalar_vars.push(vid);
                    } else {
                        row_ops.push((vid, op));
                    }
                }
            }
        }
    } else {
        for (at, op) in region.ops.iter().enumerate() {
            row_ops.push((n_params + at as u32, op));
        }
    }

    // Final write-out loop: if any output is packed Bf16, iterate pairs `(2*p, 2*p+1)`
    // so each thread owns a disjoint 32-bit word (zero data races in WGSL/SPIR-V).
    if has_bf16_out {
        s.push_str("    for (uint pair = tid; pair < (WIDTH >> 1); pair += TG) {\n");
        for (k, &Out::Rows(_)) in outs.iter().enumerate() {
            let _ = writeln!(s, "        float res_{k}_lo = 0.0; float res_{k}_hi = 0.0;");
        }
        s.push_str("        for (uint lane = 0u; lane < 2u; ++lane) {\n");
        s.push_str("            uint col = (pair << 1) + lane;\n");
        emit_param_loads(&mut s, ins, "            ");
        for &(hv, head_size) in &head_vars {
            let _ = writeln!(
                s,
                "            float v{hv} = head_{hv}[col / {head_size}u];"
            );
        }
        for &(pv, pop) in &row_ops {
            if !scalar_vars.contains(&pv) && !head_vars.iter().any(|(hv, _)| *hv == pv) {
                emit_op_slang(&mut s, region, &types, pv, pop, "            ");
            }
        }
        for (k, &res_id) in region.results.iter().enumerate() {
            let _ = writeln!(
                s,
                "            if (lane == 0u) res_{k}_lo = v{res_id}; else res_{k}_hi = v{res_id};"
            );
        }
        s.push_str("        }\n");
        for (k, &Out::Rows(dt)) in outs.iter().enumerate() {
            match dt {
                Dtype::Bf16 => {
                    let _ = writeln!(
                        s,
                        "        out{k}[(row_base >> 1) + pair] = pack_bf16(res_{k}_lo, res_{k}_hi);"
                    );
                }
                Dtype::F32 => {
                    let _ = writeln!(
                        s,
                        "        out{k}[row_base + (pair << 1)] = res_{k}_lo;\n\
                         \x20       out{k}[row_base + (pair << 1) + 1u] = res_{k}_hi;"
                    );
                }
                _ => unreachable!("validated by slang_buf_ty"),
            }
        }
        s.push_str("    }\n");
    } else {
        s.push_str("    for (uint col = tid; col < WIDTH; col += TG) {\n");
        emit_param_loads(&mut s, ins, "        ");
        for &(hv, head_size) in &head_vars {
            let _ = writeln!(s, "        float v{hv} = head_{hv}[col / {head_size}u];");
        }
        for &(pv, pop) in &row_ops {
            if !scalar_vars.contains(&pv) && !head_vars.iter().any(|(hv, _)| *hv == pv) {
                emit_op_slang(&mut s, region, &types, pv, pop, "        ");
            }
        }
        for (k, &res_id) in region.results.iter().enumerate() {
            let _ = writeln!(s, "        out{k}[row_base + col] = v{res_id};");
        }
        s.push_str("    }\n");
    }
    s.push_str("}\n");

    Ok(SlangKernel {
        entry,
        source: s,
        workgroup_size: TG_SIZE,
        width: region.width,
        stem,
        specs,
    })
}

fn emit_param_loads(s: &mut String, ins: &[In], indent: &str) {
    for (k, &form) in ins.iter().enumerate() {
        let load = match form {
            In::Rows(Dtype::Bf16) => format!("bf16_at(in{k}, row_base + col)"),
            In::Rows(Dtype::F32) => format!("in{k}[row_base + col]"),
            In::Shared(Dtype::Bf16) => format!("bf16_at(in{k}, col)"),
            In::Shared(Dtype::F32) => format!("in{k}[col]"),
            In::One(Dtype::Bf16) => format!("bf16_at(in{k}, params.row_offset + row_idx)"),
            In::One(Dtype::F32) => format!("in{k}[params.row_offset + row_idx]"),
            _ => unreachable!("validated"),
        };
        let _ = writeln!(s, "{indent}float v{k} = {load};");
    }
}

fn emit_op_slang(
    s: &mut String,
    region: &Region,
    types: &[(Shape, Elem)],
    vid: ValueId,
    op: &Op,
    indent: &str,
) {
    let elem = types[vid as usize].1;
    let ty = slang_elem(elem);
    let expr = match *op {
        Op::Const(Literal::F32(x)) => format_f32(x),
        Op::Const(Literal::Bool(b)) => if b { "true" } else { "false" }.to_string(),
        Op::Const(Literal::U32(u)) => format!("{u}u"),
        Op::Spec(slot, _) => format!("spec_{slot}"),
        Op::Column => "col".to_string(),
        Op::Broadcast(a) => format!("v{a}"),
        Op::Unary(u, a) => match u {
            Unary::Exp => format!("exp(v{a})"),
            Unary::Log => format!("log(v{a})"),
            Unary::Recip => format!("(1.0 / v{a})"),
            Unary::Sin => format!("sin(v{a})"),
            Unary::Cos => format!("cos(v{a})"),
            Unary::Sqrt => format!("sqrt(v{a})"),
            Unary::Rsqrt => format!("rsqrt(v{a})"),
            Unary::Tanh => format!("tanh(v{a})"),
            Unary::Erf => format!("pie_erf(v{a})"),
            Unary::Floor => format!("floor(v{a})"),
            Unary::Neg => format!("(-v{a})"),
            Unary::Abs => format!("abs(v{a})"),
            Unary::Sign => format!("((v{a} > 0.0) ? 1.0 : ((v{a} < 0.0) ? -1.0 : 0.0))"),
            Unary::Not => format!("(!v{a})"),
            Unary::Atan => format!("pie_atan(v{a})"),
        },
        Op::Binary(b, a, c) => match b {
            Binary::Add => format!("(v{a} + v{c})"),
            Binary::Sub => format!("(v{a} - v{c})"),
            Binary::Mul => format!("(v{a} * v{c})"),
            Binary::Div => format!("(v{a} / v{c})"),
            Binary::Max => format!("max(v{a}, v{c})"),
            Binary::Min => format!("min(v{a}, v{c})"),
            Binary::Rem => {
                if elem == Elem::F32 {
                    format!("fmod(v{a}, v{c})")
                } else {
                    format!("(v{a} % v{c})")
                }
            }
            Binary::Pow => format!("pow(v{a}, v{c})"),
            Binary::Gt => format!("(v{a} > v{c})"),
            Binary::Ge => format!("(v{a} >= v{c})"),
            Binary::Eq => format!("(v{a} == v{c})"),
            Binary::Ne => format!("(v{a} != v{c})"),
            Binary::Lt => format!("(v{a} < v{c})"),
            Binary::Le => format!("(v{a} <= v{c})"),
            Binary::And => format!("(v{a} && v{c})"),
            Binary::Or => format!("(v{a} || v{c})"),
        },
        Op::Select(cond, a, b) => format!("(v{cond} ? v{a} : v{b})"),
        Op::Fma(a, b, c) => format!("(v{a} * v{b} + v{c})"),
        Op::Cast(a, to) => match to {
            Elem::F32 => format!("float(v{a})"),
            Elem::U32 => format!("uint(v{a})"),
            Elem::Bool => format!("(v{a} != 0)"),
        },
        Op::Peer(_, at) | Op::CodebookLut { index: at, .. } => format!("peer_row[v{at}]"),
        Op::BitUnpack {
            word,
            lane,
            bits,
            signed,
        } => {
            let mask = (1u32 << bits) - 1;
            if signed {
                let sh = 32 - u32::from(bits);
                format!(
                    "float(int(((v{word} >> ((v{lane} * {bits}u) & 31u)) & {mask}u) << {sh}u) >> {sh}u)"
                )
            } else {
                format!("float(((v{word} >> ((v{lane} * {bits}u) & 31u)) & {mask}u))")
            }
        }
        Op::MinifloatCast { value, fmt, to_f32 } => match (fmt, to_f32) {
            (poem_loop::MinifloatFmt::E8m0, true) => {
                format!(
                    "(((v{value} & 0xFFu) == 0u) ? asfloat(0x00400000u) : asfloat((v{value} & 0xFFu) << 23u))"
                )
            }
            (poem_loop::MinifloatFmt::E8m0, false) => {
                format!("((asuint(v{value}) >> 23u) & 0xFFu)")
            }
            (poem_loop::MinifloatFmt::E2m1, true) => {
                format!(
                    "((((v{value} & 8u) != 0u) ? -1.0f : 1.0f) * (((v{value} & 7u) == 0u) ? 0.0f : (((v{value} & 7u) == 1u) ? 0.5f : (((v{value} & 7u) == 2u) ? 1.0f : (((v{value} & 7u) == 3u) ? 1.5f : (((v{value} & 7u) == 4u) ? 2.0f : (((v{value} & 7u) == 5u) ? 3.0f : (((v{value} & 7u) == 6u) ? 4.0f : 6.0f))))))))"
                )
            }
            (poem_loop::MinifloatFmt::E4m3, true) => {
                format!(
                    "((((v{value} & 0x80u) != 0u) ? -1.0f : 1.0f) * ((((v{value} >> 3u) & 0xFu) == 0u) ? (float(v{value} & 7u) * 0.001953125f) : ((1.0f + float(v{value} & 7u) * 0.125f) * asfloat((((v{value} >> 3u) & 0xFu) + 120u) << 23u))))"
                )
            }
            (poem_loop::MinifloatFmt::E5m2, true) => {
                format!(
                    "((((v{value} & 0x80u) != 0u) ? -1.0f : 1.0f) * ((((v{value} >> 2u) & 0x1Fu) == 0u) ? (float(v{value} & 3u) * 0.000015258789f) : ((1.0f + float(v{value} & 3u) * 0.25f) * asfloat((((v{value} >> 2u) & 0x1Fu) + 112u) << 23u))))"
                )
            }
            (_, false) => format!("asuint(v{value})"),
        },
        Op::Reduce(..) | Op::ReduceHeads(..) => unreachable!("handled in multi-pass emitter"),
    };
    let expr = if !region.results.contains(&vid) && region.rounding(vid) == Some(Dtype::Bf16) {
        format!("bf16_to_f32(f32_to_bf16({expr}))")
    } else {
        expr
    };
    let _ = writeln!(s, "{indent}{ty} v{vid} = {expr};");
}

#[cfg(all(test, not(target_arch = "wasm32")))]
pub(crate) fn slangc_path() -> Option<std::path::PathBuf> {
    std::env::var_os("PIE_SLANGC").map(std::path::PathBuf::from)
}
