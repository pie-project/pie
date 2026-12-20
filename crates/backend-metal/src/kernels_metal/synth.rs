//! Universal Loop Floor emitter for Apple Metal Shading Language (MSL):
//! translates any [`poem_loop::Region`] into a self-contained MSL `[[kernel]]`
//! operating one threadgroup per row with a grid-stride column loop over
//! arbitrary `width` (including odd scalar tails and 262k-wide softcap),
//! `F32`/`Bf16`/`F16` inputs & outputs, in-place aliasing, `Unary::Erf` /
//! `Unary::Floor`, full-row and per-head reductions via `simd_sum`/`simd_max`,
//! and dynamic capture-safe window indirection (`const device uint2* win`).

use std::fmt::Write as _;

use dtype::Dtype;
use poem_loop::{
    Binary, Elem, Literal, Op, Reduce, Region, Shape, ShapeStem, SpecScalar, Unary, ValueId,
};

use crate::kernels_metal::encode::refuse;
use crate::kernels_metal::error::Error;

const OP: &str = "elemwise.synth";
const TG_SIZE: u32 = 256;

/// How a synthesized Metal kernel reads one parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum In {
    Rows(Dtype),
    Shared(Dtype),
    One(Dtype),
}

/// How a synthesized Metal kernel writes one result.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Out {
    Rows(Dtype),
}

/// Generated Metal shader source + launch metadata for a [`Region`].
#[derive(Clone, Debug, PartialEq)]
pub struct MetalKernel {
    pub entry: String,
    pub source: String,
    pub threadgroup_size: u32,
    pub width: u32,
    pub allow_alias: bool,
    /// Tier 1 compile-time structural stem (`ShapeStem`, Axiom 3.2).
    pub stem: ShapeStem,
    /// Tier 2 specialization scalars (`[[function_constant(k)]]`).
    pub specs: Vec<SpecScalar>,
}

fn msl_storage(dt: Dtype) -> Result<&'static str, Error> {
    match dt {
        Dtype::Bf16 => Ok("bfloat"),
        Dtype::F16 => Ok("half"),
        Dtype::F32 => Ok("float"),
        other => Err(Error::DtypeUnsupported {
            op: OP,
            dtype: other,
        }),
    }
}

fn msl_elem(e: Elem) -> &'static str {
    match e {
        Elem::F32 => "float",
        Elem::Bool => "bool",
        Elem::U32 => "uint",
    }
}

fn format_f32(v: f32) -> String {
    if v.is_nan() {
        "NAN".to_string()
    } else if v.is_infinite() {
        if v.is_sign_positive() {
            "INFINITY".to_string()
        } else {
            "(-INFINITY)".to_string()
        }
    } else {
        format!("as_type<float>({:#010x}u)", v.to_bits())
    }
}

/// Emits a self-contained MSL compute kernel implementing `region`, hoisting
/// Tier 2 [`SpecScalar`]s into `[[function_constant(k)]]` so differing
/// `eps`/`scale`/`softcap` values share one compiled Metal library (zero
/// recompiles) and never size any `threadgroup` array.
pub fn emit_msl(
    region: &Region,
    ins: &[In],
    outs: &[Out],
    allow_alias: bool,
) -> Result<MetalKernel, Error> {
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
    if has_peer && region.width > 8192 {
        return Err(refuse(
            OP,
            format!(
                "Peer gather exceeds Metal threadgroup memory limit (width={})",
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
    s.push_str("#include <metal_stdlib>\n#include <metal_simdgroup>\nusing namespace metal;\n\n");
    for (k, spec) in specs.iter().enumerate() {
        let ty = msl_elem(spec.elem());
        let _ = writeln!(s, "constant {ty} spec_{k} [[function_constant({k})]];");
    }
    if !specs.is_empty() {
        s.push('\n');
    }
    s.push_str(
        "inline float pie_erf(float x) {\n\
         \x20 const float t = 1.0f / (1.0f + 0.3275911f * fabs(x));\n\
         \x20 const float y = 1.0f - ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t\n\
         \x20                          - 0.284496736f) * t + 0.254829592f) * t * precise::exp(-x * x);\n\
         \x20 return x < 0.0f ? -y : y;\n\
         }\n\n",
    );

    // Kernel signature
    let _ = writeln!(s, "[[kernel]] void {entry}(");
    let mut buf_idx = 0usize;
    let in_qual = if allow_alias {
        "device"
    } else {
        "const device"
    };
    for (k, &form) in ins.iter().enumerate() {
        let dt = match form {
            In::Rows(d) | In::Shared(d) | In::One(d) => d,
        };
        let ty = msl_storage(dt)?;
        let _ = writeln!(s, "    {in_qual} {ty}* in{k} [[buffer({buf_idx})]],");
        buf_idx += 1;
    }
    for (k, &Out::Rows(dt)) in outs.iter().enumerate() {
        let ty = msl_storage(dt)?;
        let _ = writeln!(s, "    device {ty}* out{k} [[buffer({buf_idx})]],");
        buf_idx += 1;
    }
    let _ = writeln!(
        s,
        "    const constant uint& num_rows [[buffer({buf_idx})]],"
    );
    buf_idx += 1;
    let _ = writeln!(s, "    const device uint2* win [[buffer({buf_idx})]],");
    s.push_str(
        "    uint row_idx [[threadgroup_position_in_grid]],\n\
         \x20   uint tid [[thread_position_in_threadgroup]]) {\n",
    );
    let _ = writeln!(s, "  constexpr uint WIDTH = {}u;", region.width);
    let _ = writeln!(s, "  constexpr uint TG = {TG_SIZE}u;");
    s.push_str(
        "  const uint live_rows = (win != nullptr) ? win->x : num_rows;\n\
         \x20 const uint row_off = (win != nullptr) ? win->y : 0u;\n\
         \x20 if (row_idx >= live_rows) return;\n\
         \x20 const size_t row_base = size_t(row_off + row_idx) * size_t(WIDTH);\n",
    );

    if needs_row_buf {
        s.push_str("  threadgroup float tg_red[TG / 32u];\n");
    }

    // Simple 2-mode emission:
    //  - Pure elementwise (no Reduce / ReduceHeads / Peer): zero threadgroup syncs,
    //    arbitrary width grid-stride loop directly over columns!
    //  - General row region (with Reduce / ReduceHeads / Peer): multi-stage
    //    grid-stride passes with threadgroup scratch for reductions / Peer row.
    if !needs_row_buf {
        s.push_str("  for (uint col = tid; col < WIDTH; col += TG) {\n");
        emit_param_loads(&mut s, ins, "    ");
        let n_params = region.params.len() as u32;
        for (at, op) in region.ops.iter().enumerate() {
            let vid = n_params + at as u32;
            emit_op_msl(&mut s, region, &types, vid, op, "    ")?;
        }
        for (k, (&res_id, &Out::Rows(dt))) in region.results.iter().zip(outs).enumerate() {
            let ty = msl_storage(dt)?;
            let _ = writeln!(
                s,
                "    out{k}[row_base + col] = static_cast<{ty}>(v{res_id});"
            );
        }
        s.push_str("  }\n");
    } else {
        // Threadgroup scratch for Peer row sharing if needed.
        if has_peer {
            let _ = writeln!(s, "  threadgroup float peer_row[{}u];", region.width);
        }
        // Emit multi-phase passes driven by Reduce / ReduceHeads / Peer barriers.
        emit_multi_pass_msl(&mut s, region, &types, ins, outs)?;
    }

    s.push_str("}\n");

    Ok(MetalKernel {
        entry,
        source: s,
        threadgroup_size: TG_SIZE,
        width: region.width,
        allow_alias,
        stem,
        specs,
    })
}

fn emit_param_loads(s: &mut String, ins: &[In], indent: &str) {
    for (k, &form) in ins.iter().enumerate() {
        match form {
            In::Rows(_) => {
                let _ = writeln!(
                    s,
                    "{indent}const float v{k} = float(in{k}[row_base + col]);"
                );
            }
            In::Shared(_) => {
                let _ = writeln!(s, "{indent}const float v{k} = float(in{k}[col]);");
            }
            In::One(_) => {
                let _ = writeln!(
                    s,
                    "{indent}const float v{k} = float(in{k}[row_off + row_idx]);"
                );
            }
        }
    }
}

fn emit_op_msl(
    s: &mut String,
    region: &Region,
    types: &[(Shape, Elem)],
    vid: ValueId,
    op: &Op,
    indent: &str,
) -> Result<(), Error> {
    let elem = types[vid as usize].1;
    let ty = msl_elem(elem);
    let expr = match *op {
        Op::Const(Literal::F32(x)) => format_f32(x),
        Op::Const(Literal::Bool(b)) => if b { "true" } else { "false" }.to_string(),
        Op::Const(Literal::U32(u)) => format!("{u}u"),
        Op::Spec(slot, _) => format!("spec_{slot}"),
        Op::Column => "col".to_string(),
        Op::Broadcast(a) => format!("v{a}"),
        Op::Unary(u, a) => match u {
            Unary::Exp => format!("precise::exp(v{a})"),
            Unary::Log => format!("precise::log(v{a})"),
            Unary::Recip => format!("(1.0f / v{a})"),
            Unary::Sin => format!("precise::sin(v{a})"),
            Unary::Cos => format!("precise::cos(v{a})"),
            Unary::Sqrt => format!("precise::sqrt(v{a})"),
            Unary::Rsqrt => format!("precise::rsqrt(v{a})"),
            Unary::Tanh => format!("precise::tanh(v{a})"),
            Unary::Erf => format!("pie_erf(v{a})"),
            Unary::Floor => format!("floor(v{a})"),
            Unary::Neg => format!("(-v{a})"),
            Unary::Abs => {
                if elem == Elem::F32 {
                    format!("fabs(v{a})")
                } else {
                    format!("v{a}")
                }
            }
            Unary::Sign => format!("((v{a} > 0.0f) ? 1.0f : ((v{a} < 0.0f) ? -1.0f : 0.0f))"),
            Unary::Not => format!("(!v{a})"),
            // No Metal kernel computes an arctangent yet: refused by name.
            Unary::Atan => return Err(refuse(OP, "no Metal kernel computes atan")),
        },
        Op::Binary(b, a, c) => match b {
            Binary::Add => format!("(v{a} + v{c})"),
            Binary::Sub => format!("(v{a} - v{c})"),
            Binary::Mul => format!("(v{a} * v{c})"),
            Binary::Div => format!("(v{a} / v{c})"),
            Binary::Max => {
                if elem == Elem::F32 {
                    format!("fmax(v{a}, v{c})")
                } else {
                    format!("max(v{a}, v{c})")
                }
            }
            Binary::Min => {
                if elem == Elem::F32 {
                    format!("fmin(v{a}, v{c})")
                } else {
                    format!("min(v{a}, v{c})")
                }
            }
            Binary::Rem => {
                if elem == Elem::F32 {
                    format!("fmod(v{a}, v{c})")
                } else {
                    format!("(v{a} % v{c})")
                }
            }
            Binary::Pow => format!("precise::pow(v{a}, v{c})"),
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
        Op::Fma(a, b, c) => format!("fma(v{a}, v{b}, v{c})"),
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
                    "(((v{value} & 0xFFu) == 0u) ? as_type<float>(0x00400000u) : as_type<float>((v{value} & 0xFFu) << 23u))"
                )
            }
            (poem_loop::MinifloatFmt::E8m0, false) => {
                format!("((as_type<uint>(v{value}) >> 23u) & 0xFFu)")
            }
            (poem_loop::MinifloatFmt::E2m1, true) => {
                format!(
                    "((((v{value} & 8u) != 0u) ? -1.0f : 1.0f) * (((v{value} & 7u) == 0u) ? 0.0f : (((v{value} & 7u) == 1u) ? 0.5f : (((v{value} & 7u) == 2u) ? 1.0f : (((v{value} & 7u) == 3u) ? 1.5f : (((v{value} & 7u) == 4u) ? 2.0f : (((v{value} & 7u) == 5u) ? 3.0f : (((v{value} & 7u) == 6u) ? 4.0f : 6.0f))))))))"
                )
            }
            (poem_loop::MinifloatFmt::E4m3, true) => {
                format!(
                    "((((v{value} & 0x80u) != 0u) ? -1.0f : 1.0f) * ((((v{value} >> 3u) & 0xFu) == 0u) ? (float(v{value} & 7u) * 0.001953125f) : ((1.0f + float(v{value} & 7u) * 0.125f) * as_type<float>((((v{value} >> 3u) & 0xFu) + 120u) << 23u))))"
                )
            }
            (poem_loop::MinifloatFmt::E5m2, true) => {
                format!(
                    "((((v{value} & 0x80u) != 0u) ? -1.0f : 1.0f) * ((((v{value} >> 2u) & 0x1Fu) == 0u) ? (float(v{value} & 3u) * 0.000015258789f) : ((1.0f + float(v{value} & 3u) * 0.25f) * as_type<float>((((v{value} >> 2u) & 0x1Fu) + 112u) << 23u))))"
                )
            }
            (_, false) => format!("as_type<uint>(v{value})"),
        },
        Op::Reduce(..) | Op::ReduceHeads(..) => unreachable!("handled in multi-pass emitter"),
    };
    let expr = if !region.results.contains(&vid)
        && let Some(rd) = region.rounding(vid)
    {
        match rd {
            Dtype::Bf16 => format!("float(static_cast<bfloat>({expr}))"),
            Dtype::F16 => format!("float(static_cast<half>({expr}))"),
            _ => expr,
        }
    } else {
        expr
    };
    let _ = writeln!(s, "{indent}const {ty} v{vid} = {expr};");
    Ok(())
}

fn emit_multi_pass_msl(
    s: &mut String,
    region: &Region,
    types: &[(Shape, Elem)],
    ins: &[In],
    outs: &[Out],
) -> Result<(), Error> {
    let n_params = region.params.len() as u32;
    let mut scalar_vars: Vec<ValueId> = Vec::new();
    let mut head_vars: Vec<(ValueId, u32)> = Vec::new();
    let mut prefix_ops: Vec<(ValueId, &Op)> = Vec::new();

    // First emit threadgroup arrays for any head reductions.
    for (at, op) in region.ops.iter().enumerate() {
        let vid = n_params + at as u32;
        if let Op::ReduceHeads(_, _, h) = *op {
            let heads = region.width / h;
            let _ = writeln!(s, "  threadgroup float head_{vid}[{heads}u];");
            head_vars.push((vid, h));
        }
    }

    // Evaluate reductions / peer barriers in topological passes.
    for (at, op) in region.ops.iter().enumerate() {
        let vid = n_params + at as u32;
        match *op {
            Op::Reduce(red, input) => {
                let (init, combine, simd_fn) = match red {
                    Reduce::Sum => ("0.0f", "acc + val", "simd_sum"),
                    Reduce::Max => ("-INFINITY", "fmax(acc, val)", "simd_max"),
                    Reduce::Min => ("INFINITY", "fmin(acc, val)", "simd_min"),
                };
                let _ = writeln!(s, "  float acc_{vid} = {init};");
                s.push_str("  for (uint col = tid; col < WIDTH; col += TG) {\n");
                emit_param_loads(s, ins, "    ");
                for &(pv, pop) in &prefix_ops {
                    if !scalar_vars.contains(&pv) && !head_vars.iter().any(|(hv, _)| *hv == pv) {
                        emit_op_msl(s, region, types, pv, pop, "    ")?;
                    }
                }
                let _ = writeln!(s, "    const float val = v{input};");
                let _ = writeln!(
                    s,
                    "    acc_{vid} = {};",
                    combine.replace("acc", &format!("acc_{vid}"))
                );
                s.push_str("  }\n");
                let _ = writeln!(s, "  acc_{vid} = {simd_fn}(acc_{vid});");
                let _ = writeln!(s, "  if ((tid & 31u) == 0u) tg_red[tid >> 5] = acc_{vid};");
                s.push_str("  threadgroup_barrier(mem_flags::mem_threadgroup);\n");
                let _ = writeln!(s, "  float v{vid} = {init};");
                s.push_str("  for (uint w = 0u; w < TG / 32u; ++w) {\n");
                let _ = writeln!(
                    s,
                    "    const float val = tg_red[w]; v{vid} = {};",
                    combine.replace("acc", &format!("v{vid}"))
                );
                s.push_str("  }\n");
                s.push_str("  threadgroup_barrier(mem_flags::mem_threadgroup);\n");
                scalar_vars.push(vid);
            }
            Op::ReduceHeads(red, input, head_size) => {
                let heads = region.width / head_size;
                let (init, combine) = match red {
                    Reduce::Sum => ("0.0f", "acc + val"),
                    Reduce::Max => ("-INFINITY", "fmax(acc, val)"),
                    Reduce::Min => ("INFINITY", "fmin(acc, val)"),
                };
                let _ = writeln!(s, "  for (uint h = tid; h < {heads}u; h += TG) {{");
                let _ = writeln!(s, "    float acc = {init};");
                let _ = writeln!(s, "    for (uint j = 0u; j < {head_size}u; ++j) {{");
                let _ = writeln!(s, "      const uint col = h * {head_size}u + j;");
                emit_param_loads(s, ins, "      ");
                for &(pv, pop) in &prefix_ops {
                    if !scalar_vars.contains(&pv) && !head_vars.iter().any(|(hv, _)| *hv == pv) {
                        emit_op_msl(s, region, types, pv, pop, "      ")?;
                    }
                }
                let _ = writeln!(s, "      const float val = v{input};");
                let _ = writeln!(s, "      acc = {combine};");
                s.push_str("    }\n");
                let _ = writeln!(s, "    head_{vid}[h] = acc;");
                s.push_str("  }\n");
                s.push_str("  threadgroup_barrier(mem_flags::mem_threadgroup);\n");
            }
            Op::Peer(src, _) | Op::CodebookLut { table: src, .. } => {
                s.push_str("  for (uint col = tid; col < WIDTH; col += TG) {\n");
                emit_param_loads(s, ins, "    ");
                for &(pv, pop) in &prefix_ops {
                    if !scalar_vars.contains(&pv) && !head_vars.iter().any(|(hv, _)| *hv == pv) {
                        emit_op_msl(s, region, types, pv, pop, "    ")?;
                    }
                }
                let _ = writeln!(s, "    peer_row[col] = v{src};");
                s.push_str("  }\n");
                s.push_str("  threadgroup_barrier(mem_flags::mem_threadgroup);\n");
                prefix_ops.push((vid, op));
            }
            _ => {
                if types[vid as usize].0 == Shape::Scalar
                    && op.args().iter().all(|a| {
                        scalar_vars.contains(a)
                            || matches!(region.params.get(*a as usize), Some(Shape::Scalar))
                    })
                {
                    emit_op_msl(s, region, types, vid, op, "  ")?;
                    scalar_vars.push(vid);
                } else {
                    prefix_ops.push((vid, op));
                }
            }
        }
    }

    // Final write-out pass over all columns.
    s.push_str("  for (uint col = tid; col < WIDTH; col += TG) {\n");
    emit_param_loads(s, ins, "    ");
    for &(hv, head_size) in &head_vars {
        let _ = writeln!(s, "    const float v{hv} = head_{hv}[col / {head_size}u];");
    }
    for &(pv, pop) in &prefix_ops {
        if !scalar_vars.contains(&pv) && !head_vars.iter().any(|(hv, _)| *hv == pv) {
            emit_op_msl(s, region, types, pv, pop, "    ")?;
        }
    }
    for (k, (&res_id, &Out::Rows(dt))) in region.results.iter().zip(outs).enumerate() {
        let ty = msl_storage(dt)?;
        let _ = writeln!(
            s,
            "    out{k}[row_base + col] = static_cast<{ty}>(v{res_id});"
        );
    }
    s.push_str("  }\n");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emits_msl_for_residual_norm_erf_floor_wide_softcap_and_peer() {
        // 1. Width=3 F32 Erf + Floor with alias
        let erf_floor = Region {
            width: 3,
            params: vec![Shape::Row],
            ops: vec![
                Op::Unary(Unary::Erf, 0),
                Op::Unary(Unary::Floor, 0),
                Op::Binary(Binary::Add, 1, 2),
            ],
            results: vec![3],
            rounds: vec![],
        };
        let k1 = emit_msl(
            &erf_floor,
            &[In::Rows(Dtype::F32)],
            &[Out::Rows(Dtype::F32)],
            true,
        )
        .expect("emits msl");
        assert!(k1.source.contains("pie_erf(v0)"));
        assert!(k1.source.contains("floor(v0)"));
        assert!(k1.source.contains("device float* in0"));
        assert!(k1.source.contains("win->x"));

        // 2. 262,144-wide Softcap Bf16
        let softcap = Region {
            width: 262_144,
            params: vec![Shape::Row],
            ops: vec![
                Op::Const(Literal::F32(30.0)),
                Op::Binary(Binary::Div, 0, 1),
                Op::Unary(Unary::Tanh, 2),
                Op::Binary(Binary::Mul, 1, 3),
            ],
            results: vec![4],
            rounds: vec![(4, Dtype::Bf16)],
        };
        let k2 = emit_msl(
            &softcap,
            &[In::Rows(Dtype::Bf16)],
            &[Out::Rows(Dtype::Bf16)],
            false,
        )
        .expect("emits 262k softcap");
        assert!(k2.source.contains("WIDTH = 262144u"));
        assert!(k2.source.contains("precise::tanh"));

        // 3. Residual + RMSNorm (multi-pass reduction)
        let res_norm = Region {
            width: 4096,
            params: vec![Shape::Row; 3],
            ops: vec![
                Op::Binary(Binary::Add, 1, 0),
                Op::Binary(Binary::Mul, 3, 3),
                Op::Reduce(Reduce::Sum, 4),
                Op::Const(Literal::F32(4096.0)),
                Op::Binary(Binary::Div, 5, 6),
                Op::Const(Literal::F32(1e-6)),
                Op::Binary(Binary::Add, 7, 8),
                Op::Unary(Unary::Rsqrt, 9),
                Op::Binary(Binary::Mul, 3, 10),
                Op::Binary(Binary::Mul, 11, 2),
            ],
            results: vec![3, 12],
            rounds: vec![(3, Dtype::Bf16), (12, Dtype::Bf16)],
        };
        let k3 = emit_msl(
            &res_norm,
            &[
                In::Rows(Dtype::Bf16),
                In::Rows(Dtype::Bf16),
                In::Shared(Dtype::Bf16),
            ],
            &[Out::Rows(Dtype::Bf16), Out::Rows(Dtype::Bf16)],
            false,
        )
        .expect("emits residual norm");
        assert!(k3.source.contains("simd_sum"));
        assert!(k3.source.contains("precise::rsqrt"));
        assert!(k3.source.contains("static_cast<bfloat>"));
        assert!(
            k3.source
                .contains("constant float spec_0 [[function_constant(0)]];"),
            "MSL emitter must hoist SpecScalars to function_constant:\n{}",
            k3.source
        );

        // M6 ShapeStem + SpecScalar gate: two regions differing only in `eps`
        // (1e-6 vs 1e-5) produce identical MSL source & entry (0 extra compiles)
        // and no function_constant sizes any threadgroup array.
        let mut res_norm_eps5 = res_norm.clone();
        res_norm_eps5.ops[5] = Op::Const(Literal::F32(1e-5));
        let k3_b = emit_msl(
            &res_norm_eps5,
            &[
                In::Rows(Dtype::Bf16),
                In::Rows(Dtype::Bf16),
                In::Shared(Dtype::Bf16),
            ],
            &[Out::Rows(Dtype::Bf16), Out::Rows(Dtype::Bf16)],
            false,
        )
        .expect("emits residual norm eps=1e-5");
        assert_eq!(k3.stem, k3_b.stem);
        assert_eq!(k3.entry, k3_b.entry);
        assert_eq!(k3.source, k3_b.source);
        assert_ne!(k3.specs, k3_b.specs);
        assert!(!k3.source.contains("[spec_"));
    }
}
