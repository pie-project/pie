#[cfg(any(test, feature = "test-support"))]
pub use super::compat::ssm::gdn_gates;
use super::*;

pub fn causal_conv1d(
    x: &Value,
    weight: &Weight,
    bias: Option<&Weight>,
    state: ValueId,
    conv_width: u32,
) -> Value {
    causal_conv1d_epilogue(x, weight, bias, state, conv_width, 1, ConvOut::Silu)
}

pub fn causal_conv1d_dilated(
    x: &Value,
    weight: &Weight,
    bias: Option<&Weight>,
    state: ValueId,
    conv_width: u32,
    dilation: u32,
) -> Value {
    causal_conv1d_epilogue(x, weight, bias, state, conv_width, dilation, ConvOut::Silu)
}

pub(crate) fn causal_conv1d_epilogue(
    x: &Value,
    weight: &Weight,
    bias: Option<&Weight>,
    state: ValueId,
    conv_width: u32,
    dilation: u32,
    epilogue: ConvOut,
) -> Value {
    let r = x.rec();
    let y = r.fresh(x.ty().clone());
    r.push(
        Ssm::CausalConv1d {
            x: x.id(),
            weight: r.weight(weight),
            bias: bias.map(|b| r.weight(b)),
            state,
            coeff: None,
            conv_width,
            dilation,
            epilogue,
            y: y.id(),
        },
        &[x],
    );
    y
}

pub fn short_conv(
    x: &Value,
    weight: &Weight,
    state: ValueId,
    conv_width: u32,
    coeff: Option<&Value>,
) -> Value {
    if let Some(coeff) = coeff {
        let taps = u64::from(conv_width);
        assert!(
            (coeff.dtype() == Dtype::F32 || coeff.dtype() == x.dtype())
                && coeff.width().is_multiple_of(taps)
                && x.width().is_multiple_of(coeff.width() / taps),
            "a short conv's own taps are f32 or its rows' dtype, a run of {conv_width} for each \
             of an equal split of its {} channels (got {} wide)",
            x.width(),
            coeff.width()
        );
    }
    let r = x.rec();
    let y = r.fresh(x.ty().clone());
    let mut ins = vec![x];
    ins.extend(coeff);
    r.push(
        Ssm::CausalConv1d {
            x: x.id(),
            weight: r.weight(weight),
            bias: None,
            state,
            coeff: coeff.map(Value::id),
            conv_width,
            dilation: 1,
            epilogue: ConvOut::Residual,
            y: y.id(),
        },
        &ins,
    );
    y
}

pub fn dyn_conv(
    x: &Value,
    coeff: &Value,
    base: &Weight,
    side: u32,
    taps: u32,
    group: u32,
) -> Value {
    let r = x.rec();
    let y = r.fresh(x.ty().clone());
    r.push(
        Ssm::DynConv {
            x: x.id(),
            coeff: coeff.id(),
            base: r.weight(base),
            side,
            taps,
            group,
            y: y.id(),
        },
        &[x, coeff],
    );
    y
}

#[allow(clippy::too_many_arguments)]
pub fn gated_delta(
    qkv: &Value,
    z: &Value,
    gates: &Value,
    state: ValueId,
    k_heads: u32,
    v_heads: u32,
    k_dim: u32,
    v_dim: u32,
) -> Value {
    gated_delta_product(qkv, z, gates, state, k_heads, v_heads, k_dim, v_dim, 1)
}

/// [`gated_delta`] of `householder` updates a row (Gated DeltaProduct).
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_product(
    qkv: &Value,
    z: &Value,
    gates: &Value,
    state: ValueId,
    k_heads: u32,
    v_heads: u32,
    k_dim: u32,
    v_dim: u32,
    householder: u32,
) -> Value {
    let r = qkv.rec();
    let width = u64::from(v_heads) * u64::from(v_dim);
    let y = r.fresh(tensor(qkv.rows(), width, Dtype::F32));
    r.push(
        Ssm::GatedDelta {
            qkv: qkv.id(),
            z: z.id(),
            gates: gates.id(),
            state,
            k_heads,
            v_heads,
            k_dim,
            v_dim,
            householder,
            y: y.id(),
        },
        &[qkv, z, gates],
    );
    y
}

#[allow(clippy::too_many_arguments)]
pub fn kda(
    mixed: &Value,
    f: &Value,
    b: &Value,
    dt_bias: &Weight,
    a_log: &Weight,
    state: ValueId,
    heads: u32,
    head_dim: u32,
    norm_eps: f32,
    gate_floor: f32,
) -> Value {
    let r = mixed.rec();
    let width = u64::from(heads) * u64::from(head_dim);
    let y = r.fresh(tensor(mixed.rows(), width, Dtype::F32));
    r.push(
        Ssm::Kda {
            mixed: mixed.id(),
            f: f.id(),
            b: b.id(),
            dt_bias: r.weight(dt_bias),
            a_log: r.weight(a_log),
            state,
            heads,
            head_dim,
            norm_eps,
            gate_floor,
            y: y.id(),
        },
        &[mixed, f, b],
    );
    y
}

/// Mamba-2's scan over the convolved `xbc` rows, gated by `silu(z)` and
/// RMS-normed a group; bf16 rows `z` wide.
#[allow(clippy::too_many_arguments)]
pub fn mamba2(
    xbc: &Value,
    dt: &Value,
    z: &Value,
    a_log: &Weight,
    dt_bias: &Weight,
    d: &Weight,
    norm: &Weight,
    eps: f32,
    state: ValueId,
    heads: u32,
    groups: u32,
    state_dim: u32,
) -> Value {
    let r = xbc.rec();
    let y = r.fresh(tensor(xbc.rows(), z.width(), Dtype::Bf16));
    r.push(
        Ssm::Mamba2 {
            xbc: xbc.id(),
            dt: dt.id(),
            z: z.id(),
            a_log: r.weight(a_log),
            dt_bias: r.weight(dt_bias),
            d: r.weight(d),
            norm: r.weight(norm),
            eps,
            state,
            heads,
            groups,
            state_dim,
            y: y.id(),
        },
        &[xbc, dt, z],
    );
    y
}
