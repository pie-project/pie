use half::bf16;

/// The scale and bias of a group's codes, each at the bf16 it is stored as: a
/// code is chosen against the values it is read back with.
pub fn mlx_affine_group_params_bits(values: &[f64], bits: u32) -> (f32, f32) {
    #[allow(clippy::cast_precision_loss)]
    let n_bins = ((1u32 << bits) - 1) as f32;
    const EPS: f32 = 1e-7;
    let mut w_min = f32::INFINITY;
    let mut w_max = 0.0f32;
    for &value in values {
        let value = value as f32;
        w_min = w_min.min(value);
        w_max = w_max.max(value);
    }
    let mask = w_min.abs() > w_max.abs();
    let mut scale = ((w_max - w_min) / n_bins).max(EPS);
    if !mask {
        scale = -scale;
    }
    let edge = if mask { w_min } else { w_max };
    let q0 = (edge / scale).round();
    let mut bias = 0.0f32;
    if q0 != 0.0 {
        scale = edge / q0;
        bias = edge;
    }
    (
        bf16::from_f32(scale).to_f32(),
        bf16::from_f32(bias).to_f32(),
    )
}
