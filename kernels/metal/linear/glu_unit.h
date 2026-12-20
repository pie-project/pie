// The gated unit a fused `[gate | up]` product lands in place of its plane (`gemm_glu.metal`,
// `gemm_glu_mpp.metal`): each gate and up column's float sum rounded to bfloat as the plane held
// it, then the activation `glu_packed.metal` applies to the plane, in the same operations, so the
// unit lands bit for bit what the product and its `packed_*` launch land.
//
// `G` names the activation, as `gemm::Glu::form` numbers it:
//   0 `silu(gate) . up`                                    (`packed_swiglu`)
//   1 the same, gate and up clamped at `limit` (`p0`)      (`packed_swiglu_clamp`)
//   2 `gate . sigmoid(alpha . gate) . (up + 1)`, clamped   (`packed_swiglu_clamp_alpha`;
//     `limit` `p0`, `alpha` `p1`)
//   3 `gelu_tanh(gate) . up`                               (`packed_geglu_tanh`)
//   4 `situ_beta(gate) . up`, up capped where `p2 > 0`     (`packed_situ`; `beta` `p1`,
//     `up_cap` `p2`)

#include <metal_stdlib>

template <int G>
inline float glu_unit(float gate_sum, float up_sum, float p0, float p1, float p2) {
  float g = float(bfloat(gate_sum));
  float u = float(bfloat(up_sum));
  if (G == 0) {
    return (g / (1.0f + metal::exp(-g))) * u;
  } else if (G == 1) {
    g = metal::min(g, p0);
    u = metal::clamp(u, -p0, p0);
    return (g / (1.0f + metal::exp(-g))) * u;
  } else if (G == 2) {
    g = metal::min(g, p0);
    u = metal::clamp(u, -p0, p0);
    const float sig = 1.0f / (1.0f + metal::fast::exp(-p1 * g));
    return (g * sig) * (u + 1.0f);
  } else if (G == 3) {
    constexpr float k = 0.7978845608028654f;
    const float inner = k * (g + 0.044715f * g * g * g);
    const float gelu = 0.5f * g * (1.0f + metal::precise::tanh(inner));
    return gelu * u;
  } else {
    const float s = p1 * metal::precise::tanh(g / p1) / (1.0f + metal::exp(-g));
    if (p2 > 0.0f) {
      u = p2 * metal::precise::tanh(u / p2);
    }
    return s * u;
  }
}
