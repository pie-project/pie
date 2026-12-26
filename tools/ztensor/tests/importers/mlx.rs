//! mlx_lm's exports, read whole as stored: codes packed a row at a time.

use crate::common::{Dtype, Tensors, reads_whole};

/// Phi-4-mini, 4-bit beside f16 scales, a layer: q, k and v fused, and gate and up.
fn phi4_mini() -> Tensors {
    let (vocab, hidden, inter) = (200064, 3072, 8192);
    let mut t = Tensors::new("model.").at(Dtype::F16);
    let n = |leaf: &str| format!("layers.0.{leaf}");
    t.mlx("embed_tokens", &[vocab, hidden], 4);
    t.put("norm.weight", &[hidden]);
    t.put(n("input_layernorm.weight"), &[hidden]);
    t.put(n("post_attention_layernorm.weight"), &[hidden]);
    t.mlx(n("self_attn.qkv_proj"), &[5120, hidden], 4);
    t.mlx(n("self_attn.o_proj"), &[hidden, hidden], 4);
    t.mlx(n("mlp.gate_up_proj"), &[2 * inter, hidden], 4);
    t.mlx(n("mlp.down_proj"), &[hidden, inter], 4);
    t
}

#[test]
fn phi4_reads_the_legs_of_fused_codes_with_their_scales() {
    let args = ["size=mini_3p8b", "layers=1"];
    reads_whole("phi4.poem", &args, &phi4_mini().release());
}
