//! mlx_lm's packed-code releases.

use crate::common::{Tensors, reads_whole};

/// GigaChat 4 37B-A4B, 8-bit, one dense layer of gated MLA, its `kv_b_proj` split.
fn gigachat4_mla(split_group: usize) -> Tensors {
    let (vocab, hidden) = (128256, 2560);
    let mut t = Tensors::new("");
    let gated = |t: &mut Tensors, stem: &str, dim: usize| {
        t.put(format!("{stem}.weight"), &[dim]);
        t.put(format!("{stem}.gate_up_projection.weight"), &[16, dim]);
        t.put(format!("{stem}.gate_down_projection.weight"), &[dim, 16]);
    };
    let n = |leaf: &str| format!("model.layers.0.{leaf}");
    t.mlx("model.embed_tokens", &[vocab, hidden], 8, 64);
    gated(&mut t, "model.norm", hidden);
    gated(&mut t, &n("input_layernorm"), hidden);
    gated(&mut t, &n("post_self_attn_layernorm"), hidden);
    gated(&mut t, &n("post_attention_layernorm"), hidden);
    gated(&mut t, &n("post_feedforward_layernorm"), hidden);
    gated(&mut t, &n("self_attn.q_a_layernorm"), 1536);
    gated(&mut t, &n("self_attn.kv_a_layernorm"), 512);
    t.put(n("self_attn.indexer.k_norm.weight"), &[128]);
    t.mlx(n("self_attn.q_a_proj"), &[1536, hidden], 8, 64);
    t.mlx(n("self_attn.q_b_proj"), &[6144, 1536], 8, 64);
    t.mlx(n("self_attn.kv_a_proj_with_mqa"), &[576, hidden], 8, 64);
    t.mlx(n("self_attn.embed_q"), &[32, 512, 128], 8, split_group);
    t.mlx(n("self_attn.unembed_out"), &[32, 128, 512], 8, 64);
    t.mlx(n("self_attn.gate_proj"), &[4096, hidden], 8, 64);
    t.mlx(n("self_attn.o_proj"), &[hidden, 4096], 8, 64);
    t.mlx(n("self_attn.indexer.wq_b"), &[64 * 128, 1536], 8, 64);
    t.mlx(n("self_attn.indexer.wk"), &[128, hidden], 8, 64);
    t.mlx(n("self_attn.indexer.weights_proj"), &[64, hidden], 8, 64);
    t.mlx(n("mlp.gate_proj"), &[8192, hidden], 8, 64);
    t.mlx(n("mlp.up_proj"), &[8192, hidden], 8, 64);
    t.mlx(n("mlp.down_proj"), &[hidden, 8192], 8, 64);
    t.mlx("lm_head", &[vocab, hidden], 8, 64);
    t
}

#[test]
fn gigachat4_reads_its_split_latent_projection() {
    let args = ["layers=1", "mla_every=1"];
    for group in [32, 64] {
        reads_whole("gigachat4.poem", &args, &gigachat4_mla(group).release());
    }
}
