//! The families that hear: each read whole from a release of its smallest
//! size, named as its published release names its tensors.

use crate::common::{Tensors, reads_whole};

/// A Qwen3 stack's layers under `p` (q and k normed per head): `n` layers of
/// width `h`, `q` and `kv` heads of `hd`, an MLP `inter` wide.
#[allow(clippy::too_many_arguments)]
fn qwen3_layers(
    t: &mut Tensors,
    p: &str,
    n: usize,
    h: usize,
    q: usize,
    kv: usize,
    hd: usize,
    inter: usize,
) {
    for l in 0..n {
        let s = format!("{p}layers.{l}.");
        t.put(format!("{s}input_layernorm.weight"), &[h]);
        t.linear(format!("{s}self_attn.q_proj"), q * hd, h);
        t.linear(format!("{s}self_attn.k_proj"), kv * hd, h);
        t.linear(format!("{s}self_attn.v_proj"), kv * hd, h);
        t.linear(format!("{s}self_attn.o_proj"), h, q * hd);
        t.put(format!("{s}self_attn.q_norm.weight"), &[hd]);
        t.put(format!("{s}self_attn.k_norm.weight"), &[hd]);
        t.put(format!("{s}post_attention_layernorm.weight"), &[h]);
        t.linear(format!("{s}mlp.gate_proj"), inter, h);
        t.linear(format!("{s}mlp.up_proj"), inter, h);
        t.linear(format!("{s}mlp.down_proj"), h, inter);
    }
    t.put(format!("{p}norm.weight"), &[h]);
}

#[test]
fn qwen3_asr_reads_a_release_whole() {
    let (ch, bands, w, inter, out) = (480, 16, 896, 3584, 1024);
    let mut t = Tensors::new("thinker.audio_tower.");
    for (i, cin) in [(1, 1), (2, ch), (3, ch)] {
        t.put(format!("conv2d{i}.weight"), &[ch, cin, 3, 3]);
        t.put(format!("conv2d{i}.bias"), &[ch]);
    }
    t.linear("conv_out", w, ch * bands);
    for l in 0..2 {
        let p = format!("layers.{l}.");
        t.norm(format!("{p}self_attn_layer_norm"), w);
        t.norm(format!("{p}final_layer_norm"), w);
        for x in ["q", "k", "v", "out"] {
            t.biased(format!("{p}self_attn.{x}_proj"), w, w);
        }
        t.biased(format!("{p}fc1"), inter, w);
        t.biased(format!("{p}fc2"), w, inter);
    }
    t.norm("ln_post", w);
    t.biased("proj1", w, w);
    t.biased("proj2", out, w);
    t.under("thinker.");
    t.put("model.embed_tokens.weight", &[151_936, 1024]);
    t.linear("lm_head", 151_936, 1024);
    qwen3_layers(&mut t, "model.", 2, 1024, 16, 8, 128, 3072);
    reads_whole(
        "qwen3_asr.poem",
        &["size=0p6b", "layers=2", "audio_layers=2"],
        &t.release(),
    );
}
