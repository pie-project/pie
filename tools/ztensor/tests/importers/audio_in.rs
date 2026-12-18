//! A family that hears (Whisper): read whole from a release of its smallest
//! size, named as its published release names its tensors.

use crate::common::{Tensors, reads_whole};

/// A Whisper-style attention under `p`: q, v and out biased, k not.
fn whisper_attn(t: &mut Tensors, p: &str, d: usize) {
    t.biased(format!("{p}q_proj"), d, d);
    t.linear(format!("{p}k_proj"), d, d);
    t.biased(format!("{p}v_proj"), d, d);
    t.biased(format!("{p}out_proj"), d, d);
}

#[test]
fn whisper_reads_a_release_whole() {
    let (d, ffn, mels, vocab, layers) = (512, 2048, 80, 51_865, 6);
    let mut t = Tensors::new("model.encoder.");
    t.conv1d("conv1", d, mels, 3, true);
    t.conv1d("conv2", d, d, 3, true);
    t.put("embed_positions.weight", &[1500, d]);
    for l in 0..layers {
        let p = format!("layers.{l}.");
        t.norm(format!("{p}self_attn_layer_norm"), d);
        whisper_attn(&mut t, &format!("{p}self_attn."), d);
        t.norm(format!("{p}final_layer_norm"), d);
        t.biased(format!("{p}fc1"), ffn, d);
        t.biased(format!("{p}fc2"), d, ffn);
    }
    t.norm("layer_norm", d);
    t.under("model.decoder.");
    t.put("embed_tokens.weight", &[vocab, d]);
    t.put("embed_positions.weight", &[448, d]);
    for l in 0..layers {
        let p = format!("layers.{l}.");
        t.norm(format!("{p}self_attn_layer_norm"), d);
        whisper_attn(&mut t, &format!("{p}self_attn."), d);
        t.norm(format!("{p}encoder_attn_layer_norm"), d);
        whisper_attn(&mut t, &format!("{p}encoder_attn."), d);
        t.norm(format!("{p}final_layer_norm"), d);
        t.biased(format!("{p}fc1"), ffn, d);
        t.biased(format!("{p}fc2"), d, ffn);
    }
    t.norm("layer_norm", d);
    reads_whole("whisper.poem", &["size=base"], &t.release());
}
