//! Chatterbox fixtures: the release's `t3_cfg` and `s3gen` state_dicts merged
//! into one checkpoint at a size's dimensions, its values zero.

use crate::common::{Release, Tensors, reads_whole};

/// A Chatterbox model's dimensions, as its spec and its entry state them.
struct Chatterbox {
    layers: usize,
    vocab: usize,
    hidden: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    inter: usize,
    text_vocab: usize,
    text_max_pos: usize,
    speech_max_pos: usize,
    t3_spk_dim: usize,
    perceiver_queries: usize,
    s3_vocab: usize,
    mel_bins: usize,
    flow_spk_dim: usize,
    flow_enc_dim: usize,
    flow_enc_ffn: usize,
    flow_enc_layers: usize,
    flow_up_layers: usize,
    cfm_dim: usize,
    cfm_heads: usize,
    cfm_head_dim: usize,
    cfm_ffn: usize,
    cfm_time_in: usize,
    cfm_time_dim: usize,
    cfm_mid_blocks: usize,
    cfm_tf_layers: usize,
    hifi_ch: usize,
    hifi_kernels: &'static [usize],
    hifi_res_kernels: &'static [usize],
    hifi_res_dilations: usize,
    hifi_out: usize,
}

const CHATTERBOX_0P5B: Chatterbox = Chatterbox {
    layers: 30,
    vocab: 8194,
    hidden: 1024,
    q_heads: 16,
    kv_heads: 16,
    head_dim: 64,
    inter: 4096,
    text_vocab: 704,
    text_max_pos: 2050,
    speech_max_pos: 4100,
    t3_spk_dim: 256,
    perceiver_queries: 32,
    s3_vocab: 6561,
    mel_bins: 80,
    flow_spk_dim: 192,
    flow_enc_dim: 512,
    flow_enc_ffn: 2048,
    flow_enc_layers: 6,
    flow_up_layers: 4,
    cfm_dim: 256,
    cfm_heads: 8,
    cfm_head_dim: 64,
    cfm_ffn: 1024,
    cfm_time_in: 320,
    cfm_time_dim: 1024,
    cfm_mid_blocks: 12,
    cfm_tf_layers: 4,
    hifi_ch: 512,
    hifi_kernels: &[16, 11, 7],
    hifi_res_kernels: &[3, 7, 11],
    hifi_res_dilations: 3,
    hifi_out: 18,
};

fn conformer(t: &mut Tensors, p: &str, d: usize, ffn: usize) {
    t.norm(format!("{p}.norm_mha"), d);
    for q in ["linear_q", "linear_k", "linear_v", "linear_out"] {
        t.biased(format!("{p}.self_attn.{q}"), d, d);
    }
    t.norm(format!("{p}.norm_ff"), d);
    t.biased(format!("{p}.feed_forward.w_1"), ffn, d);
    t.biased(format!("{p}.feed_forward.w_2"), d, ffn);
}

fn cfm_stage(t: &mut Tensors, p: &str, inp: usize, out: usize, c: &Chatterbox) {
    t.conv1d(format!("{p}.0.block1.block.0"), out, inp, 3, true);
    t.norm(format!("{p}.0.block1.block.2"), out);
    t.biased(format!("{p}.0.mlp.1"), out, c.cfm_time_dim);
    t.conv1d(format!("{p}.0.block2.block.0"), out, out, 3, true);
    t.norm(format!("{p}.0.block2.block.2"), out);
    t.conv1d(format!("{p}.0.res_conv"), out, inp, 1, true);
    let attn = c.cfm_heads * c.cfm_head_dim;
    for j in 0..c.cfm_tf_layers {
        let q = format!("{p}.1.{j}.");
        t.norm(format!("{q}norm1"), out);
        for x in ["to_q", "to_k", "to_v"] {
            t.linear(format!("{q}attn1.{x}"), attn, out);
        }
        t.biased(format!("{q}attn1.to_out.0"), out, attn);
        t.norm(format!("{q}norm3"), out);
        t.biased(format!("{q}ff.net.0.proj"), c.cfm_ffn, out);
        t.biased(format!("{q}ff.net.2"), out, c.cfm_ffn);
    }
}

fn release(c: &Chatterbox) -> Release {
    let mut t = Tensors::new("");
    let h = c.hidden;
    t.biased("cond_enc.spkr_enc", h, c.t3_spk_dim);
    t.linear("cond_enc.emotion_adv_fc", h, 1);
    t.put(
        "cond_enc.perceiver.pre_attention_query",
        &[1, c.perceiver_queries, h],
    );
    t.norm("cond_enc.perceiver.attn.norm", h);
    for x in ["to_q", "to_k", "to_v", "proj_out"] {
        t.biased(format!("cond_enc.perceiver.attn.{x}"), h, h);
    }
    t.put("text_emb.weight", &[c.text_vocab, h]);
    t.put("text_pos_emb.emb.weight", &[c.text_max_pos, h]);
    t.put("speech_emb.weight", &[c.vocab, h]);
    t.put("speech_pos_emb.emb.weight", &[c.speech_max_pos, h]);
    for l in 0..c.layers {
        let p = format!("tfmr.layers.{l}.");
        t.put(format!("{p}input_layernorm.weight"), &[h]);
        t.linear(format!("{p}self_attn.q_proj"), c.q_heads * c.head_dim, h);
        t.linear(format!("{p}self_attn.k_proj"), c.kv_heads * c.head_dim, h);
        t.linear(format!("{p}self_attn.v_proj"), c.kv_heads * c.head_dim, h);
        t.linear(format!("{p}self_attn.o_proj"), h, c.q_heads * c.head_dim);
        t.put(format!("{p}post_attention_layernorm.weight"), &[h]);
        t.linear(format!("{p}mlp.gate_proj"), c.inter, h);
        t.linear(format!("{p}mlp.up_proj"), c.inter, h);
        t.linear(format!("{p}mlp.down_proj"), h, c.inter);
    }
    t.put("tfmr.norm.weight", &[h]);
    t.linear("speech_head", c.vocab, h);
    t.linear("text_head", c.text_vocab, h);

    let d = c.flow_enc_dim;
    t.put("flow.input_embedding.weight", &[c.s3_vocab, d]);
    t.biased("flow.encoder.embed.out.0", d, d);
    t.norm("flow.encoder.embed.out.1", d);
    t.conv1d("flow.encoder.pre_lookahead_layer.conv1", d, d, 4, true);
    t.conv1d("flow.encoder.pre_lookahead_layer.conv2", d, d, 3, true);
    for i in 0..c.flow_enc_layers {
        conformer(
            &mut t,
            &format!("flow.encoder.encoders.{i}"),
            d,
            c.flow_enc_ffn,
        );
    }
    t.conv1d("flow.encoder.up_layer.conv", d, d, 5, true);
    t.biased("flow.encoder.up_embed.out.0", d, d);
    t.norm("flow.encoder.up_embed.out.1", d);
    for i in 0..c.flow_up_layers {
        conformer(
            &mut t,
            &format!("flow.encoder.up_encoders.{i}"),
            d,
            c.flow_enc_ffn,
        );
    }
    t.norm("flow.encoder.after_norm", d);
    t.biased("flow.encoder_proj", c.mel_bins, d);

    let e = "flow.decoder.estimator.";
    let cd = c.cfm_dim;
    t.biased("flow.spk_embed_affine_layer", c.mel_bins, c.flow_spk_dim);
    t.biased(
        format!("{e}time_mlp.linear_1"),
        c.cfm_time_dim,
        c.cfm_time_in,
    );
    t.biased(
        format!("{e}time_mlp.linear_2"),
        c.cfm_time_dim,
        c.cfm_time_dim,
    );
    cfm_stage(&mut t, &format!("{e}down_blocks.0"), 4 * c.mel_bins, cd, c);
    t.conv1d(format!("{e}down_blocks.0.2"), cd, cd, 3, true);
    for i in 0..c.cfm_mid_blocks {
        cfm_stage(&mut t, &format!("{e}mid_blocks.{i}"), cd, cd, c);
    }
    cfm_stage(&mut t, &format!("{e}up_blocks.0"), 2 * cd, cd, c);
    t.conv1d(format!("{e}up_blocks.0.2"), cd, cd, 3, true);
    t.conv1d(format!("{e}final_block.block.0"), cd, cd, 3, true);
    t.conv1d(format!("{e}final_proj"), c.mel_bins, cd, 1, true);

    t.conv1d("mel2wav.conv_pre", c.hifi_ch, c.mel_bins, 7, true);
    let mut ch = c.hifi_ch;
    let mut rb = 0;
    for (i, &k) in c.hifi_kernels.iter().enumerate() {
        let out = ch / 2;
        t.conv1d(format!("mel2wav.ups.{i}"), ch, out, k, true);
        // A transposed convolution's bias is its output's.
        t.held.last_mut().expect("the bias").1 = vec![out];
        for &rk in c.hifi_res_kernels {
            let p = format!("mel2wav.resblocks.{rb}.");
            for j in 0..c.hifi_res_dilations {
                t.put(format!("{p}activations1.{j}.alpha"), &[out]);
                t.conv1d(format!("{p}convs1.{j}"), out, out, rk, true);
                t.put(format!("{p}activations2.{j}.alpha"), &[out]);
                t.conv1d(format!("{p}convs2.{j}"), out, out, rk, true);
            }
            rb += 1;
        }
        ch = out;
    }
    t.conv1d("mel2wav.conv_post", c.hifi_out, ch, 7, true);
    t.release()
}

#[test]
fn chatterbox_reads_a_release_whole() {
    reads_whole(
        "chatterbox.poem",
        &["size=0p5b"],
        &release(&CHATTERBOX_0P5B),
    );
}
