//! Haru, OWLv2, Ergo and InfiX-V1: each read whole from a release of its
//! miniature, named as its published release names its tensors.

use crate::common::{Dtype, Release, Tensors, reads_whole};

/// A tensor of a release: its name, shape and safetensors dtype.
type Held = (String, Vec<u64>, &'static str);

/// `tensors` as a release.
fn release_of(tensors: Vec<Held>) -> Release {
    let mut t = Tensors::new("");
    for (name, shape, dtype) in tensors {
        let dtype = match dtype {
            "BF16" => Dtype::BF16,
            "F32" => Dtype::F32,
            "U8" => Dtype::U8,
            other => panic!("no dtype `{other}`"),
        };
        let shape: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
        t.put_as(name, &shape, dtype);
    }
    t.release()
}

// haru
/// A Haru model's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
struct Haru {
    layers: u64,
    vocab: u64,
    inter: u64,
    head_layers: u64,
    head_inter: u64,
    codec_dims: &'static [u64],
    dec_depths: &'static [u64],
    enc_depths: &'static [u64],
    kernels: &'static [u64],
}

/// Haru-4B cut to four layers, the last a gated GQA.
const HARU_4B: Haru = Haru {
    layers: 4,
    vocab: 248_320,
    inter: 9216,
    head_layers: 4,
    head_inter: 7680,
    codec_dims: &[2048, 1024, 512, 256, 128, 64, 32],
    dec_depths: &[8, 3, 3, 3, 3, 3, 3],
    enc_depths: &[3, 3, 3, 3, 3, 3, 8],
    kernels: &[16, 10, 10, 8, 4, 4],
};

const H: u64 = 2560;
const LATENT: u64 = 64;
const HEAD_DIM: u64 = 256;
const Q_HEADS: u64 = 16;
const KV_HEADS: u64 = 4;
const K_HEADS: u64 = 16;
const V_HEADS: u64 = 32;
const K_DIM: u64 = 128;
const V_DIM: u64 = 128;
const CONV: u64 = 4;

/// A Haru release of dimensions `c`.
fn haru_release(c: &Haru) -> Release {
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>, dtype| tensors.push((name, shape, dtype));
    put("lm.embed_tokens.weight".into(), vec![c.vocab, H], "BF16");
    put("lm.norm.weight".into(), vec![H], "BF16");
    for l in 0..c.layers {
        let n = |leaf: &str| format!("lm.layers.{l}.{leaf}");
        put(n("input_layernorm.weight"), vec![H], "BF16");
        put(n("post_attention_layernorm.weight"), vec![H], "BF16");
        if (l + 1) % 4 == 0 {
            put(
                n("self_attn.q_proj.weight"),
                vec![2 * Q_HEADS * HEAD_DIM, H],
                "BF16",
            );
            put(
                n("self_attn.k_proj.weight"),
                vec![KV_HEADS * HEAD_DIM, H],
                "BF16",
            );
            put(
                n("self_attn.v_proj.weight"),
                vec![KV_HEADS * HEAD_DIM, H],
                "BF16",
            );
            put(
                n("self_attn.o_proj.weight"),
                vec![H, Q_HEADS * HEAD_DIM],
                "BF16",
            );
            put(n("self_attn.q_norm.weight"), vec![HEAD_DIM], "BF16");
            put(n("self_attn.k_norm.weight"), vec![HEAD_DIM], "BF16");
        } else {
            let (kw, vw) = (K_HEADS * K_DIM, V_HEADS * V_DIM);
            put(
                n("linear_attn.in_proj_qkv.weight"),
                vec![2 * kw + vw, H],
                "BF16",
            );
            put(n("linear_attn.in_proj_z.weight"), vec![vw, H], "BF16");
            put(n("linear_attn.in_proj_b.weight"), vec![V_HEADS, H], "BF16");
            put(n("linear_attn.in_proj_a.weight"), vec![V_HEADS, H], "BF16");
            put(
                n("linear_attn.conv1d.weight"),
                vec![2 * kw + vw, 1, CONV],
                "BF16",
            );
            put(n("linear_attn.dt_bias"), vec![V_HEADS], "BF16");
            put(n("linear_attn.A_log"), vec![V_HEADS], "F32");
            put(n("linear_attn.norm.weight"), vec![V_DIM], "F32");
            put(n("linear_attn.out_proj.weight"), vec![H, vw], "BF16");
        }
        put(n("mlp.gate_proj.weight"), vec![c.inter, H], "BF16");
        put(n("mlp.up_proj.weight"), vec![c.inter, H], "BF16");
        put(n("mlp.down_proj.weight"), vec![H, c.inter], "BF16");
    }
    for p in ["user_audio_proj", "model_audio_proj"] {
        put(format!("{p}.fc1.weight"), vec![H, LATENT], "BF16");
        put(format!("{p}.fc1.bias"), vec![H], "BF16");
        put(format!("{p}.fc2.weight"), vec![H, H], "BF16");
        put(format!("{p}.fc2.bias"), vec![H], "BF16");
        put(format!("{p}.norm.weight"), vec![H], "BF16");
    }
    put("head.latent_proj.weight".into(), vec![H, LATENT], "BF16");
    put("head.cond_proj.weight".into(), vec![H, H], "BF16");
    for t in ["t_embed", "dt_embed", "h_embed", "omega_embed"] {
        put(format!("head.{t}.fc1.weight"), vec![H, 256], "BF16");
        put(format!("head.{t}.fc2.weight"), vec![H, H], "BF16");
    }
    for i in 0..c.head_layers {
        let p = |leaf: &str| format!("head.layers.{i}.{leaf}");
        put(p("norm.weight"), vec![H], "BF16");
        put(p("ada.weight"), vec![3 * H, H], "BF16");
        put(p("ffn.gate_proj.weight"), vec![c.head_inter, H], "BF16");
        put(p("ffn.up_proj.weight"), vec![c.head_inter, H], "BF16");
        put(p("ffn.down_proj.weight"), vec![H, c.head_inter], "BF16");
    }
    put("head.final.ada.weight".into(), vec![2 * H, H], "BF16");
    put("head.final.proj.weight".into(), vec![LATENT, H], "BF16");
    let conv = |put: &mut dyn FnMut(String, Vec<u64>, &'static str),
                stem: String,
                cin: u64,
                cout: u64,
                taps: u64| {
        put(format!("{stem}.weight"), vec![cout, cin, taps], "BF16");
        put(format!("{stem}.bias"), vec![cout], "F32");
    };
    let block = |put: &mut dyn FnMut(String, Vec<u64>, &'static str), stem: String, dim: u64| {
        conv(put, format!("{stem}.conv"), 1, dim, 7);
        put(format!("{stem}.norm.weight"), vec![dim], "BF16");
        put(format!("{stem}.gamma"), vec![dim], "BF16");
        put(format!("{stem}.ffn_norm.weight"), vec![dim], "BF16");
        put(format!("{stem}.fc1.weight"), vec![4 * dim, dim], "BF16");
        put(format!("{stem}.fc1.bias"), vec![4 * dim], "BF16");
        put(format!("{stem}.fc2.weight"), vec![dim, 4 * dim], "BF16");
        put(format!("{stem}.fc2.bias"), vec![dim], "BF16");
        put(format!("{stem}.ffn_gamma"), vec![dim], "BF16");
    };
    let dims = c.codec_dims;
    conv(&mut put, "codec.decoder.stem".into(), LATENT, dims[0], 7);
    for (s, (&d, &n)) in dims.iter().zip(c.dec_depths).enumerate() {
        for b in 0..n {
            block(&mut put, format!("codec.decoder.stages.{s}.{b}"), d);
        }
    }
    for (i, &k) in c.kernels.iter().enumerate() {
        conv(
            &mut put,
            format!("codec.decoder.up.{i}"),
            dims[i],
            dims[i + 1],
            k,
        );
    }
    conv(
        &mut put,
        "codec.decoder.head".into(),
        dims[dims.len() - 1],
        1,
        7,
    );
    let enc: Vec<u64> = dims.iter().rev().copied().collect();
    let enc_kernels: Vec<u64> = c.kernels.iter().rev().copied().collect();
    conv(&mut put, "codec.encoder.stem".into(), 1, enc[0], 7);
    for (s, (&d, &n)) in enc.iter().zip(c.enc_depths).enumerate() {
        for b in 0..n {
            block(&mut put, format!("codec.encoder.stages.{s}.{b}"), d);
        }
    }
    for (i, &k) in enc_kernels.iter().enumerate() {
        conv(
            &mut put,
            format!("codec.encoder.down.{i}"),
            enc[i],
            enc[i + 1],
            k,
        );
    }
    conv(
        &mut put,
        "codec.encoder.head".into(),
        enc[enc.len() - 1],
        LATENT,
        7,
    );
    release_of(tensors)
}

// owl2
/// An OWLv2 model's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
struct Owl2 {
    vocab: u64,
    proj_dim: u64,
    t_hidden: u64,
    t_layers: u64,
    t_inter: u64,
    t_max_pos: u64,
    v_hidden: u64,
    v_layers: u64,
    v_inter: u64,
    patch: u64,
    grid_side: u64,
}

const OWL2_BASE: Owl2 = Owl2 {
    vocab: 49408,
    proj_dim: 512,
    t_hidden: 512,
    t_layers: 12,
    t_inter: 2048,
    t_max_pos: 16,
    v_hidden: 768,
    v_layers: 12,
    v_inter: 3072,
    patch: 16,
    grid_side: 60,
};

/// An OWLv2 release of dimensions `c`.
fn owl2_release(c: &Owl2) -> Release {
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>, dtype| tensors.push((name, shape, dtype));
    let biased =
        |put: &mut dyn FnMut(String, Vec<u64>, &'static str), stem: String, o: u64, i: u64| {
            put(format!("{stem}.weight"), vec![o, i], "F32");
            put(format!("{stem}.bias"), vec![o], "F32");
        };
    let layer =
        |put: &mut dyn FnMut(String, Vec<u64>, &'static str), stem: String, d: u64, inter: u64| {
            for ln in ["layer_norm1", "layer_norm2"] {
                put(format!("{stem}.{ln}.weight"), vec![d], "F32");
                put(format!("{stem}.{ln}.bias"), vec![d], "F32");
            }
            for p in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                put(format!("{stem}.self_attn.{p}.weight"), vec![d, d], "F32");
                put(format!("{stem}.self_attn.{p}.bias"), vec![d], "F32");
            }
            put(format!("{stem}.mlp.fc1.weight"), vec![inter, d], "F32");
            put(format!("{stem}.mlp.fc1.bias"), vec![inter], "F32");
            put(format!("{stem}.mlp.fc2.weight"), vec![d, inter], "F32");
            put(format!("{stem}.mlp.fc2.bias"), vec![d], "F32");
        };
    let t = "owlv2.text_model.";
    put(
        format!("{t}embeddings.token_embedding.weight"),
        vec![c.vocab, c.t_hidden],
        "F32",
    );
    put(
        format!("{t}embeddings.position_embedding.weight"),
        vec![c.t_max_pos, c.t_hidden],
        "F32",
    );
    for l in 0..c.t_layers {
        layer(
            &mut put,
            format!("{t}encoder.layers.{l}"),
            c.t_hidden,
            c.t_inter,
        );
    }
    put(
        format!("{t}final_layer_norm.weight"),
        vec![c.t_hidden],
        "F32",
    );
    put(format!("{t}final_layer_norm.bias"), vec![c.t_hidden], "F32");
    put(
        "owlv2.text_projection.weight".into(),
        vec![c.proj_dim, c.t_hidden],
        "F32",
    );
    put("owlv2.logit_scale".into(), vec![], "F32");
    let v = "owlv2.vision_model.";
    let vh = c.v_hidden;
    put(
        format!("{v}embeddings.patch_embedding.weight"),
        vec![vh, 3, c.patch, c.patch],
        "F32",
    );
    put(format!("{v}embeddings.class_embedding"), vec![vh], "F32");
    put(
        format!("{v}embeddings.position_embedding.weight"),
        vec![c.grid_side * c.grid_side + 1, vh],
        "F32",
    );
    for ln in ["pre_layernorm", "post_layernorm"] {
        put(format!("{v}{ln}.weight"), vec![vh], "F32");
        put(format!("{v}{ln}.bias"), vec![vh], "F32");
    }
    for l in 0..c.v_layers {
        layer(&mut put, format!("{v}encoder.layers.{l}"), vh, c.v_inter);
    }
    put(
        "owlv2.visual_projection.weight".into(),
        vec![c.proj_dim, vh],
        "F32",
    );
    put("layer_norm.weight".into(), vec![vh], "F32");
    put("layer_norm.bias".into(), vec![vh], "F32");
    for (stem, o) in [
        ("class_head.dense0", c.proj_dim),
        ("class_head.logit_scale", 1),
        ("class_head.logit_shift", 1),
        ("box_head.dense0", vh),
        ("box_head.dense1", vh),
        ("box_head.dense2", 4),
        ("objectness_head.dense0", vh),
        ("objectness_head.dense1", vh),
        ("objectness_head.dense2", 1),
    ] {
        biased(&mut put, stem.to_string(), o, vh);
    }
    release_of(tensors)
}

// ergo
/// An Ergo model's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
struct Ergo {
    vocab: u64,
    hidden: u64,
    layers: u64,
    q_heads: u64,
    kv_heads: u64,
    head_dim: u64,
    dense_layers: u64,
    dense_inter: u64,
    experts: u64,
    moe_inter: u64,
    shared_inter: u64,
}

/// Its 1.1T's first four layers: the dense one, then three of routed
/// experts, the last global.
const ERGO_1P1T_L4: Ergo = Ergo {
    vocab: 262_144,
    hidden: 8192,
    layers: 4,
    q_heads: 64,
    kv_heads: 8,
    head_dim: 128,
    dense_layers: 1,
    dense_inter: 32_768,
    experts: 256,
    moe_inter: 4096,
    shared_inter: 8192,
};

/// An Ergo release of dimensions `c`.
fn ergo_release(c: &Ergo, mxfp4: bool) -> Release {
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>, dtype| tensors.push((name, shape, dtype));
    put(
        "tok_embeddings.weight".into(),
        vec![c.vocab, c.hidden],
        "BF16",
    );
    put("norm.weight".into(), vec![c.hidden], "BF16");
    put("output.weight".into(), vec![c.vocab, c.hidden], "BF16");
    let (q, kv) = (c.q_heads * c.head_dim, c.kv_heads * c.head_dim);
    for l in 0..c.layers {
        let n = |leaf: &str| format!("layers.{l}.{leaf}");
        for norm in [
            "attention_norm.weight",
            "post_attention_norm.weight",
            "ffn_norm.weight",
            "post_ffn_norm.weight",
        ] {
            put(n(norm), vec![c.hidden], "BF16");
        }
        put(n("post_attention_residual.scale"), vec![c.hidden], "F32");
        put(n("post_ffn_residual.scale"), vec![c.hidden], "F32");
        put(
            n("attention.wqkv.weight"),
            vec![q + 2 * kv, c.hidden],
            "BF16",
        );
        put(n("attention.wo.weight"), vec![c.hidden, q], "BF16");
        put(n("attention.q_norm.weight"), vec![c.head_dim], "BF16");
        put(n("attention.k_norm.weight"), vec![c.head_dim], "BF16");
        if l < c.dense_layers {
            put(
                n("feed_forward.up.weight"),
                vec![c.dense_inter, c.hidden],
                "BF16",
            );
            put(
                n("feed_forward.down.weight"),
                vec![c.hidden, c.dense_inter],
                "BF16",
            );
            continue;
        }
        put(
            n("feed_forward.gate_kernel"),
            vec![c.hidden, c.experts],
            "BF16",
        );
        put(n("feed_forward.router_bias"), vec![c.experts], "F32");
        for (leg, rows, cols) in [
            ("up_proj", c.moe_inter, c.hidden),
            ("down_proj", c.hidden, c.moe_inter),
        ] {
            let name = n(&format!("feed_forward.{leg}"));
            if mxfp4 {
                put(name.clone(), vec![c.experts, rows, cols / 2], "U8");
                put(
                    format!("{name}_scale"),
                    vec![c.experts, rows, cols / 32],
                    "U8",
                );
            } else {
                put(name, vec![c.experts, rows, cols], "BF16");
            }
        }
        put(
            n("feed_forward.expert_output_norm.scale"),
            vec![c.experts, c.hidden],
            "BF16",
        );
        put(
            n("feed_forward.shared_up_proj"),
            vec![c.hidden, c.shared_inter],
            "BF16",
        );
        put(
            n("feed_forward.shared_down_proj"),
            vec![c.shared_inter, c.hidden],
            "BF16",
        );
        put(
            n("feed_forward.shared_expert_output_norm.scale"),
            vec![c.hidden],
            "BF16",
        );
    }
    release_of(tensors)
}

// infix
/// An InfiX-V1 model's dimensions, as its spec and its entry state them.
#[derive(Clone, Debug)]
struct Infix {
    vocab: u64,
    hidden: u64,
    layers: u64,
    q_heads: u64,
    kv_heads: u64,
    head_dim: u64,
    swa_q_heads: u64,
    swa_kv_heads: u64,
    swa_qk_dim: u64,
    swa_v_dim: u64,
    full_layers: Vec<u64>,
    dense_layers: u64,
    dense_inter: u64,
    experts: u64,
    moe_inter: u64,
    shared_inter: u64,
}

/// InfiX-V1's, cut to four layers (the first full attention and dense).
fn infix_v1_cut() -> Infix {
    Infix {
        vocab: 129_280,
        hidden: 4096,
        layers: 4,
        q_heads: 64,
        kv_heads: 4,
        head_dim: 128,
        swa_q_heads: 80,
        swa_kv_heads: 8,
        swa_qk_dim: 192,
        swa_v_dim: 128,
        full_layers: vec![0],
        dense_layers: 1,
        dense_inter: 15488,
        experts: 288,
        moe_inter: 1408,
        shared_inter: 1408,
    }
}

/// An InfiX-V1 release of dimensions `c`.
fn infix_release(c: &Infix, stacked: bool) -> Release {
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>, dtype| tensors.push((name, shape, dtype));
    put(
        "model.embed_tokens.weight".into(),
        vec![c.vocab, c.hidden],
        "BF16",
    );
    put("model.norm.weight".into(), vec![c.hidden], "BF16");
    put("lm_head.weight".into(), vec![c.vocab, c.hidden], "BF16");
    for l in 0..c.layers {
        let n = |leaf: &str| format!("model.layers.{l}.{leaf}");
        put(n("input_layernorm.weight"), vec![c.hidden], "BF16");
        put(n("post_attention_layernorm.weight"), vec![c.hidden], "BF16");
        let (heads, kv_heads, qk, v) = if c.full_layers.contains(&l) {
            (c.q_heads, c.kv_heads, c.head_dim, c.head_dim)
        } else {
            (c.swa_q_heads, c.swa_kv_heads, c.swa_qk_dim, c.swa_v_dim)
        };
        put(
            n("self_attn.q_proj.weight"),
            vec![heads * qk, c.hidden],
            "BF16",
        );
        put(
            n("self_attn.k_proj.weight"),
            vec![kv_heads * qk, c.hidden],
            "BF16",
        );
        put(
            n("self_attn.v_proj.weight"),
            vec![kv_heads * v, c.hidden],
            "BF16",
        );
        put(
            n("self_attn.o_proj.weight"),
            vec![c.hidden, heads * v],
            "BF16",
        );
        put(n("self_attn.q_norm.weight"), vec![qk], "BF16");
        put(n("self_attn.k_norm.weight"), vec![qk], "BF16");
        put(n("self_attn.softmax_offset"), vec![heads], "BF16");
        if l < c.dense_layers {
            put(
                n("mlp.gate_proj.weight"),
                vec![c.dense_inter, c.hidden],
                "BF16",
            );
            put(
                n("mlp.up_proj.weight"),
                vec![c.dense_inter, c.hidden],
                "BF16",
            );
            put(
                n("mlp.down_proj.weight"),
                vec![c.hidden, c.dense_inter],
                "BF16",
            );
            continue;
        }
        put(n("moe.gate.weight"), vec![c.experts, c.hidden], "BF16");
        put(n("moe.router_bias"), vec![c.experts], "F32");
        if stacked {
            put(
                n("moe.gate_proj.weight"),
                vec![c.experts, c.moe_inter, c.hidden],
                "BF16",
            );
            put(
                n("moe.up_proj.weight"),
                vec![c.experts, c.moe_inter, c.hidden],
                "BF16",
            );
            put(
                n("moe.down_proj.weight"),
                vec![c.experts, c.hidden, c.moe_inter],
                "BF16",
            );
        } else {
            for e in 0..c.experts {
                let x = |leg: &str| n(&format!("mlp.experts.{e}.{leg}.weight"));
                put(x("gate_proj"), vec![c.moe_inter, c.hidden], "BF16");
                put(x("up_proj"), vec![c.moe_inter, c.hidden], "BF16");
                put(x("down_proj"), vec![c.hidden, c.moe_inter], "BF16");
            }
        }
        let x = |leg: &str| n(&format!("share_expert.{leg}.weight"));
        put(x("gate_proj"), vec![c.shared_inter, c.hidden], "BF16");
        put(x("up_proj"), vec![c.shared_inter, c.hidden], "BF16");
        put(x("down_proj"), vec![c.hidden, c.shared_inter], "BF16");
    }
    release_of(tensors)
}

#[test]
fn haru_s_cut_is_read_whole() {
    reads_whole(
        "haru.poem",
        &["layers=4", "size=4b"],
        &haru_release(&HARU_4B),
    );
}

#[test]
fn owl2_s_base_is_read_whole() {
    reads_whole(
        "owl2.poem",
        &["size=base_patch16"],
        &owl2_release(&OWL2_BASE),
    );
}

#[test]
fn ergo_s_first_layers_are_read_whole() {
    reads_whole(
        "ergo.poem",
        &["layers=4", "size=1p1t"],
        &ergo_release(&ERGO_1P1T_L4, false),
    );
}

#[test]
fn infix_s_cut_is_read_whole() {
    reads_whole(
        "infix.poem",
        &["layers=4", "size=v1"],
        &infix_release(&infix_v1_cut(), false),
    );
}
