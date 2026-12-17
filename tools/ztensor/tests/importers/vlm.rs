//! The families that see and read: each read whole from a release of one
//! of its sizes, named as its published release names its tensors.

use crate::common::{Dtype, Release, Tensors, reads_whole};

/// A tensor of a release: its name and shape.
type Held = (String, Vec<usize>);

/// `held`, each stored bf16, as a release.
fn written(held: Vec<Held>) -> Release {
    let mut t = Tensors::new("").at(Dtype::BF16);
    for (name, shape) in held {
        t.put(name, &shape);
    }
    t.release()
}

/// A weight `[shape]` and its bias `[shape[0]]` under `stem`.
fn biased(put: &mut dyn FnMut(String, Vec<usize>), stem: String, shape: Vec<usize>) {
    let rows = shape[0];
    put(format!("{stem}.weight"), shape);
    put(format!("{stem}.bias"), vec![rows]);
}

/// A SigLIP encoder's layers under `v` (`encoder.layers.`): `depth` of them,
/// `th` wide with an MLP `ti` wide.
fn siglip_layers(
    put: &mut dyn FnMut(String, Vec<usize>),
    v: &str,
    depth: usize,
    th: usize,
    ti: usize,
) {
    for l in 0..depth {
        let b = |leaf: &str| format!("{v}encoder.layers.{l}.{leaf}");
        biased(put, b("layer_norm1"), vec![th]);
        for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            biased(put, b(&format!("self_attn.{proj}")), vec![th, th]);
        }
        biased(put, b("layer_norm2"), vec![th]);
        biased(put, b("mlp.fc1"), vec![ti, th]);
        biased(put, b("mlp.fc2"), vec![th, ti]);
    }
}

/// A Llama-shaped decoder layer's tensors under `p`: `q` and `kv` the
/// attention's widths, `width` the stream, `inter` the MLP.
fn llama_layer(
    put: &mut dyn FnMut(String, Vec<usize>),
    p: &str,
    q: usize,
    kv: usize,
    width: usize,
    inter: usize,
) {
    put(format!("{p}input_layernorm.weight"), vec![width]);
    put(format!("{p}self_attn.q_proj.weight"), vec![q, width]);
    put(format!("{p}self_attn.k_proj.weight"), vec![kv, width]);
    put(format!("{p}self_attn.v_proj.weight"), vec![kv, width]);
    put(format!("{p}self_attn.o_proj.weight"), vec![width, q]);
    put(format!("{p}post_attention_layernorm.weight"), vec![width]);
    put(format!("{p}mlp.gate_proj.weight"), vec![inter, width]);
    put(format!("{p}mlp.up_proj.weight"), vec![inter, width]);
    put(format!("{p}mlp.down_proj.weight"), vec![width, inter]);
}

const ACTION: usize = 32;
const STATE: usize = 32;

#[test]
fn pi0_reads_lerobot_s_release_whole() {
    // Two layers of the base; the table held by the tied `lm_head` alone.
    // The expert's `lm_head`, which the policy never reads, is left out.
    let (vocab, h, layers, q, kv, eh) = (257_152, 2048, 2, 8 * 256, 256, 1024);
    let (inter, expert_inter) = (16_384, 4096);
    let (depth, th, ti, grid) = (27, 1152, 4304, 16);
    let mut held = Vec::new();
    let mut put = |name: String, shape: Vec<usize>| held.push((name, shape));
    let pg = "paligemma_with_expert.paligemma.";
    let ex = "paligemma_with_expert.gemma_expert.";
    put(format!("{pg}lm_head.weight"), vec![vocab, h]);
    biased(&mut put, "state_proj".into(), vec![eh, STATE]);
    biased(&mut put, "action_in_proj".into(), vec![eh, ACTION]);
    biased(&mut put, "action_time_mlp_in".into(), vec![eh, 2 * eh]);
    biased(&mut put, "action_time_mlp_out".into(), vec![eh, eh]);
    biased(&mut put, "action_out_proj".into(), vec![ACTION, eh]);
    for (p, width, inter) in [
        (format!("{pg}model.language_model."), h, inter),
        (format!("{ex}model."), eh, expert_inter),
    ] {
        put(format!("{p}norm.weight"), vec![width]);
        for l in 0..layers {
            llama_layer(&mut put, &format!("{p}layers.{l}."), q, kv, width, inter);
        }
    }
    let v = format!("{pg}model.vision_tower.vision_model.");
    biased(
        &mut put,
        format!("{v}embeddings.patch_embedding"),
        vec![th, 3, 14, 14],
    );
    put(
        format!("{v}embeddings.position_embedding.weight"),
        vec![grid * grid, th],
    );
    biased(&mut put, format!("{v}post_layernorm"), vec![th]);
    biased(
        &mut put,
        format!("{pg}model.multi_modal_projector.linear"),
        vec![h, th],
    );
    siglip_layers(&mut put, &v, depth, th, ti);
    reads_whole("pi0.poem", &["layers=2", "size=base"], &written(held));
}

#[test]
fn smolvla_reads_lerobot_s_release_whole() {
    let (vocab, h, layers, q, kv) = (49_280, 960, 2, 15 * 64, 5 * 64);
    let (inter, eh, expert_inter) = (2560, 720, 2048);
    let (depth, th, ti, grid) = (12, 768, 3072, 32);
    let mut held = Vec::new();
    let mut put = |name: String, shape: Vec<usize>| held.push((name, shape));
    let vlm = "model.vlm_with_expert.vlm.";
    let text = format!("{vlm}model.text_model.");
    put(format!("{text}embed_tokens.weight"), vec![vocab, h]);
    put(format!("{vlm}lm_head.weight"), vec![vocab, h]);
    put(format!("{text}norm.weight"), vec![h]);
    biased(&mut put, "model.state_proj".into(), vec![h, STATE]);
    for l in 0..layers {
        llama_layer(&mut put, &format!("{text}layers.{l}."), q, kv, h, inter);
    }
    let expert = "model.vlm_with_expert.lm_expert.";
    put(format!("{expert}norm.weight"), vec![eh]);
    for l in 0..layers {
        // Odd layers attend across to the backbone's kv rows.
        let p = format!("{expert}layers.{l}.");
        let kv_in = if l % 2 == 1 { kv } else { eh };
        llama_layer(&mut put, &p, q, kv, eh, expert_inter);
        put(format!("{p}self_attn.k_proj.weight"), vec![kv, kv_in]);
        put(format!("{p}self_attn.v_proj.weight"), vec![kv, kv_in]);
    }
    biased(&mut put, "model.action_in_proj".into(), vec![eh, ACTION]);
    biased(
        &mut put,
        "model.action_time_mlp_in".into(),
        vec![eh, 2 * eh],
    );
    biased(&mut put, "model.action_time_mlp_out".into(), vec![eh, eh]);
    biased(&mut put, "model.action_out_proj".into(), vec![ACTION, eh]);
    let v = format!("{vlm}model.vision_model.");
    biased(
        &mut put,
        format!("{v}embeddings.patch_embedding"),
        vec![th, 3, 16, 16],
    );
    put(
        format!("{v}embeddings.position_embedding.weight"),
        vec![grid * grid, th],
    );
    biased(&mut put, format!("{v}post_layernorm"), vec![th]);
    put(
        format!("{vlm}model.connector.modality_projection.proj.weight"),
        vec![h, 16 * th],
    );
    siglip_layers(&mut put, &v, depth, th, ti);
    // An expert layer's k and v are stated once, at the width it reads.
    let mut seen = std::collections::BTreeMap::new();
    for (name, shape) in held {
        seen.insert(name, shape);
    }
    reads_whole(
        "smolvla.poem",
        &["layers=2", "size=base"],
        &written(seen.into_iter().collect()),
    );
}

#[test]
fn florence2_reads_microsoft_s_release_whole() {
    let (vocab, d, ffn, layers, max_pos) = (51_289, 768, 3072, 2, 1024);
    let (dims, depths, pos_max) = ([128, 256, 512, 1024], [1, 1, 9, 1], 50);
    let mut held = Vec::new();
    let mut put = |name: String, shape: Vec<usize>| held.push((name, shape));
    let lm = "language_model.model.";
    put(format!("{lm}shared.weight"), vec![vocab, d]);
    put("language_model.final_logits_bias".into(), vec![1, vocab]);
    for side in ["encoder", "decoder"] {
        put(
            format!("{lm}{side}.embed_positions.weight"),
            vec![max_pos + 2, d],
        );
        biased(&mut put, format!("{lm}{side}.layernorm_embedding"), vec![d]);
        for l in 0..layers {
            let p = |leaf: &str| format!("{lm}{side}.layers.{l}.{leaf}");
            let attns: &[&str] = if side == "decoder" {
                &["self_attn", "encoder_attn"]
            } else {
                &["self_attn"]
            };
            for attn in attns {
                for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                    biased(&mut put, p(&format!("{attn}.{proj}")), vec![d, d]);
                }
                biased(&mut put, p(&format!("{attn}_layer_norm")), vec![d]);
            }
            biased(&mut put, p("fc1"), vec![ffn, d]);
            biased(&mut put, p("fc2"), vec![d, ffn]);
            biased(&mut put, p("final_layer_norm"), vec![d]);
        }
    }
    for si in 0..4 {
        let out = dims[si];
        let conv = if si == 0 {
            vec![out, 3, 7, 7]
        } else {
            vec![out, dims[si - 1], 3, 3]
        };
        biased(&mut put, format!("vision_tower.convs.{si}.proj"), conv);
        let norm = if si == 0 { out } else { dims[si - 1] };
        biased(
            &mut put,
            format!("vision_tower.convs.{si}.norm"),
            vec![norm],
        );
        for bi in 0..depths[si] {
            for (block, attn) in [
                ("spatial_block", "window_attn"),
                ("channel_block", "channel_attn"),
            ] {
                let b = |leaf: &str| format!("vision_tower.blocks.{si}.{bi}.{block}.{leaf}");
                for conv in ["conv1", "conv2"] {
                    biased(&mut put, b(&format!("{conv}.fn.dw")), vec![out, 1, 3, 3]);
                }
                biased(&mut put, b(&format!("{attn}.norm")), vec![out]);
                biased(&mut put, b(&format!("{attn}.fn.qkv")), vec![3 * out, out]);
                biased(&mut put, b(&format!("{attn}.fn.proj")), vec![out, out]);
                biased(&mut put, b("ffn.norm"), vec![out]);
                biased(&mut put, b("ffn.fn.net.fc1"), vec![4 * out, out]);
                biased(&mut put, b("ffn.fn.net.fc2"), vec![out, 4 * out]);
            }
        }
    }
    let last = dims[3];
    for axis in ["column", "row"] {
        put(
            format!("image_pos_embed.{axis}_embeddings.weight"),
            vec![pos_max, last / 2],
        );
    }
    put(
        "visual_temporal_embed.pos_idx_to_embed".into(),
        vec![100, last],
    );
    put("image_projection".into(), vec![last, d]);
    biased(&mut put, "image_proj_norm".into(), vec![d]);
    reads_whole("florence2.poem", &["layers=2", "size=base"], &written(held));
}

#[test]
fn moondream2_reads_its_release_whole() {
    let (vocab, h, layers, heads, hd, inter) = (51_200, 2048, 2, 32, 64, 8192);
    let (depth, th, ti, grid, inner) = (27, 1152, 4304, 27, 8192);
    let mut held = Vec::new();
    let mut put = |name: String, shape: Vec<usize>| held.push((name, shape));
    put("model.text.wte".into(), vec![vocab, h]);
    biased(&mut put, "model.text.post_ln".into(), vec![h]);
    biased(&mut put, "model.text.lm_head".into(), vec![vocab, h]);
    for l in 0..layers {
        let n = |leaf: &str| format!("model.text.blocks.{l}.{leaf}");
        biased(&mut put, n("ln"), vec![h]);
        biased(&mut put, n("attn.qkv"), vec![3 * heads * hd, h]);
        biased(&mut put, n("attn.proj"), vec![h, heads * hd]);
        biased(&mut put, n("mlp.fc1"), vec![inter, h]);
        biased(&mut put, n("mlp.fc2"), vec![h, inter]);
    }
    let v = |leaf: &str| format!("model.vision.{leaf}");
    biased(&mut put, v("patch_emb"), vec![th, 3 * 14 * 14]);
    put(v("pos_emb"), vec![1, grid * grid, th]);
    for l in 0..depth {
        let b = |leaf: &str| v(&format!("blocks.{l}.{leaf}"));
        biased(&mut put, b("ln1"), vec![th]);
        biased(&mut put, b("attn.qkv"), vec![3 * th, th]);
        biased(&mut put, b("attn.proj"), vec![th, th]);
        biased(&mut put, b("ln2"), vec![th]);
        biased(&mut put, b("mlp.fc1"), vec![ti, th]);
        biased(&mut put, b("mlp.fc2"), vec![th, ti]);
    }
    biased(&mut put, v("post_ln"), vec![th]);
    biased(&mut put, v("proj_mlp.fc1"), vec![inner, 2 * th]);
    biased(&mut put, v("proj_mlp.fc2"), vec![h, inner]);
    reads_whole("moondream2.poem", &["layers=2", "size=2b"], &written(held));
}

#[test]
fn granite_docling_reads_ibm_s_release_whole_with_its_mtp_head() {
    let (vocab, h, layers, q, kv, inter) = (133_800, 2048, 4, 16 * 128, 4 * 128, 8192);
    let (depth, th, ti, grid, deepstack, mtp) = (27, 1152, 4304, 32, 3, 3);
    let mut held = Vec::new();
    let mut put = |name: String, shape: Vec<usize>| held.push((name, shape));
    let t = |leaf: &str| format!("model.text_model.{leaf}");
    put(t("embed_tokens.weight"), vec![vocab, h]);
    put(t("norm.weight"), vec![h]);
    for l in 0..layers {
        llama_layer(&mut put, &t(&format!("layers.{l}.")), q, kv, h, inter);
    }
    for l in 0..mtp {
        let n = |leaf: &str| format!("mtp.layers.{l}.{leaf}");
        llama_layer(&mut put, &n(""), q, kv, h, inter);
        put(n("enorm.weight"), vec![h]);
        put(n("hnorm.weight"), vec![h]);
        put(n("post_norm.weight"), vec![h]);
        put(n("eh_proj.weight"), vec![h, 2 * h]);
    }
    let p = |leaf: &str| format!("model.vision_model.{leaf}");
    let merged = 4 * th;
    biased(
        &mut put,
        p("embeddings.patch_embedding"),
        vec![th, 3, 16, 16],
    );
    put(
        p("embeddings.position_embedding.weight"),
        vec![grid * grid, th],
    );
    siglip_layers(&mut put, &p(""), depth, th, ti);
    for i in 0..deepstack {
        let d = |leaf: &str| p(&format!("connector.coarse.deepstack_mergers.{i}.{leaf}"));
        biased(&mut put, d("layer_norm"), vec![merged]);
        biased(&mut put, d("linear_1"), vec![h, merged]);
        biased(&mut put, d("linear_2"), vec![h, h]);
    }
    biased(&mut put, p("post_layernorm"), vec![th]);
    biased(&mut put, p("connector.ln_in"), vec![th]);
    put(p("connector.coarse.projection.weight"), vec![h, merged]);
    biased(&mut put, p("connector.ln_mid"), vec![h]);
    put(p("connector.mlp_fc2.weight"), vec![h, h]);
    biased(&mut put, p("connector.ln_out"), vec![h]);
    reads_whole(
        "granite_docling.poem",
        &["size=2b", "layers=4", "drafter=mtp"],
        &written(held),
    );
}

#[test]
fn paddleocr_vl_reads_paddle_s_release_whole() {
    let (vocab, h, layers, q, kv, inter) = (103_424, 1024, 2, 16 * 128, 2 * 128, 3072);
    let (depth, th, ti, grid) = (27, 1152, 4304, 27);
    let mut held = Vec::new();
    let mut put = |name: String, shape: Vec<usize>| held.push((name, shape));
    put("model.embed_tokens.weight".into(), vec![vocab, h]);
    put("model.norm.weight".into(), vec![h]);
    put("lm_head.weight".into(), vec![vocab, h]);
    for l in 0..layers {
        llama_layer(&mut put, &format!("model.layers.{l}."), q, kv, h, inter);
    }
    let v = "visual.vision_model.";
    biased(
        &mut put,
        format!("{v}embeddings.patch_embedding"),
        vec![th, 3, 14, 14],
    );
    put(
        format!("{v}embeddings.position_embedding.weight"),
        vec![grid * grid, th],
    );
    siglip_layers(&mut put, v, depth, th, ti);
    biased(&mut put, format!("{v}post_layernorm"), vec![th]);
    let merged = 4 * th;
    biased(&mut put, "mlp_AR.pre_norm".into(), vec![th]);
    biased(&mut put, "mlp_AR.linear_1".into(), vec![merged, merged]);
    biased(&mut put, "mlp_AR.linear_2".into(), vec![h, merged]);
    reads_whole(
        "paddleocr_vl.poem",
        &["layers=2", "size=1p8"],
        &written(held),
    );
}

#[test]
fn qwen25_vl_reads_qwen_s_release_whole() {
    // The 3B ties its head to the table.
    let (vocab, h, layers, q, kv, inter) = (151_936, 2048, 2, 16 * 128, 2 * 128, 11_008);
    let (depth, th, ti) = (32, 1280, 3420);
    let mut held = Vec::new();
    let mut put = |name: String, shape: Vec<usize>| held.push((name, shape));
    put("model.embed_tokens.weight".into(), vec![vocab, h]);
    put("model.norm.weight".into(), vec![h]);
    for l in 0..layers {
        let n = format!("model.layers.{l}.");
        llama_layer(&mut put, &n, q, kv, h, inter);
        for (p, rows) in [("q_proj", q), ("k_proj", kv), ("v_proj", kv)] {
            put(format!("{n}self_attn.{p}.bias"), vec![rows]);
        }
    }
    put(
        "visual.patch_embed.proj.weight".into(),
        vec![th, 3, 2, 14, 14],
    );
    for l in 0..depth {
        let b = |leaf: &str| format!("visual.blocks.{l}.{leaf}");
        biased(&mut put, b("attn.qkv"), vec![3 * th, th]);
        biased(&mut put, b("attn.proj"), vec![th, th]);
        biased(&mut put, b("mlp.gate_proj"), vec![ti, th]);
        biased(&mut put, b("mlp.up_proj"), vec![ti, th]);
        biased(&mut put, b("mlp.down_proj"), vec![th, ti]);
        put(b("norm1.weight"), vec![th]);
        put(b("norm2.weight"), vec![th]);
    }
    let merged = 4 * th;
    biased(&mut put, "visual.merger.mlp.0".into(), vec![merged, merged]);
    biased(&mut put, "visual.merger.mlp.2".into(), vec![h, merged]);
    put("visual.merger.ln_q.weight".into(), vec![th]);
    reads_whole("qwen25_vl.poem", &["layers=2", "size=3b"], &written(held));
}

#[test]
fn qwen3_vl_reads_qwen_s_release_whole() {
    // The 2B: dense, its head tied to the table.
    let (vocab, h, layers, hd, q, kv, inter) = (151_936, 2048, 2, 128, 16 * 128, 8 * 128, 6144);
    let (depth, th, ti, grid, deepstack) = (24, 1024, 4096, 48, 3);
    let mut held = Vec::new();
    let mut put = |name: String, shape: Vec<usize>| held.push((name, shape));
    let lm = "model.language_model.";
    put(format!("{lm}embed_tokens.weight"), vec![vocab, h]);
    put(format!("{lm}norm.weight"), vec![h]);
    for l in 0..layers {
        let n = format!("{lm}layers.{l}.");
        llama_layer(&mut put, &n, q, kv, h, inter);
        put(format!("{n}self_attn.q_norm.weight"), vec![hd]);
        put(format!("{n}self_attn.k_norm.weight"), vec![hd]);
    }
    let v = |leaf: &str| format!("model.visual.{leaf}");
    put(v("patch_embed.proj.weight"), vec![th, 3, 2, 16, 16]);
    put(v("patch_embed.proj.bias"), vec![th]);
    put(v("pos_embed.weight"), vec![grid * grid, th]);
    for l in 0..depth {
        let b = |leaf: &str| v(&format!("blocks.{l}.{leaf}"));
        biased(&mut put, b("norm1"), vec![th]);
        biased(&mut put, b("attn.qkv"), vec![3 * th, th]);
        biased(&mut put, b("attn.proj"), vec![th, th]);
        biased(&mut put, b("norm2"), vec![th]);
        biased(&mut put, b("mlp.linear_fc1"), vec![ti, th]);
        biased(&mut put, b("mlp.linear_fc2"), vec![th, ti]);
    }
    let merged = 4 * th;
    for (stem, norm) in (0..deepstack)
        .map(|i| (v(&format!("deepstack_merger_list.{i}")), merged))
        .chain([(v("merger"), th)])
    {
        biased(&mut put, format!("{stem}.norm"), vec![norm]);
        biased(&mut put, format!("{stem}.linear_fc1"), vec![merged, merged]);
        biased(&mut put, format!("{stem}.linear_fc2"), vec![h, merged]);
    }
    reads_whole("qwen3_vl.poem", &["layers=2", "size=2b"], &written(held));
}

#[test]
fn unlimited_ocr_reads_baidu_s_release_whole() {
    // The 3B cut to two layers and 16 routed experts: layer 0 dense, layer 1
    // the routed experts beside the shared ones.
    let (vocab, h, layers, dense_inter, experts) = (129_280, 1280, 2, 6848, 16);
    let (moe_inter, shared_inter) = (896, 1792);
    let (sam_inter, sam_depth, sam_global, clip_inter, clip_depth) =
        (3072, 12, [2, 5, 8, 11], 4096, 24);
    let mut held = Vec::new();
    let mut put = |name: String, shape: Vec<usize>| held.push((name, shape));
    put("model.embed_tokens.weight".into(), vec![vocab, h]);
    put("lm_head.weight".into(), vec![vocab, h]);
    put("model.norm.weight".into(), vec![h]);
    let mlp = |put: &mut dyn FnMut(String, Vec<usize>), stem: String, inter: usize| {
        put(format!("{stem}.gate_proj.weight"), vec![inter, h]);
        put(format!("{stem}.up_proj.weight"), vec![inter, h]);
        put(format!("{stem}.down_proj.weight"), vec![h, inter]);
    };
    for l in 0..layers {
        let n = |leaf: &str| format!("model.layers.{l}.{leaf}");
        put(n("input_layernorm.weight"), vec![h]);
        put(n("post_attention_layernorm.weight"), vec![h]);
        for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            put(n(&format!("self_attn.{proj}.weight")), vec![h, h]);
        }
        if l == 0 {
            mlp(&mut put, n("mlp"), dense_inter);
        } else {
            put(n("mlp.gate.weight"), vec![experts, h]);
            for e in 0..experts {
                mlp(&mut put, n(&format!("mlp.experts.{e}")), moe_inter);
            }
            mlp(&mut put, n("mlp.shared_experts"), shared_inter);
        }
    }
    let sam = |leaf: &str| format!("model.sam_model.{leaf}");
    biased(&mut put, sam("patch_embed.proj"), vec![768, 3, 16, 16]);
    put(sam("pos_embed"), vec![1, 64, 64, 768]);
    for i in 0..sam_depth {
        let b = |leaf: &str| sam(&format!("blocks.{i}.{leaf}"));
        let n = if sam_global.contains(&i) { 64 } else { 14 };
        biased(&mut put, b("norm1"), vec![768]);
        biased(&mut put, b("attn.qkv"), vec![3 * 768, 768]);
        put(b("attn.rel_pos_h"), vec![2 * n - 1, 64]);
        put(b("attn.rel_pos_w"), vec![2 * n - 1, 64]);
        biased(&mut put, b("attn.proj"), vec![768, 768]);
        biased(&mut put, b("norm2"), vec![768]);
        biased(&mut put, b("mlp.lin1"), vec![sam_inter, 768]);
        biased(&mut put, b("mlp.lin2"), vec![768, sam_inter]);
    }
    put(sam("neck.0.weight"), vec![256, 768, 1, 1]);
    biased(&mut put, sam("neck.1"), vec![256]);
    put(sam("neck.2.weight"), vec![256, 256, 3, 3]);
    biased(&mut put, sam("neck.3"), vec![256]);
    put(sam("net_2.weight"), vec![512, 256, 3, 3]);
    put(sam("net_3.weight"), vec![1024, 512, 3, 3]);
    let clip = |leaf: &str| format!("model.vision_model.{leaf}");
    // CLIP reads the SAM features, not pixels: the release's own patch
    // convolution is never read, and is left out here.
    put(clip("embeddings.class_embedding"), vec![1024]);
    put(
        clip("embeddings.position_embedding.weight"),
        vec![257, 1024],
    );
    biased(&mut put, clip("pre_layrnorm"), vec![1024]);
    for i in 0..clip_depth {
        let b = |leaf: &str| clip(&format!("transformer.layers.{i}.{leaf}"));
        biased(&mut put, b("layer_norm1"), vec![1024]);
        biased(&mut put, b("self_attn.qkv_proj"), vec![3 * 1024, 1024]);
        biased(&mut put, b("self_attn.out_proj"), vec![1024, 1024]);
        biased(&mut put, b("layer_norm2"), vec![1024]);
        biased(&mut put, b("mlp.fc1"), vec![clip_inter, 1024]);
        biased(&mut put, b("mlp.fc2"), vec![1024, clip_inter]);
    }
    biased(&mut put, "model.projector.layers".into(), vec![h, 2048]);
    put("model.image_newline".into(), vec![h]);
    put("model.view_seperator".into(), vec![h]);
    reads_whole(
        "unlimited_ocr.poem",
        &["experts=16", "layers=2", "size=3b"],
        &written(held),
    );
}
