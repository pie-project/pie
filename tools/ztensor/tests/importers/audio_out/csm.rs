//! CSM: the backbone and depth decoder as Transformers' `CsmForConditionalGeneration`
//! names them, and the Mimi codec under `codec_model.`, its values zero.

use super::mimi::mimi;
use crate::common::{Tensors, program, reads_whole};

/// A Llama stack's layers and final norm under `p`: `n` layers of width
/// `h`, `q` and `kv` heads of `hd`, an MLP `inter` wide.
#[allow(clippy::too_many_arguments)]
fn llama(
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
        t.put(format!("{s}post_attention_layernorm.weight"), &[h]);
        t.linear(format!("{s}mlp.gate_proj"), inter, h);
        t.linear(format!("{s}mlp.up_proj"), inter, h);
        t.linear(format!("{s}mlp.down_proj"), h, inter);
    }
    t.put(format!("{p}norm.weight"), &[h]);
}

#[test]
fn csm_reads_a_release_whole() {
    let (vocab, text_vocab, hidden, books) = (256, 4096, 256, 4);
    let (depth_hidden, depth_inter) = (128, 256);
    let mut t = Tensors::new("");
    t.put("embed_text_tokens.weight", &[text_vocab, hidden]);
    t.put(
        "depth_decoder.model.embed_tokens.weight",
        &[books * vocab, hidden],
    );
    llama(&mut t, "backbone_model.", 2, hidden, 4, 2, 64, 512);
    t.linear("lm_head", vocab, hidden);
    t.linear(
        "depth_decoder.model.inputs_embeds_projector",
        depth_hidden,
        hidden,
    );
    llama(
        &mut t,
        "depth_decoder.model.",
        2,
        depth_hidden,
        2,
        1,
        64,
        depth_inter,
    );
    t.put(
        "depth_decoder.codebooks_head.weight",
        &[books - 1, depth_hidden, vocab],
    );
    mimi(&mut t, "codec_model.", &super::mimi::MINI);
    reads_whole("csm.poem", &["size=mini"], &t.release());
}

/// A frame's row is its codes alone, as the release embeds a frame: the
/// text table holds a row of zeros after the text's, the token such a row
/// names.
#[test]
fn csm_s_text_table_ends_in_a_row_for_a_frame() {
    let program = program("csm.poem", &["size=mini"]);
    let weights = program
        .declared_weights(&poem::star::Knobs::default())
        .expect("the miniature declares its weights");
    let table = weights
        .iter()
        .find(|w| w.name.starts_with("text_embed"))
        .expect("the miniature declares its text table");
    assert_eq!(table.shape, [4096 + 1, 256], "{}", table.name);
}
