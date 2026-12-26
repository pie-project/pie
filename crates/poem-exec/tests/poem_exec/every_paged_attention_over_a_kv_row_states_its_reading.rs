//! Every paged attention over a kv row in the catalog states how it reads
//! that row (`reads`), opened on CUDA: every engine lays its kv pools by
//! that reading, and a reading it names no heads from leaves the row laid
//! as one head of its whole width. Inkling 2's attention, under a relative bias and
//! returning its log-sum-exp, once stated none: CUDA laid its rows at a
//! head stride of 1024 for heads of 128, XLA refused the attention, and
//! no paged attention of the catalog was left unread but it.
//!
//! The rows' readers agree on the heads they state, as the probes require.
//!
//! How an attention reads its row does not hang on the model's depth, and
//! the catalog's paged attentions take few forms: the entries below hold
//! one each of every form the catalog states (by its bias, log-sum-exp,
//! selection, relative bias, mask, causality and window), each opened at
//! two layers where its program takes `layers` (else whole), on CUDA. (The
//! whole catalog was walked once, at full depth, on CUDA, Metal, Vulkan
//! and XLA: 112 entries, Inkling 2's attentions alone unread before.)

use std::collections::BTreeMap;

use poem_exec::store::kv::{reads, row_of};
use poem_ir::{Attn, Operation, Platform};

#[test]
fn every_paged_attention_over_a_kv_row_states_its_reading() {
    let mut unread = Vec::new();
    let mut disagree = Vec::new();
    let mut read = 0usize;
    for stem in [
        "deepseek4",
        "gemma2",
        "infix",
        "inkling",
        "inkling2",
        "mimi",
        "mimo2",
        "minimax_m3",
        "modernbert",
        "qwen3_embed",
        "smolvla",
    ] {
        let shallow = format!("{stem}(layers=2)-bf16-kv-bf16");
        let deployment = poem_compiler::catalog::deployment(&shallow)
            .or_else(|| poem_compiler::catalog::deployment(&format!("{stem}-bf16-kv-bf16")))
            .unwrap_or_else(|| panic!("the catalog lists `{stem}`"));
        let platform = Platform::Cuda;
        let trace = deployment
            .try_trace(platform)
            .unwrap_or_else(|why| panic!("`{stem}` traces on CUDA: {why:?}"));
        let mut heads: BTreeMap<usize, (u32, u32)> = BTreeMap::new();
        for node in &trace.nodes {
            let Operation::Attn(Attn::Paged {
                cache,
                head_dim,
                kv_heads,
                ..
            }) = &node.op
            else {
                continue;
            };
            let Some(row) = row_of(&trace, *cache) else {
                continue;
            };
            match reads(&node.op) {
                Some(reader) => {
                    read += 1;
                    assert_eq!(
                        (reader.kv_heads, reader.head_dim),
                        (Some(*kv_heads), *head_dim),
                        "{stem} on {platform:?}: a reading states its op's heads"
                    );
                }
                None => unread.push(format!("{stem} on {platform:?}: kv row {row}")),
            }
            let known = heads.entry(row).or_insert((*kv_heads, *head_dim));
            if *known != (*kv_heads, *head_dim) {
                disagree.push(format!(
                    "{stem} on {platform:?}: kv row {row} read as {known:?} and \
                     {kv_heads} x {head_dim}"
                ));
            }
        }
    }
    assert!(read > 0, "the catalog attends its kv rows");
    assert!(unread.is_empty(), "unread:\n{}", unread.join("\n"));
    assert!(disagree.is_empty(), "{}", disagree.join("\n"));
}
