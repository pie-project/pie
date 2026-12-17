//! The text, protein and series encoders: each read whole from a release of
//! its miniature, named as its published release names its tensors.

use crate::common::{Tensors, reads_whole};

/// Transformers' `BertModel`, as `bert(size=mini)`'s release names it: two
/// layers at 256 wide, a 4096-id table.
#[test]
fn bert_reads_its_release_whole() {
    let (vocab, h, inter) = (4096, 256, 512);
    let mut t = Tensors::new("");
    t.put("embeddings.word_embeddings.weight", &[vocab, h]);
    t.put("embeddings.position_embeddings.weight", &[512, h]);
    t.put("embeddings.token_type_embeddings.weight", &[2, h]);
    t.norm("embeddings.LayerNorm", h);
    for l in 0..2 {
        let n = |leaf: &str| format!("encoder.layer.{l}.{leaf}");
        for x in ["query", "key", "value"] {
            t.biased(n(&format!("attention.self.{x}")), h, h);
        }
        t.biased(n("attention.output.dense"), h, h);
        t.norm(n("attention.output.LayerNorm"), h);
        t.biased(n("intermediate.dense"), inter, h);
        t.biased(n("output.dense"), h, inter);
        t.norm(n("output.LayerNorm"), h);
    }
    reads_whole("bert.poem", &["size=mini"], &t.release());
}
