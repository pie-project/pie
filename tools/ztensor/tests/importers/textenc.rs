//! An encoder-decoder text family (T5): read whole from a release of a
//! published size cut to a few layers, named as that release names its
//! tensors.

use crate::common::{Tensors, reads_whole};

/// `T5ForConditionalGeneration`, as `t5(size=flan_base)`'s release names it,
/// cut to two layers each side at 768 wide, the first layer's relative bias
/// shared, its head the shared table.
#[test]
fn t5_reads_its_release_whole() {
    let (vocab, d, heads, ff) = (32128, 768, 12, 2048);
    let inner = heads * 64;
    let mut t = Tensors::new("");
    t.put("shared.weight", &[vocab, d]);
    for side in ["encoder", "decoder"] {
        for l in 0..2 {
            let n = |sub: usize, leaf: &str| format!("{side}.block.{l}.layer.{sub}.{leaf}");
            t.put(n(0, "layer_norm.weight"), &[d]);
            for x in ["q", "k", "v"] {
                t.linear(n(0, &format!("SelfAttention.{x}")), inner, d);
            }
            t.linear(n(0, "SelfAttention.o"), d, inner);
            if l == 0 {
                t.put(
                    n(0, "SelfAttention.relative_attention_bias.weight"),
                    &[32, heads],
                );
            }
            let mut ffn = 1;
            if side == "decoder" {
                t.put(n(1, "layer_norm.weight"), &[d]);
                for x in ["q", "k", "v"] {
                    t.linear(n(1, &format!("EncDecAttention.{x}")), inner, d);
                }
                t.linear(n(1, "EncDecAttention.o"), d, inner);
                ffn = 2;
            }
            t.put(n(ffn, "layer_norm.weight"), &[d]);
            t.linear(n(ffn, "DenseReluDense.wi_0"), ff, d);
            t.linear(n(ffn, "DenseReluDense.wi_1"), ff, d);
            t.linear(n(ffn, "DenseReluDense.wo"), d, ff);
        }
        t.put(format!("{side}.final_layer_norm.weight"), &[d]);
    }
    reads_whole("t5.poem", &["layers=2", "size=flan_base"], &t.release());
}
