//! A windowed attention under a relative bias that returns its log-sum-exp
//! (Inkling 2's, whose blocks read it) is a reading of its cache this
//! engine dispatches: the load's probe states the cache's heads from it
//! (8 of 128), where it stated none and the pool took the row for one head
//! of its whole width, refusing the attention ("the head width 128 is not
//! the pool's head stride 1024").

use poem::Platform;

#[test]
fn inkling2_s_relative_bias_attention_states_its_cache_s_heads() {
    let name = "inkling2(layers=8)-bf16-kv-bf16";
    let deployment = poem_compiler::catalog::deployment(name).expect("the deployment is listed");
    let trace = deployment.trace(Platform::Xla);
    let facts = backend_xla::store::kv::probe(&trace).expect("the probe reads the trace");
    let full: Vec<_> = (trace.nodes.iter())
        .filter_map(|node| match &node.op {
            poem_ir::Operation::Attn(poem_ir::Attn::Paged {
                cache,
                rel: Some(_),
                lse: Some(_),
                ..
            }) => backend_xla::store::kv::row_of(&trace, *cache),
            _ => None,
        })
        .collect();
    assert!(
        !full.is_empty(),
        "{name} reads a cache under a relative bias"
    );
    for row in full {
        let seat = facts.rows[row].expect("the cache's heads are stated");
        assert_eq!((seat.kv_heads, seat.head_dim), (8, 128), "cache row {row}");
    }
}
