//! A drafted block runs its drafter's stages alone. The trunk's compressed
//! pools close an entry over rows the trunk has run, and a drafted row is
//! none: no pool op of DeepSeek-V4.1's trunk holds for a lane that reads a
//! drafted block, where each holds for one that reads the trunk. Its 22
//! layers reach past the decoder's first, whose rows are fewer still.

use poem_ir::{Operands, Request};

#[test]
fn a_drafted_block_leaves_the_trunk_s_pools_alone() {
    let trace = poem_compiler::catalog::deployment(
        "deepseek4(size=v4p1_flash,layers=22)-dspark-bf16-kv-bf16",
    )
    .expect("the deployment")
    .try_trace(poem_ir::Platform::Cuda)
    .unwrap_or_else(|why| panic!("{}", why.0));
    let pooled = |reading: &str| {
        let word = (trace.facts).word(&Request::new(5, false).switched("reading", reading));
        let ran = trace.nodes.iter().filter(|node| {
            node.guard.holds(word) && Operands::name(&node.op).starts_with("attn.pool_")
        });
        ran.map(|node| Operands::name(&node.op)).collect::<Vec<_>>()
    };
    assert!(!pooled("trunk").is_empty(), "the trunk pools its rows");
    assert_eq!(pooled("draft"), Vec::<&str>::new());
}
