//! Qwen 3.5 A3B's routed graph at toy widths, every layer attention: the
//! MoE micro the rank-group tests serve, a size they add to the family's
//! `SIZES`.

use poem::{Dtype, Platform};
use poem_ir::Trace;

const MICRO: &str = r#"
SIZES["micro"] = struct(
    vocab = 2048,
    hidden = 512,
    layers = 4,
    attn_every = 1,
    q_heads = 8,
    kv_heads = 2,
    head_dim = 64,
    rotary_dim = 64,
    theta = 10000000.0,
    k_heads = 8,
    v_heads = 8,
    k_dim = 64,
    v_dim = 64,
    conv_kernel = 4,
    norm_eps = 1e-6,
    tied = True,
    routed = True,
    experts = 32,
    top_k = 4,
    inter = 128,
    shared_inter = 128,
)
"#;

/// The trace of `qwen35(size=micro)`, [`MICRO`] added to the family held in
/// memory, every plane and its kv bf16, as one rank records it unlowered.
pub fn trace() -> Trace {
    use poem_compiler::catalog::{Deployment, one_rank, open_spelled};
    let models = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let mut files = poem::star::shared_files(&models).expect("the shared files are read");
    let family = std::fs::read_to_string(models.join("qwen35.poem")).expect("the family is read");
    files.retain(|(name, _)| name != "qwen35.poem");
    files.push(("qwen35.poem".to_string(), family + MICRO));
    let source = poem::star::Source::files(files).expect("the files are held");
    let program =
        open_spelled(&source, "qwen35(size=micro)").unwrap_or_else(|why| panic!("{}", why.0));
    Deployment::of_target(program, one_rank(Dtype::Bf16, Dtype::Bf16))
        .unwrap_or_else(|why| panic!("{}", why.0))
        .recorded(Platform::Cuda)
        .unwrap_or_else(|why| panic!("{}", why.0))
}
