//! A GGUF, read by the Qwen 3.5 family's program as each older deployment
//! of its size reads it: over GGUFs that name the tensors without holding
//! them, the program asks of every builder what the older package asks, in
//! each of llama.cpp's spellings (v-heads tiled or in block order, a
//! v-grouped output, the GDN's projections fused or apart, `ssm_a` for its
//! logarithm, routed experts banked). No GGUF spelling of a tower or an MTP
//! head is settled: serving one from a GGUF is refused.

use crate::equivalence::{Precisions, gate_reads};
use crate::sparse_gguf::{Kv, Scratch, sparse};

fn arch(name: &str) -> (&'static str, Kv) {
    ("general.architecture", Kv::Str(name.into()))
}

/// Every older deployment of the model `id`, gated by `entry`'s reads of
/// the GGUF stating `kvs`, `seed` among its names: by the deployment's
/// precisions, and where it states one dtype, by it as the target.
fn gated(tag: &str, id: &str, entry: &str, kvs: &[(&str, Kv)], seed: &[String]) -> usize {
    let scratch = Scratch::new(tag);
    let path = sparse(&scratch.0, id, kvs, seed);
    let src = ztensor_compat::index(&path).unwrap();
    let mut gated = 0;
    for d in poem_compiler::catalog::repository()
        .deployments()
        .filter(|d| d.model.id == id)
    {
        let alike =
            gate_reads(&d.name, entry, &src, Precisions::Older).unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{}: {alike:?}", d.name);
        if d.deploy.weights.len() == 1 {
            gate_reads(&d.name, entry, &src, Precisions::Target).unwrap_or_else(|e| panic!("{e}"));
        }
        gated += 1;
    }
    gated
}

/// The names that make a GGUF of `layers` (an attention layer every
/// fourth) spell each GDN's projections fused, and `ssm_a`.
fn fused(layers: usize) -> Vec<String> {
    (0..layers)
        .filter(|l| l % 4 != 3)
        .flat_map(|l| {
            ["ssm_in.weight", "ssm_beta_alpha.weight", "ssm_a"].map(|t| format!("blk.{l}.{t}"))
        })
        .collect()
}

#[test]
fn a_qwen35_gguf_s_tiled_heads_are_read_as_its_older_deployments_read_them() {
    assert!(
        gated(
            "gguf-tiled",
            "qwen35-tiny",
            "qwen35_tiny.poem",
            &[arch("qwen35")],
            &[]
        ) > 0
    );
}

#[test]
fn a_gguf_in_block_order_is_read_as_stored() {
    assert!(
        gated(
            "gguf-block",
            "qwen35-tiny",
            "qwen35_tiny.poem",
            &[arch("qwen3next")],
            &[]
        ) > 0
    );
}

#[test]
fn a_v_grouped_gguf_keeps_its_output_as_its_older_deployments_do() {
    let kvs = [
        arch("qwen35"),
        ("prism.hadamard.gdn_v_grouped", Kv::Bool(true)),
    ];
    assert!(gated("gguf-grouped", "qwen35-tiny", "qwen35_tiny.poem", &kvs, &[]) > 0);
}

#[test]
fn a_gguf_s_fused_projections_are_taken_apart_as_its_older_deployments_do() {
    for name in ["qwen35", "qwen3next"] {
        assert!(
            gated(
                &format!("gguf-fused-{name}"),
                "qwen35-tiny",
                "qwen35_tiny.poem",
                &[arch(name)],
                &fused(4)
            ) > 0
        );
    }
}

#[test]
fn a_routed_gguf_is_read_as_its_older_deployments_read_it() {
    let entry = "qwen35_122b_a10b_mini.poem";
    assert!(
        gated(
            "gguf-routed",
            "qwen35-122b-a10b-mini",
            entry,
            &[arch("qwen35moe")],
            &[]
        ) > 0
    );
    let next = "qwen3_next_80b_a3b_mini.poem";
    assert!(
        gated(
            "gguf-next",
            "qwen3-next-80b-a3b-mini",
            next,
            &[arch("qwen3next")],
            &[]
        ) > 0
    );
}

#[test]
fn a_tower_or_mtp_head_asked_of_a_gguf_is_refused() {
    let scratch = Scratch::new("gguf-parts");
    let path = sparse(&scratch.0, "qwen35-d0.8b", &[arch("qwen35")], &[]);
    let src = ztensor_compat::index(&path).unwrap();
    let program = poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        "qwen35_d0p8b.poem",
    )
    .unwrap();
    let live = program.live_parts(&src).unwrap();
    assert!(
        !live.contains("vision") && !live.contains("mtp"),
        "{live:?}"
    );
    for part in ["vision", "mtp"] {
        let asked = [part.to_string()];
        let why = program
            .serving_parts(&src, Some(&asked), None)
            .expect_err("a part a GGUF holds none of is refused");
        assert!(
            format!("{why}").contains("holds none of its weights"),
            "{part}: {why}"
        );
    }
}

#[test]
fn the_family_reads_its_tokenizer_from_a_release_s_json_else_a_gguf_s_tables() {
    let program = poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        "qwen35_d2b.poem",
    )
    .unwrap();
    let candidates: Vec<&Vec<String>> = program
        .tokenizers()
        .values()
        .map(|(_, read)| read)
        .collect();
    assert_eq!(
        candidates,
        [&vec![
            "tokenizer.json".to_string(),
            "gguf:tokenizer.ggml".to_string()
        ]]
    );
}
