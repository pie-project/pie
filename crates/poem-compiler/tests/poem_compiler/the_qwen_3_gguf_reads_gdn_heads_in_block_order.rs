//! A GGUF's GDN layers read into the order the scan pairs heads by: beta
//! and alpha each from its own tensor, joined into `in_ba` beta first, and a
//! qwen35 GGUF's tiled v-heads are gathered back into block order. No GGUF
//! spelling of a tower or an MTP head is settled: serving one is refused.

use crate::programs::program;
use crate::sparse_gguf::{Kv, Scratch, sized_stating, sparse_by};
use poem::Dtype;

/// What the program `entry` reads at bf16 of a GGUF stating `kvs`, `seed`
/// among the names it holds.
fn reads(dir: &Scratch, entry: &str, kvs: &[(&str, Kv)], seed: &[String]) -> Vec<String> {
    let program = program(entry);
    let knobs = poem::star::Knobs {
        compute: Some(Dtype::Bf16),
        parts: Some(Default::default()),
        ..poem::star::Knobs::default()
    };
    let tag = entry.trim_end_matches(".poem");
    sparse_by(&dir.0, tag, kvs, seed, |src| {
        program.import(src, poem::Platform::Metal, &knobs)
    })
    .1
}

fn arch(name: &str) -> (&'static str, Kv) {
    ("general.architecture", Kv::Str(name.into()))
}

/// The recorded read of `weight`.
fn read_of<'a>(log: &'a [String], weight: &str) -> &'a str {
    log.iter()
        .find(|r| r.contains(&format!("name: \"{weight}\"")))
        .unwrap_or_else(|| panic!("no read of `{weight}`"))
}

// qwen35_tiny: 8 v-heads over 4 k-heads, two each. Block position `p` draws
// tiled head `(p % 2) * 4 + p / 2`.
const BLOCK_ORDER: &str = "indices: [0, 4, 1, 5, 2, 6, 3, 7]";

#[test]
fn in_ba_concatenates_beta_first() {
    let scratch = Scratch::new("qwen3-in-ba");
    let log = reads(&scratch, "qwen35_tiny.poem", &[arch("qwen35")], &[]);
    assert!(read_of(&log, "layers.0.gdn.in_b").contains("blk.0.ssm_beta.weight"));
    assert!(read_of(&log, "layers.0.gdn.in_a").contains("blk.0.ssm_alpha.weight"));
    let trace = poem_compiler::catalog::trace_of(
        "qwen35_tiny",
        Dtype::Bf16,
        Dtype::Bf16,
        poem::Platform::Metal,
    );
    let joins = poem_compiler::catalog::lowering_of(&trace, 1).joins;
    let ba = joins
        .iter()
        .find(|j| j.name == "layers.0.gdn.in_ba")
        .expect("the compiler joins beta and alpha");
    assert_eq!(
        ba.legs,
        ["layers.0.gdn.in_b", "layers.0.gdn.in_a"],
        "beta first"
    );
}

#[test]
fn a_qwen35_gguf_gathers_its_tiled_heads_into_block_order() {
    let scratch = Scratch::new("qwen3-tiled");
    let tiled = reads(&scratch, "qwen35_tiny.poem", &[arch("qwen35")], &[]);
    let read = read_of(&tiled, "layers.0.gdn.dt_bias");
    assert!(
        read.contains(BLOCK_ORDER),
        "the tiled v-heads are gathered into block order: {read}"
    );
    assert!(
        read_of(&tiled, "layers.0.gdn.out_proj").contains("Gather"),
        "out_proj's tiled columns are gathered too"
    );
}

#[test]
fn a_v_grouped_gguf_keeps_its_folded_out_proj() {
    let scratch = Scratch::new("qwen3-v-grouped");
    let grouped = reads(
        &scratch,
        "qwen35_tiny.poem",
        &[
            arch("qwen35"),
            ("prism.hadamard.gdn_v_grouped", Kv::Bool(true)),
        ],
        &[],
    );
    assert!(read_of(&grouped, "layers.0.gdn.dt_bias").contains(BLOCK_ORDER));
    assert!(
        !read_of(&grouped, "layers.0.gdn.out_proj").contains("Gather"),
        "a Hadamard-folded out_proj is already in block order"
    );
}

#[test]
fn a_block_stored_gguf_is_read_as_stored() {
    let scratch = Scratch::new("qwen3-block");
    let plain = reads(&scratch, "qwen35_tiny.poem", &[arch("qwen3next")], &[]);
    assert!(!read_of(&plain, "layers.0.gdn.dt_bias").contains("Gather"));
    assert!(!read_of(&plain, "layers.0.gdn.out_proj").contains("Gather"));
}

#[test]
fn a_gguf_s_fused_projections_are_taken_apart() {
    let seed: Vec<String> = (0..3)
        .flat_map(|l| {
            ["ssm_in.weight", "ssm_beta_alpha.weight", "ssm_a"].map(|t| format!("blk.{l}.{t}"))
        })
        .collect();
    for name in ["qwen35", "qwen3next"] {
        let scratch = Scratch::new(&format!("qwen3-fused-{name}"));
        let log = reads(&scratch, "qwen35_tiny.poem", &[arch(name)], &seed);
        for (weight, from) in [
            ("in_qkv", "ssm_in.weight"),
            ("in_z", "ssm_in.weight"),
            ("in_b", "ssm_beta_alpha.weight"),
            ("in_a", "ssm_beta_alpha.weight"),
        ] {
            let read = read_of(&log, &format!("layers.0.gdn.{weight}"));
            assert!(read.contains(&format!("blk.0.{from}")), "{name}: {read}");
        }
    }
}

#[test]
fn qwen3_next_s_betas_and_alphas_are_taken_apart_head_by_head() {
    let seed: Vec<String> = (0..3).map(|l| format!("blk.{l}.ssm_ba.weight")).collect();
    let scratch = Scratch::new("qwen3-next-ba");
    let log = reads(&scratch, "qwen35_tiny.poem", &[arch("qwen3next")], &seed);
    for (weight, rows) in [
        ("in_b", "indices: [0, 1, 4, 5, 8, 9, 12, 13]"),
        ("in_a", "indices: [2, 3, 6, 7, 10, 11, 14, 15]"),
    ] {
        let read = read_of(&log, &format!("layers.0.gdn.{weight}"));
        assert!(
            read.contains("blk.0.ssm_ba.weight") && read.contains(rows),
            "{read}"
        );
    }
}

/// The names, shapes and architecture of published releases, read from their
/// files' headers: each weight the entry serves is there, at its shape.
#[test]
fn a_published_gguf_holds_every_weight_its_entry_reads() {
    let releases: Vec<serde_json::Value> =
        serde_json::from_str(include_str!("../fixtures/qwen35_gguf_headers.json")).unwrap();
    let scratch = Scratch::new("qwen3-published");
    for (i, release) in releases.iter().enumerate() {
        let file = release["file"].as_str().unwrap();
        let mut tensors = Vec::new();
        for t in release["tensors"].as_array().unwrap() {
            let name = t["name"].as_str().unwrap();
            let shape: Vec<u64> = serde_json::from_value(t["shape"].clone()).unwrap();
            match t["blocks"].as_array() {
                None => tensors.push((name.to_string(), shape, true)),
                Some(blocks) => tensors.extend(
                    blocks
                        .iter()
                        .map(|l| (format!("blk.{l}.{name}"), shape.clone(), true)),
                ),
            }
        }
        let facts = &release["facts"];
        let mut kvs = vec![arch(facts["general.architecture"].as_str().unwrap())];
        // What tells a Bonsai release from Qwen 3.5's own.
        if facts["prism.hadamard.block_size"].is_u64() {
            kvs.push(("prism.hadamard.sign_values", Kv::I32s(vec![1])));
            kvs.push(("prism.hadamard.gdn_v_grouped", Kv::Bool(true)));
        }
        let src = sized_stating(&scratch.0.join(format!("{i}.gguf")), &kvs, &tensors);
        let program = program(&format!("{}.poem", release["entry"].as_str().unwrap()));
        let holding = program.held_of(&src).unwrap();
        let holding = holding.unwrap_or_else(|| panic!("{file}: no format reads it"));
        assert_eq!(holding.missed, None, "{file}");
        assert_eq!(holding.held, holding.weights, "{file}");
    }
}

#[test]
fn a_routed_gguf_is_read_whole() {
    for (name, entry) in [
        ("qwen35moe", "qwen35_122b_a10b_mini.poem"),
        ("qwen3next", "qwen3_next_80b_a3b_mini.poem"),
    ] {
        let scratch = Scratch::new(&format!("qwen3-routed-{name}"));
        let log = reads(&scratch, entry, &[arch(name)], &[]);
        assert!(
            log.iter().any(|r| r.contains("blk.0.ffn_up_exps.weight")),
            "{entry} reads its banked experts"
        );
    }
}

#[test]
fn a_tower_or_mtp_head_asked_of_a_gguf_is_refused() {
    let scratch = Scratch::new("gguf-parts");
    let program = program("qwen35_d0p8b.poem");
    let knobs = poem::star::Knobs {
        compute: Some(Dtype::Bf16),
        parts: Some(Default::default()),
        ..poem::star::Knobs::default()
    };
    let (path, _) = sparse_by(&scratch.0, "d0p8b", &[arch("qwen35")], &[], |src| {
        program.import(src, poem::Platform::Metal, &knobs)
    });
    let src = ztensor_compat::index(&path).unwrap();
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
fn a_gguf_of_another_architecture_is_not_the_family_s() {
    let program = program("qwen35_tiny.poem");
    let seed = ["token_embd.weight".to_string()];
    for (name, own) in [("qwen35", true), ("qwen3", false), ("llama", false)] {
        let scratch = Scratch::new(&format!("qwen3-gguf-{name}"));
        let (path, _) = sparse_by(&scratch.0, "tiny", &[arch(name)], &seed, |_| Ok(()));
        let src = ztensor_compat::index(&path).unwrap();
        let foreign = matches!(program.fits(&src), poem::star::Fit::Foreign);
        assert_eq!(foreign, !own, "{name}");
    }
}
