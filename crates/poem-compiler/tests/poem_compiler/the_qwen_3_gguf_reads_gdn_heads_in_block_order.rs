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

// qwen35(size=tiny): 8 v-heads over 4 k-heads, two each. Block position `p` draws
// tiled head `(p % 2) * 4 + p / 2`.
const BLOCK_ORDER: &str = "indices: [0, 4, 1, 5, 2, 6, 3, 7]";

#[test]
fn in_ba_concatenates_beta_first() {
    let scratch = Scratch::new("qwen3-in-ba");
    let log = reads(&scratch, "qwen35(size=tiny).poem", &[arch("qwen35")], &[]);
    assert!(read_of(&log, "layers.0.gdn.in_b").contains("blk.0.ssm_beta.weight"));
    assert!(read_of(&log, "layers.0.gdn.in_a").contains("blk.0.ssm_alpha.weight"));
    let trace = poem_compiler::catalog::trace_of(
        "qwen35(size=tiny)",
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
    let tiled = reads(&scratch, "qwen35(size=tiny).poem", &[arch("qwen35")], &[]);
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
        "qwen35(size=tiny).poem",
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
    let plain = reads(
        &scratch,
        "qwen35(size=tiny).poem",
        &[arch("qwen3next")],
        &[],
    );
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
        let log = reads(&scratch, "qwen35(size=tiny).poem", &[arch(name)], &seed);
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
    let log = reads(
        &scratch,
        "qwen35(size=tiny).poem",
        &[arch("qwen3next")],
        &seed,
    );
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

/// Qwen3.5-0.8B's BF16 GGUF (`unsloth/Qwen3.5-0.8B-GGUF`), as its header
/// names and shapes its tensors: each weight the entry serves is there, at its
/// shape. Every fourth layer is full attention, the rest gated delta.
#[test]
fn a_published_gguf_holds_every_weight_its_entry_reads() {
    let every: Vec<u64> = (0..24).collect();
    let attention: Vec<u64> = (3..24).step_by(4).collect();
    let delta: Vec<u64> = (0..24).filter(|l| l % 4 != 3).collect();
    let rows: [(&str, &[u64], &[u64]); 20] = [
        ("attn_norm.weight", &[1024], &every),
        ("post_attention_norm.weight", &[1024], &every),
        ("ffn_down.weight", &[1024, 3584], &every),
        ("ffn_gate.weight", &[3584, 1024], &every),
        ("ffn_up.weight", &[3584, 1024], &every),
        ("ssm_a", &[16], &delta),
        ("ssm_conv1d.weight", &[6144, 4], &delta),
        ("ssm_dt.bias", &[16], &delta),
        ("ssm_alpha.weight", &[16, 1024], &delta),
        ("ssm_beta.weight", &[16, 1024], &delta),
        ("attn_qkv.weight", &[6144, 1024], &delta),
        ("attn_gate.weight", &[2048, 1024], &delta),
        ("ssm_norm.weight", &[128], &delta),
        ("ssm_out.weight", &[1024, 2048], &delta),
        ("attn_q.weight", &[4096, 1024], &attention),
        ("attn_k.weight", &[512, 1024], &attention),
        ("attn_v.weight", &[512, 1024], &attention),
        ("attn_q_norm.weight", &[256], &attention),
        ("attn_k_norm.weight", &[256], &attention),
        ("attn_output.weight", &[1024, 2048], &attention),
    ];
    let mut tensors = vec![
        ("token_embd.weight".to_string(), vec![248320, 1024], true),
        ("output_norm.weight".to_string(), vec![1024], true),
    ];
    for (name, shape, layers) in rows {
        tensors.extend(
            layers
                .iter()
                .map(|l| (format!("blk.{l}.{name}"), shape.to_vec(), true)),
        );
    }
    let scratch = Scratch::new("qwen35-0p8b-published");
    let src = sized_stating(&scratch.0.join("0p8b.gguf"), &[arch("qwen35")], &tensors);
    let holding = program("qwen35(size=d0p8b).poem").held_of(&src).unwrap();
    let holding = holding.expect("a format reads it");
    assert_eq!(holding.missed, None);
    assert_eq!(holding.held, holding.weights);
}

#[test]
fn a_routed_gguf_is_read_whole() {
    for (name, entry) in [
        (
            "qwen35moe",
            "qwen35(experts=16,layers=8,size=122b_a10b,vision=false).poem",
        ),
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
    let program = program("qwen35(drafter=mtp,size=d0p8b).poem");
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
    let program = program("qwen35(size=tiny).poem");
    let seed = ["token_embd.weight".to_string()];
    for (name, own) in [("qwen35", true), ("qwen3", false), ("llama", false)] {
        let scratch = Scratch::new(&format!("qwen3-gguf-{name}"));
        let (path, _) = sparse_by(&scratch.0, "tiny", &[arch(name)], &seed, |_| Ok(()));
        let src = ztensor_compat::index(&path).unwrap();
        let foreign = matches!(program.fits(&src), poem::star::Fit::Foreign);
        assert_eq!(foreign, !own, "{name}");
    }
}
