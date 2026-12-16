//! Five published GGUFs of the Qwen 3 families, by the names, shapes and
//! architecture their headers state (`tests/fixtures/qwen35_gguf_headers.json`,
//! read from the files on the Hub): each holds every weight its entry reads.

use crate::programs::program;
use crate::sparse_gguf::{Kv, Scratch, sized_stating};

fn arch(name: &str) -> (&'static str, Kv) {
    ("general.architecture", Kv::Str(name.into()))
}

#[test]
fn every_published_gguf_holds_every_weight_its_entry_reads() {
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
