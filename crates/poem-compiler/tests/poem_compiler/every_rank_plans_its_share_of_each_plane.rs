//! A program split over 2 and 4 ranks loads from its canonical artifact, which
//! holds each weight whole: each rank's load plans, and lands each plane its
//! trace reads at the shape the trace declares it, that rank's share. One
//! small program for each kind of cut a trace states.

use std::collections::BTreeMap;
use std::path::Path;

use checkpoint::plan::{StorageTarget, compile_streaming};
use checkpoint::types::BackendKind;
use poem::{Dtype, Platform, Weight};
use poem_compiler::catalog::Deployment;
use poem_compiler::testing::deployment;

/// `weights` in a file of `dir`, their bytes a hole of the file.
fn write(dir: &Path, weights: &[Weight]) {
    let (mut header, mut end) = (serde_json::Map::new(), 0u64);
    for w in weights {
        let (dtype, bytes) = match w.dtype {
            Dtype::Bf16 => ("BF16", 2),
            Dtype::F32 => ("F32", 4),
            other => panic!("`{}` is declared at {other:?}", w.name),
        };
        let start = end;
        end += w.shape.iter().product::<u64>() * bytes;
        header.insert(
            w.name.clone(),
            serde_json::json!({"dtype": dtype, "shape": w.shape, "data_offsets": [start, end]}),
        );
    }
    let header = serde_json::Value::Object(header).to_string();
    let head = [&(header.len() as u64).to_le_bytes(), header.as_bytes()].concat();
    let path = dir.join("model.safetensors");
    std::fs::write(&path, &head).expect("the header is written");
    let file = std::fs::File::options().write(true).open(&path);
    (file.and_then(|file| file.set_len(head.len() as u64 + end))).expect("the file is laid out");
}

/// The planes rank `rank` of `d`'s lands otherwise than its trace reads them.
fn misplanned(d: &Deployment, rank: u32, dir: &Path) -> Result<Vec<String>, String> {
    let (s, tp) = (d.program(), d.deploy.tp);
    let trace = d.try_trace(Platform::Cuda).map_err(|why| why.0)?;
    let src = checkpoint::file::snapshot::open(dir).expect("the file opens");
    let lowering = d.lowering(Platform::Cuda);
    let contract = (s.program)
        .import_own(&src, Platform::Cuda, &s.knobs, &lowering, &[], tp)
        .map_err(|why| why.to_string())?;
    let metadata = checkpoint::file::read::parse_metadata(dir).expect("the file reads");
    let target = StorageTarget::for_backend(BackendKind::Cuda, rank, tp);
    let plan = compile_streaming(&metadata, &contract, target).map_err(|why| why.to_string())?;
    let landed: BTreeMap<&str, Vec<u64>> = (plan.tensors.iter())
        .map(|t| (t.name.as_str(), t.shape.iter().map(|&d| d as u64).collect()))
        .collect();
    let wrong = trace.params.iter().filter_map(|param| {
        let got = landed.get(param.name.as_str());
        (got != Some(&param.shape))
            .then(|| format!("`{}` lands {got:?} for {:?}", param.name, param.shape))
    });
    Ok(wrong.collect())
}

#[test]
fn every_rank_plans_its_share_of_each_plane() {
    for program in [
        // Heads, a gate and an up joined, a vocabulary; two kv heads, fewer
        // than four ranks.
        "llama(size=mistral_7b_v0p1,layers=1,kv_heads=2)",
        // A query, key and value stored as one, joined with an MLP's rows.
        "falcon(size=11b,layers=1)",
        // Routed experts, and a recurrent layer's fused rows.
        "qwen35(size=a3b,layers=4)",
        // A latent attention's factors.
        "deepseek3(size=v3,layers=4)",
    ] {
        let one = deployment(&format!("{program}-bf16-kv-bf16"));
        let dir = tempfile::tempdir().expect("a directory");
        let s = one.program();
        let weights =
            (s.program.declared_weights(&s.knobs, &[])).expect("its weights are declared");
        write(dir.path(), &weights);
        for tp in [2, 4] {
            let d = deployment(&format!("{}-tp{tp}", one.name));
            for rank in 0..tp {
                let wrong = misplanned(&d, rank, dir.path());
                assert_eq!(wrong, Ok(Vec::new()), "{program}, rank {rank} of {tp}");
            }
        }
    }
}
