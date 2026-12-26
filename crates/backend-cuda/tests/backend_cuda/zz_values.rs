//! TEMP, never to be laid: the Vulkan suite's ringed miniatures on CUDA, from the same planes.
use crate::common::{contract_of, miniature};
use backend_cuda::{Lane, Shell};
use poem::{Dtype, Platform, Request};
use poem_compiler::{Budget, catalog::Deployment};

#[path = "../../../backend-gpu/suite/zz_ringed.rs"]
mod ringed;

#[test]
fn zz_values() {
    if !crate::common::require_device() {
        return;
    }
    let dir = std::path::PathBuf::from(std::env::var("ZZ_DIR").unwrap());
    let fixtures = std::path::PathBuf::from(std::env::var("ZZ_FIXTURES").unwrap());
    for (family, args) in ringed::RINGED {
        let program = ringed::narrowed(family, args);
        let deploy = poem_compiler::catalog::one_rank(Dtype::Bf16, Dtype::Bf16);
        let trace = Deployment::of_target(program, deploy)
            .unwrap_or_else(|why| panic!("{}", why.0))
            .trace(Platform::Cuda);
        let floats = std::fs::read_dir(&fixtures)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .find(|path| {
                let name = path.file_name().unwrap().to_string_lossy().into_owned();
                name.starts_with(&format!("{family}-ringed")) && name.ends_with(".zt")
            })
            .expect("the Vulkan test wrote its planes first");
        let artifact = dir.join(format!("{family}.serving.zt"));
        drop(std::fs::remove_file(&artifact));
        checkpoint::testkit::artifact::import(
            &floats,
            &contract_of(&floats, &trace),
            &checkpoint::layout::Records::canonical(),
            &artifact,
        )
        .unwrap_or_else(|why| panic!("{family} imports: {why}"));
        let contract = contract_of(&artifact, &trace);
        let target = checkpoint::plan::StorageTarget::for_backend(
            checkpoint::types::BackendKind::Cuda,
            0,
            1,
        );
        let prospect = backend_cuda::weights::prospect(&trace, &contract, &artifact, target)
            .unwrap_or_else(|why| panic!("{why}"));
        let mut shell = Shell::load(backend_cuda::Boot {
            patches: backend_cuda::tune::patches(&trace, 4),
            residency: backend_cuda::experts::Plan::cut(&prospect.ranking),
            kv_budget: None,
            ..crate::common::boot(
                trace.clone(),
                &contract,
                &artifact,
                Budget::new(4, 256),
                256,
                4,
            )
        })
        .unwrap_or_else(|why| panic!("{family} loads: {why}"));
        for slot in 0..4 {
            shell.open(slot).unwrap();
        }
        let word = |rows: u32| trace.facts.word(&Request::new(rows, false));
        let mut bytes: Vec<u8> = Vec::new();
        let mut fresh: Vec<u8> = Vec::new();
        let mut held = [Vec::new(), Vec::new()];
        for fire in ringed::past_the_ring() {
            let lanes: Vec<Lane<'_>> = fire
                .iter()
                .map(|(slot, tokens)| Lane {
                    slot: *slot,
                    word: word(tokens.len() as u32),
                    tokens,
                })
                .collect();
            let out = shell
                .fire(&lanes)
                .unwrap_or_else(|why| panic!("{family}: {why}"));
            miniature::finite(&out);
            bytes.extend(out.iter().flatten().flat_map(|v| v.to_le_bytes()));
            for (slot, tokens) in &fire {
                held[*slot as usize].extend_from_slice(tokens);
                shell.open(3).unwrap();
                let whole = shell
                    .fire(&[Lane {
                        slot: 3,
                        word: word(held[*slot as usize].len() as u32),
                        tokens: &held[*slot as usize],
                    }])
                    .unwrap();
                fresh.extend(whole[0].iter().flat_map(|v| v.to_le_bytes()));
            }
        }
        std::fs::write(dir.join(format!("cuda-{family}-ringed.bin")), bytes).unwrap();
        std::fs::write(dir.join(format!("cuda-{family}-fresh.bin")), fresh).unwrap();
        drop(std::fs::remove_file(&artifact));
    }
}
