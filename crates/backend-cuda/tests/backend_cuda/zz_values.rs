//! TEMP: the Vulkan suite's ringed miniatures on CUDA, from the same planes.
use crate::common::{contract_of, miniature};
use backend_cuda::{Lane, Shell};
use poem::{Dtype, Platform, Request};
use poem_compiler::{Budget, catalog::Deployment};

#[path = "../../../backend-gpu/suite/zz_ringed.rs"]
mod ringed;

/// The file of float planes the Vulkan suite wrote under `stem` and a digest.
fn planes(dir: &std::path::Path, stem: &str) -> std::path::PathBuf {
    std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find(|path| {
            let name = path.file_name().unwrap().to_string_lossy();
            name.starts_with(stem) && name.ends_with(".zt") && !name.ends_with(".serving.zt")
        })
        .unwrap_or_else(|| panic!("no planes `{stem}*`"))
}

#[test]
fn zz_values() {
    if !crate::common::require_device() {
        return;
    }
    let dir = std::path::PathBuf::from(std::env::var("ZZ_DIR").unwrap());
    let fixtures = std::path::PathBuf::from(std::env::var("ZZ_FIXTURES").unwrap());
    let ringed = ringed::RINGED.map(|(family, args)| (family, args, "ringed"));
    let others = ringed::OTHERS;
    for (family, args, tag) in (ringed.into_iter().chain(others)).chain([ringed::FLOORED]) {
        if std::env::var("ZZ_ONLY").is_ok_and(|only| only != format!("{family}-{tag}")) {
            continue;
        }
        let run = std::panic::AssertUnwindSafe(|| {
            let program = ringed::narrowed(family, args);
            let deploy = poem_compiler::catalog::one_rank(Dtype::Bf16, Dtype::Bf16);
            // Its products apart, as the planes are written.
            let mut trace = Deployment::of_target(program, deploy)
                .unwrap_or_else(|why| panic!("{}", why.0))
                .recorded(Platform::Cuda)
                .unwrap_or_else(|why| panic!("{}", why.0));
            poem_compiler::shard::infer::resolve(&mut trace, 1);
            let floats = planes(&fixtures, &format!("{family}-{tag}-"));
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
            std::fs::write(dir.join(format!("cuda-{family}-{tag}.bin")), bytes).unwrap();
            std::fs::write(dir.join(format!("cuda-{family}-{tag}-fresh.bin")), fresh).unwrap();
            drop(std::fs::remove_file(&artifact));
        });
        println!(
            "zz {family}-{tag} {}",
            if std::panic::catch_unwind(run).is_ok() {
                "landed"
            } else {
                "FAILED"
            }
        );
    }
}

#[test]
fn zz_marks() {
    drop(tracing::subscriber::set_global_default(Said));
    use backend_cuda::{Media, Seated};
    if !crate::common::require_device() {
        return;
    }
    let dir = std::path::PathBuf::from(std::env::var("ZZ_DIR").unwrap());
    let fixtures = std::path::PathBuf::from(std::env::var("ZZ_FIXTURES").unwrap());
    let deploy = poem::star::Deploy {
        parts: vec!["vision".to_string()],
        ..poem_compiler::catalog::one_rank(Dtype::Bf16, Dtype::Bf16)
    };
    let model = ringed::MARKED;
    let trace = poem_compiler::catalog::traced(model, &deploy, model, Platform::Cuda)
        .unwrap_or_else(|why| panic!("{}", why.0));
    let floats = planes(&fixtures, &format!("{model}-marks-"));
    let artifact = dir.join("marks.serving.zt");
    drop(std::fs::remove_file(&artifact));
    checkpoint::testkit::artifact::import(
        &floats,
        &contract_of(&floats, &trace),
        &checkpoint::layout::Records::canonical(),
        &artifact,
    )
    .unwrap_or_else(|why| panic!("imports: {why}"));
    let contract = contract_of(&artifact, &trace);
    let mut shell = Shell::load(backend_cuda::Boot {
        patches: backend_cuda::tune::patches(&trace, 4),
        kv_budget: None,
        ..crate::common::boot(
            trace.clone(),
            &contract,
            &artifact,
            Budget::new(4, 512),
            512,
            4,
        )
    })
    .unwrap_or_else(|why| panic!("loads: {why}"));
    for slot in 0..4 {
        shell.open(slot).unwrap();
    }
    let mut bytes: Vec<u8> = Vec::new();
    for (at, fire) in ringed::pictured().into_iter().enumerate() {
        println!("zz fire {at}: {} lanes", fire.len());
        let media: Vec<_> = (fire.iter().enumerate())
            .filter_map(|(lane, (_, _, still))| still.as_ref().map(|still| (lane, still)))
            .map(|(lane, still)| Media {
                lane: lane as u32,
                rows: &[4096],
                patches: &still.patches,
                routes: &still.routes,
                positions: &still.positions,
                grids: &[1, 64, 64],
                token_positions: &[],
                marks: if std::env::var_os("ZZ_UNMARKED").is_some() {
                    &[]
                } else {
                    &still.marks
                },
                ends: &[],
                runs: &[],
                places: &[],
            })
            .collect();
        let seated: Vec<_> = (fire.iter())
            .map(|(slot, tokens, still)| {
                Seated::of(Lane {
                    slot: *slot,
                    word: trace.facts.word(
                        &Request::new(tokens.len() as u32, false).with_media(still.is_some()),
                    ),
                    tokens,
                })
            })
            .collect();
        let out = shell
            .fire_media(&seated, &[], &media)
            .unwrap_or_else(|why| panic!("{why}"));
        bytes.extend(out.iter().flatten().flat_map(|v| v.to_le_bytes()));
    }
    std::fs::write(dir.join("cuda-marks.bin"), bytes).unwrap();
    drop(std::fs::remove_file(&artifact));
}

/// Prints a load's own log lines.
struct Said;

impl tracing::Subscriber for Said {
    fn enabled(&self, meta: &tracing::Metadata<'_>) -> bool {
        meta.target().starts_with("backend_cuda") && *meta.level() <= tracing::Level::DEBUG
    }
    fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }
    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn event(&self, event: &tracing::Event<'_>) {
        struct Line(String);
        impl tracing::field::Visit for Line {
            fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
                self.0 += &format!(" {}={value:?}", field.name());
            }
        }
        let mut line = Line(String::new());
        event.record(&mut line);
        println!("zzlog {}{}", event.metadata().target(), line.0);
    }
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
}
