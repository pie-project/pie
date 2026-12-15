//! A program served as a deployment (`Deployment::of_program`): its entry
//! and a checkpoint, served as the checkpoint stores it; it traces, reads
//! the checkpoint and names what serves it as the older deployment of its
//! size at the checkpoint's dtype does.

use std::sync::Arc;

use poem::Platform;
use poem_compiler::catalog::Deployment;

use crate::a_program_serves_what_its_older_deployment_does::QWEN35_TINY;
use crate::equivalence::{Scratch, contract_difference, models, qwen35_hf};

fn program(entry: &str) -> poem::star::Program {
    poem::star::Program::open(&poem::star::Source::dir(models()), entry).unwrap()
}

#[test]
fn a_program_serves_its_checkpoint_as_its_older_deployment_does() {
    let dir = Scratch::new("served-tiny");
    let src = qwen35_hf(dir.path(), &QWEN35_TINY);
    let served = Deployment::of_program(
        program("qwen35_tiny.poem"),
        "default",
        &src,
        None,
        None,
        1,
        1,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    let older = poem_compiler::catalog::repository()
        .parse("qwen35-tiny-bf16-kv-bf16")
        .expect("the tiny package spells a bf16 deployment");

    let (was, is) = (
        older.recorded(Platform::Cuda).unwrap(),
        served.recorded(Platform::Cuda).unwrap(),
    );
    poem::star::same_lanes(&was, &is).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(poem_ir::canon::difference(&was, &is), None);
    let (was, is) = (
        older.contract(&src, Platform::Cuda).unwrap(),
        served.contract(&src, Platform::Cuda).unwrap(),
    );
    assert_eq!(contract_difference(&was, &is), None);
    served
        .try_trace(Platform::Cuda)
        .unwrap_or_else(|e| panic!("{e}"));

    // Served as stored: bf16 weights and kv, no part, its own name.
    assert_eq!(served.name, "default");
    assert_eq!(served.deploy.weights, older.deploy.weights);
    assert_eq!(served.deploy.kv, poem::Dtype::Bf16);
    assert!(
        served.deploy.parts.is_empty() && served.deploy.drafter.is_none(),
        "{:?} {:?}",
        served.deploy.parts,
        served.deploy.drafter
    );
    assert_eq!(served.model.id, "qwen35_tiny");
    assert_eq!(served.model.layers, 4);
    // Its vocabulary the logits' width, past the ids its tokenizer spells.
    assert_eq!(served.model.vocab, older.model.vocab);
    assert_eq!(served.model.vocab, 248_320);
    assert!(
        served.model.template.is_none(),
        "a driver assembles a program's turns"
    );
    assert!(served.try_generative().unwrap().is_none());
    assert!(served.image().unwrap().is_none());

    // Its stamp names its entry and a digest of every file it reads.
    assert_eq!(served.origin_name(), "qwen35_tiny.poem");
    assert_eq!(
        served.digest(),
        served.program().unwrap().program.digest().unwrap()
    );
    assert!(served.package().is_none());

    // Its kv is the deployment's to change; nothing else of it.
    let e4m3 = served.with(poem::star::Deploy {
        kv: poem::Dtype::E4m3,
        ..served.deploy.clone()
    });
    assert_eq!(e4m3.name, "default");
    assert_eq!(e4m3.program().unwrap().knobs.kv, Some(poem::Dtype::E4m3));
    assert!(Arc::ptr_eq(
        &e4m3.program().unwrap().program,
        &served.program().unwrap().program
    ));
}

#[test]
fn a_program_whose_checkpoint_holds_a_part_partly_is_refused() {
    let dir = Scratch::new("served-partial");
    let src = qwen35_hf(dir.path(), &QWEN35_TINY);
    // The 0.8B over the tiny checkpoint: its trunk is not the tiny's.
    assert!(
        Deployment::of_program(
            program("qwen35_d0p8b.poem"),
            "default",
            &src,
            None,
            None,
            1,
            1
        )
        .is_err()
    );
}

/// The 0.8B of `c` served as stored, against the older deployment `older`.
fn served_as(c: &crate::equivalence::Qwen35, older: &str, tag: &str) -> Deployment {
    let dir = Scratch::new(tag);
    let src = qwen35_hf(dir.path(), c);
    let served = Deployment::of_program(
        program("qwen35_d0p8b.poem"),
        "default",
        &src,
        None,
        None,
        1,
        1,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    let older = poem_compiler::catalog::deployment(older).expect("an older deployment");
    let (was, is) = (
        older.recorded(Platform::Cuda).unwrap(),
        served.recorded(Platform::Cuda).unwrap(),
    );
    poem::star::same_lanes(&was, &is).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(poem_ir::canon::difference(&was, &is), None);
    let (was, is) = (
        older.contract(&src, Platform::Cuda).unwrap(),
        served.contract(&src, Platform::Cuda).unwrap(),
    );
    assert_eq!(contract_difference(&was, &is), None);
    served
}

#[test]
fn a_checkpoint_shipping_a_trained_head_drafts_by_it_and_one_shipping_none_by_itself() {
    use crate::a_program_serves_what_its_older_deployment_does::QWEN35_D0P8B;
    // The 0.8B release, its MTP head held: served by default as `-mtp`.
    let release = crate::equivalence::Qwen35 {
        mtp: true,
        ..QWEN35_D0P8B
    };
    let with_head = served_as(
        &release,
        "qwen35-d0.8b-vision-mtp-bf16-kv-bf16",
        "served-head",
    );
    assert_eq!(with_head.deploy.drafter.as_deref(), Some("mtp"));
    // Without a head: it drafts by itself, as the deployment naming none.
    let by_itself = served_as(
        &QWEN35_D0P8B,
        "qwen35-d0.8b-vision-bf16-kv-bf16",
        "served-self",
    );
    assert_eq!(by_itself.deploy.drafter, None);
    let parts = by_itself.program().unwrap().knobs.parts.clone().unwrap();
    assert!(parts.contains("self"), "{parts:?}");
}

/// Where the end-to-end suite's sources are at hand: the released 0.8B,
/// which ships its MTP head, served by default by it.
#[test]
#[ignore = "reads the released checkpoint from the end-to-end suite's sources"]
fn the_released_0p8b_serves_its_mtp_head_by_default() {
    let home = std::env::var("HOME").unwrap_or_else(|_| "/root".to_string());
    let release = std::path::Path::new(&home).join(".cache/pie-e2e/sources/Qwen--Qwen3.5-0.8B");
    let src = ztensor_compat::index(release.join("model.safetensors-00001-of-00001.safetensors"))
        .unwrap();
    let served = Deployment::of_program(
        program("qwen35_d0p8b.poem"),
        "default",
        &src,
        None,
        None,
        1,
        1,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(served.deploy.drafter.as_deref(), Some("mtp"));
    assert_eq!(served.deploy.parts, ["vision"]);
}

fn target(weights: &[poem::Precision], kv: poem::Dtype) -> poem::star::Deploy {
    poem::star::Deploy {
        weights: weights.to_vec(),
        ..poem_compiler::catalog::one_rank(poem::Dtype::Bf16, kv)
    }
}

fn dtype_of(d: &Deployment, param: &str) -> poem::Dtype {
    let trace = d.recorded(Platform::Cuda).unwrap();
    trace
        .params
        .iter()
        .find(|p| p.name == param)
        .unwrap_or_else(|| panic!("no param `{param}`"))
        .dtype
}

#[test]
fn a_program_imported_to_a_target_lays_its_groups_out_as_its_model_says() {
    use poem::{Dtype, Precision};
    let d = Deployment::of_target(
        program("qwen35_d0p8b.poem"),
        target(&[Precision::of(Dtype::U4g64)], Dtype::Bf16),
    )
    .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(d.name, "qwen35_d0p8b");
    assert_eq!(d.origin_name(), "qwen35_d0p8b.poem");
    // Its projections and its table at the target, as the family states.
    assert_eq!(dtype_of(&d, "layers.3.attn.o_proj"), Dtype::U4g64);
    assert_eq!(dtype_of(&d, "embed"), Dtype::U4g64);
    // Naming no drafter or part: drafting by itself, as an older
    // deployment naming none did; no tower.
    let parts = d.program().unwrap().knobs.parts.clone().unwrap();
    assert_eq!(parts.into_iter().collect::<Vec<_>>(), ["self"]);
    assert!(d.deploy.parts.is_empty() && d.deploy.drafter.is_none());

    // Its tower and MTP head, named.
    let with = Deployment::of_target(
        program("qwen35_d0p8b.poem"),
        poem::star::Deploy {
            parts: vec!["vision".to_string()],
            drafter: Some("mtp".to_string()),
            ..target(&[Precision::of(Dtype::Bf16)], Dtype::E4m3)
        },
    )
    .unwrap_or_else(|e| panic!("{e}"));
    let parts = with.program().unwrap().knobs.parts.clone().unwrap();
    assert_eq!(parts.into_iter().collect::<Vec<_>>(), ["mtp", "vision"]);
    assert_eq!(with.program().unwrap().knobs.kv, Some(Dtype::E4m3));
}

#[test]
fn a_target_quantizes_activations_as_its_model_computes_over_what_it_holds() {
    use poem::{Dtype, Precision};
    let fp8 = Precision::ACTED
        .into_iter()
        .find(|p| p.dtype == Dtype::E4m3tile128)
        .unwrap();
    let d = Deployment::of_target(
        program("qwen36_35b_a3b_mini.poem"),
        target(&[fp8], Dtype::Bf16),
    )
    .unwrap_or_else(|e| panic!("{e}"));
    let acts = d
        .program()
        .unwrap()
        .program
        .target_acts(&d.program().unwrap().knobs)
        .unwrap();
    // Under block FP8 its table stays at the compute dtype.
    assert_eq!(dtype_of(&d, "embed"), Dtype::Bf16);
    assert_eq!(acts["proj"], poem_ir::ActQuant::E4m3 { gran: 128 });
    assert_eq!(acts["experts"], poem_ir::ActQuant::E4m3 { gran: 128 });
}

#[test]
fn a_target_the_program_cannot_lay_out_is_refused_by_name() {
    use poem::{Dtype, Precision};
    let refused = |entry: &str, deploy: poem::star::Deploy, says: &str| {
        let Err(why) = Deployment::of_target(program(entry), deploy) else {
            panic!("`{entry}` lays out a target it cannot")
        };
        assert!(why.0.contains(says), "{}", why.0);
    };
    let bf16 = || target(&[Precision::of(Dtype::Bf16)], Dtype::Bf16);
    refused(
        "qwen35_d0p8b.poem",
        poem::star::Deploy {
            parts: vec!["audio".to_string()],
            ..bf16()
        },
        "no part `audio`",
    );
    refused(
        "qwen35_d0p8b.poem",
        poem::star::Deploy {
            drafter: Some("dflash".to_string()),
            ..bf16()
        },
        "no drafter `dflash`",
    );
    refused(
        "qwen35_d0p8b.poem",
        poem::star::Deploy {
            tap: Some("hidden".to_string()),
            ..bf16()
        },
        "a tap",
    );
    refused(
        "qwen35_d0p8b.poem",
        target(
            &[Precision::of(Dtype::Bf16), Precision::of(Dtype::Nvfp4)],
            Dtype::Bf16,
        ),
        "one dtype",
    );
    // A dense size computes over no NVFP4 at W4A4: its model states none.
    let w4a4 = Precision::ACTED
        .into_iter()
        .find(|p| p.dtype == Dtype::Nvfp4)
        .unwrap();
    refused("qwen35_d0p8b.poem", target(&[w4a4], Dtype::Bf16), "at no");
}
