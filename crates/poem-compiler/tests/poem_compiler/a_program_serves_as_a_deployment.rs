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
    assert_eq!(served.model.template.format, "raw");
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
