//! A deployment's name past its model's id is its [`Deploy`] spelled
//! (`Display`), and parsed back to it: one grammar, so the two never
//! drift. The test spelling of a program's target, `{entry stem}-{deploy}`,
//! is the catalog's for a caller naming a traced model, not a slug.

use poem::Dtype;
use poem::star::Deploy;
use poem_compiler::catalog::{self, Deployment, one_rank};
use poem_ir::Platform;

#[test]
fn every_listed_deployment_s_name_is_its_deploy_spelled_and_parsed_back() {
    let mut seen = 0;
    for d in catalog::deployments() {
        assert_eq!(d.model.name(&d.deploy), d.name);
        let rest = d
            .name
            .strip_prefix(&format!("{}-", d.model.id))
            .unwrap_or_else(|| panic!("`{}` starts with no `{}-`", d.name, d.model.id));
        // Its parts in the model's order, as the name spells them.
        let ordered = Deploy {
            parts: d
                .model
                .parts
                .iter()
                .filter(|p| d.deploy.parts.contains(p))
                .cloned()
                .collect(),
            ..d.deploy.clone()
        };
        assert_eq!(rest, ordered.to_string(), "{}", d.name);
        assert_eq!(d.model.parse(rest).as_ref(), Some(&ordered), "{}", d.name);
        seen += 1;
    }
    assert!(seen > 0);
}

#[test]
fn a_program_s_target_is_spelled_by_its_entry_and_its_deploy() {
    let name = "qwen35_d0p8b-vision-mtp-bf16-kv-e4m3";
    let d = catalog::deployment(name).expect("the spelling names a target");
    assert_eq!(d.name, name);
    assert_eq!(d.model.id, "qwen35_d0p8b");
    assert_eq!(d.origin_name(), "qwen35_d0p8b.poem");
    assert_eq!(d.deploy.parts, ["vision"]);
    assert_eq!(d.deploy.drafter.as_deref(), Some("mtp"));
    assert_eq!(d.deploy.kv, Dtype::E4m3);
    // Spelled from its Deploy, and parsed back to it.
    assert_eq!(d.model.name(&d.deploy), name);
    assert_eq!(
        catalog::spelled_deploy("qwen35_d0p8b", "vision-mtp-bf16-kv-e4m3").as_ref(),
        Some(&d.deploy)
    );
    // No program's entry stem, no target.
    assert!(catalog::deployment("qwen35_d0p8c-bf16-kv-bf16").is_none());
}

#[test]
fn a_target_s_layers_cut_its_model_short_and_no_further() {
    let d = catalog::deployment("qwen35_d0p8b-bf16-kv-bf16-l1").expect("a cut to one layer");
    assert_eq!(d.model.layers, 1);
    let trace = d.recorded(Platform::Cuda).unwrap();
    let held = |prefix: &str| trace.params.iter().any(|p| p.name.starts_with(prefix));
    assert!(held("layers.0."));
    assert!(!held("layers.1."));

    let deep = |layers: u32| {
        Deployment::of_target(
            poem::star::Program::open(
                &poem::star::Source::dir(catalog::REPOSITORY),
                "qwen35_d0p8b.poem",
            )
            .unwrap(),
            Deploy {
                layers: Some(layers),
                ..one_rank(Dtype::Bf16, Dtype::Bf16)
            },
        )
    };
    for layers in [0, 24, 25] {
        let Err(why) = deep(layers) else {
            panic!("a cut to {layers} of 24 layers")
        };
        assert!(why.0.contains("a cut keeps fewer"), "{}", why.0);
    }
}

#[test]
fn every_program_is_an_entry_a_sweep_reaches() {
    let entries = catalog::entries();
    for (stem, is) in [
        ("qwen35_d0p8b", true),
        // A package, and no file of the library.
        ("qwen3", false),
        ("codec", false),
    ] {
        assert_eq!(entries.iter().any(|e| e == stem), is, "`{stem}`");
    }
    let formats = [(Dtype::Bf16, Dtype::Bf16), (Dtype::U4g64, Dtype::Bf16)];
    let targets: Vec<&Deployment> = catalog::targets(&formats).collect();
    for stem in entries {
        assert!(targets.iter().any(|d| d.model.id == *stem), "`{stem}`");
    }
    for d in targets {
        // Found by the name a sweep reports it under.
        let found = catalog::deployment(&d.name).expect("a target is spelled");
        assert!(std::ptr::eq(found, d), "{}", d.name);
    }
}
