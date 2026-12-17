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
    let name = "qwen35(drafter=mtp,size=d0p8b)-vision-mtp-bf16-kv-e4m3";
    let d = catalog::deployment(name).expect("the spelling names a target");
    assert_eq!(d.name, name);
    assert_eq!(d.model.id, "qwen35(drafter=mtp,size=d0p8b)");
    assert_eq!(d.origin_name(), "qwen35.poem");
    assert_eq!(d.deploy.parts, ["vision"]);
    assert_eq!(d.deploy.drafter.as_deref(), Some("mtp"));
    assert_eq!(d.deploy.kv, Dtype::E4m3);
    // Spelled from its Deploy, and parsed back to it.
    assert_eq!(d.model.name(&d.deploy), name);
    assert_eq!(
        catalog::spelled_deploy("qwen35(drafter=mtp,size=d0p8b)", "vision-mtp-bf16-kv-e4m3")
            .as_ref(),
        Some(&d.deploy)
    );
    // No program's entry stem, no target.
    assert!(catalog::deployment("qwen35_d0p8c-bf16-kv-bf16").is_none());
}

#[test]
fn a_target_s_layers_cut_its_model_short_and_no_further() {
    let d = catalog::deployment("qwen35(size=d0p8b)-bf16-kv-bf16-l1").expect("a cut to one layer");
    assert_eq!(d.model.layers, 1);
    let trace = d.recorded(Platform::Cuda).unwrap();
    let held = |prefix: &str| trace.params.iter().any(|p| p.name.starts_with(prefix));
    assert!(held("layers.0."));
    assert!(!held("layers.1."));

    let deep = |layers: u32| {
        Deployment::of_target(
            poem_compiler::catalog::open_spelled(
                &poem::star::Source::dir(catalog::models_dir()),
                "qwen35(size=d0p8b).poem",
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
        ("qwen35", true),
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

#[test]
fn a_sweep_s_named_rows_are_the_targets_they_spell() {
    let names = [
        "qwen35(size=d9b)-u4g64-kv-bf16-tp2",
        "qwen35(size=d9b)-vision-u4g64-kv-bf16",
        "qwen35(drafter=mtp,size=d9b)-mtp-u4g64-kv-bf16",
        "qwen35(drafter=dflash,size=d9b)-dflash-u4g64-kv-bf16",
        "qwen35(drafter=eagle,size=d0p8b)-eagle-u4g64-kv-bf16",
        "qwen36_35b_a3b(drafter=dflash2)-dflash2-u4g64-kv-bf16",
        "qwen38_27b(drafter=dspark)-dspark-u4g64-kv-bf16",
    ];
    let rows: Vec<&Deployment> = catalog::rows(&names).collect();
    let found: Vec<&str> = rows.iter().map(|d| d.name.as_str()).collect();
    assert_eq!(found, names);
    assert_eq!(rows[0].deploy.tp, 2);
    assert_eq!(rows[1].deploy.parts, ["vision"]);
    assert_eq!(rows[3].deploy.drafter.as_deref(), Some("dflash"));
    // A row its program refuses is left out: it cuts no model to its depth.
    assert_eq!(
        catalog::rows(&["qwen35(size=d9b)-bf16-kv-bf16-l32"]).count(),
        0
    );
}

#[test]
#[should_panic(expected = "spells no target")]
fn a_sweep_s_row_that_spells_no_target_is_a_mistake() {
    let _ = catalog::rows(&["qwen35(size=d9b)-dflash3-u4g64-kv-bf16"]).count();
}
