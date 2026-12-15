//! A program (`[model] spec`) serves the checkpoint it is given, as stored:
//! every lookup of its deployment by name finds it, its load traces it and
//! its contract reads the checkpoint by it, on one rank, its kv the config's.
//!
//! Its own binary, not a module of `tests/runtime`: it serves the process's
//! one program, which no other test may see.

use std::path::Path;

use checkpoint::file::write::Writer;
use checkpoint::serving::Stamp;
use engine::load::{Budgets, Residency};
use poem_ir::{Dtype, Platform};
use runtime::engine::load::{Overrides, contract_for, request};

const ENTRY: &str = r#"
load("./lib/checkpoints.poem", "read_weight")

def forward(s, inputs):
    output("logits", s.head(s.embed(inputs.tokens())))

def checkpoints(b, s):
    read_weight(b, s.embed, "embed.weight")
    read_weight(b, s.head, "head.weight")

MODEL = model(
    struct(embed = embed(64, 16), head = linear(16, 64), layers = [1, 2, 3]),
    forward,
    checkpoints = checkpoints,
)
"#;

fn checkpoint(dir: &Path) -> std::path::PathBuf {
    let path = dir.join("weights.zt");
    let mut writer = ztensor::Writer::create(&path).unwrap();
    for (name, shape) in [
        ("embed.weight", vec![64u64, 16]),
        ("head.weight", vec![64, 16]),
    ] {
        let bytes = vec![0u8; shape.iter().product::<u64>() as usize * 2];
        writer
            .add(name, shape, ztensor::Leaf::BF16, &bytes)
            .unwrap();
    }
    writer.finish().unwrap();
    path
}

fn spec(dir: &Path) -> String {
    let lib = dir.join("lib");
    std::fs::create_dir_all(&lib).unwrap();
    std::fs::write(
        lib.join("checkpoints.poem"),
        include_str!("../../../models/lib/checkpoints.poem"),
    )
    .unwrap();
    std::fs::write(
        lib.join("codec.poem"),
        include_str!("../../../models/lib/codec.poem"),
    )
    .unwrap();
    let entry = dir.join("tiny_lm.poem");
    std::fs::write(&entry, ENTRY).unwrap();
    entry.to_str().unwrap().to_string()
}

fn load(overrides: &Overrides, weights: &Path) -> anyhow::Result<engine::load::LoadRequest> {
    request(
        overrides,
        weights,
        Platform::Cuda,
        Budgets::default(),
        Residency::default(),
        0,
        1,
    )
}

/// The cases share the one program served, so they run in order.
#[test]
fn a_program_serves_the_checkpoint_it_is_given() {
    let home = tempfile::tempdir().unwrap();
    let spec = spec(home.path());
    let weights = checkpoint(home.path());

    let served = runtime::catalog::serve_program(&spec, &weights, None, None)
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(served.name, "tiny_lm");
    assert_eq!(served.origin_name(), "tiny_lm.poem");
    assert_eq!(served.model.layers, 3);
    assert_eq!(
        served.deploy.weights,
        vec![poem::Precision::from(Dtype::Bf16)]
    );

    // Every lookup by its name finds it.
    for found in [
        runtime::catalog::deployment("tiny_lm"),
        runtime::engine::load::deployment("tiny_lm").ok(),
        runtime::model::deployment_of("tiny_lm", &weights).ok(),
    ] {
        let found = found.expect("the program served is found by its name");
        assert_eq!(found.digest(), served.digest());
    }

    // It states no template: the host's builtin chat refuses it.
    let why = runtime::model::templated(&served).unwrap_err();
    assert!(format!("{why}").contains("serve it with a driver"), "{why}");
    let older = runtime::catalog::catalog()
        .parse("qwen35-tiny-bf16-kv-bf16")
        .unwrap();
    runtime::model::templated(&older).unwrap();

    // Its load traces it, and reads the checkpoint by it.
    let loaded = load(&Overrides::default(), &weights).unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(loaded.trace.name, "tiny_lm");
    let contract = contract_for(&loaded.trace, &weights).unwrap_or_else(|e| panic!("{e}"));
    assert!(contract.tensors.iter().any(|t| t.name == "embed"));

    // Its kv is the config's; its ranks one.
    let e4m3 = Overrides {
        kv: Some(Dtype::E4m3),
        ..Overrides::default()
    };
    load(&e4m3, &weights).unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(
        runtime::catalog::served_program().unwrap().deploy.kv,
        Dtype::E4m3
    );
    let two = Overrides {
        tp: Some(2),
        ..Overrides::default()
    };
    let why = load(&two, &weights).unwrap_err();
    assert!(format!("{why:#}").contains("one rank"), "{why:#}");

    // A stamped artifact serves by its stamp, not by a program.
    let artifact = home.path().join("stamped.zt");
    Writer::create_serving(
        &artifact,
        &Default::default(),
        Stamp::of("cuda", "qwen35-tiny-bf16-kv-bf16"),
    )
    .unwrap()
    .finish()
    .unwrap();
    let Err(why) = runtime::catalog::serve_program(&spec, &artifact, None, None) else {
        panic!("a stamped artifact is refused");
    };
    assert!(why.0.contains("package's artifact"), "{}", why.0);

    // An artifact a target of it was imported to serves as stored: its
    // objects state their formats, and its stamp names the entry alone.
    let imported = home.path().join("imported.zt");
    let mut writer = Writer::create_serving(
        &imported,
        &Default::default(),
        Stamp::of("cuda", "").with_package("tiny_lm.poem", ""),
    )
    .unwrap();
    for (id, name) in ["embed", "head"].into_iter().enumerate() {
        let decl = checkpoint::types::TensorDecl {
            id: checkpoint::types::TensorId(id as u32),
            name: name.to_string(),
            shape: vec![64, 16],
            encoding: checkpoint::types::Encoding::Raw(Dtype::Bf16),
            alignment: 256,
            visibility: checkpoint::types::Visibility::Public,
        };
        writer.plane_of(
            name,
            ztensor::format::plane_of::PlaneOf {
                format: Dtype::Bf16.spelling().to_string(),
                role: ztensor::format::plane_of::Role::Codes,
            },
        );
        writer.add_tensor(&decl, &vec![0u8; 64 * 16 * 2]).unwrap();
    }
    writer.finish().unwrap();
    let served = runtime::catalog::serve_program(&spec, &imported, None, Some(Platform::Cuda))
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(served.name, "tiny_lm");
    assert_eq!(
        served.deploy.weights,
        vec![poem::Precision::from(Dtype::Bf16)]
    );
    let loaded = load(&Overrides::default(), &imported).unwrap_or_else(|e| panic!("{e:#}"));
    let contract = contract_for(&loaded.trace, &imported).unwrap_or_else(|e| panic!("{e}"));
    assert!(contract.tensors.iter().any(|t| t.name == "head"));
    // The platform is the stamp's backend where the boot names none.
    runtime::catalog::serve_program(&spec, &imported, None, None).unwrap_or_else(|e| panic!("{e}"));
    // One imported from another entry is refused by name.
    let other = home.path().join("other.zt");
    Writer::create_serving(
        &other,
        &Default::default(),
        Stamp::of("cuda", "").with_package("qwen35_tiny.poem", ""),
    )
    .unwrap()
    .finish()
    .unwrap();
    let Err(why) = runtime::catalog::serve_program(&spec, &other, None, None) else {
        panic!("an artifact of another entry is refused");
    };
    assert!(why.0.contains("`qwen35_tiny.poem`"), "{}", why.0);

    // A spec naming no entry is refused.
    let Err(why) = runtime::catalog::serve_program("no_such_model", &weights, None, None) else {
        panic!("a spec naming no entry is refused");
    };
    assert!(why.0.contains("names no model entry"), "{}", why.0);
}

#[test]
fn a_server_serves_a_bare_entry_and_refuses_a_target_s_test_spelling() {
    let Err(why) = runtime::catalog::open_spec("qwen35_d0p8b-vision-bf16-kv-bf16") else {
        panic!("a server serves the catalog's test spelling of a target")
    };
    assert!(why.0.contains("test spelling"), "{}", why.0);
    assert!(why.0.contains("`qwen35_d0p8b`"), "{}", why.0);
}

#[test]
fn an_entry_with_no_models_beside_the_host_opens_as_this_build_embeds_it() {
    // A test binary has no models directory beside it, as a browser has none.
    let program = runtime::catalog::open_spec("qwen35_tiny").unwrap_or_else(|e| panic!("{}", e.0));
    assert_eq!(program.entry(), "qwen35_tiny.poem");
    assert_eq!(program.depth(), Some(4));
    let Err(why) = runtime::catalog::open_spec("no_such_entry") else {
        panic!("an entry this build embeds none of is refused");
    };
    assert!(why.0.contains("embeds none so named"), "{}", why.0);
}
