//! A program (`[model] arch`) serves the checkpoint it is given, as stored:
//! every lookup of its deployment by name finds it, its load traces it and
//! its contract reads the checkpoint by it, on one rank, its kv the config's.
//!
//! Its own binary, not a module of `tests/runtime`: it serves the process's
//! one program, which no other test may see.

use std::path::Path;

use checkpoint::file::write::Writer;
use checkpoint::layout::Records;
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

def model():
    return program(
    struct(embed = embed(64, 16), head = linear(16, 64), layers = [1, 2, 3]),
    forward,
    checkpoints = checkpoints,
)
"#;

/// A release of `tiny_lm`'s two weights, as a safetensors file names them.
fn checkpoint(dir: &Path) -> std::path::PathBuf {
    let release = dir.join("release");
    std::fs::create_dir_all(&release).unwrap();
    let bytes = 64 * 16 * 2;
    let header = format!(
        r#"{{"embed.weight":{{"dtype":"BF16","shape":[64,16],"data_offsets":[0,{bytes}]}},"head.weight":{{"dtype":"BF16","shape":[64,16],"data_offsets":[{bytes},{}]}}}}"#,
        2 * bytes
    );
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header.as_bytes());
    file.extend(std::iter::repeat_n(0u8, 2 * bytes));
    std::fs::write(release.join("model.safetensors"), file).unwrap();
    release
}

fn spec(dir: &Path) -> runtime::arch::Arch {
    let lib = dir.join("lib");
    std::fs::create_dir_all(&lib).unwrap();
    std::fs::write(
        lib.join("checkpoints.poem"),
        include_str!("../../../importers/lib/codec.poem"),
    )
    .unwrap();
    let entry = dir.join("tiny_lm.poem");
    std::fs::write(&entry, ENTRY).unwrap();
    runtime::arch::Arch::new(entry.to_str().unwrap(), poem::Args::new())
}

/// A canonical artifact of `tiny_lm`'s weights `names`.
fn write_artifact(path: &Path, names: &[&str]) {
    let mut writer =
        Writer::create_serving(path, &Default::default(), Records::canonical()).unwrap();
    for (id, name) in names.iter().enumerate() {
        let decl = checkpoint::types::TensorDecl {
            id: checkpoint::types::TensorId(id as u32),
            name: name.to_string(),
            shape: vec![64, 16],
            encoding: checkpoint::types::Encoding::Raw(Dtype::Bf16),
            alignment: 256,
            visibility: checkpoint::types::Visibility::Public,
        };
        writer.add_tensor(&decl, &vec![0u8; 64 * 16 * 2]).unwrap();
    }
    writer.finish().unwrap();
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

    // With no program served, an artifact names none: the boot states the
    // one that reads it. A release is no artifact.
    let named = home.path().join("tiny_lm.cuda.zt");
    write_artifact(&named, &["embed", "head"]);
    let why = load(&Overrides::default(), &named).unwrap_err();
    assert!(format!("{why:#}").contains("`[model] arch`"), "{why:#}");
    let why = load(&Overrides::default(), &weights).unwrap_err();
    assert!(format!("{why:#}").contains("no `.zt` artifact"), "{why:#}");

    let served = runtime::catalog::serve_program(&spec, &weights, None, &[])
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

    // A release, though a program reads it, does not load: pie serves
    // `.zt` artifacts alone.
    let why = load(&Overrides::default(), &weights).unwrap_err();
    assert!(format!("{why:#}").contains("no `.zt` artifact"), "{why:#}");
    let why = load(&Overrides::default(), home.path()).unwrap_err();
    assert!(format!("{why:#}").contains("no `.zt` artifact"), "{why:#}");
    // A `.zt` is a container of tensors the program binds by name, as
    // their types state them: one another writer wrote serves.
    let plain = home.path().join("plain.zt");
    let mut writer = ztensor::Writer::create(&plain).unwrap();
    for name in ["embed", "head"] {
        writer
            .add(name, vec![64, 16], ztensor::Leaf::BF16, &[0u8; 64 * 16 * 2])
            .unwrap();
    }
    writer.finish().unwrap();
    runtime::catalog::serve_program(&spec, &plain, Some(Platform::Cuda), &[])
        .unwrap_or_else(|e| panic!("{e}"));
    // One lacking a tensor the program reads is refused by its name.
    let short = home.path().join("short.zt");
    write_artifact(&short, &["embed"]);
    let Err(why) = runtime::catalog::serve_program(&spec, &short, Some(Platform::Cuda), &[]) else {
        panic!("an artifact lacking a weight is refused");
    };
    assert!(why.0.contains("head"), "{}", why.0);

    // An artifact a target of it was imported to serves as stored.
    let imported = home.path().join("imported.zt");
    write_artifact(&imported, &["embed", "head"]);
    let served = runtime::catalog::serve_program(&spec, &imported, Some(Platform::Cuda), &[])
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(served.name, "tiny_lm");
    assert_eq!(
        served.deploy.weights,
        vec![poem::Precision::from(Dtype::Bf16)]
    );
    // Its load traces it, and reads the artifact by it; the contract of a
    // release is refused.
    let loaded = load(&Overrides::default(), &imported).unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(loaded.trace.name, "tiny_lm");
    let contract = contract_for(&loaded.trace, &imported).unwrap_or_else(|e| panic!("{e}"));
    assert!(contract.tensors.iter().any(|t| t.name == "head"));
    let why = contract_for(&loaded.trace, &weights).unwrap_err();
    assert!(why.contains("no `.zt` artifact"), "{why}");
    // Its kv is the config's.
    let e4m3 = Overrides {
        kv: Some(Dtype::E4m3),
        ..Overrides::default()
    };
    load(&e4m3, &imported).unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(
        runtime::catalog::served_program().unwrap().deploy.kv,
        Dtype::E4m3
    );
    // An artifact is laid out for the platform it is served on, which the
    // boot names.
    let Err(why) = runtime::catalog::serve_program(&spec, &imported, None, &[]) else {
        panic!("an artifact served on no platform is refused");
    };
    assert!(why.0.contains("the boot names none"), "{}", why.0);
    // It registers with no template: a driver assembles its turns, and the
    // host's chat, tools and grammars refuse it by name.
    runtime::catalog::serve_program(&spec, &weights, None, &[]).unwrap_or_else(|e| panic!("{e}"));
    runtime::model::register(
        "tiny_lm".to_string(),
        "tiny_lm",
        poem_ir::Facts::default(),
        Vec::new(),
        poem_ir::LaneClasses::default(),
        16,
        runtime::model::RsCaps {
            state_size: 0,
            buffer_page_size: 16,
            window_state: false,
            ring_cut: None,
        },
        runtime::model::EtaCaps {
            has_attn_page_mask: false,
            pages_per_lane: false,
            hold_for_arrivals: false,
            has_lora: false,
            adapter_attachments: false,
            rs_snapshots: 0,
            step_snapshots: 0,
            budget: eta_ir::validate::Budget {
                room_bytes: 1 << 20,
                submit: None,
            },
        },
        home.path().to_path_buf(),
        // A tokenizer it carries: the host would build a template over it,
        // where the model stated one.
        &runtime::model::ModelMetadata {
            tokenizer: Some(
                tokenizer::Tokenizer::from_vocab(
                    &(0..64).map(|i| format!("t{i}")).collect::<Vec<_>>(),
                )
                .to_canonical()
                .unwrap()
                .objects()
                .into_iter()
                .map(|(name, bytes)| (name.to_string(), bytes.to_vec()))
                .collect(),
            ),
            config: Vec::new(),
            weights: None,
        },
    )
    .unwrap_or_else(|e| panic!("a program's deployment registers: {e:#}"));

    // An architecture naming no model is refused.
    let none = runtime::arch::Arch::new("no_such_model.poem", poem::Args::new());
    let Err(why) = runtime::catalog::serve_program(&none, &weights, None, &[]) else {
        panic!("an architecture naming no model is refused");
    };
    assert!(
        why.0.contains("no installed model is so named"),
        "{}",
        why.0
    );
}

#[test]
fn a_server_serves_a_bare_entry_and_refuses_a_target_s_test_spelling() {
    let Err(why) = runtime::catalog::open_spec("qwen35(size=d0p8b)-vision-bf16-kv-bf16") else {
        panic!("a server serves the catalog's test spelling of a target")
    };
    assert!(why.0.contains("test spelling"), "{}", why.0);
    assert!(why.0.contains("`qwen35(size=d0p8b)`"), "{}", why.0);
}

#[test]
fn a_bare_entry_opens_from_the_models_shipped() {
    let program =
        runtime::catalog::open_spec("qwen35(size=d0p8b)").unwrap_or_else(|e| panic!("{}", e.0));
    assert_eq!(program.identity(), "qwen35.poem size=d0p8b");
    assert_eq!(program.depth(), Some(24));
    let Err(why) = runtime::catalog::open_spec("no_such_entry") else {
        panic!("an entry pie does not ship is refused");
    };
    assert!(why.0.contains("no_such_entry.poem"), "{}", why.0);
}
