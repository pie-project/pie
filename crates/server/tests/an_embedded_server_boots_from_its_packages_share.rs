//! An app's executable has no `share/pie` beside it: its package ships one and
//! states where (`Settings::share_dir`), and the boot's policy, the model's
//! package and the driver the settings name are read there.

use std::path::Path;

use anyhow::Result;
use server::{Server, Settings};

/// A two-matrix program: the model the share's `models` holds.
const ENTRY: &str = r#"
load("./lib/checkpoints.poem", "read_weight")

def forward(s, inputs):
    output("logits", s.head(s.embed(inputs.tokens())))

def checkpoints(b, s):
    read_weight(b, s.embed, "embed.weight")
    read_weight(b, s.head, "head.weight")

def model():
    return program(
    struct(embed = embed(64, 16), head = linear(16, 64), layers = [1]),
    forward,
    checkpoints = checkpoints,
)
"#;

/// The program's checkpoint, an artifact: its two matrices, and the config
/// it carries.
fn artifact_at(path: &Path) -> Result<()> {
    use checkpoint::types::{DType, Encoding, TensorDecl, TensorId};
    // Its config names the .poem in its place.
    let pointers = checkpoint::file::serve::Pointers {
        poem: Some(checkpoint::file::serve::PoemPointer {
            file: "named.poem".into(),
            args: Vec::new(),
        }),
        driver: None,
    };
    let records = checkpoint::layout::Records::canonical();
    let mut writer = checkpoint::file::write::Writer::create_serving(path, &pointers, records)?;
    for (id, name) in ["embed", "head"].into_iter().enumerate() {
        let decl = TensorDecl {
            id: TensorId(u32::try_from(id)?),
            name: name.to_string(),
            shape: vec![64, 16],
            encoding: Encoding::Raw(DType::Bf16),
            alignment: 1,
            visibility: Default::default(),
        };
        writer.add_tensor(&decl, &[0u8; 64 * 16 * 2])?;
    }
    writer.finish()?;
    Ok(())
}

#[test]
fn an_embedded_server_boots_from_its_packages_share() -> Result<()> {
    let home = tempfile::tempdir()?;
    let artifact = home.path().join("model.zt");
    artifact_at(&artifact)?;

    let share = home.path().join("share/pie");
    std::fs::create_dir_all(share.join("policies"))?;
    let settings = Settings::parse(&format!(
        r#"{{"engine": false, "cache_dir": {:?}, "share_dir": {share:?}, "arch": "tiny_lm.poem"}}"#,
        home.path().join("cache")
    ))?;

    // The stated directory alone is looked in, though this checkout's holds
    // one: the policy first, before the model or a weight is.
    let Err(why) = Server::embed(&artifact, &settings) else {
        panic!("a share with no policy booted");
    };
    let why = format!("{why:#}");
    let missing = share.join("policies").join("default.wasm");
    assert!(why.contains(&missing.display().to_string()), "{why}");

    // And the binary holds no model: the boot names the place.
    std::fs::write(&missing, policy_testing::component("default"))?;
    let Err(why) = Server::embed(&artifact, &settings) else {
        panic!("a share with no models booted");
    };
    let why = format!("{why:#}");
    let models = share.join("models");
    assert!(why.contains(&models.display().to_string()), "{why}");

    std::fs::create_dir_all(models.join("lib"))?;
    std::fs::write(models.join("tiny_lm.poem"), ENTRY)?;
    std::fs::write(
        models.join("lib/checkpoints.poem"),
        include_str!("../../../importers/lib/codec.poem"),
    )?;
    let server = Server::embed(&artifact, &settings)?;
    server.open_session()?;
    server.shutdown();

    // A driver the settings name is the share's too, refused where it is not
    // there and served once it is.
    let settings = Settings::parse(&format!(
        r#"{{"engine": false, "cache_dir": {:?}, "share_dir": {share:?}, "arch": "tiny_lm.poem",
            "routes": {{"/": {{"driver": "chatml.wasm", "args": {{"thinks": false}}}}}}}}"#,
        home.path().join("cache")
    ))?;
    let Err(why) = Server::embed(&artifact, &settings) else {
        panic!("a share with no drivers booted naming one");
    };
    let why = format!("{why:#}");
    assert!(why.contains("chatml"), "{why}");
    assert!(
        why.contains(&share.join("drivers").display().to_string()),
        "{why}"
    );

    let built = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../drivers/target/wasm32-wasip3/release/chatml.wasm"
    );
    std::fs::create_dir(share.join("drivers"))?;
    std::fs::copy(built, share.join("drivers").join("chatml.wasm"))?;
    let server = Server::embed(&artifact, &settings)?;
    server.open_session()?;
    server.shutdown();
    Ok(())
}
