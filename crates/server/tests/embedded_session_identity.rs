use std::path::Path;

use anyhow::Result;
use client::{ClientMessage, HandleOp, ServerMessage};
use serde_json::{Value, json};
use server::{Engine, Server, Settings};

/// A two-matrix program, written in `home` with the library it loads: its
/// path, the architecture served.
fn program(home: &Path) -> Result<String> {
    let lib = home.join("lib");
    std::fs::create_dir_all(&lib)?;
    std::fs::write(
        lib.join("checkpoints.poem"),
        include_str!("../../../importers/lib/codec.poem"),
    )?;
    let entry = home.join("tiny_lm.poem");
    std::fs::write(
        &entry,
        r#"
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
"#,
    )?;
    Ok(entry.to_string_lossy().into_owned())
}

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
fn an_embedded_session_reads_only_its_tenants_saved_names() -> Result<()> {
    let home = tempfile::tempdir()?;
    let artifact = home.path().join("model.zt");
    artifact_at(&artifact)?;
    let spec = program(home.path())?;
    // The test lists state and never runs a forward pass. Snapshots persist
    // only where `[runtime] snapshot_dir` names a directory.
    let mut config = Settings {
        engine: false,
        cache_dir: Some(home.path().join("cache")),
        arch: Some(spec),
        ..Settings::default()
    }
    .config(&artifact)?;
    config.runtime.snapshot_dir = Some(home.path().join("snapshots"));
    let server = Server::start(config, Engine::None)?;

    let saved = home.path().join("snapshots/t61636d65/s7361766564"); // acme/saved
    std::fs::create_dir_all(&saved)?;
    std::fs::write(
        saved.join("manifest.json"),
        serde_json::to_vec(&json!({
            "version": 3, "name": "saved", "domain": "model", "page_tokens": 16,
            "tokens": 16, "bytes": 0, "page_len": 0, "folded": 0, "prompt_pages": 0,
            "logged": {"tokens": [], "segments": []}, "pages": [], "files": [], "state": null,
            "cursor": {"tail": null, "reserved": 0, "written": 0, "readable": 0, "spans": []}
        }))?,
    )?;
    let query = rmp_serde::to_vec_named(&ClientMessage::Handles {
        corr_id: 1,
        ops: vec![HandleOp::ListSnapshots {
            prefix: String::new(),
        }],
    })?;
    let list = |session| -> Result<Value> {
        server.send_frame(session, &query)?;
        let frames = server.recv_frames(session, 5_000, 1)?;
        let [frame] = frames.as_slice() else {
            anyhow::bail!("missing reply")
        };
        let ServerMessage::Response {
            corr_id: 1,
            ok: true,
            result,
        } = rmp_serde::from_slice(frame)?
        else {
            anyhow::bail!("expected a list of saved names")
        };
        server.close_session(session);
        Ok(serde_json::from_str(&result)?)
    };
    assert_eq!(
        list(server.open_session_for("acme".into(), "alice".into())?)?[0]["snapshots"][0]["name"],
        "saved"
    );
    assert_eq!(list(server.open_session()?)?[0]["snapshots"], json!([]));
    Ok(())
}
