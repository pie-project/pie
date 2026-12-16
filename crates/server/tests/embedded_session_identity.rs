use std::path::Path;

use anyhow::Result;
use client::{ClientMessage, HandleOp, ServerMessage};
use serde_json::{Value, json};
use server::{Engine, Server, Settings};

/// A two-matrix program, written in `home` with the library it loads: its
/// path, the spec served.
fn program(home: &Path) -> Result<String> {
    let lib = home.join("lib");
    std::fs::create_dir_all(&lib)?;
    std::fs::write(
        lib.join("checkpoints.poem"),
        include_str!("../../../models/lib/checkpoints.poem"),
    )?;
    std::fs::write(
        lib.join("codec.poem"),
        include_str!("../../../models/lib/codec.poem"),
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

MODEL = model(
    struct(embed = embed(64, 16), head = linear(16, 64), layers = [1]),
    forward,
    checkpoints = checkpoints,
)
"#,
    )?;
    Ok(entry.to_string_lossy().into_owned())
}

/// The program's checkpoint, a snapshot directory: its two matrices as
/// safetensors, and the config beside them.
fn snapshot(dir: &Path) -> Result<()> {
    const BYTES: usize = 64 * 16 * 2;
    std::fs::create_dir_all(dir)?;
    let header = format!(
        r#"{{"embed.weight":{{"dtype":"BF16","shape":[64,16],"data_offsets":[0,{BYTES}]}},"head.weight":{{"dtype":"BF16","shape":[64,16],"data_offsets":[{BYTES},{}]}}}}"#,
        2 * BYTES
    );
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header.as_bytes());
    file.resize(file.len() + 2 * BYTES, 0);
    std::fs::write(dir.join("model.safetensors"), file)?;
    std::fs::write(dir.join("config.json"), "{}")?;
    Ok(())
}

#[test]
fn an_embedded_session_reads_only_its_tenants_saved_names() -> Result<()> {
    let home = tempfile::tempdir()?;
    let artifact = home.path().join("model");
    snapshot(&artifact)?;
    let spec = program(home.path())?;
    // The test lists state and never runs a forward pass. Snapshots persist
    // only where `[runtime] snapshot_dir` names a directory.
    let mut config = Settings {
        engine: false,
        cache_dir: Some(home.path().join("cache")),
        spec: Some(spec),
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
            "version": 2, "name": "saved", "domain": "model", "page_tokens": 16,
            "tokens": 16, "bytes": 0, "page_len": 0, "folded": 0, "prompt_pages": 0,
            "logged": [], "pages": [], "files": [], "state": null,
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
