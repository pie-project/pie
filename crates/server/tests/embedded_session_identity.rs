use anyhow::Result;
use checkpoint::file::write::Writer;
use checkpoint::serving::Stamp;
use checkpoint::types::{Encoding, TensorDecl, TensorId, Visibility};
use client::{ClientMessage, HandleOp, ServerMessage};
use serde_json::{Value, json};
use server::{Engine, Server, Settings};
use ztensor::format::plane_of::{PlaneOf, Role};

#[test]
fn an_embedded_session_reads_only_its_tenants_saved_names() -> Result<()> {
    let home = tempfile::tempdir()?;
    let artifact = home.path().join("model.zt");
    // A program's artifact: every plane its target reads, zeroed, each
    // stating its format.
    let target = poem_compiler::catalog::deployment("vit_mini-bf16-kv-bf16").unwrap();
    let mut writer = Writer::create_serving(
        &artifact,
        &Default::default(),
        Stamp::of("metal", "").with_package(target.origin_name(), ""),
    )?;
    let planes = poem_compiler::pack::pack(target.trace(poem_ir::Platform::Metal)).params;
    for (id, plane) in planes.into_iter().enumerate() {
        let width = poem_compiler::arena::elem_bytes(plane.dtype).unwrap();
        let bytes = plane.shape.iter().product::<u64>() * width;
        let decl = TensorDecl {
            id: TensorId(id as u32),
            name: plane.name,
            shape: plane.shape.iter().map(|&n| n as i64).collect(),
            encoding: Encoding::Raw(plane.dtype),
            alignment: 256,
            visibility: Visibility::Public,
        };
        let format = PlaneOf {
            format: plane.dtype.spelling().to_string(),
            role: Role::Codes,
        };
        writer.plane_of(&decl.name, format);
        writer.add_tensor(&decl, &vec![0; bytes as usize])?;
    }
    writer.add_meta(server::weights::CONFIG_OBJECT, b"{}")?;
    writer.finish()?;
    // The test lists state and never runs a forward pass. Snapshots persist
    // only where `[runtime] snapshot_dir` names a directory.
    let mut config = Settings {
        engine: false,
        cache_dir: Some(home.path().join("cache")),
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
