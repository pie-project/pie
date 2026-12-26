//! A program whose text lane reads a row input of its own (positions it is
//! given) boots with the load's measurements on: the warm run that times the
//! host cover decodes through it, its rows bound.

#![cfg(feature = "backend-cuda")]

use std::path::Path;

use anyhow::Result;
use server::{Server, Settings};

/// One attention layer over a kv cache, turned by the positions its guest
/// gives each row.
const ENTRY: &str = r#"
load("./lib/checkpoints.poem", "read_weight")

def forward(s, all):
    positions = all.input("positions", dtype.f32, "row", 2)
    y = s.embed(all.tokens())
    q, k, v = ops.gather.split_qkv(s.attn_qkv(y), 16, 16)
    turn = lambda x: ops.elemwise.rope_axes(x, positions, [8, 8, 0, 0], [10000.0] * 4, "split", 16, 16)
    q, k = turn(q), turn(k)
    pages = all.kv(s.kv)
    ops.attn.kv_append(k, v, pages, all.write_page(s.kv), all.write_offset(s.kv))
    plan = ops.attn.plan(all, 1, 1, 16, None)
    a = ops.attn.paged(q, plan, pages, None, 16, 1, f32(0.25))
    x = ops.gather.rows(ops.elemwise.add(s.attn_o(a), y), all.readout_rows())
    output("logits", ops.linear.lm_head(x, s.head))

def checkpoints(b, s):
    for name in ["attn_o", "attn_qkv", "embed", "head"]:
        read_weight(b, getattr(s, name), name + ".weight")

def model():
    return program(
    struct(
        embed = embed(64, 16),
        attn_qkv = linear(16, 48),
        attn_o = linear(16, 16),
        kv = state([tokens, 2, 1, 16], dtype.bf16),
        head = linear(16, 64),
        layers = [1],
    ),
    forward,
    checkpoints = checkpoints,
)
"#;

/// The program's checkpoint: its four matrices, zeros.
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
    let matrices = [
        ("attn_o", 16),
        ("attn_qkv", 48),
        ("embed", 64),
        ("head", 64),
    ];
    for (id, (name, rows)) in matrices.into_iter().enumerate() {
        let decl = TensorDecl {
            id: TensorId(u32::try_from(id)?),
            name: name.to_string(),
            shape: vec![rows, 16],
            encoding: Encoding::Raw(DType::Bf16),
            alignment: 1,
            visibility: Default::default(),
        };
        writer.add_tensor(&decl, &vec![0u8; rows as usize * 16 * 2])?;
    }
    writer.finish()?;
    Ok(())
}

#[test]
fn a_text_lane_reading_rows_boots_measured() -> Result<()> {
    let home = tempfile::tempdir()?;
    let artifact = home.path().join("model.zt");
    artifact_at(&artifact)?;
    let share = home.path().join("share/pie");
    let models = share.join("models");
    std::fs::create_dir_all(models.join("lib"))?;
    std::fs::create_dir_all(share.join("policies"))?;
    std::fs::write(models.join("given_rows.poem"), ENTRY)?;
    std::fs::write(
        models.join("lib/checkpoints.poem"),
        include_str!("../../../importers/lib/codec.poem"),
    )?;
    std::fs::write(
        share.join("policies").join("default.wasm"),
        policy_testing::component("default"),
    )?;
    let settings = Settings::parse(&format!(
        r#"{{"measure": true, "max_context": 256, "budget_device": "4GiB", "cache_dir": {:?},
            "share_dir": {share:?}, "arch": "given_rows.poem"}}"#,
        home.path().join("cache")
    ))?;
    let server = Server::embed(&artifact, &settings)?;
    server.open_session()?;
    server.shutdown();
    Ok(())
}
