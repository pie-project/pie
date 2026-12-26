//! A program none of whose layers attends, its one layer a Gated DeltaNet
//! over a recurrent state, boots with the load's measurements on (the warm
//! run that times the host cover prefills and decodes through it), and its
//! greedy decode, the state carried fire to fire, reads what each prefix
//! prefilled afresh reads.

#![cfg(feature = "backend-cuda")]

use std::path::Path;

use anyhow::Result;
use client::{ClientMessage, ServerMessage};
use server::{Server, Settings};

/// One Gated DeltaNet layer: a causal convolution and a delta rule, each
/// over a recurrent state, and no kv cache.
const ENTRY: &str = r#"
load("./lib/checkpoints.poem", "read_weight")
load("./lib/ssm.poem", "gdn_gates")

def forward(s, all):
    y = s.embed(all.tokens())
    qkv = ops.ssm.causal_conv1d(s.in_qkv(y), s.conv, all.state(s.conv_state), 4)
    core = ops.ssm.gated_delta(qkv, s.in_z(y), gdn_gates(s.in_g(y), s.dt_bias, s.a_log), all.state(s.delta_state), 1, 1, 16, 16)
    x = ops.gather.rows(ops.elemwise.add(s.mix(core.cast(y.dtype)), y), all.readout_rows())
    output("logits", ops.linear.lm_head(x, s.head))

def checkpoints(b, s):
    for name in ["a_log", "conv", "dt_bias", "embed", "head", "in_g", "in_qkv", "in_z", "mix"]:
        read_weight(b, getattr(s, name), name + ".weight")

def model():
    return program(
    struct(
        embed = embed(64, 16),
        in_qkv = linear(16, 48),
        in_z = linear(16, 16),
        in_g = linear(16, 2),
        conv = weight([48, 4]),
        dt_bias = weight([1]),
        a_log = weight([1], dtype.f32),
        mix = linear(16, 16),
        head = linear(16, 64),
        conv_state = state([4, 48], dtype.bf16),
        delta_state = state([1, 16, 16], dtype.bf16),
        layers = [1],
    ),
    forward,
    checkpoints = checkpoints,
)
"#;

/// The program's checkpoint: its matrices, a fixed spread of small values
/// (`a_log` zero, so the state decays by a half a row).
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
    let dtype = |name: &str| {
        if name == "a_log" {
            DType::F32
        } else {
            DType::Bf16
        }
    };
    let matrices: [(&str, &[i64]); 9] = [
        ("a_log", &[1]),
        ("conv", &[48, 4]),
        ("dt_bias", &[1]),
        ("embed", &[64, 16]),
        ("head", &[64, 16]),
        ("in_g", &[2, 16]),
        ("in_qkv", &[48, 16]),
        ("in_z", &[16, 16]),
        ("mix", &[16, 16]),
    ];
    for (id, (name, shape)) in matrices.into_iter().enumerate() {
        let decl = TensorDecl {
            id: TensorId(u32::try_from(id)?),
            name: name.to_string(),
            shape: shape.to_vec(),
            encoding: Encoding::Raw(dtype(name)),
            alignment: 1,
            visibility: Default::default(),
        };
        let count = shape.iter().product::<i64>() as usize;
        let bytes = if name == "a_log" {
            vec![0u8; count * 4]
        } else {
            spread(id, count)
        };
        writer.add_tensor(&decl, &bytes)?;
    }
    writer.finish()?;
    Ok(())
}

/// `count` bf16 values in [-0.5, 0.5), the same for the same `seed`.
fn spread(seed: usize, count: usize) -> Vec<u8> {
    let mut state = 0x9e37_79b9_7f4a_7c15u64 ^ seed as u64;
    (0..count)
        .flat_map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let unit = (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
            ((unit.to_bits() >> 16) as u16).to_le_bytes()
        })
        .collect()
}

/// The ids the runtime's warm program decodes greedily from `prompt`, `n`
/// of them.
fn greedy(
    server: &Server,
    session: u32,
    corr_id: u32,
    prompt: &[u32],
    n: usize,
) -> Result<Vec<u32>> {
    let input = serde_json::json!({"tokens": prompt, "max_tokens": n, "temperature": 0.0});
    let launch = rmp_serde::to_vec_named(&ClientMessage::LaunchProcess {
        corr_id,
        inferlet: "warm".into(),
        input: input.to_string(),
        capture_outputs: true,
        props: Default::default(),
        session: None,
        files: Default::default(),
        handles: Default::default(),
        returns: Default::default(),
        cluster_props: Default::default(),
        executors: Vec::new(),
    })?;
    server.send_frame(session, &launch)?;
    loop {
        for frame in server.recv_frames(session, 60_000, 16)? {
            match rmp_serde::from_slice(&frame)? {
                ServerMessage::ProcessEvent { event, value, .. } if event == "return" => {
                    let answer: serde_json::Value = serde_json::from_str(&value)?;
                    return Ok(serde_json::from_value(answer["tokens"].clone())?);
                }
                ServerMessage::ProcessEvent { event, value, .. } if event == "error" => {
                    anyhow::bail!("the warm program failed: {value}")
                }
                ServerMessage::Response {
                    ok: false, result, ..
                } => {
                    anyhow::bail!("the launch was refused: {result}")
                }
                _ => {}
            }
        }
    }
}

#[test]
fn a_lane_reading_only_a_recurrent_state_boots_measured() -> Result<()> {
    let home = tempfile::tempdir()?;
    let artifact = home.path().join("model.zt");
    artifact_at(&artifact)?;
    let share = home.path().join("share/pie");
    let models = share.join("models");
    std::fs::create_dir_all(models.join("lib"))?;
    std::fs::create_dir_all(share.join("policies"))?;
    std::fs::write(models.join("recurrent.poem"), ENTRY)?;
    std::fs::write(
        models.join("lib/checkpoints.poem"),
        include_str!("../../../importers/lib/codec.poem"),
    )?;
    std::fs::write(
        models.join("lib/ssm.poem"),
        include_str!("../../../models/lib/ssm.poem"),
    )?;
    std::fs::write(
        share.join("policies").join("default.wasm"),
        policy_testing::component("default"),
    )?;
    let settings = Settings::parse(&format!(
        r#"{{"measure": true, "max_context": 256, "budget_device": "4GiB", "cache_dir": {:?},
            "share_dir": {share:?}, "arch": "recurrent.poem"}}"#,
        home.path().join("cache")
    ))?;
    let server = Server::embed(&artifact, &settings)?;
    let session = server.open_session()?;
    let prompt = [3u32, 14, 15, 9, 2, 6];
    let carried = greedy(&server, session, 1, &prompt, 8)?;
    assert_eq!(carried.len(), 8);
    let mut afresh = Vec::new();
    for at in 0..carried.len() {
        let prefix: Vec<u32> = prompt.iter().chain(&carried[..at]).copied().collect();
        afresh.extend(greedy(&server, session, 2 + at as u32, &prefix, 1)?);
    }
    assert_eq!(
        carried, afresh,
        "a decode reads what its prefix prefilled afresh reads"
    );
    server.shutdown();
    Ok(())
}
