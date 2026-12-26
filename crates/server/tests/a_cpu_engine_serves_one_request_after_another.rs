//! The CPU engine serves request after request in one boot: two in a row,
//! many in a row, several at once, and one near the context. Before, the
//! kv budget it stated was less than one of its pool's chunks, which the
//! pool counts as none: the first request ran before the statement
//! landed, and every one after was refused ("fits nowhere").

#![cfg(feature = "net")]

use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::{Result, bail};
use client::{ClientMessage, ServerMessage};
use server::{ByteSize, Config, Engine, Server};

/// One attention layer over a kv cache.
const ENTRY: &str = r#"
load("./lib/checkpoints.poem", "read_weight")

def forward(s, all):
    y = s.embed(all.tokens())
    q, k, v = ops.gather.split_qkv(s.attn_qkv(y), 16, 16)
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

const CONTEXT: usize = 256;

/// The one-lane boot's context: more pages (64) than the pool's floor of
/// state chunks (32).
const LONG: usize = 1024;

/// A prompt short of a page (16 tokens) with its decode.
const SHORT: usize = 8;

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

/// Tokens each request decodes.
const DECODED: usize = 4;

/// Launches the built-in decode (the boot's warm run, a request through no
/// driver) from `tokens` on a session of its own: its kv is its own, given
/// back when it exits.
fn launch(server: &Server, tokens: &[u32]) -> Result<u32> {
    let session = server.open_session()?;
    let launch = ClientMessage::LaunchProcess {
        corr_id: 1,
        inferlet: runtime::bootstrap::WARM_PROGRAM.into(),
        input: serde_json::json!({ "tokens": tokens, "max_tokens": DECODED }).to_string(),
        capture_outputs: true,
        props: Default::default(),
        session: None,
        files: Default::default(),
        handles: Default::default(),
        returns: Default::default(),
        cluster_props: Default::default(),
        executors: Vec::new(),
    };
    server.send_frame(session, &rmp_serde::to_vec_named(&launch)?)?;
    Ok(session)
}

/// What the process on `session` returned: an error or a refusal is the
/// test's failure.
fn returned(server: &Server, session: u32) -> Result<String> {
    let deadline = Instant::now() + Duration::from_secs(30);
    while Instant::now() < deadline {
        for frame in server.recv_frames(session, 1_000, 16)? {
            match rmp_serde::from_slice(&frame)? {
                ServerMessage::Response {
                    ok: false, result, ..
                } => {
                    bail!("launch refused: {result}")
                }
                ServerMessage::ProcessEvent { event, value, .. } => match event.as_str() {
                    "return" => {
                        server.close_session(session);
                        return Ok(value);
                    }
                    "error" => bail!("the request failed: {value}"),
                    _ => {}
                },
                _ => {}
            }
        }
    }
    bail!("no answer within 30 s")
}

/// Whether a request's answer holds the tokens it was to decode.
fn decoded(value: &str) -> Result<()> {
    let answer: serde_json::Value = serde_json::from_str(value)?;
    let tokens = answer["tokens"].as_array().map_or(0, Vec::len);
    anyhow::ensure!(tokens == DECODED, "decoded {tokens} of {DECODED}: {value}");
    Ok(())
}

/// `n` tokens, `seed` setting them apart from another request's.
fn tokens(seed: usize, n: usize) -> Vec<u32> {
    (0..n)
        .map(|i| u32::try_from((seed * 7 + i * 3) % 64).unwrap())
        .collect()
}

#[test]
fn a_cpu_engine_serves_one_request_after_another() -> Result<()> {
    let home = tempfile::tempdir()?;
    let artifact = home.path().join("model.zt");
    artifact_at(&artifact)?;
    std::fs::create_dir_all(home.path().join("lib"))?;
    std::fs::write(
        home.path().join("lib/checkpoints.poem"),
        include_str!("../../../importers/lib/codec.poem"),
    )?;
    let entry = home.path().join("one_layer.poem");
    std::fs::write(&entry, ENTRY)?;
    let config = Config::parse(&format!(
        "[server]\nlisten = \"127.0.0.1:0\"\nworker_threads = 2\n\
         [model]\nname = \"default\"\narch = {entry:?}\nweights = {artifact:?}\n\
         [runtime]\ncache_dir = {:?}\n\
         [engine]\ntype = \"cpu\"\ndevice = \"cpu:0\"\n\
         [sandbox]\nallow_fs = false\nallow_network = false\n",
        home.path().join("cache"),
    ))?;
    let boot = |context: usize, budget: Option<ByteSize>| -> Result<Server> {
        let mut config = config.clone();
        config.engine.max_context = Some(u32::try_from(context)?);
        config.engine.memory.budget_device = budget;
        config.sandbox.scratch_dir = home.path().join("cache/scratch");
        Server::start(config, Engine::Configured)
    };
    let server = boot(CONTEXT, None)?;

    let mut seed = 0;
    let mut one = |n: usize| -> Result<()> {
        seed += 1;
        let session = launch(&server, &tokens(seed, n))?;
        decoded(&returned(&server, session)?)
    };
    // Two in a row, then many: a prompt and its decode short of a page, so
    // none stays cached and the pool's kv chunk empties between them.
    for i in 0..20 {
        one(SHORT).map_err(|e| e.context(format!("request {} in a row", i + 1)))?;
    }
    // Four at once, then one after them.
    let sessions: Vec<u32> = (0..4)
        .map(|i| launch(&server, &tokens(100 + i, SHORT)))
        .collect::<Result<_>>()?;
    for (i, session) in sessions.into_iter().enumerate() {
        returned(&server, session)
            .and_then(|value| decoded(&value))
            .map_err(|e| e.context(format!("request {} of four at once", i + 1)))?;
    }
    one(SHORT).map_err(|e| e.context("a request after four at once"))?;
    // One near the context.
    one(CONTEXT - 2 * DECODED).map_err(|e| e.context("a request near the context"))?;
    server.shutdown();

    // One lane, its budget its one sequence's pages: a prompt filling the
    // context takes every kv page beside the guest's state, and a request
    // after it is served.
    let server = boot(LONG, Some(ByteSize::from_mib(1)))?;
    assert_eq!(server.summary().max_lanes, 1, "a lane the budget fits");
    for (n, what) in [
        (LONG - DECODED, "a prompt filling the context"),
        (SHORT, "one after it"),
    ] {
        let session = launch(&server, &tokens(n, n))?;
        returned(&server, session)
            .and_then(|value| decoded(&value))
            .map_err(|e| e.context(format!("one lane: {what}")))?;
    }
    server.shutdown();
    Ok(())
}
