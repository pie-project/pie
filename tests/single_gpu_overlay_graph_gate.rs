//! Hardware Gate (Item 2): 1-GPU 2-process `ControlPlan::Overlay` (`CommId(200)`)
//! captured inside CUDA Graphs for BOTH `TP=2` and `PP=2` over `CommTransportKind::CudaIpc`.
//!
//! Verifies:
//! 1. Live 2-process `PP=2` serving (`pie serve --pp-shards local,<cuda-shard>`) with
//!    real Eta decode executes strictly via captured CUDA Graph replay (`unrecorded=0`,
//!    `eager=0`, `compiled=0`, `built_in_fire=0`, `host_syncs=0`) on both Stage 0 and Stage 1.
//! 2. Teacher-forced full-vocab `[151936]` `f32` logits `rel_rmse` gate on `Qwen3-0.6B`
//!    for BOTH 2-process `CudaIpc` `TP=2` AND 2-process `CudaIpc` `PP=2` (with
//!    `OverlayFeedback` `CommId(200)` captured inside every graph body) against 1-rank
//!    CUDA oracle, asserting `unrecorded=0`, `eager=0`, `compiled=0`, `built_in_fire=0`,
//!    `host_syncs=0`, and logits tolerance on every rank/stage.

#![cfg(feature = "cuda")]

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use comm::{
    CommAuth, CommChannelConfig, CommConfig, CommGroupKind, CommTransportKind, HandshakePolicy,
    HostCoordinator, PeerEndpoint,
};
use engine::Engine;
use engine::chunk::{ShapeId, SlotRole};
use engine::fire::{FrameSubmission, KvDelta, Lane, Readout, Step};
use engine::load::{Allowance, Budgets, LoadRequest, Residency};
use engine::wire::{
    CommId, MeshDims, PageKind, ShardCoord, ShardGroupPlan, ShardHandshake, ShardLoadPlan,
    StageAssignment,
};
use poem_compiler::project::{MeshPlan, project_all_stages};
use shard::Shard;
use shard::group::ShardGroup;
use shard::remote::RemoteConnectConfig;

const CUDA_ZT: &str =
    "/tmp/pie-bench-home/artifacts/Qwen--Qwen3-0.6B/qwen--qwen3-0-6b.qwen3-0-6b-bf16-kv-bf16.cuda.zt";
const PAGE_SIZE: u32 = 16;
const DECODE_STEPS: usize = 16;

const PROMPT_TOKENS: [u32; 24] = [
    151644, 872, 198, 840, 20772, 1246, 264, 15971, 15897, 36000, 12951, 3941, 14635, 304, 2326,
    2805, 22994, 13, 151645, 198, 151644, 77091, 198, 32313,
];

fn pie_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_pie"))
}

fn free_loopback_addr() -> SocketAddr {
    let l = TcpListener::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0))).unwrap();
    l.local_addr().unwrap()
}

fn rel_rmse(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = f64::from(x) - f64::from(y);
        diff_sq += d * d;
        ref_sq += f64::from(x) * f64::from(x);
    }
    if ref_sq == 0.0 {
        return diff_sq.sqrt();
    }
    (diff_sq / ref_sq).sqrt()
}

fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map_or(0, |(idx, _)| idx as u32)
}

fn strip_ansi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' && chars.peek() == Some(&'[') {
            let _ = chars.next();
            for ch in chars.by_ref() {
                if ch.is_ascii_alphabetic() {
                    break;
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

struct ShardProc {
    child: Child,
    addr: SocketAddr,
    logs: Arc<Mutex<String>>,
}

impl Drop for ShardProc {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn wait_for_stdout_marker(
    child: &mut Child,
    marker: &str,
    label: &str,
    timeout: Duration,
) -> Arc<Mutex<String>> {
    let stdout = child.stdout.take().expect("child stdout");
    let stderr = child.stderr.take().expect("child stderr");
    let logs = Arc::new(Mutex::new(String::new()));
    let (tx, rx) = mpsc::channel();

    let logs_out = Arc::clone(&logs);
    let needle = marker.to_string();
    std::thread::spawn(move || {
        let mut r = BufReader::new(stdout);
        let mut line = String::new();
        while let Ok(n) = r.read_line(&mut line) {
            if n == 0 {
                break;
            }
            logs_out.lock().unwrap().push_str("[stdout] ");
            logs_out.lock().unwrap().push_str(&line);
            if line.contains(&needle) {
                let _ = tx.send(());
            }
            line.clear();
        }
    });

    let logs_err = Arc::clone(&logs);
    std::thread::spawn(move || {
        let mut r = BufReader::new(stderr);
        let mut line = String::new();
        while let Ok(n) = r.read_line(&mut line) {
            if n == 0 {
                break;
            }
            logs_err.lock().unwrap().push_str("[stderr] ");
            logs_err.lock().unwrap().push_str(&line);
            line.clear();
        }
    });

    match rx.recv_timeout(timeout) {
        Ok(()) => logs,
        Err(e) => {
            let _ = child.kill();
            let _ = child.wait();
            panic!(
                "{label} did not print `{marker}` ({e:?}); logs:\n{}",
                logs.lock().unwrap()
            );
        }
    }
}

fn spawn_cuda_shard(home: &Path, token_file: &Path, ckpt: &Path, label: &str) -> ShardProc {
    std::fs::create_dir_all(home).unwrap();
    let addr = free_loopback_addr();
    let mut child = Command::new(pie_bin())
        .args([
            "shard",
            "--listen",
            &addr.to_string(),
            "--auth-token-file",
            &token_file.display().to_string(),
            "--engine",
            "cuda",
            "--device",
            "cuda:0",
            "--checkpoint",
            &ckpt.display().to_string(),
        ])
        .env("PIE_HOME", home)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn cuda pie shard");
    let logs = wait_for_stdout_marker(
        &mut child,
        "Shard ready at tls://",
        label,
        Duration::from_secs(30),
    );
    ShardProc { child, addr, logs }
}

fn post_chat_completion(
    addr: SocketAddr,
    prompt: &str,
    max_tokens: u32,
) -> Result<(usize, String), String> {
    let payload = serde_json::json!({
        "model": "default",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": false
    });
    let body = serde_json::to_vec(&payload).map_err(|e| format!("encode json: {e}"))?;
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(10))
        .map_err(|e| format!("connect {addr}: {e}"))?;
    stream
        .set_read_timeout(Some(Duration::from_secs(120)))
        .map_err(|e| format!("set_read_timeout: {e}"))?;
    stream
        .set_write_timeout(Some(Duration::from_secs(15)))
        .map_err(|e| format!("set_write_timeout: {e}"))?;

    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream
        .write_all(req.as_bytes())
        .and_then(|()| stream.write_all(&body))
        .map_err(|e| format!("write http req: {e}"))?;

    let mut raw = Vec::new();
    stream
        .read_to_end(&mut raw)
        .map_err(|e| format!("read http resp: {e}"))?;
    let text = String::from_utf8_lossy(&raw);
    let (headers, resp_body) = text
        .split_once("\r\n\r\n")
        .ok_or_else(|| format!("malformed http response: {text}"))?;
    let status_line = headers.lines().next().unwrap_or("");
    if !status_line.contains(" 200 ") {
        return Err(format!("non-200 HTTP response: {status_line}\n{resp_body}"));
    }
    let decoded = if headers.to_ascii_lowercase().contains("transfer-encoding: chunked") {
        let mut out = String::new();
        let mut rest = resp_body;
        while let Some((sz, tail)) = rest.split_once("\r\n") {
            let len = usize::from_str_radix(sz.trim(), 16).unwrap_or(0);
            if len == 0 || tail.len() < len {
                break;
            }
            out.push_str(&tail[..len]);
            rest = tail[len..].strip_prefix("\r\n").unwrap_or(&tail[len..]);
        }
        out
    } else {
        resp_body.to_string()
    };
    let val: serde_json::Value =
        serde_json::from_str(&decoded).map_err(|e| format!("parse json: {e} ({decoded})"))?;
    let msg = &val["choices"][0]["message"];
    let content = msg["content"].as_str().unwrap_or("");
    let reasoning = msg["reasoning_content"]
        .as_str()
        .or_else(|| msg["reasoning"].as_str())
        .unwrap_or("");
    let tokens = val["usage"]["completion_tokens"].as_u64().unwrap_or(0) as usize;
    Ok((tokens, format!("{reasoning}{content}")))
}

fn budgets() -> Budgets {
    Budgets {
        max_lanes: 64,
        max_tokens: 512,
        buckets: Vec::new(),
        max_adapters: 0,
        page_size: PAGE_SIZE,
        max_context: 1024,
        context_declared: false,
        slots: 0,
        max_patches: None,
        max_images: None,
        max_voxels: None,
        max_clips: None,
    }
}

fn residency() -> Residency {
    Residency {
        device: Allowance {
            budget: Some(10u64 << 30),
        },
        device_kv_budget: Some(512u64 << 20),
        disk_kv_budget: Some(0),
        ..Default::default()
    }
}

fn load_req(ckpt: &Path, tp: Option<u32>) -> LoadRequest {
    let overrides = runtime::engine::load::Overrides {
        tp,
        ..Default::default()
    };
    runtime::engine::load::request(
        &overrides,
        ckpt,
        poem::Platform::Cuda,
        budgets(),
        residency(),
        0,
        1,
    )
    .expect("build LoadRequest from artifact")
}

fn single_token_word(loaded: &engine::load::Loaded) -> u64 {
    loaded
        .caps
        .facts
        .table
        .iter()
        .position(|f| format!("{f:?}") == "Builtin(SingleToken)")
        .map_or(0, |bit| 1u64 << bit)
}

fn kv_shape_id(loaded: &engine::load::Loaded) -> ShapeId {
    loaded
        .caps
        .chunks
        .shapes
        .iter()
        .find(|s| s.role == SlotRole::State)
        .expect("state shape in loaded caps")
        .id
}

fn make_step(
    kv_shape: ShapeId,
    tokens: &[u32],
    pos_start: u32,
    pages: &[u32],
    word: u64,
    stated: &engine::StatedSteps,
) -> Step {
    let n = tokens.len() as u32;
    let positions: Vec<u32> = (pos_start..pos_start + n).collect();
    let lane = Lane {
        slot: 0,
        tokens: tokens.to_vec(),
        positions,
        kv: KvDelta {
            held: pos_start,
            folded: pos_start,
            write_end: pos_start + n,
            readable: pos_start,
            set: 0,
        },
        readout: Readout::Last,
        tables: vec![(kv_shape, pages.to_vec())],
        word,
        ..Lane::default()
    };
    let mut step = Step {
        lanes: vec![lane],
        ..Step::default()
    };
    let comp = engine::StepComposition::of(&step.lanes);
    let shape = stated
        .shapes
        .fire_shape(&comp)
        .unwrap_or_else(|e| panic!("no recorded rung for step {comp}: {e}"));
    assert!(!stated.eager.contains(&shape.id));
    step.shape = Some(shape);
    step
}

fn assert_zero_sync_recorded_tallies(group: &ShardGroup, label: &str, expected_steps: u64) {
    let per = group.per_shard_live().expect("per_shard_live");
    for (shard_id, (kind, tallies)) in &per {
        let get = |name: &str| {
            tallies
                .iter()
                .find(|(k, _)| k == name)
                .map_or(0, |(_, v)| *v)
        };
        eprintln!(
            "{label} shard={shard_id} ({kind}): unrecorded={} eager={} compiled={} built_in_fire={} host_syncs={} fires_folds={}",
            get("unrecorded"),
            get("eager"),
            get("compiled"),
            get("built_in_fire"),
            get("host_syncs"),
            get("fires_folds"),
        );
        assert_eq!(get("unrecorded"), 0, "{label} shard={shard_id} unrecorded");
        assert_eq!(get("eager"), 0, "{label} shard={shard_id} eager");
        assert_eq!(get("compiled"), 0, "{label} shard={shard_id} compiled");
        assert_eq!(get("built_in_fire"), 0, "{label} shard={shard_id} built_in_fire");
        assert_eq!(get("host_syncs"), 0, "{label} shard={shard_id} host_syncs");
        assert!(
            get("fires_folds") >= expected_steps,
            "{label} shard={shard_id} fires_folds={} < {expected_steps}",
            get("fires_folds")
        );
    }
}

#[test]
fn single_gpu_pp2_cuda_ipc_overlay_serving_gate() {
    let cuda_zt = PathBuf::from(CUDA_ZT);
    if !cuda_zt.exists() {
        eprintln!("skipping single_gpu_pp2_cuda_ipc_overlay_serving_gate: missing {CUDA_ZT}");
        return;
    }

    let tmp = tempfile::tempdir().expect("tempdir");
    let home = tmp.path().join("pie-home");
    let shard_home = tmp.path().join("shard-home");
    std::fs::create_dir_all(&home).unwrap();
    let token_file = tmp.path().join("pp2.token");
    std::fs::write(&token_file, "single-gpu-pp2-overlay-secret\n").expect("write token");

    let shard_proc = spawn_cuda_shard(&shard_home, &token_file, &cuda_zt, "PP2 Stage 1 CUDA shard");

    let pp_addr = free_loopback_addr();
    let pp_spec = format!("local,{}", shard_proc.addr);
    let mut pp_proc = Command::new(pie_bin())
        .args([
            "serve",
            &cuda_zt.display().to_string(),
            "--engine",
            "cuda",
            "--device",
            "cuda:0",
            "--pp-shards",
            &pp_spec,
            "--auth-token-file",
            &token_file.display().to_string(),
            "--budget-device",
            "8589934592",
            "--max-context",
            "4096",
            "--no-measure",
            "--listen",
            &pp_addr.to_string(),
        ])
        .env("PIE_HOME", &home)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn 1-GPU PP=2 pie serve");
    let pp_logs = wait_for_stdout_marker(
        &mut pp_proc,
        "Server ready",
        "1-GPU multi-process CUDA PP=2 pie serve",
        Duration::from_secs(180),
    );

    let prompts = [
        "Explain pipeline parallelism in three concise sentences.",
        "What is the sum of the first five prime numbers? Show the steps.",
        "Describe why CUDA Graphs reduce CPU launch overhead.",
    ];
    let results: Result<Vec<_>, String> = std::thread::scope(|s| {
        let hs: Vec<_> = prompts
            .iter()
            .map(|&p| s.spawn(move || post_chat_completion(pp_addr, p, 48)))
            .collect();
        hs.into_iter()
            .map(|h| h.join().map_err(|_| "client panic".to_string())?)
            .collect()
    });
    let out = results.unwrap_or_else(|e| {
        let _ = pp_proc.kill();
        panic!(
            "1-GPU CUDA PP=2 query failed: {e}\n--- pp_logs ---\n{}\n--- shard_logs ---\n{}",
            pp_logs.lock().unwrap(),
            shard_proc.logs.lock().unwrap()
        );
    });

    let _ = Command::new("kill")
        .args(["-TERM", &pp_proc.id().to_string()])
        .status();
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline {
        if let Ok(Some(_)) = pp_proc.try_wait() {
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    let _ = pp_proc.kill();
    let _ = pp_proc.wait();
    drop(shard_proc);

    for (i, (toks, txt)) in out.iter().enumerate() {
        eprintln!("single_gpu_pp2 prompt[{i}]: toks={toks} text={txt:?}");
        assert!(*toks >= 8 && !txt.trim().is_empty(), "PP=2 prompt[{i}] empty");
    }

    let logs_snapshot = strip_ansi(&pp_logs.lock().unwrap());
    let mut stage_lines: Vec<String> = logs_snapshot
        .lines()
        .filter(|l| l.contains("shard serving live tallies"))
        .map(str::to_string)
        .collect();
    stage_lines.sort();
    eprintln!("single_gpu_pp2 per-stage live tallies:\n{}", stage_lines.join("\n"));
    assert!(
        stage_lines.iter().any(|l| l.contains("shard_id=0") && l.contains("backend=cuda")),
        "missing PP stage 0 live tallies:\n{logs_snapshot}"
    );
    assert!(
        stage_lines.iter().any(|l| l.contains("shard_id=1") && l.contains("backend=cuda")),
        "missing PP stage 1 live tallies:\n{logs_snapshot}"
    );
    for line in &stage_lines {
        assert!(
            line.contains("unrecorded=0")
                && line.contains("eager=0")
                && line.contains("compiled=0")
                && line.contains("built_in_fire=0")
                && line.contains("host_syncs=0")
                && !line.contains("fires_folds=0 "),
            "PP=2 stage ran unrecorded/eager/compiled/host-synced: {line}"
        );
    }
}

#[test]
fn single_gpu_tp2_and_pp2_cuda_ipc_overlay_teacher_forced_logits_gate() {
    let cuda_zt = PathBuf::from(CUDA_ZT);
    if !cuda_zt.exists() {
        eprintln!(
            "skipping single_gpu_tp2_and_pp2_cuda_ipc_overlay_teacher_forced_logits_gate: missing {CUDA_ZT}"
        );
        return;
    }

    let tmp = tempfile::tempdir().expect("tempdir");
    let token = "cuda-ipc-overlay-logits-secret".to_string();
    let token_file = tmp.path().join("logits.token");
    std::fs::write(&token_file, format!("{token}\n")).unwrap();

    // 1. 1-rank CUDA oracle on `cuda:0`.
    eprintln!("[overlay_gate] phase 1: oracle start");
    let (ref_tokens, ref_logits) = {
        let p0 = spawn_cuda_shard(
            &tmp.path().join("oracle-home"),
            &token_file,
            &cuda_zt,
            "oracle CUDA shard",
        );
        let mut shard =
            Shard::connect(&p0.addr.to_string(), RemoteConnectConfig::new(token.clone()))
                .expect("connect oracle shard");
        let loaded = shard
            .load(load_req(&cuda_zt, None))
            .expect("load oracle");
        let stated = loaded.caps.steps.clone();
        let decode_word = single_token_word(&loaded);
        let kv_shape = kv_shape_id(&loaded);
        let total_tokens = PROMPT_TOKENS.len() + DECODE_STEPS;
        let num_pages = (total_tokens as u32).div_ceil(PAGE_SIZE);
        let pages: Vec<u32> = (0..num_pages).collect();
        shard
            .vm_memory()
            .unwrap()
            .alloc_pages(PageKind::Kv, &pages)
            .unwrap();

        let mut generated = Vec::with_capacity(DECODE_STEPS);
        let mut out = Vec::with_capacity(DECODE_STEPS + 1);
        let prefill_pages = (PROMPT_TOKENS.len() as u32).div_ceil(PAGE_SIZE) as usize;
        let mut ticket = shard
            .submit(&FrameSubmission {
                steps: vec![make_step(
                    kv_shape,
                    &PROMPT_TOKENS,
                    0,
                    &pages[..prefill_pages],
                    0,
                    &stated,
                )],
            })
            .unwrap();
        shard.settle_frame(&mut ticket).unwrap();
        let l = ticket.steps[0].readouts[0].values.clone();
        let mut next = argmax(&l);
        generated.push(next);
        out.push(l);

        for step_idx in 0..DECODE_STEPS {
            let pos = (PROMPT_TOKENS.len() + step_idx) as u32;
            let used = (pos + 1).div_ceil(PAGE_SIZE) as usize;
            let mut ticket = shard
                .submit(&FrameSubmission {
                    steps: vec![make_step(
                        kv_shape,
                        &[next],
                        pos,
                        &pages[..used],
                        decode_word,
                        &stated,
                    )],
                })
                .unwrap();
            shard.settle_frame(&mut ticket).unwrap();
            let l = ticket.steps[0].readouts[0].values.clone();
            if step_idx + 1 < DECODE_STEPS {
                next = argmax(&l);
                generated.push(next);
            }
            out.push(l);
        }
        drop(shard);
        drop(p0);
        (generated, out)
    };

    // 2. 2-process CUDA `TP=2` over `CudaIpc` + `OverlayFeedback` (`CommId(200)`).
    eprintln!("[overlay_gate] phase 2: TP=2 start");
    {
        let p0 = spawn_cuda_shard(&tmp.path().join("tp0"), &token_file, &cuda_zt, "TP2 rank0");
        let p1 = spawn_cuda_shard(&tmp.path().join("tp1"), &token_file, &cuda_zt, "TP2 rank1");
        let s0 = Shard::connect(&p0.addr.to_string(), RemoteConnectConfig::new(token.clone()))
            .expect("connect TP2 rank0");
        let s1 = Shard::connect(&p1.addr.to_string(), RemoteConnectConfig::new(token.clone()))
            .expect("connect TP2 rank1");
        eprintln!("[overlay_gate] phase 2: connected TP=2 shards");

        let tp_policy = HandshakePolicy::open_loopback(CommId::DEFAULT_TP, 2)
            .with_shared_secret("shard-auth", token.clone());
        let tp_coord = HostCoordinator::bind_tcp(
            SocketAddr::from((Ipv4Addr::LOCALHOST, 0)),
            tp_policy,
            None,
        )
        .expect("bind TP bootstrap");
        let tp_addr = comm::format_transport_addr(tp_coord.addr());

        let ov_policy = HandshakePolicy::open_loopback(CommId(200), 2)
            .with_shared_secret("shard-auth", token.clone());
        let ov_coord = HostCoordinator::bind_tcp(
            SocketAddr::from((Ipv4Addr::LOCALHOST, 0)),
            ov_policy,
            None,
        )
        .expect("bind TP overlay bootstrap");
        let ov_addr = comm::format_transport_addr(ov_coord.addr());

        let base_req = load_req(&cuda_zt, Some(2));
        eprintln!("[overlay_gate] phase 2: built TP=2 trace");
        let layer_count = 28;

        let mut shard_plans = BTreeMap::new();
        for rank in 0u32..2 {
            let mut comm_cfg = CommConfig::default();
            comm_cfg.channels.push(CommChannelConfig {
                id: CommId::DEFAULT_TP,
                kind: CommGroupKind::Tp,
                transport: CommTransportKind::CudaIpc,
                world_size: 2,
                local_rank: rank,
                peers: vec![PeerEndpoint {
                    rank: 1 - rank,
                    node_id: "coord".into(),
                    address: tp_addr.clone(),
                    device_ordinal: None,
                }],
                auth: CommAuth::SharedSecret {
                    token_id: "shard-auth".into(),
                },
            });
            comm_cfg.channels.push(CommChannelConfig {
                id: CommId(200),
                kind: CommGroupKind::OverlayFeedback,
                transport: CommTransportKind::CudaIpc,
                world_size: 2,
                local_rank: rank,
                peers: vec![PeerEndpoint {
                    rank: 1 - rank,
                    node_id: "coord".into(),
                    address: ov_addr.clone(),
                    device_ordinal: None,
                }],
                auth: CommAuth::SharedSecret {
                    token_id: "shard-auth".into(),
                },
            });
            shard_plans.insert(
                rank,
                ShardLoadPlan {
                    handshake: ShardHandshake::default(),
                    coord: ShardCoord {
                        dp_rank: 0,
                        ep_rank: 0,
                        ep_size: 1,
                        pp_stage: 0,
                        pp_size: 1,
                        tp_rank: rank,
                        tp_size: 2,
                    },
                    request: base_req.clone(),
                    comm: comm_cfg,
                    global_analysis: None,
                },
            );
        }
        let mut shards = BTreeMap::new();
        shards.insert(0, s0);
        shards.insert(1, s1);
        let plan = ShardGroupPlan {
            replica_id: 0,
            mesh: MeshDims {
                dp: 1,
                ep: 1,
                pp: 1,
                tp: 2,
            },
            stages: vec![StageAssignment {
                pp_stage: 0,
                tp_size: 2,
                layer_start: 0,
                layer_end: layer_count,
                shard_ids: vec![0, 1],
                backend_kind: "cuda".into(),
            }],
            wave_depth: 1,
            comm: CommConfig::default(),
        };
        let mut group = ShardGroup::open(&plan, shard_plans, shards).expect("open TP2 CudaIpc");
        eprintln!("[overlay_gate] phase 2: TP=2 ShardGroup opened");
        group.attach_comm_coordinators(vec![tp_coord, ov_coord]);

        let loaded = group.loaded().expect("TP2 loaded");
        let stated = loaded.caps.steps.clone();
        let decode_word = single_token_word(&loaded);
        let kv_shape = kv_shape_id(&loaded);
        let total_tokens = PROMPT_TOKENS.len() + DECODE_STEPS;
        let num_pages = (total_tokens as u32).div_ceil(PAGE_SIZE);
        let pages: Vec<u32> = (0..num_pages).collect();
        group.alloc_pages(PageKind::Kv, &pages).unwrap();

        let mut tp_logits = Vec::with_capacity(DECODE_STEPS + 1);
        let prefill_pages = (PROMPT_TOKENS.len() as u32).div_ceil(PAGE_SIZE) as usize;
        let mut ticket = group
            .submit(&FrameSubmission {
                steps: vec![make_step(
                    kv_shape,
                    &PROMPT_TOKENS,
                    0,
                    &pages[..prefill_pages],
                    0,
                    &stated,
                )],
            })
            .unwrap();
        <_ as Engine>::settle_frame(&mut group, &mut ticket).unwrap();
        tp_logits.push(ticket.steps[0].readouts[0].values.clone());

        for (step_idx, &tok) in ref_tokens.iter().enumerate() {
            let pos = (PROMPT_TOKENS.len() + step_idx) as u32;
            let used = (pos + 1).div_ceil(PAGE_SIZE) as usize;
            let mut ticket = group
                .submit(&FrameSubmission {
                    steps: vec![make_step(
                        kv_shape,
                        &[tok],
                        pos,
                        &pages[..used],
                        decode_word,
                        &stated,
                    )],
                })
                .unwrap();
            <_ as Engine>::settle_frame(&mut group, &mut ticket).unwrap();
            tp_logits.push(ticket.steps[0].readouts[0].values.clone());
        }

        assert_zero_sync_recorded_tallies(&group, "tp2_cuda_ipc_overlay", (DECODE_STEPS + 1) as u64);
        let rmses: Vec<f64> = (0..=DECODE_STEPS)
            .map(|s| rel_rmse(&ref_logits[s], &tp_logits[s]))
            .collect();
        let max_rmse = rmses.iter().copied().fold(0.0f64, f64::max);
        let mean_rmse = rmses.iter().sum::<f64>() / rmses.len() as f64;
        let argmax_matches = (0..=DECODE_STEPS)
            .filter(|&s| argmax(&ref_logits[s]) == argmax(&tp_logits[s]))
            .count();
        eprintln!(
            "2-proc 1-GPU CUDA TP=2 (CudaIpc+Overlay) vs T=1 over {} steps: mean_rel_rmse={mean_rmse:.6}, max_rel_rmse={max_rmse:.6}, argmax_match={argmax_matches}/{}",
            DECODE_STEPS + 1,
            DECODE_STEPS + 1
        );
        assert!(
            max_rmse < 3.5e-2 && mean_rmse < 2.0e-2 && argmax_matches >= 15,
            "TP=2 CudaIpc+Overlay logits exceeded tolerance: mean={mean_rmse:.6}, max={max_rmse:.6}, argmax={argmax_matches}/{}",
            DECODE_STEPS + 1
        );
        drop(group);
        drop(p1);
        drop(p0);
    }

    // 3. 2-process CUDA `PP=2` over `CudaIpc` + `OverlayFeedback` (`CommId(200)`).
    eprintln!("[overlay_gate] phase 3: PP=2 start");
    {
        let p0 = spawn_cuda_shard(&tmp.path().join("pp0"), &token_file, &cuda_zt, "PP2 stage0");
        let p1 = spawn_cuda_shard(&tmp.path().join("pp1"), &token_file, &cuda_zt, "PP2 stage1");
        let s0 = Shard::connect(&p0.addr.to_string(), RemoteConnectConfig::new(token.clone()))
            .expect("connect PP2 stage0");
        let s1 = Shard::connect(&p1.addr.to_string(), RemoteConnectConfig::new(token.clone()))
            .expect("connect PP2 stage1");

        let edge_policy = HandshakePolicy::open_loopback(CommId(100), 2)
            .with_shared_secret("shard-auth", token.clone());
        let edge_coord = HostCoordinator::bind_tcp(
            SocketAddr::from((Ipv4Addr::LOCALHOST, 0)),
            edge_policy,
            None,
        )
        .expect("bind PP edge bootstrap");
        let edge_addr = comm::format_transport_addr(edge_coord.addr());

        let ov_policy = HandshakePolicy::open_loopback(CommId(200), 2)
            .with_shared_secret("shard-auth", token.clone());
        let ov_coord = HostCoordinator::bind_tcp(
            SocketAddr::from((Ipv4Addr::LOCALHOST, 0)),
            ov_policy,
            None,
        )
        .expect("bind PP overlay bootstrap");
        let ov_addr = comm::format_transport_addr(ov_coord.addr());

        let base_req = load_req(&cuda_zt, None);
        let mesh_plan = MeshPlan::new(2, 1, 1);
        let projected = project_all_stages(&base_req.trace, &mesh_plan).expect("project PP=2");
        let global_analysis = None;

        let mut stages_plan = Vec::new();
        let mut shard_plans = BTreeMap::new();
        for s in 0u32..2 {
            let ps = projected
                .iter()
                .find(|p| p.stage.pp_stage == s)
                .expect("projected stage");
            stages_plan.push(StageAssignment {
                pp_stage: s,
                tp_size: 1,
                layer_start: ps.stage.layer_start,
                layer_end: ps.stage.layer_end,
                shard_ids: vec![s],
                backend_kind: "cuda".into(),
            });
            let mut comm_cfg = CommConfig::default();
            comm_cfg.channels.push(CommChannelConfig {
                id: CommId(100),
                kind: CommGroupKind::PpEdge {
                    src_stage: 0,
                    dst_stage: 1,
                },
                transport: CommTransportKind::CudaIpc,
                world_size: 2,
                local_rank: s,
                peers: vec![PeerEndpoint {
                    rank: 1 - s,
                    node_id: "coord".into(),
                    address: edge_addr.clone(),
                    device_ordinal: None,
                }],
                auth: CommAuth::SharedSecret {
                    token_id: "shard-auth".into(),
                },
            });
            comm_cfg.channels.push(CommChannelConfig {
                id: CommId(200),
                kind: CommGroupKind::OverlayFeedback,
                transport: CommTransportKind::CudaIpc,
                world_size: 2,
                local_rank: s,
                peers: vec![PeerEndpoint {
                    rank: 1 - s,
                    node_id: "coord".into(),
                    address: ov_addr.clone(),
                    device_ordinal: None,
                }],
                auth: CommAuth::SharedSecret {
                    token_id: "shard-auth".into(),
                },
            });
            let mut req = base_req.clone();
            req.trace = ps.trace.clone();
            shard_plans.insert(
                s,
                ShardLoadPlan {
                    handshake: ShardHandshake::default(),
                    coord: ShardCoord {
                        dp_rank: 0,
                        ep_rank: 0,
                        ep_size: 1,
                        pp_stage: s,
                        pp_size: 2,
                        tp_rank: 0,
                        tp_size: 1,
                    },
                    request: req,
                    comm: comm_cfg,
                    global_analysis: global_analysis.clone(),
                },
            );
        }
        let mut shards = BTreeMap::new();
        shards.insert(0, s0);
        shards.insert(1, s1);
        let plan = ShardGroupPlan {
            replica_id: 0,
            mesh: MeshDims {
                dp: 1,
                ep: 1,
                pp: 2,
                tp: 1,
            },
            stages: stages_plan,
            wave_depth: 2,
            comm: CommConfig::default(),
        };
        let mut group = ShardGroup::open(&plan, shard_plans, shards).expect("open PP2 CudaIpc");
        group.attach_comm_coordinators(vec![edge_coord, ov_coord]);

        let loaded = group.loaded().expect("PP2 loaded");
        let stated = loaded.caps.steps.clone();
        let decode_word = single_token_word(&loaded);
        let kv_shape = kv_shape_id(&loaded);
        let total_tokens = PROMPT_TOKENS.len() + DECODE_STEPS;
        let num_pages = (total_tokens as u32).div_ceil(PAGE_SIZE);
        let pages: Vec<u32> = (0..num_pages).collect();
        group.alloc_pages(PageKind::Kv, &pages).unwrap();

        let mut pp_logits = Vec::with_capacity(DECODE_STEPS + 1);
        let prefill_pages = (PROMPT_TOKENS.len() as u32).div_ceil(PAGE_SIZE) as usize;
        let mut ticket = group
            .submit(&FrameSubmission {
                steps: vec![make_step(
                    kv_shape,
                    &PROMPT_TOKENS,
                    0,
                    &pages[..prefill_pages],
                    0,
                    &stated,
                )],
            })
            .unwrap();
        <_ as Engine>::settle_frame(&mut group, &mut ticket).unwrap();
        pp_logits.push(ticket.steps[0].readouts[0].values.clone());

        for (step_idx, &tok) in ref_tokens.iter().enumerate() {
            let pos = (PROMPT_TOKENS.len() + step_idx) as u32;
            let used = (pos + 1).div_ceil(PAGE_SIZE) as usize;
            let mut ticket = group
                .submit(&FrameSubmission {
                    steps: vec![make_step(
                        kv_shape,
                        &[tok],
                        pos,
                        &pages[..used],
                        decode_word,
                        &stated,
                    )],
                })
                .unwrap();
            <_ as Engine>::settle_frame(&mut group, &mut ticket).unwrap();
            pp_logits.push(ticket.steps[0].readouts[0].values.clone());
        }

        assert_zero_sync_recorded_tallies(&group, "pp2_cuda_ipc_overlay", (DECODE_STEPS + 1) as u64);
        let rmses: Vec<f64> = (0..=DECODE_STEPS)
            .map(|s| rel_rmse(&ref_logits[s], &pp_logits[s]))
            .collect();
        let max_rmse = rmses.iter().copied().fold(0.0f64, f64::max);
        let mean_rmse = rmses.iter().sum::<f64>() / rmses.len() as f64;
        let argmax_matches = (0..=DECODE_STEPS)
            .filter(|&s| argmax(&ref_logits[s]) == argmax(&pp_logits[s]))
            .count();
        eprintln!(
            "2-proc 1-GPU CUDA PP=2 (CudaIpc+Overlay) vs T=1 over {} steps: mean_rel_rmse={mean_rmse:.6}, max_rel_rmse={max_rmse:.6}, argmax_match={argmax_matches}/{}",
            DECODE_STEPS + 1,
            DECODE_STEPS + 1
        );
        assert!(
            max_rmse < 5.0e-3 && mean_rmse < 1.0e-3 && argmax_matches == DECODE_STEPS + 1,
            "PP=2 CudaIpc+Overlay logits exceeded tolerance: mean={mean_rmse:.6}, max={max_rmse:.6}, argmax={argmax_matches}/{}",
            DECODE_STEPS + 1
        );
        drop(group);
        drop(p1);
        drop(p0);
    }
}
