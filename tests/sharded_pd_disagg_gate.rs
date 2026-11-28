//! Item (E) Gate: Sharded P/D Disaggregation Real Serving End-to-End.
//!
//! Verifies all five requirements over real `controller`, `gateway`, `pie pool`,
//! `Role::Prefill` runtime, and `Role::Decode` runtime processes:
//!
//! 1. **Asymmetric CPU P/D (`Prefill TP=2 -> Decode TP=1`)**: 64 tokens × 3 concurrent
//!    HTTP `/v1/chat/completions` requests match a solo single-runtime baseline.
//! 2. **Zero Runtime-Proxied KV Bytes (Instrumented)**: asserts
//!    `runtime_kv_bytes_proxied=0` and `shard_data_plane_kv_bytes > 0` on both
//!    Prefill (`shards=2`) and Decode runtimes (all KV bytes move directly
//!    `Shard -> Pool -> Shard` over TCP using `state::reshard::plan`).
//! 3. **Hybrid `RecurrentState` + `WindowedRing` + `FullKv` Continuation**:
//!    asymmetric `Prefill TP=2 -> TCP Pool -> Decode TP=1` transfer preserves both
//!    KV pages and recurrent short-conv boundary state to within numerical tolerance
//!    of a solo oracle.
//! 4. **Decode Failure -> Structured Error**: killing the `Role::Decode` runtime
//!    returns a structured HTTP JSON error (`503`/`502`/`500` with `{"error": ...}`)
//!    without hanging or panicking.
//! 5. **1-GPU CUDA 2-Process P/D (`--budget-device 6GiB` each)**:
//!    - Teacher-forced full-vocab `[151936]` `f32` logits gate across two live
//!      `pie shard --engine cuda` processes (`Prefill -> TCP Pool -> Decode`),
//!      asserting `max_rel_rmse < 1e-3` and `8/8` argmax agreement against solo CUDA.
//!    - End-to-end 2-process `Role::Prefill` + `Role::Decode` serving `Qwen3-0.6B`
//!      over `Shard -> Pool -> Shard` TCP across 3 concurrent prompts with
//!      `runtime_kv_bytes_proxied=0` and `shard_data_plane_kv_bytes > 0`.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

const CUDA_ZT: &str =
    "/tmp/pie-bench-home/artifacts/Qwen--Qwen3-0.6B/qwen--qwen3-0-6b.qwen3-0-6b-bf16-kv-bf16.cuda.zt";

fn pie_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_pie"))
}

fn free_loopback_addr() -> SocketAddr {
    let l = TcpListener::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0))).unwrap();
    l.local_addr().unwrap()
}

/// Reserves two consecutive ports (`port`, `port + 1`) because `worker::link::peer::serve`
/// binds `port` for the peer RPC link and `port + 1` for the bulk listener.
fn free_loopback_port_pair() -> SocketAddr {
    for _ in 0..64 {
        let l1 = TcpListener::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0))).unwrap();
        let addr1 = l1.local_addr().unwrap();
        if let Some(p2) = addr1.port().checked_add(1)
            && TcpListener::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, p2))).is_ok()
        {
            return addr1;
        }
    }
    panic!("failed to allocate adjacent loopback port pair");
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

fn post_chat_raw(
    addr: SocketAddr,
    prompt: &str,
    max_tokens: u32,
    read_timeout: Duration,
) -> Result<(u16, String), String> {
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
        .set_read_timeout(Some(read_timeout))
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
    let status_code: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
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
    Ok((status_code, decoded))
}

fn post_chat_completion(
    addr: SocketAddr,
    prompt: &str,
    max_tokens: u32,
) -> Result<(usize, String), String> {
    let (status, decoded) = post_chat_raw(addr, prompt, max_tokens, Duration::from_secs(240))?;
    if status != 200 {
        return Err(format!("non-200 HTTP response: {status}\n{decoded}"));
    }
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

fn query_chat_concurrent(
    addr: SocketAddr,
    prompts: &[&str],
    max_tokens: u32,
) -> Result<Vec<(usize, String)>, String> {
    std::thread::scope(|s| {
        let handles: Vec<_> = prompts
            .iter()
            .map(|&p| s.spawn(move || post_chat_completion(addr, p, max_tokens)))
            .collect();
        let mut results = Vec::with_capacity(prompts.len());
        for h in handles {
            results.push(h.join().map_err(|_| "client thread panicked".to_string())??);
        }
        Ok(results)
    })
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

fn extract_u64_field(line: &str, key: &str) -> Option<u64> {
    let needle = format!("{key}=");
    let pos = line.find(&needle)?;
    let rest = &line[pos + needle.len()..];
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

fn kill_child(child: &mut Child) {
    let _ = child.kill();
    let _ = child.wait();
}

/// Long prompts (>= 48 tokens each) so every prompt seals multiple 16-token KV pages
/// and triggers `Role::Prefill -> Pool -> Role::Decode` offload on `--offload-min-tokens 16`.
const PD_PROMPTS: [&str; 3] = [
    "In a distributed large language model serving system with disaggregated prefill and decode workers, explain clearly in three concise sentences how separating compute-bound prompt prefill from memory-bandwidth-bound token decode improves tail latency and GPU utilization across concurrent requests.",
    "Write a concise technical explanation of why tensor parallelism partitions attention KV heads evenly across ranks, and describe how an asymmetric prefill-to-decode resharding step gathers split KV heads from two prefill ranks into a single decode rank without recomputing prompt attention.",
    "Compare TCP-based shard-to-pool KV cache transfer against proxying raw KV page bytes through a central runtime control process, focusing on memory copies, head-of-line blocking, and why keeping the runtime control plane strictly metadata-only simplifies fault isolation.",
];

/// Spawns `controller`, `gateway`, and TCP `pool::Pool` inside a background tokio thread
/// and returns `(ctrl_addr, gw_http_addr, gw_worker_addr, pool_addr, shutdown_tx)`.
fn start_cluster_infra() -> (
    SocketAddr,
    SocketAddr,
    SocketAddr,
    SocketAddr,
    std::sync::mpsc::Sender<()>,
) {
    let ctrl_addr = free_loopback_addr();
    let gw_http_addr = free_loopback_addr();
    let gw_worker_addr = free_loopback_addr();
    let pool_addr = free_loopback_addr();

    let (ready_tx, ready_rx) = mpsc::channel();
    let (stop_tx, stop_rx) = mpsc::channel::<()>();

    std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("cluster infra tokio runtime");
        rt.block_on(async move {
            let ctrl = controller::run(controller::Config {
                listen: ctrl_addr.to_string(),
                ..controller::Config::default()
            })
            .await
            .expect("start controller");

            let gw = gateway::run(gateway::Config {
                listen: gw_http_addr,
                worker_listen: gw_worker_addr,
                controller: ctrl_addr.to_string(),
            })
            .await
            .expect("start gateway");

            let pool_store = Arc::new(pool::Pool::new(512 << 20));
            let pool_listener = tokio::net::TcpListener::bind(pool_addr)
                .await
                .expect("bind TCP pool");
            let pool_task = tokio::spawn(transport::tcp::serve(pool_listener, pool_store));

            let _ = ready_tx.send(());
            let _ = tokio::task::spawn_blocking(move || stop_rx.recv()).await;

            pool_task.abort();
            gw.shutdown().await;
            ctrl.shutdown().await;
        });
    });

    ready_rx
        .recv_timeout(Duration::from_secs(15))
        .expect("cluster infra ready");
    (ctrl_addr, gw_http_addr, gw_worker_addr, pool_addr, stop_tx)
}

#[test]
fn sharded_pd_asymmetric_cpu_tp2_to_tp1_serving_and_decode_fault_gate() {
    let cuda_zt = PathBuf::from(CUDA_ZT);
    if !cuda_zt.exists() {
        eprintln!(
            "skipping sharded_pd_asymmetric_cpu_tp2_to_tp1_serving_and_decode_fault_gate: missing {CUDA_ZT}"
        );
        return;
    }

    let tmp = tempfile::tempdir().expect("tempdir");
    let solo_home = tmp.path().join("solo-home");
    let prefill_home = tmp.path().join("prefill-home");
    let decode_home = tmp.path().join("decode-home");
    std::fs::create_dir_all(&solo_home).unwrap();
    std::fs::create_dir_all(&prefill_home).unwrap();
    std::fs::create_dir_all(&decode_home).unwrap();

    // 1. Solo single-runtime CPU baseline (`TP=1`, 64 tokens × 3 concurrent requests).
    let solo_addr = free_loopback_addr();
    let mut solo_proc = Command::new(pie_bin())
        .args([
            "serve",
            &cuda_zt.display().to_string(),
            "--engine",
            "cpu",
            "--listen",
            &solo_addr.to_string(),
        ])
        .env("PIE_HOME", &solo_home)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn solo CPU pie serve");
    let solo_logs = wait_for_stdout_marker(
        &mut solo_proc,
        "Server ready",
        "solo CPU pie serve",
        Duration::from_secs(120),
    );
    let solo_out = query_chat_concurrent(solo_addr, &PD_PROMPTS, 64).unwrap_or_else(|e| {
        kill_child(&mut solo_proc);
        panic!("solo CPU query failed: {e}\nlogs:\n{}", solo_logs.lock().unwrap());
    });
    kill_child(&mut solo_proc);
    for (i, (toks, txt)) in solo_out.iter().enumerate() {
        eprintln!("pd_cpu solo prompt[{i}]: toks={toks} text={txt:?}");
        assert!(*toks >= 8 && !txt.trim().is_empty());
    }

    // 2. Disaggregated cluster: controller + gateway + TCP pool + Prefill (CPU TP=2) + Decode (CPU TP=1).
    let (ctrl_addr, gw_http_addr, gw_worker_addr, pool_addr, stop_infra) = start_cluster_infra();
    let prefill_peer_addr = free_loopback_port_pair();
    let decode_peer_addr = free_loopback_port_pair();

    let mut prefill_proc = Command::new(pie_bin())
        .args([
            "serve",
            &cuda_zt.display().to_string(),
            "--engine",
            "cpu",
            "--tp",
            "2",
            "--role",
            "prefill",
            "--controller",
            &ctrl_addr.to_string(),
            "--gateway",
            &gw_worker_addr.to_string(),
            "--offload-listen",
            &prefill_peer_addr.to_string(),
            "--offload-pool",
            &pool_addr.to_string(),
        ])
        .env("PIE_HOME", &prefill_home)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn CPU TP=2 prefill runtime");
    let prefill_logs = wait_for_stdout_marker(
        &mut prefill_proc,
        "Cluster runtime ready",
        "CPU TP=2 prefill runtime",
        Duration::from_secs(180),
    );

    let mut decode_proc = Command::new(pie_bin())
        .args([
            "serve",
            &cuda_zt.display().to_string(),
            "--engine",
            "cpu",
            "--tp",
            "1",
            "--role",
            "decode",
            "--controller",
            &ctrl_addr.to_string(),
            "--gateway",
            &gw_worker_addr.to_string(),
            "--offload-listen",
            &decode_peer_addr.to_string(),
            "--offload-pool",
            &pool_addr.to_string(),
            "--offload-min-tokens",
            "16",
        ])
        .env("PIE_HOME", &decode_home)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn CPU TP=1 decode runtime");
    let decode_logs = wait_for_stdout_marker(
        &mut decode_proc,
        "Cluster runtime ready",
        "CPU TP=1 decode runtime",
        Duration::from_secs(120),
    );

    // Wait briefly so Prefill's first `StateReport` registers its peer link in the controller
    // and gateway receives the updated `RoutingTable` with both Prefill and Decode workers.
    std::thread::sleep(Duration::from_secs(2));

    let pd_out = query_chat_concurrent(gw_http_addr, &PD_PROMPTS, 64).unwrap_or_else(|e| {
        let p_log = prefill_logs.lock().unwrap().clone();
        let d_log = decode_logs.lock().unwrap().clone();
        kill_child(&mut decode_proc);
        kill_child(&mut prefill_proc);
        let _ = stop_infra.send(());
        panic!("asymmetric CPU P/D query failed: {e}\n--- prefill ---\n{p_log}\n--- decode ---\n{d_log}");
    });

    for (i, ((solo_toks, solo_txt), (pd_toks, pd_txt))) in
        solo_out.iter().zip(pd_out.iter()).enumerate()
    {
        eprintln!("pd_cpu disagg prompt[{i}]: toks={pd_toks} text={pd_txt:?}");
        assert_eq!(
            pd_txt, solo_txt,
            "asymmetric CPU TP=2->TP=1 P/D prompt[{i}] text diverged from solo baseline (solo_toks={solo_toks}, pd_toks={pd_toks})"
        );
    }

    // 3. Verify zero-runtime-proxy instrumentation on BOTH Prefill (shards=2) and Decode (TP=1).
    let prefill_snap = strip_ansi(&prefill_logs.lock().unwrap());
    let decode_snap = strip_ansi(&decode_logs.lock().unwrap());

    let prefill_exports: Vec<&str> = prefill_snap
        .lines()
        .filter(|l| l.contains("exported KV pages directly from shard(s) to pool"))
        .collect();
    let decode_imports: Vec<&str> = decode_snap
        .lines()
        .filter(|l| l.contains("imported resharded KV pages directly from pool into shard(s)"))
        .collect();
    eprintln!("pd_cpu prefill export logs:\n{}", prefill_exports.join("\n"));
    eprintln!("pd_cpu decode import logs:\n{}", decode_imports.join("\n"));

    assert!(
        !prefill_exports.is_empty(),
        "expected Prefill runtime to export KV pages directly from shards to pool;\nprefill logs:\n{prefill_snap}\ndecode logs:\n{decode_snap}"
    );
    assert!(
        !decode_imports.is_empty(),
        "expected Decode runtime to import resharded KV pages directly from pool;\ndecode logs:\n{decode_snap}"
    );
    for line in &prefill_exports {
        assert_eq!(
            extract_u64_field(line, "shards"),
            Some(2),
            "expected Prefill TP=2 to export from 2 shards: {line}"
        );
        assert_eq!(
            extract_u64_field(line, "runtime_kv_bytes_proxied"),
            Some(0),
            "KV bytes must NOT traverse Prefill Runtime process: {line}"
        );
        assert!(
            extract_u64_field(line, "shard_data_plane_kv_bytes").unwrap_or(0) > 0,
            "expected >0 shard data-plane bytes on Prefill: {line}"
        );
    }
    for line in &decode_imports {
        assert_eq!(
            extract_u64_field(line, "runtime_kv_bytes_proxied"),
            Some(0),
            "KV bytes must NOT traverse Decode Runtime process: {line}"
        );
        assert!(
            extract_u64_field(line, "shard_data_plane_kv_bytes").unwrap_or(0) > 0,
            "expected >0 shard data-plane bytes on Decode: {line}"
        );
    }

    // 4. Decode failure test: kill the Decode runtime and assert the gateway returns
    //    a structured HTTP JSON error cleanly (no hang, no panic).
    kill_child(&mut decode_proc);
    std::thread::sleep(Duration::from_millis(500));
    let t_fail = Instant::now();
    let (status, err_body) = post_chat_raw(
        gw_http_addr,
        "Verify decode failure returns a structured error.",
        16,
        Duration::from_secs(20),
    )
    .expect("HTTP connection to gateway must still respond cleanly when decode worker dies");
    eprintln!(
        "pd_cpu decode-fault response in {:?}: HTTP {status} body={err_body}",
        t_fail.elapsed()
    );
    assert!(
        status == 503 || status == 502 || status == 500,
        "expected structured 5xx error when decode worker is dead, got HTTP {status}: {err_body}"
    );
    let err_json: serde_json::Value = serde_json::from_str(&err_body)
        .unwrap_or_else(|e| panic!("decode-fault body must be structured JSON ({e}): {err_body}"));
    assert!(
        err_json.get("error").is_some(),
        "expected JSON `{{\"error\": ...}}` payload on decode failure, got: {err_json}"
    );

    kill_child(&mut prefill_proc);
    let _ = stop_infra.send(());
}

#[test]
fn sharded_pd_hybrid_recurrent_windowed_continuation_gate() {
    use backend_cpu::{CpuBackend, deterministic_weights};
    use comm::{
        CommAuth, CommChannelConfig, CommConfig, CommGroupKind, CommTransportKind, HandshakePolicy,
        HostCoordinator, PeerEndpoint,
    };
    use engine::Engine;
    use engine::fire::{FrameSubmission, KvDelta, Lane, Readout, Step};
    use engine::load::{Budgets, Checkpoint, LoadRequest, Residency};
    use engine::wire::{
        CommId, MeshDims, PageKind, ShardCoord, ShardGroupPlan, ShardHandshake, ShardLoadPlan,
        ShardMutation, StageAssignment,
    };
    use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Weight, ops};
    use poem_compiler::project::{MeshPlan, project_all_stages};
    use shard::Shard;
    use shard::group::ShardGroup;

    const VOCAB: u32 = 32;
    const WIDTH: u64 = 32;
    const HEAD_DIM: u32 = 16;
    const HEADS: u32 = 4;
    const PAGE: u32 = 16;
    const CONV_W: u32 = 4;

    struct HybridModel;

    impl ForwardHybrid for HybridModel {
        fn states(&self) -> StateRows {
            let mut spec = StateRows::new();
            let plane = u64::from(HEADS) * u64::from(HEAD_DIM);
            spec.kv("kv_full", Dtype::F32, [plane, plane], HEAD_DIM);
            spec.kv("kv_win", Dtype::F32, [plane, plane], HEAD_DIM)
                .window(32);
            spec.state("conv_state", [u64::from(CONV_W - 1), WIDTH], Dtype::F32);
            spec
        }

        fn forward(&self, inputs: Input) {
            let w = |name: &str, out: u64, inner: u64| Weight::sym(name, [out, inner], Dtype::F32);
            let plane = u64::from(HEADS) * u64::from(HEAD_DIM);
            let table = w("embed", u64::from(VOCAB), WIDTH);
            let x = ops::gather::embed(&inputs.tokens(), &table, VOCAB);

            // Layer 0: full KV attention.
            let q0 = ops::linear::matmul(&x, &w("q0", plane, WIDTH));
            let k0 = ops::linear::matmul(&x, &w("k0", plane, WIDTH));
            let v0 = ops::linear::matmul(&x, &w("v0", plane, WIDTH));
            ops::attn::kv_append(
                &k0,
                Some(&v0),
                inputs.kv("kv_full"),
                &inputs.write_page("kv_full"),
                &inputs.write_offset("kv_full"),
            );
            let a0 = ops::attn::attend(
                &q0, &inputs, "kv_full", HEADS, HEADS, HEAD_DIM, 0.25, None, None, None, true,
                None, None, false, false,
            );
            let h0 = ops::linear::matmul(&a0, &w("o0", WIDTH, plane));
            let x1 = ops::elemwise::residual_add(&x, &h0);

            // Layer 1: windowed KV attention.
            let q1 = ops::linear::matmul(&x1, &w("q1", plane, WIDTH));
            let k1 = ops::linear::matmul(&x1, &w("k1", plane, WIDTH));
            let v1 = ops::linear::matmul(&x1, &w("v1", plane, WIDTH));
            ops::attn::kv_append(
                &k1,
                Some(&v1),
                inputs.kv("kv_win"),
                &inputs.write_page("kv_win"),
                &inputs.write_offset("kv_win"),
            );
            let a1 = ops::attn::attend(
                &q1, &inputs, "kv_win", HEADS, HEADS, HEAD_DIM, 0.25, None, None, None, true,
                None, None, false, false,
            );
            let h1 = ops::linear::matmul(&a1, &w("o1", WIDTH, plane));
            let x2 = ops::elemwise::residual_add(&x1, &h1);

            // Layer 2: recurrent short-conv SSM state.
            let cw = w("conv_w", WIDTH, u64::from(CONV_W));
            let c_out = ops::ssm::short_conv(&x2, &cw, inputs.state("conv_state"), CONV_W);
            let x3 = ops::elemwise::residual_add(&x2, &c_out);

            let logits = ops::linear::lm_head(&x3, &table);
            poem::output("logits", &logits, None);
        }
    }

    let make_req = |trace| LoadRequest {
        trace,
        checkpoint: Checkpoint::None,
        budgets: Budgets {
            max_lanes: 4,
            max_tokens: 64,
            buckets: vec![1, 16, 32, 64],
            max_adapters: 0,
            page_size: PAGE,
            max_context: 128,
            context_declared: false,
            slots: 4,
            max_patches: None,
            max_images: None,
            max_voxels: None,
            max_clips: None,
        },
        residency: Residency::default(),
        ordinal: 0,
        frames_in_flight: 1,
        steps: engine::StepRules::default(),
    };

    let make_step = |tokens: &[u32], start_pos: u32, pages: &[u32]| -> Step {
        let positions: Vec<u32> = (start_pos..start_pos + tokens.len() as u32).collect();
        Step {
            lanes: vec![Lane {
                slot: 0,
                tokens: tokens.to_vec(),
                positions,
                kv: KvDelta {
                    held: start_pos,
                    folded: start_pos,
                    write_end: start_pos + tokens.len() as u32,
                    readable: start_pos,
                    set: 0,
                },
                readout: Readout::Last,
                tables: vec![(engine::chunk::ShapeId(0), pages.to_vec())],
                ..Lane::default()
            }],
            ..Step::default()
        }
    };

    let trace = poem::trace_hybrid("tiny-hybrid-pd", &HybridModel, Platform::Cuda);
    let weights = deterministic_weights(1337);
    let prompt: Vec<u32> = (0..32).map(|i| (i * 7 + 3) % VOCAB).collect();
    let suffix: Vec<u32> = (0..16).map(|i| (i * 5 + 1) % VOCAB).collect();

    // 1. Solo TP=1 oracle: prefill 32 tokens, then decode 16 tokens one-by-one.
    let mut oracle = Shard::local(Box::new(CpuBackend::with_weights(Arc::clone(&weights))));
    oracle.load(make_req(trace.clone())).expect("load oracle");
    oracle
        .apply(vec![ShardMutation::AllocPages {
            kind: PageKind::Kv,
            pages: vec![0, 1, 2],
        }])
        .unwrap();
    let _ = oracle
        .submit(&FrameSubmission::of(make_step(&prompt, 0, &[0, 1])))
        .expect("oracle prefill");
    let mut oracle_logits = Vec::with_capacity(suffix.len());
    for (i, &tok) in suffix.iter().enumerate() {
        let pos = 32 + i as u32;
        let t = oracle
            .submit(&FrameSubmission::of(make_step(&[tok], pos, &[0, 1, 2])))
            .expect("oracle decode");
        oracle_logits.push(t.steps[0].readouts[0].values.clone());
    }

    // 2. Live TCP `pool::Pool` server.
    let pool_addr = free_loopback_addr();
    let (pool_ready_tx, pool_ready_rx) = mpsc::channel();
    let (pool_stop_tx, pool_stop_rx) = mpsc::channel::<()>();
    std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async move {
            let store = Arc::new(pool::Pool::new(64 << 20));
            let listener = tokio::net::TcpListener::bind(pool_addr).await.unwrap();
            let task = tokio::spawn(transport::tcp::serve(listener, store));
            let _ = pool_ready_tx.send(());
            let _ = tokio::task::spawn_blocking(move || pool_stop_rx.recv()).await;
            task.abort();
        });
    });
    pool_ready_rx.recv_timeout(Duration::from_secs(5)).unwrap();

    // 3. Asymmetric Prefill TP=2 ShardGroup -> ExportKvToPool over live TCP.
    let projected = project_all_stages(&trace, &MeshPlan::new(1, 2, 1)).expect("project tp=2");
    let ps = &projected[0];
    let tp_coord = HostCoordinator::bind_tcp(
        SocketAddr::from((Ipv4Addr::LOCALHOST, 0)),
        HandshakePolicy::open_loopback(CommId::DEFAULT_TP, 2),
        None,
    )
    .expect("bind TP coordinator");
    let tp_addr = comm::format_transport_addr(tp_coord.addr());

    let mut prefill_shards = BTreeMap::new();
    let mut prefill_plans = BTreeMap::new();
    for rank in 0u32..2 {
        let mut comm_cfg = CommConfig::default();
        comm_cfg.channels.push(CommChannelConfig {
            id: CommId::DEFAULT_TP,
            kind: CommGroupKind::Tp,
            transport: CommTransportKind::Tcp,
            world_size: 2,
            local_rank: rank,
            peers: vec![PeerEndpoint {
                rank: 1 - rank,
                node_id: "coord".into(),
                address: tp_addr.clone(),
                device_ordinal: None,
            }],
            auth: CommAuth::None,
        });
        prefill_shards.insert(
            rank,
            Shard::local(Box::new(CpuBackend::with_weights(Arc::clone(&weights)))),
        );
        prefill_plans.insert(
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
                request: make_req(ps.trace.clone()),
                comm: comm_cfg,
                global_analysis: None,
            },
        );
    }
    let prefill_group_plan = ShardGroupPlan {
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
            layer_start: ps.stage.layer_start,
            layer_end: ps.stage.layer_end,
            shard_ids: vec![0, 1],
            backend_kind: "cpu".into(),
        }],
        wave_depth: 1,
        comm: Default::default(),
    };
    let mut prefill_group =
        ShardGroup::open(&prefill_group_plan, prefill_plans, prefill_shards).expect("open tp2");
    prefill_group.attach_comm_coordinators(vec![tp_coord]);
    prefill_group
        .alloc_pages(PageKind::Kv, &[10, 11])
        .expect("alloc prefill pages");
    let _ = prefill_group
        .submit(&FrameSubmission::of(make_step(&prompt, 0, &[10, 11])))
        .expect("prefill tp=2");

    let logical_keys = [[0xA1u8; 32], [0xB2u8; 32]];
    let (exported_bytes, src_layouts) = prefill_group
        .peers()
        .expect("prefill group peers")
        .export_kv_to_pool(&pool_addr.to_string(), &logical_keys, &[10, 11])
        .expect("export hybrid TP=2 pages to TCP pool");
    assert_eq!(src_layouts.len(), 2);
    assert!(exported_bytes > 0);
    // Confirm hybrid layout carries FullKv + WindowedKv + Recurrent layers.
    assert!(
        src_layouts[0]
            .layers
            .iter()
            .any(|l| matches!(l.kind, state::LayerKind::WindowedKv { window: 32 }))
    );
    assert!(
        src_layouts[0]
            .layers
            .iter()
            .any(|l| matches!(l.kind, state::LayerKind::Recurrent { state_bytes } if state_bytes > 0))
    );

    // 4. Fresh Decode TP=1 Shard -> ImportKvFromPool (reshard TP=2 -> TP=1) -> continue decode!
    let mut decode_shard = Shard::local(Box::new(CpuBackend::with_weights(Arc::clone(&weights))));
    decode_shard
        .load(make_req(trace))
        .expect("load decode TP=1");
    decode_shard
        .apply(vec![ShardMutation::AllocPages {
            kind: PageKind::Kv,
            pages: vec![20, 21, 22],
        }])
        .unwrap();
    let imported_bytes = decode_shard
        .peers()
        .expect("decode peers")
        .import_kv_from_pool(
            &pool_addr.to_string(),
            &src_layouts,
            &logical_keys,
            &[20, 21],
        )
        .expect("import resharded hybrid pages from TCP pool");
    assert!(imported_bytes > 0);

    let mut max_rel_rmse = 0.0f64;
    for (i, &tok) in suffix.iter().enumerate() {
        let pos = 32 + i as u32;
        let t = decode_shard
            .submit(&FrameSubmission::of(make_step(&[tok], pos, &[20, 21, 22])))
            .expect("decode continuation step");
        let got = &t.steps[0].readouts[0].values;
        let want = &oracle_logits[i];
        let mut diff_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        for (&a, &b) in want.iter().zip(got.iter()) {
            let d = f64::from(a) - f64::from(b);
            diff_sq += d * d;
            ref_sq += f64::from(a) * f64::from(a);
        }
        let r = if ref_sq == 0.0 {
            diff_sq.sqrt()
        } else {
            (diff_sq / ref_sq).sqrt()
        };
        max_rel_rmse = max_rel_rmse.max(r);
    }
    eprintln!(
        "hybrid_pd TP=2->Pool->TP=1 (FullKv + WindowedKv + Recurrent short_conv): exported_bytes={exported_bytes}, imported_bytes={imported_bytes}, max_rel_rmse={max_rel_rmse:.2e}"
    );
    assert!(
        max_rel_rmse < 1e-4,
        "hybrid P/D continuation diverged from solo oracle: max_rel_rmse={max_rel_rmse}"
    );
    let _ = CommId::DEFAULT_TP;
    let _ = pool_stop_tx.send(());
}

#[cfg(feature = "cuda")]
fn run_cuda_two_process_pd_teacher_forced_logits_gate(
    cuda_zt: &std::path::Path,
    tmp: &std::path::Path,
) {
    use engine::Engine;
    use engine::chunk::{ShapeId, SlotRole};
    use engine::fire::{FrameSubmission, KvDelta, Lane, Readout, Step};
    use engine::load::{Allowance, Budgets, Residency};
    use engine::wire::PageKind;
    use shard::Shard;
    use shard::remote::RemoteConnectConfig;

    const PAGE_SIZE: u32 = 16;
    const PROMPT_TOKENS: [u32; 32] = [
        151644, 872, 198, 3838, 374, 279, 6722, 315, 9625, 30, 151645, 198, 151644, 77091, 198,
        785, 6722, 315, 9625, 374, 12095, 13, 3838, 374, 220, 17, 489, 220, 17, 30, 151645, 198,
    ];
    const DECODE_STEPS: usize = 8;

    let token = "cuda-pd-logits-secret".to_string();
    let token_file = tmp.join("pd-logits.token");
    std::fs::write(&token_file, format!("{token}\n")).unwrap();

    let spawn_shard = |home: &std::path::Path, label: &str| -> (Child, SocketAddr, Arc<Mutex<String>>) {
        std::fs::create_dir_all(home).unwrap();
        let addr = free_loopback_addr();
        let mut child = Command::new(pie_bin())
            .args([
                "shard",
                "--listen",
                &addr.to_string(),
                "--engine",
                "cuda",
                "--device",
                "cuda:0",
                "--auth-token-file",
                &token_file.display().to_string(),
            ])
            .env("PIE_HOME", home)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap_or_else(|e| panic!("spawn {label}: {e}"));
        let logs = wait_for_stdout_marker(
            &mut child,
            "Shard ready at",
            label,
            Duration::from_secs(60),
        );
        (child, addr, logs)
    };

    let load_req = || {
        let overrides = runtime::engine::load::Overrides::default();
        let budgets = Budgets {
            max_lanes: 16,
            max_tokens: 256,
            buckets: Vec::new(),
            max_adapters: 0,
            page_size: PAGE_SIZE,
            max_context: 512,
            context_declared: false,
            slots: 0,
            max_patches: None,
            max_images: None,
            max_voxels: None,
            max_clips: None,
        };
        let residency = Residency {
            device: Allowance {
                budget: Some(6u64 << 30),
            },
            device_kv_budget: Some(256u64 << 20),
            disk_kv_budget: Some(0),
            ..Default::default()
        };
        runtime::engine::load::request(
            &overrides,
            cuda_zt,
            poem::Platform::Cuda,
            budgets,
            residency,
            0,
            1,
        )
        .expect("build CUDA LoadRequest")
    };

    let make_step = |kv_shape: ShapeId,
                     tokens: &[u32],
                     start_pos: u32,
                     pages: &[u32],
                     word: u64,
                     stated: &engine::StatedSteps|
     -> Step {
        let positions: Vec<u32> = (start_pos..start_pos + tokens.len() as u32).collect();
        let lane = Lane {
            slot: 0,
            word,
            tokens: tokens.to_vec(),
            positions,
            kv: KvDelta {
                held: start_pos,
                folded: start_pos,
                write_end: start_pos + tokens.len() as u32,
                readable: start_pos,
                set: 0,
            },
            readout: Readout::Last,
            tables: vec![(kv_shape, pages.to_vec())],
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
    };

    let argmax = |v: &[f32]| -> u32 {
        v.iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(i, _)| i as u32)
            .unwrap_or(0)
    };
    let rel_rmse = |a: &[f32], b: &[f32]| -> f64 {
        assert_eq!(a.len(), b.len(), "logits vocab length mismatch");
        let mut diff_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let d = f64::from(x) - f64::from(y);
            diff_sq += d * d;
            ref_sq += f64::from(x) * f64::from(x);
        }
        if ref_sq == 0.0 {
            diff_sq.sqrt()
        } else {
            (diff_sq / ref_sq).sqrt()
        }
    };

    // Live TCP KV pool server for Shard -> Pool -> Shard direct transfer.
    let pool_addr = free_loopback_addr();
    let (pool_ready_tx, pool_ready_rx) = mpsc::channel();
    let (pool_stop_tx, pool_stop_rx) = mpsc::channel::<()>();
    std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async move {
            let store = Arc::new(pool::Pool::new(128 << 20));
            let listener = tokio::net::TcpListener::bind(pool_addr).await.unwrap();
            let task = tokio::spawn(transport::tcp::serve(listener, store));
            let _ = pool_ready_tx.send(());
            let _ = tokio::task::spawn_blocking(move || pool_stop_rx.recv()).await;
            task.abort();
        });
    });
    pool_ready_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("pool ready");

    // Process 1: Prefill CUDA shard -> prefill 32 tokens into pages [0, 1], export to TCP pool,
    // then run 8 greedy teacher-forced steps locally as the solo CUDA oracle.
    let (mut prefill_child, prefill_addr, _prefill_logs) =
        spawn_shard(&tmp.join("pd-shard-prefill"), "CUDA prefill shard");
    let mut prefill_shard = Shard::connect(
        &prefill_addr.to_string(),
        RemoteConnectConfig::new(token.clone()),
    )
    .expect("connect CUDA prefill shard");
    let loaded = prefill_shard
        .load(load_req())
        .expect("load CUDA prefill shard");
    let stated = loaded.caps.steps.clone();
    let decode_word = loaded
        .caps
        .facts
        .table
        .iter()
        .position(|f| format!("{f:?}") == "Builtin(SingleToken)")
        .map_or(0, |bit| 1u64 << bit);
    let kv_shape = loaded
        .caps
        .chunks
        .shapes
        .iter()
        .find(|s| s.role == SlotRole::State)
        .expect("state shape in loaded caps")
        .id;

    prefill_shard
        .vm_memory()
        .unwrap()
        .alloc_pages(PageKind::Kv, &[0, 1, 2])
        .expect("alloc prefill KV pages");
    // Prefill the 32-token prompt across two 16-token chunks (filling KV pages 0 and 1).
    let mut prefill_c0 = prefill_shard
        .submit(&FrameSubmission {
            steps: vec![make_step(
                kv_shape,
                &PROMPT_TOKENS[..16],
                0,
                &[0],
                0,
                &stated,
            )],
        })
        .expect("CUDA prefill chunk 0");
    prefill_shard
        .settle_frame(&mut prefill_c0)
        .expect("settle CUDA prefill chunk 0");
    let mut prefill_ticket = prefill_shard
        .submit(&FrameSubmission {
            steps: vec![make_step(
                kv_shape,
                &PROMPT_TOKENS[16..32],
                16,
                &[0, 1],
                0,
                &stated,
            )],
        })
        .expect("CUDA prefill chunk 1");
    prefill_shard
        .settle_frame(&mut prefill_ticket)
        .expect("settle CUDA prefill chunk 1");
    let first_tok = argmax(&prefill_ticket.steps[0].readouts[0].values);

    let logical_keys = [[0xC1u8; 32], [0xD2u8; 32]];
    let (exported_bytes, src_layout) = prefill_shard
        .peers()
        .expect("CUDA prefill peers")
        .export_kv_to_pool(&pool_addr.to_string(), &logical_keys, &[0, 1])
        .expect("export CUDA KV pages directly to TCP pool");
    assert!(
        exported_bytes > 0,
        "CUDA prefill shard must export >0 KV bytes"
    );

    // Solo CUDA oracle continuation on the same prefilled KV pages.
    let mut teacher_tokens = Vec::with_capacity(DECODE_STEPS);
    let mut oracle_logits = Vec::with_capacity(DECODE_STEPS);
    let mut cur_tok = first_tok;
    for step_idx in 0..DECODE_STEPS {
        teacher_tokens.push(cur_tok);
        let pos = PROMPT_TOKENS.len() as u32 + step_idx as u32;
        let mut ticket = prefill_shard
            .submit(&FrameSubmission {
                steps: vec![make_step(
                    kv_shape,
                    &[cur_tok],
                    pos,
                    &[0, 1, 2],
                    decode_word,
                    &stated,
                )],
            })
            .expect("solo CUDA oracle decode");
        prefill_shard
            .settle_frame(&mut ticket)
            .expect("settle solo CUDA oracle decode");
        let l = ticket.steps[0].readouts[0].values.clone();
        cur_tok = argmax(&l);
        oracle_logits.push(l);
    }

    // Process 2: Fresh Decode CUDA shard -> import KV pages [0, 1] from TCP pool into [10, 11],
    // then run the exact same 8 teacher-forced continuation tokens and compare full-vocab logits.
    let (mut decode_child, decode_addr, _decode_logs) =
        spawn_shard(&tmp.join("pd-shard-decode"), "CUDA decode shard");
    let mut decode_shard = Shard::connect(
        &decode_addr.to_string(),
        RemoteConnectConfig::new(token),
    )
    .expect("connect CUDA decode shard");
    let _ = decode_shard
        .load(load_req())
        .expect("load CUDA decode shard");
    decode_shard
        .vm_memory()
        .unwrap()
        .alloc_pages(PageKind::Kv, &[10, 11, 12])
        .expect("alloc decode KV pages");
    let imported_bytes = decode_shard
        .peers()
        .expect("CUDA decode peers")
        .import_kv_from_pool(&pool_addr.to_string(), &src_layout, &logical_keys, &[10, 11])
        .expect("import CUDA KV pages directly from TCP pool");
    assert_eq!(
        imported_bytes, exported_bytes,
        "imported KV bytes must equal exported KV bytes"
    );

    let mut max_rel_rmse = 0.0f64;
    let mut sum_rel_rmse = 0.0f64;
    let mut argmax_matches = 0usize;
    for (step_idx, &tok) in teacher_tokens.iter().enumerate() {
        let pos = PROMPT_TOKENS.len() as u32 + step_idx as u32;
        let mut ticket = decode_shard
            .submit(&FrameSubmission {
                steps: vec![make_step(
                    kv_shape,
                    &[tok],
                    pos,
                    &[10, 11, 12],
                    decode_word,
                    &stated,
                )],
            })
            .expect("CUDA P/D decode continuation");
        decode_shard
            .settle_frame(&mut ticket)
            .expect("settle CUDA P/D decode continuation");
        let got = &ticket.steps[0].readouts[0].values;
        let want = &oracle_logits[step_idx];
        let r = rel_rmse(want, got);
        max_rel_rmse = max_rel_rmse.max(r);
        sum_rel_rmse += r;
        if argmax(want) == argmax(got) {
            argmax_matches += 1;
        }
    }
    let mean_rel_rmse = sum_rel_rmse / DECODE_STEPS as f64;
    eprintln!(
        "2-proc 1-GPU CUDA P/D teacher-forced logits (Qwen3-0.6B, 32p+{DECODE_STEPS}d, exported={exported_bytes}B): mean_rel_rmse={mean_rel_rmse:.6}, max_rel_rmse={max_rel_rmse:.6}, argmax_match={argmax_matches}/{DECODE_STEPS}"
    );

    drop(decode_shard);
    drop(prefill_shard);
    kill_child(&mut decode_child);
    kill_child(&mut prefill_child);
    let _ = pool_stop_tx.send(());

    assert!(
        max_rel_rmse < 1e-3,
        "2-proc CUDA P/D logits diverged from solo CUDA oracle: max_rel_rmse={max_rel_rmse:.6}"
    );
    assert_eq!(
        argmax_matches, DECODE_STEPS,
        "2-proc CUDA P/D argmax mismatch: {argmax_matches}/{DECODE_STEPS}"
    );
}

#[cfg(feature = "cuda")]
#[test]
fn sharded_pd_single_gpu_cuda_two_process_gate() {
    let cuda_zt = PathBuf::from(CUDA_ZT);
    if !cuda_zt.exists() {
        eprintln!("skipping sharded_pd_single_gpu_cuda_two_process_gate: missing {CUDA_ZT}");
        return;
    }

    let tmp = tempfile::tempdir().expect("tempdir");

    // 1. Formal numerical accuracy gate: 2-process 1-GPU CUDA P/D teacher-forced
    //    full-vocab `[151936]` `f32` logits vs solo CUDA continuation.
    run_cuda_two_process_pd_teacher_forced_logits_gate(&cuda_zt, tmp.path());

    let prefill_home = tmp.path().join("cuda-prefill-home");
    let decode_home = tmp.path().join("cuda-decode-home");
    std::fs::create_dir_all(&prefill_home).unwrap();
    std::fs::create_dir_all(&decode_home).unwrap();

    // 2. 2-process 1-GPU CUDA disaggregated P/D: controller + gateway + TCP pool + Prefill + Decode.
    let (ctrl_addr, gw_http_addr, gw_worker_addr, pool_addr, stop_infra) = start_cluster_infra();
    let prefill_peer_addr = free_loopback_port_pair();
    let decode_peer_addr = free_loopback_port_pair();

    let mut prefill_proc = Command::new(pie_bin())
        .args([
            "serve",
            &cuda_zt.display().to_string(),
            "--engine",
            "cuda",
            "--device",
            "cuda:0",
            "--budget-device",
            "6442450944",
            "--budget-host",
            "268435456",
            "--no-measure",
            "--role",
            "prefill",
            "--controller",
            &ctrl_addr.to_string(),
            "--gateway",
            &gw_worker_addr.to_string(),
            "--offload-listen",
            &prefill_peer_addr.to_string(),
            "--offload-pool",
            &pool_addr.to_string(),
        ])
        .env("PIE_HOME", &prefill_home)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn CUDA prefill runtime");
    let prefill_logs = wait_for_stdout_marker(
        &mut prefill_proc,
        "Cluster runtime ready",
        "CUDA prefill runtime",
        Duration::from_secs(120),
    );

    let mut decode_proc = Command::new(pie_bin())
        .args([
            "serve",
            &cuda_zt.display().to_string(),
            "--engine",
            "cuda",
            "--device",
            "cuda:0",
            "--budget-device",
            "6442450944",
            "--budget-host",
            "268435456",
            "--no-measure",
            "--role",
            "decode",
            "--controller",
            &ctrl_addr.to_string(),
            "--gateway",
            &gw_worker_addr.to_string(),
            "--offload-listen",
            &decode_peer_addr.to_string(),
            "--offload-pool",
            &pool_addr.to_string(),
            "--offload-min-tokens",
            "16",
        ])
        .env("PIE_HOME", &decode_home)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn CUDA decode runtime");
    let decode_logs = wait_for_stdout_marker(
        &mut decode_proc,
        "Cluster runtime ready",
        "CUDA decode runtime",
        Duration::from_secs(120),
    );

    std::thread::sleep(Duration::from_secs(2));

    let pd_out = query_chat_concurrent(gw_http_addr, &PD_PROMPTS, 64).unwrap_or_else(|e| {
        let p_log = prefill_logs.lock().unwrap().clone();
        let d_log = decode_logs.lock().unwrap().clone();
        kill_child(&mut decode_proc);
        kill_child(&mut prefill_proc);
        let _ = stop_infra.send(());
        panic!("1-GPU CUDA P/D query failed: {e}\n--- prefill ---\n{p_log}\n--- decode ---\n{d_log}");
    });

    for (i, (pd_toks, pd_txt)) in pd_out.iter().enumerate() {
        eprintln!("pd_cuda prompt[{i}]: pd_toks={pd_toks} text={pd_txt:?}");
        assert!(
            *pd_toks >= 8 && !pd_txt.trim().is_empty(),
            "CUDA P/D prompt[{i}] produced empty output"
        );
    }

    let prefill_snap = strip_ansi(&prefill_logs.lock().unwrap());
    let decode_snap = strip_ansi(&decode_logs.lock().unwrap());
    let prefill_exports: Vec<&str> = prefill_snap
        .lines()
        .filter(|l| l.contains("exported KV pages directly from shard(s) to pool"))
        .collect();
    let decode_imports: Vec<&str> = decode_snap
        .lines()
        .filter(|l| l.contains("imported resharded KV pages directly from pool into shard(s)"))
        .collect();
    eprintln!("pd_cuda prefill export logs:\n{}", prefill_exports.join("\n"));
    eprintln!("pd_cuda decode import logs:\n{}", decode_imports.join("\n"));

    assert!(!prefill_exports.is_empty(), "missing CUDA prefill export logs:\n{prefill_snap}");
    assert!(!decode_imports.is_empty(), "missing CUDA decode import logs:\n{decode_snap}");
    for line in prefill_exports.iter().chain(decode_imports.iter()) {
        assert_eq!(
            extract_u64_field(line, "runtime_kv_bytes_proxied"),
            Some(0),
            "KV bytes must NOT traverse CUDA Runtime process: {line}"
        );
        assert!(
            extract_u64_field(line, "shard_data_plane_kv_bytes").unwrap_or(0) > 0,
            "expected >0 shard data-plane bytes on CUDA P/D: {line}"
        );
    }

    kill_child(&mut decode_proc);
    kill_child(&mut prefill_proc);
    let _ = stop_infra.send(());
}
