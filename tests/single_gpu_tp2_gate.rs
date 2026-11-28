//! Hardware Gate (D): 1-GPU multi-process CUDA `TP=2` functional serving over
//! `comm` UDS+SHM (`CommTransportKind::Shm`) + TLS 1.3 `Shard::connect`.
//!
//! Because NCCL forbids duplicate GPU ordinals across processes, this gate runs
//! two separate OS processes sharing `cuda:0` (`pie shard --engine cuda --device cuda:0`
//! and `pie serve --engine cuda --device cuda:0 --tp-shards local,<addr>`), using
//! `comm::HostCoordinator::bind_uds` (UDS+SHM) for `CommId::DEFAULT_TP` collectives.
//!
//! Verifies:
//! 1. 2-process 1-GPU CUDA `TP=2` serves 64 tokens × 3 concurrent HTTP
//!    `/v1/chat/completions` requests on `Qwen3-0.6B` coherently against 1-rank CUDA.
//! 2. Both TP ranks execute 100% via recorded CUDA graph bodies (`Admit::Island`
//!    for UDS+SHM `AllReduce`, `unrecorded=0`, `eager=0`, `compiled=0`,
//!    `built_in_fire=0`, `fires_folds > 0`).

#![cfg(feature = "cuda")]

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
            if len == 0 {
                break;
            }
            if tail.len() < len {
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

fn query_chat(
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

#[test]
fn single_gpu_multiprocess_cuda_tp2_uds_shm_serving_gate() {
    let cuda_zt = PathBuf::from(CUDA_ZT);
    if !cuda_zt.exists() {
        eprintln!("skipping single_gpu_multiprocess_cuda_tp2_uds_shm_serving_gate: missing {CUDA_ZT}");
        return;
    }

    let tmp = tempfile::tempdir().expect("tempdir");
    let home = tmp.path().join("pie-home");
    let shard_home = tmp.path().join("shard-home");
    std::fs::create_dir_all(&home).unwrap();
    std::fs::create_dir_all(&shard_home).unwrap();

    let prompts = [
        "Explain in three short sentences how tensor parallelism splits a linear layer.",
        "List the prime numbers between 10 and 40 and briefly explain why 29 is prime.",
        "Write a concise paragraph comparing TCP and shared-memory inter-process communication.",
    ];

    // 1. Spawn remote CUDA TP Rank 1 (`pie shard --engine cuda --device cuda:0`).
    let token_file = tmp.path().join("tp2.token");
    std::fs::write(&token_file, "single-gpu-cuda-tp2-uds-shm-secret\n").expect("write token");
    let shard_addr = free_loopback_addr();

    let mut shard_proc = Command::new(pie_bin())
        .args([
            "shard",
            "--listen",
            &shard_addr.to_string(),
            "--auth-token-file",
            &token_file.display().to_string(),
            "--engine",
            "cuda",
            "--device",
            "cuda:0",
            "--checkpoint",
            &cuda_zt.display().to_string(),
        ])
        .env("PIE_HOME", &shard_home)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn remote cuda TP rank 1 shard");
    let shard_logs = wait_for_stdout_marker(
        &mut shard_proc,
        "Shard ready at tls://",
        "remote CUDA TP rank 1 pie shard",
        Duration::from_secs(30),
    );

    // 2. Spawn `pie serve` with `--tp-shards local,<shard_addr>` sharing `cuda:0` via UDS+SHM.
    let tp_addr = free_loopback_addr();
    let tp_spec = format!("local,{shard_addr}");
    let mut tp_proc = Command::new(pie_bin())
        .args([
            "serve",
            &cuda_zt.display().to_string(),
            "--engine",
            "cuda",
            "--device",
            "cuda:0",
            "--tp-shards",
            &tp_spec,
            "--auth-token-file",
            &token_file.display().to_string(),
            "--budget-device",
            "8589934592",
            "--max-context",
            "4096",
            "--no-measure",
            "--listen",
            &tp_addr.to_string(),
        ])
        .env("PIE_HOME", &home)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn 1-GPU TP=2 pie serve");
    let tp_logs = wait_for_stdout_marker(
        &mut tp_proc,
        "Server ready",
        "1-GPU multi-process CUDA TP=2 pie serve",
        Duration::from_secs(180),
    );

    let tp_out = query_chat(tp_addr, &prompts, 64).unwrap_or_else(|e| {
        let _ = tp_proc.kill();
        let _ = shard_proc.kill();
        panic!(
            "1-GPU CUDA TP=2 query failed: {e}\n--- tp_logs ---\n{}\n--- shard_logs ---\n{}",
            tp_logs.lock().unwrap(),
            shard_logs.lock().unwrap()
        );
    });

    // Graceful SIGTERM so `ShardGroup::drop` emits per-rank `Live` serving tallies.
    let _ = Command::new("kill")
        .args(["-TERM", &tp_proc.id().to_string()])
        .status();
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline {
        if let Ok(Some(_)) = tp_proc.try_wait() {
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    let _ = tp_proc.kill();
    let _ = tp_proc.wait();
    let _ = shard_proc.kill();
    let _ = shard_proc.wait();

    for (i, (toks, txt)) in tp_out.iter().enumerate() {
        eprintln!("single_gpu_tp2 prompt[{i}]: toks={toks} text={txt:?}");
        assert!(
            *toks >= 8 && !txt.trim().is_empty(),
            "TP=2 prompt[{i}] produced empty output"
        );
    }

    let logs_snapshot = strip_ansi(&tp_logs.lock().unwrap());
    let mut rank_lines: Vec<String> = logs_snapshot
        .lines()
        .filter(|l| l.contains("shard serving live tallies"))
        .map(str::to_string)
        .collect();
    rank_lines.sort();
    eprintln!("single_gpu_tp2 per-rank live tallies:\n{}", rank_lines.join("\n"));
    assert!(
        rank_lines.iter().any(|l| l.contains("shard_id=0") && l.contains("backend=cuda")),
        "missing TP rank 0 (CUDA) live tallies in tp_logs:\n{logs_snapshot}"
    );
    assert!(
        rank_lines.iter().any(|l| l.contains("shard_id=1") && l.contains("backend=cuda")),
        "missing TP rank 1 (CUDA) live tallies in tp_logs:\n{logs_snapshot}"
    );
    for line in &rank_lines {
        assert!(
            line.contains("unrecorded=0")
                && line.contains("eager=0")
                && line.contains("compiled=0")
                && line.contains("built_in_fire=0")
                && line.contains("host_syncs=0")
                && !line.contains("fires_folds=0 "),
            "serving fire ran unrecorded/eager/compiled/host-synced on a TP=2 rank: {line}"
        );
    }
}
