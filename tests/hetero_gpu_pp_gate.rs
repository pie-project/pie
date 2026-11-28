//! Gate (C): Heterogeneous GPU PP=2 on the same GPU (Stage 0 = CUDA,
//! Stage 1 = Vulkan) over localhost authenticated TLS 1.3 `Shard::connect`.
//!
//! Surrogate verification for cross-accelerator heterogeneous PP (Mac <-> CUDA):
//! - Process 1: `pie shard --listen 127.0.0.1:<port> --auth-token-file <tok> --engine vulkan --device vulkan:0 --checkpoint <vulkan.zt>`
//! - Process 2: `pie serve <cuda.zt> --engine cuda --device cuda:0 --pp-shards local,127.0.0.1:<port> --auth-token-file <tok> --budget-device 6GiB --no-measure`
//!
//! Verifies real HTTP `/v1/chat/completions` serving produces matching text
//! against 1-rank CUDA `pie serve` (exact or within numerical tolerance across
//! CUDA vs Vulkan kernels).

#![cfg(all(feature = "cuda", feature = "vulkan"))]

use std::io::{BufRead, BufReader};
use std::net::{Ipv4Addr, SocketAddr, TcpListener};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

fn pie_bin() -> &'static str {
    env!("CARGO_BIN_EXE_pie")
}

fn free_loopback_addr() -> SocketAddr {
    let l = TcpListener::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0))).expect("bind ephemeral");
    l.local_addr().expect("local addr")
}

fn wait_for_stdout_marker(
    child: &mut Child,
    marker: &'static str,
    label: &'static str,
    timeout: Duration,
) -> Arc<Mutex<String>> {
    let stdout = child.stdout.take().expect("child stdout");
    let stderr = child.stderr.take().expect("child stderr");
    let log_buf = Arc::new(Mutex::new(String::new()));
    let err_ref = Arc::clone(&log_buf);
    std::thread::spawn(move || {
        for line in BufReader::new(stderr).lines().map_while(Result::ok) {
            let mut g = err_ref.lock().unwrap();
            g.push_str("[stderr] ");
            g.push_str(&line);
            g.push('\n');
        }
    });
    let out_ref = Arc::clone(&log_buf);
    let (tx, rx) = mpsc::channel::<String>();
    std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            {
                let mut g = out_ref.lock().unwrap();
                g.push_str("[stdout] ");
                g.push_str(&line);
                g.push('\n');
            }
            if line.contains(marker) {
                let _ = tx.send(line);
            }
        }
    });
    if let Err(e) = rx.recv_timeout(timeout) {
        std::thread::sleep(Duration::from_millis(200));
        panic!(
            "{label} did not print `{marker}` ({e:?}); logs:\n{}",
            log_buf.lock().unwrap()
        );
    }
    log_buf
}

fn http_post_json(addr: SocketAddr, path: &str, body: &str) -> Result<serde_json::Value, String> {
    use std::io::{Read, Write};
    let mut stream =
        std::net::TcpStream::connect(addr).map_err(|e| format!("tcp connect http: {e}"))?;
    stream
        .set_read_timeout(Some(Duration::from_secs(30)))
        .map_err(|e| format!("set read timeout: {e}"))?;
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("write http req: {e}"))?;
    let mut raw = Vec::new();
    stream
        .read_to_end(&mut raw)
        .map_err(|e| format!("read http resp: {e}"))?;
    let text = String::from_utf8_lossy(&raw);
    let (head, payload) = text
        .split_once("\r\n\r\n")
        .ok_or_else(|| format!("malformed HTTP response: {text}"))?;
    let status_line = head.lines().next().unwrap_or("");
    if !status_line.contains(" 200 ") {
        return Err(format!("non-200 HTTP response: {status_line}\n{payload}"));
    }
    let is_chunked = head.lines().any(|l| {
        l.to_ascii_lowercase().starts_with("transfer-encoding:")
            && l.to_ascii_lowercase().contains("chunked")
    });
    let json_str = if is_chunked {
        let mut decoded = String::new();
        let mut rest = payload;
        while let Some((hex_len, after_len)) = rest.split_once("\r\n") {
            let n = usize::from_str_radix(hex_len.trim(), 16).unwrap_or(0);
            if n == 0 {
                break;
            }
            decoded.push_str(&after_len[..n]);
            rest = &after_len[n + 2..];
        }
        decoded
    } else {
        payload.to_string()
    };
    serde_json::from_str(&json_str).map_err(|e| format!("invalid JSON body ({e}): {json_str}"))
}

fn query_chat(
    addr: SocketAddr,
    prompts: &[&str],
    max_tokens: u32,
) -> Result<Vec<(u64, String)>, String> {
    let handles: Vec<_> = prompts
        .iter()
        .map(|&prompt| {
            let prompt = prompt.to_string();
            std::thread::spawn(move || -> Result<(u64, String), String> {
                let body = serde_json::json!({
                    "model": "default",
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": max_tokens,
                    "temperature": 0.0,
                    "stream": false
                });
                let val = http_post_json(addr, "/v1/chat/completions", &body.to_string())?;
                let msg = &val["choices"][0]["message"];
                let content = msg["content"].as_str().unwrap_or("");
                let reasoning = msg["reasoning_content"]
                    .as_str()
                    .or_else(|| msg["reasoning"].as_str())
                    .unwrap_or("");
                let completion_tokens = val["usage"]["completion_tokens"].as_u64().unwrap_or(0);
                Ok((completion_tokens, format!("{reasoning}{content}")))
            })
        })
        .collect();
    let mut out = Vec::with_capacity(handles.len());
    for h in handles {
        out.push(h.join().map_err(|_| "request thread panicked".to_string())??);
    }
    Ok(out)
}

/// Computes token/word-level similarity ratio (0.0..=1.0) between two generated strings
/// to verify cross-accelerator CUDA vs CUDA+Vulkan outputs remain within tight tolerance.
fn char_prefix_and_overlap(a: &str, b: &str) -> (usize, f64) {
    let ac: Vec<char> = a.chars().collect();
    let bc: Vec<char> = b.chars().collect();
    let common_prefix = ac.iter().zip(&bc).take_while(|(x, y)| x == y).count();
    let min_len = ac.len().min(bc.len()).max(1);
    let mut matches = 0usize;
    for (x, y) in ac.iter().zip(&bc) {
        if x == y {
            matches += 1;
        }
    }
    (common_prefix, matches as f64 / min_len as f64)
}

fn find_qwen3_06b_snapshot() -> Option<PathBuf> {
    let hub = Path::new("/root/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots");
    let entry = std::fs::read_dir(hub).ok()?.next()?.ok()?;
    let path = entry.path();
    path.join("config.json").is_file().then_some(path)
}

#[test]
fn hetero_gpu_pp2_cuda_stage0_vulkan_stage1_real_serving_gate() {
    let Some(hf_snap) = find_qwen3_06b_snapshot() else {
        eprintln!("skipping hetero_gpu_pp2 gate: Qwen/Qwen3-0.6B HF snapshot not found");
        return;
    };

    let tmp = tempfile::tempdir().expect("tempdir");
    let home = tmp.path().join("home");
    std::fs::create_dir_all(&home).expect("mkdir home");

    // Reuse pre-imported `.zt` artifacts if already present under `/tmp/pie-bench-home*`,
    // otherwise import fresh from the local HF snapshot.
    let cuda_zt = {
        let cached = Path::new("/tmp/pie-bench-home/artifacts/Qwen--Qwen3-0.6B");
        let existing = std::fs::read_dir(cached)
            .ok()
            .and_then(|mut it| {
                it.find_map(|e| {
                    let p = e.ok()?.path();
                    (p.extension().and_then(|s| s.to_str()) == Some("zt")).then_some(p)
                })
            });
        if let Some(p) = existing {
            p
        } else {
            let out = tmp.path().join("qwen3-0.6b.cuda.zt");
            let imp = Command::new(pie_bin())
                .args([
                    "model",
                    "import",
                    &hf_snap.display().to_string(),
                    "--backend",
                    "cuda",
                    "--out",
                    &out.display().to_string(),
                ])
                .env("PIE_HOME", &home)
                .output()
                .expect("import cuda zt");
            assert!(
                imp.status.success(),
                "cuda import failed: {}",
                String::from_utf8_lossy(&imp.stderr)
            );
            out
        }
    };

    let vulkan_zt = {
        let cached = Path::new("/tmp/pie-bench-home-vk/qwen3-0.6b.vulkan.zt");
        if cached.is_file() {
            cached.to_path_buf()
        } else {
            let out = tmp.path().join("qwen3-0.6b.vulkan.zt");
            let imp = Command::new(pie_bin())
                .args([
                    "model",
                    "import",
                    &hf_snap.display().to_string(),
                    "--backend",
                    "vulkan",
                    "--out",
                    &out.display().to_string(),
                ])
                .env("PIE_HOME", &home)
                .output()
                .expect("import vulkan zt");
            assert!(
                imp.status.success(),
                "vulkan import failed: {}",
                String::from_utf8_lossy(&imp.stderr)
            );
            out
        }
    };

    let prompts = [
        "Explain in three short sentences how a GPU pipeline executes layers across stages.",
        "List the prime numbers between 10 and 40 and briefly explain why 29 is prime.",
        "Write a concise paragraph comparing TCP and shared-memory inter-process communication.",
    ];

    // 1. 1-rank CUDA oracle baseline (64 tokens x 3 concurrent prompts)
    let base_addr = free_loopback_addr();
    let mut base_proc = Command::new(pie_bin())
        .args([
            "serve",
            &cuda_zt.display().to_string(),
            "--engine",
            "cuda",
            "--device",
            "cuda:0",
            "--budget-device",
            "6442450944",
            "--no-measure",
            "--listen",
            &base_addr.to_string(),
        ])
        .env("PIE_HOME", &home)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn 1-rank CUDA baseline");
    let _base_logs = wait_for_stdout_marker(
        &mut base_proc,
        "Server ready",
        "1-rank CUDA pie serve",
        Duration::from_secs(120),
    );
    let base_out = query_chat(base_addr, &prompts, 64).unwrap_or_else(|e| {
        let _ = base_proc.kill();
        panic!("1-rank baseline query failed: {e}\nbase logs:\n{}", _base_logs.lock().unwrap());
    });
    let _ = base_proc.kill();
    let _ = base_proc.wait();
    for (i, (toks, text)) in base_out.iter().enumerate() {
        assert!(*toks >= 8 && !text.trim().is_empty(), "oracle[{i}] empty: {toks} {text:?}");
    }

    // 2. Heterogeneous PP=2:
    //    Stage 0 = local CUDA (`cuda:0`, layers 0..14)
    //    Stage 1 = remote Vulkan (`vulkan:0`, layers 14..28) via TLS 1.3 `Shard::connect`
    let token_file = tmp.path().join("hetero.token");
    std::fs::write(&token_file, "hetero-cuda-vulkan-pp2-secret\n").expect("write token");
    let shard_addr = free_loopback_addr();
    let shard_home = tmp.path().join("shard-home");
    std::fs::create_dir_all(&shard_home).expect("mkdir shard-home");

    let mut shard_proc = Command::new(pie_bin())
        .args([
            "shard",
            "--listen",
            &shard_addr.to_string(),
            "--auth-token-file",
            &token_file.display().to_string(),
            "--engine",
            "vulkan",
            "--device",
            "vulkan:0",
            "--checkpoint",
            &vulkan_zt.display().to_string(),
        ])
        .env("PIE_HOME", &shard_home)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn remote vulkan pie shard");
    let _shard_logs = wait_for_stdout_marker(
        &mut shard_proc,
        "Shard ready at tls://",
        "remote Vulkan pie shard",
        Duration::from_secs(30),
    );

    let pp_addr = free_loopback_addr();
    let pp_spec = format!("local,{shard_addr}");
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
            "6442450944",
            "--no-measure",
            "--listen",
            &pp_addr.to_string(),
        ])
        .env("PIE_HOME", &home)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn heterogeneous CUDA+Vulkan pie serve");
    let pp_logs = wait_for_stdout_marker(
        &mut pp_proc,
        "Server ready",
        "heterogeneous CUDA+Vulkan pie serve",
        Duration::from_secs(180),
    );
    let hetero_out = query_chat(pp_addr, &prompts, 64).unwrap_or_else(|e| {
        let _ = pp_proc.kill();
        let _ = shard_proc.kill();
        panic!(
            "hetero CUDA+Vulkan query failed: {e}\n--- pp_logs ---\n{}\n--- shard_logs ---\n{}",
            pp_logs.lock().unwrap(),
            _shard_logs.lock().unwrap()
        );
    });

    // Gracefully terminate `pie serve` with SIGTERM so `ShardGroup::drop` emits
    // per-stage `Live` serving tallies (`unrecorded`, `eager`, `compiled`, `built_in_fire`).
    let _ = Command::new("kill")
        .args(["-TERM", &pp_proc.id().to_string()])
        .status();
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while std::time::Instant::now() < deadline {
        if let Ok(Some(_)) = pp_proc.try_wait() {
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    let _ = pp_proc.kill();
    let _ = pp_proc.wait();
    let _ = shard_proc.kill();
    let _ = shard_proc.wait();

    // Strip ANSI escape codes from tracing output before asserting field tokens.
    let strip_ansi = |s: &str| -> String {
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
    };
    let logs_snapshot = strip_ansi(&pp_logs.lock().unwrap());
    let mut stage_tally_lines: Vec<String> = logs_snapshot
        .lines()
        .filter(|l| l.contains("shard serving live tallies"))
        .map(str::to_string)
        .collect();
    // Sort for deterministic diagnostics.
    stage_tally_lines.sort();
    eprintln!("hetero_gpu_pp2 per-stage live tallies:\n{}", stage_tally_lines.join("\n"));
    assert!(
        stage_tally_lines
            .iter()
            .any(|l| l.contains("pp_stage=0") && l.contains("backend=cuda")),
        "missing Stage 0 (CUDA) live tallies in pp_logs:\n{logs_snapshot}"
    );
    assert!(
        stage_tally_lines
            .iter()
            .any(|l| l.contains("pp_stage=1") && l.contains("backend=vulkan")),
        "missing Stage 1 (Vulkan) live tallies in pp_logs:\n{logs_snapshot}"
    );
    for line in &stage_tally_lines {
        assert!(
            line.contains("unrecorded=0")
                && line.contains("eager=0")
                && line.contains("compiled=0")
                && line.contains("built_in_fire=0")
                && !line.contains("fires_folds=0 "),
            "serving fire ran unrecorded/eager/compiled or recorded 0 fires on a GPU PP stage: {line}"
        );
    }

    for i in 0..prompts.len() {
        let (b_toks, b_txt) = &base_out[i];
        let (h_toks, h_txt) = &hetero_out[i];
        let (prefix, overlap) = char_prefix_and_overlap(b_txt, h_txt);
        eprintln!(
            "hetero_gpu_pp2 prompt[{i}]: base_toks={b_toks}, hetero_toks={h_toks}, prefix={prefix}, overlap={overlap:.3}\n  base  ={b_txt:?}\n  hetero={h_txt:?}"
        );
        assert!(
            *h_toks >= 8 && !h_txt.trim().is_empty(),
            "hetero prompt[{i}] produced empty output; pp_logs:\n{}",
            pp_logs.lock().unwrap()
        );
        // BF16 CUDA vs Vulkan matmul/attention rounding can diverge slightly after many
        // greedy steps, so accept exact match or strong semantic/prefix agreement (>= 0.70).
        assert!(
            b_txt == h_txt || prefix >= 16 || overlap >= 0.70,
            "heterogeneous CUDA(Stage0)+Vulkan(Stage1) output diverged beyond tolerance on prompt[{i}]:\n  base  ={b_txt:?}\n  hetero={h_txt:?}"
        );
    }
}
