//! Gate (A): Authenticated TLS 1.3 remote `Shard::connect`, `pie shard --listen`,
//! and `pie serve --pp-shards 127.0.0.1:<port>,local` across 2 OS processes.

mod common;

use std::collections::BTreeMap;
use std::net::{Ipv4Addr, SocketAddr};
use std::path::Path;
use std::process::Command;
use std::time::{Duration, Instant};

use backend_cpu::{CpuBackend, deterministic_weights};
use comm::{CommConfig, CommGroupKind, CommTransportKind};
use common::{ProcessGuard, argmax, bind_tcp_coord, comm_channel, free_loopback_addr, pie_bin};
#[cfg(any(feature = "cuda", feature = "vulkan", feature = "wgpu"))]
use common::{query_chat_concurrent, spawn_serve, spawn_shard};
use engine::StepRules;
use engine::fire::{FrameSubmission, KvDelta, Lane, Readout, Step};
use engine::load::{Budgets, Checkpoint, LoadRequest, Residency};
use engine::wire::{
    CommId, MeshDims, ShardCoord, ShardGroupPlan, ShardHandshake, ShardLoadPlan, StageAssignment,
};
use poem::{Dtype, ForwardHybrid, Input, Platform, Split, StateRows, Trace, Weight, ops};
use poem_compiler::project::{MeshPlan, project_all_stages};
use runtime::scheduler::ProcessId;
use runtime::scheduler::cohort::{CohortScheduler, StepKind};
use shard::Shard;
use shard::group::{DRAIN_GRACE, ShardGroup};
use shard::remote::RemoteConnectConfig;

fn four_layer_trace() -> Trace {
    struct FourLayer;
    impl ForwardHybrid for FourLayer {
        fn states(&self) -> StateRows {
            StateRows::new()
        }
        fn forward(&self, inputs: Input) {
            let (hidden, inter, vocab) = (16u64, 16u64, 32u64);
            let w_cut = |name: String, shape: [u64; 2], axis: u32| Weight {
                shard: Split::Cut {
                    axis,
                    segments: vec![shape[axis as usize]],
                    heads: Vec::new(),
                },
                ..Weight::sym(name, shape, Dtype::F32)
            };
            let embed = Weight::sym("embed_tokens", [vocab, hidden], Dtype::F32);
            let mut h = ops::gather::embed(&inputs.tokens(), &embed, vocab as u32);
            for layer in 0..4u32 {
                let x = ops::elemwise::rmsnorm(
                    &h,
                    &Weight::sym(format!("layers.{layer}.norm"), [hidden], Dtype::F32),
                    1e-6,
                );
                let mid = ops::linear::matmul(
                    &x,
                    &w_cut(format!("layers.{layer}.up"), [inter, hidden], 0),
                );
                let delta = ops::linear::matmul(
                    &mid,
                    &w_cut(format!("layers.{layer}.down"), [hidden, inter], 1),
                );
                h = ops::elemwise::add(&h, &delta);
            }
            let logits =
                ops::linear::lm_head(&h, &Weight::sym("lm_head", [vocab, hidden], Dtype::F32));
            poem::output("logits", &logits, None);
        }
    }
    let mut trace = poem::trace_hybrid("remote-shard-pp-gate", &FourLayer, Platform::Cuda);
    for decl in &mut trace.values {
        if let poem::Ty::Tensor { dtype, .. } = &mut decl.ty
            && *dtype == Dtype::Bf16
        {
            *dtype = Dtype::F32;
        }
    }
    trace
}

fn load_req(trace: Trace, pp: u32) -> LoadRequest {
    LoadRequest {
        trace,
        checkpoint: Checkpoint::None,
        budgets: Budgets {
            max_lanes: 8,
            max_tokens: 128,
            max_context: 128,
            page_size: 16,
            ..Budgets::default()
        },
        residency: Residency::default(),
        ordinal: 0,
        frames_in_flight: u8::try_from(pp.max(1)).unwrap_or(1),
        steps: StepRules::default(),
    }
}

fn make_submission(slot: u32, tokens: &[u32], held: u32) -> FrameSubmission {
    let n = tokens.len() as u32;
    FrameSubmission::of(Step {
        lanes: vec![Lane {
            slot,
            tokens: tokens.to_vec(),
            positions: (held..held + n).collect(),
            kv: KvDelta {
                held,
                folded: held,
                write_end: held + n,
                readable: held,
                set: 0,
            },
            readout: Readout::Last,
            ..Lane::default()
        }],
        ..Step::default()
    })
}

fn spawn_cpu_shard(
    addr: SocketAddr,
    token_file: &Path,
    seed: u64,
    abort_grace_ms: u64,
    pie_home: &Path,
) -> ProcessGuard {
    std::fs::create_dir_all(pie_home).expect("mkdir home");
    let mut cmd = Command::new(pie_bin());
    cmd.args([
        "shard",
        "--listen",
        &addr.to_string(),
        "--auth-token-file",
        &token_file.display().to_string(),
        "--engine",
        "cpu",
        "--seed",
        &seed.to_string(),
        "--abort-grace-ms",
        &abort_grace_ms.to_string(),
    ])
    .env("PIE_HOME", pie_home);
    ProcessGuard::spawn_and_wait(
        &mut cmd,
        "Shard ready at tls://",
        "cpu pie shard",
        Duration::from_secs(15),
    )
}

#[test]
fn remote_shard_tls13_auth_abi_pp2_64tok_3concurrent_and_drain_grace_gate() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let token_file = tmp.path().join("shard.token");
    let token = "pie-remote-shard-secret-token-2026";
    std::fs::write(&token_file, format!("{token}\n")).unwrap();
    let shard_addr = free_loopback_addr();
    let mut shard_guard =
        spawn_cpu_shard(shard_addr, &token_file, 4242, 500, &tmp.path().join("home"));
    let addr_str = shard_addr.to_string();

    // 1. Wrong auth token & mismatched ABI/schema hashes rejected over TLS 1.3.
    assert!(
        Shard::connect(&addr_str, RemoteConnectConfig::new("wrong-secret"))
            .err()
            .unwrap()
            .to_string()
            .contains("AuthFailed")
    );
    for bad in [
        {
            let mut c = RemoteConnectConfig::new(token);
            c.handshake.poem_ir_schema_hash ^= 0x1234_5678;
            c
        },
        {
            let mut c = RemoteConnectConfig::new(token);
            c.handshake.eta_ir_schema_hash ^= 0xabcd_ef01;
            c
        },
        {
            let mut c = RemoteConnectConfig::new(token);
            c.handshake.build_abi_stamp = "0.0.0-incompatible".into();
            c
        },
    ] {
        assert!(
            Shard::connect(&addr_str, bad)
                .err()
                .unwrap()
                .to_string()
                .contains("AbiMismatch")
        );
    }

    // 2. 1-rank PP=1 oracle vs 2-process remote PP=2 over authenticated TCP HostCoordinator.
    let whole = four_layer_trace();
    let oracle_plan = ShardGroupPlan {
        replica_id: 0,
        mesh: MeshDims::single(),
        stages: vec![StageAssignment {
            pp_stage: 0,
            tp_size: 1,
            layer_start: 0,
            layer_end: 4,
            shard_ids: vec![0],
            backend_kind: "cpu".into(),
        }],
        wave_depth: 1,
        comm: Default::default(),
    };
    let mut oracle = ShardGroup::open(
        &oracle_plan,
        BTreeMap::from([(
            0,
            ShardLoadPlan {
                handshake: ShardHandshake::default(),
                coord: ShardCoord::default(),
                request: load_req(whole.clone(), 1),
                comm: Default::default(),
                global_analysis: None,
            },
        )]),
        BTreeMap::from([(
            0,
            Shard::loopback(Box::new(CpuBackend::with_weights(deterministic_weights(
                4242,
            )))),
        )]),
    )
    .expect("open oracle");

    let (edge_coord, edge_addr_str) = bind_tcp_coord(
        SocketAddr::from((Ipv4Addr::LOCALHOST, 0)),
        CommId(100),
        2,
        Some(token),
    );
    let projections = project_all_stages(&whole, &MeshPlan::new(2, 1, 1)).expect("project PP=2");
    let pp_shards = BTreeMap::from([
        (
            0u32,
            Shard::connect(&addr_str, RemoteConnectConfig::new(token)).expect("TLS 1.3 connect"),
        ),
        (
            1u32,
            Shard::loopback(Box::new(
                CpuBackend::with_weights(deterministic_weights(4242)).with_auth_token(token),
            )),
        ),
    ]);
    let pp_plans = (0u32..2)
        .map(|s| {
            (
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
                    request: load_req(projections[s as usize].trace.clone(), 2),
                    comm: CommConfig {
                        channels: vec![comm_channel(
                            CommId(100),
                            CommGroupKind::PpEdge {
                                src_stage: 0,
                                dst_stage: 1,
                            },
                            CommTransportKind::Tcp,
                            2,
                            s,
                            1 - s,
                            &edge_addr_str,
                            true,
                        )],
                        overlay_root: None,
                    },
                    global_analysis: None,
                },
            )
        })
        .collect();
    let pp_group_plan = ShardGroupPlan {
        replica_id: 0,
        mesh: MeshDims {
            dp: 1,
            ep: 1,
            pp: 2,
            tp: 1,
        },
        stages: (0u32..2)
            .map(|s| StageAssignment {
                pp_stage: s,
                tp_size: 1,
                layer_start: projections[s as usize].stage.layer_start,
                layer_end: projections[s as usize].stage.layer_end,
                shard_ids: vec![s],
                backend_kind: "cpu".into(),
            })
            .collect(),
        wave_depth: 2,
        comm: Default::default(),
    };
    let mut remote_pp2 =
        ShardGroup::open(&pp_group_plan, pp_plans, pp_shards).expect("open remote PP=2");
    remote_pp2.attach_comm_coordinators(vec![edge_coord]);

    let prompts: [&[u32]; 3] = [&[1, 4, 7, 10, 13], &[2, 5, 8, 11, 14, 17], &[3, 6, 9, 12]];
    let decode_steps = 64usize;
    let run_3 = |group: &mut ShardGroup| -> Vec<Vec<u32>> {
        let mut sched = CohortScheduler::new(group.pp_stages(), 1, 8, 128);
        let lanes: Vec<ProcessId> = (0..prompts.len())
            .map(|i| ProcessId::from_u128(900 + i as u128))
            .collect();
        for &l in &lanes {
            sched.admit_lane(l);
        }
        let mut generated = vec![Vec::with_capacity(decode_steps); prompts.len()];
        let mut pos: Vec<u32> = prompts.iter().map(|p| p.len() as u32).collect();
        for (slot, (&prompt, &lane)) in prompts.iter().zip(&lanes).enumerate() {
            let (_, wave) = sched.start_step(lane, StepKind::PrefillChunk).unwrap();
            let ack = group
                .submit_wave(wave.0, &make_submission(slot as u32, prompt, 0))
                .unwrap();
            generated[slot].push(argmax(&ack.steps[0].readouts[0].values));
            sched.on_wave_settled(wave, &[(lane, StepKind::PrefillChunk)]);
        }
        for _ in 1..decode_steps {
            for (slot, &lane) in lanes.iter().enumerate() {
                let (_, wave) = sched.start_step(lane, StepKind::Decode).unwrap();
                let prev = *generated[slot].last().unwrap();
                let ack = group
                    .submit_wave(wave.0, &make_submission(slot as u32, &[prev], pos[slot]))
                    .unwrap();
                generated[slot].push(argmax(&ack.steps[0].readouts[0].values));
                pos[slot] += 1;
                sched.on_wave_settled(wave, &[(lane, StepKind::Decode)]);
            }
        }
        generated
    };

    let (oracle_out, remote_out) = (run_3(&mut oracle), run_3(&mut remote_pp2));
    for i in 0..prompts.len() {
        assert_eq!(remote_out[i].len(), decode_steps);
        assert_eq!(
            remote_out[i], oracle_out[i],
            "remote PP=2 mismatch on prompt {i}"
        );
    }

    // 3. Peer kill (`SIGKILL`): immediate disconnect detection, zero deadlock, DRAIN_GRACE drain.
    let kill_start = Instant::now();
    shard_guard.kill_now();
    assert!(
        remote_pp2
            .submit_wave(0, &make_submission(0, &[1], 70))
            .is_err()
    );
    assert!(kill_start.elapsed() < DRAIN_GRACE);
    let report = remote_pp2.drain_on_fatal_fault(0, "remote shard SIGKILL", 1);
    assert_eq!((report.failed_cohorts, report.poisoned_shards), (1, 2));
    assert!(
        remote_pp2
            .drain_faults()
            .iter()
            .any(|f| f.shard_id == 0 && f.pp_stage == 0)
    );
}

#[test]
fn remote_shard_abort_grace_helper_entry() {
    let Ok(addr) = std::env::var("PIE_TEST_COORDINATOR_TARGET") else {
        return;
    };
    let token = std::env::var("PIE_TEST_COORDINATOR_TOKEN").expect("token env");
    let mut shard = Shard::connect(&addr, RemoteConnectConfig::new(token)).expect("helper connect");
    shard
        .open(ShardLoadPlan {
            handshake: ShardHandshake::default(),
            coord: ShardCoord::default(),
            request: load_req(four_layer_trace(), 1),
            comm: Default::default(),
            global_analysis: None,
        })
        .expect("helper open");
    println!("HELPER_OPENED");
    std::thread::sleep(Duration::from_secs(60));
}

#[test]
fn remote_shard_exits_within_abort_grace_when_coordinator_killed() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let token_file = tmp.path().join("shard.token");
    let token = "abort-grace-token-99";
    std::fs::write(&token_file, token).unwrap();
    let shard_addr = free_loopback_addr();
    let home = tmp.path().join("home");
    std::fs::create_dir_all(&home).unwrap();
    let mut shard_child = Command::new(pie_bin())
        .args([
            "shard",
            "--listen",
            &shard_addr.to_string(),
            "--auth-token-file",
            &token_file.display().to_string(),
            "--engine",
            "cpu",
            "--seed",
            "77",
            "--abort-grace-ms",
            "300",
        ])
        .env("PIE_HOME", &home)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn shard");
    let stdout = shard_child.stdout.take().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        use std::io::{BufRead, BufReader};
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            if line.contains("Shard ready at tls://") {
                let _ = tx.send(());
                break;
            }
        }
    });
    rx.recv_timeout(Duration::from_secs(15))
        .expect("shard ready");

    let mut helper_cmd = Command::new(std::env::current_exe().unwrap());
    helper_cmd
        .args([
            "--exact",
            "remote_shard_abort_grace_helper_entry",
            "--nocapture",
        ])
        .env("PIE_TEST_COORDINATOR_TARGET", shard_addr.to_string())
        .env("PIE_TEST_COORDINATOR_TOKEN", token);
    let mut coord_guard = ProcessGuard::spawn_and_wait(
        &mut helper_cmd,
        "HELPER_OPENED",
        "coord helper",
        Duration::from_secs(15),
    );
    let killed_at = Instant::now();
    coord_guard.kill_now();

    let deadline = Instant::now() + Duration::from_secs(5);
    let status = loop {
        if let Some(st) = shard_child.try_wait().unwrap() {
            break st;
        }
        assert!(
            Instant::now() < deadline,
            "remote pie shard did not exit within ABORT_GRACE"
        );
        std::thread::sleep(Duration::from_millis(20));
    };
    assert_eq!(
        status.code(),
        Some(2),
        "expected exit code 2 after {:?}",
        killed_at.elapsed()
    );
}

#[cfg(any(feature = "cuda", feature = "vulkan", feature = "wgpu"))]
fn write_qwen3_sim_snapshot(dir: &Path) {
    let (hidden, heads, kv_heads, head_dim, inter, vocab, layers) =
        (256i64, 2i64, 1i64, 128i64, 256i64, 512i64, 2i64);
    let mut tensors: Vec<(String, Vec<i64>)> = vec![
        ("model.embed_tokens.weight".into(), vec![vocab, hidden]),
        ("model.norm.weight".into(), vec![hidden]),
    ];
    for l in 0..layers {
        let p = format!("model.layers.{l}");
        tensors.extend([
            (format!("{p}.input_layernorm.weight"), vec![hidden]),
            (
                format!("{p}.self_attn.q_proj.weight"),
                vec![heads * head_dim, hidden],
            ),
            (
                format!("{p}.self_attn.k_proj.weight"),
                vec![kv_heads * head_dim, hidden],
            ),
            (
                format!("{p}.self_attn.v_proj.weight"),
                vec![kv_heads * head_dim, hidden],
            ),
            (
                format!("{p}.self_attn.o_proj.weight"),
                vec![hidden, heads * head_dim],
            ),
            (format!("{p}.self_attn.q_norm.weight"), vec![head_dim]),
            (format!("{p}.self_attn.k_norm.weight"), vec![head_dim]),
            (format!("{p}.post_attention_layernorm.weight"), vec![hidden]),
            (format!("{p}.mlp.gate_proj.weight"), vec![inter, hidden]),
            (format!("{p}.mlp.up_proj.weight"), vec![inter, hidden]),
            (format!("{p}.mlp.down_proj.weight"), vec![hidden, inter]),
        ]);
    }
    let (mut header, mut body, mut offset, mut rng) = (
        String::from("{"),
        Vec::<u8>::new(),
        0u64,
        0x51a7_cafe_beef_1234u64,
    );
    for (idx, (name, shape)) in tensors.iter().enumerate() {
        let elems: usize = shape.iter().map(|&d| d as usize).product();
        let nbytes = (elems * 2) as u64;
        if idx > 0 {
            header.push(',');
        }
        let dims: Vec<String> = shape.iter().map(ToString::to_string).collect();
        header.push_str(&format!(
            "\"{name}\":{{\"dtype\":\"BF16\",\"shape\":[{}],\"data_offsets\":[{offset},{}]}}",
            dims.join(","),
            offset + nbytes
        ));
        offset += nbytes;
        let (is_norm, is_embed) = (name.contains("norm"), name == "model.embed_tokens.weight");
        for i in 0..elems {
            let val = if is_norm {
                1.0f32
            } else {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let mut v = ((((rng >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0) * 0.04;
                if is_embed && !(3..97).contains(&(i / hidden as usize)) {
                    v *= 0.05;
                }
                v
            };
            body.extend_from_slice(&((val.to_bits() >> 16) as u16).to_le_bytes());
        }
    }
    header.push('}');
    std::fs::create_dir_all(dir).unwrap();
    let mut sf = Vec::with_capacity(8 + header.len() + body.len());
    sf.extend_from_slice(&(header.len() as u64).to_le_bytes());
    sf.extend_from_slice(header.as_bytes());
    sf.extend_from_slice(&body);
    std::fs::write(dir.join("model.safetensors"), sf).unwrap();
    std::fs::write(dir.join("config.json"), r#"{"model_type":"qwen3","architectures":["Qwen3ForCausalLM"],"num_hidden_layers":2,"hidden_size":256,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":128,"intermediate_size":256,"vocab_size":512,"max_position_embeddings":2048,"rope_theta":1000000.0,"rms_norm_eps":1e-6,"tie_word_embeddings":true}"#).unwrap();

    let mut bs: Vec<u8> = (33u8..=126).chain(161u8..=172).chain(174u8..=255).collect();
    let mut cs: Vec<u32> = bs.iter().map(|&b| u32::from(b)).collect();
    let mut n = 0u32;
    for b in 0u8..=255 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut vocab_entries = vec![
        "\"<|endoftext|>\":0".into(),
        "\"<|im_start|>\":1".into(),
        "\"<|im_end|>\":2".into(),
    ];
    for (idx, c) in cs.into_iter().enumerate() {
        vocab_entries.push(format!(
            "{}:{}",
            serde_json::to_string(&char::from_u32(c).unwrap().to_string()).unwrap(),
            3 + idx
        ));
    }
    let specials = [
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
    ];
    let mut added = Vec::new();
    for (idx, tok) in specials.iter().enumerate() {
        let id = if idx < 3 { idx } else { 3 + 256 + (idx - 3) };
        if idx >= 3 {
            vocab_entries.push(format!("\"{tok}\":{id}"));
        }
        added.push(format!(r#"{{"id":{id},"content":"{tok}","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}}"#));
    }
    for id in (3 + 256 + 6)..512 {
        vocab_entries.push(format!("\"tok{id}\":{id}"));
    }
    let tok_json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[{}],"normalizer":null,"pre_tokenizer":{{"type":"Sequence","pretokenizers":[{{"type":"Split","pattern":{{"Regex":"\\s+"}},"behavior":"Isolated","invert":false}},{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}}]}},"post_processor":null,"decoder":{{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true}},"model":{{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,"vocab":{{{}}},"merges":[]}}}}"#,
        added.join(","),
        vocab_entries.join(",")
    );
    std::fs::write(dir.join("tokenizer.json"), tok_json).unwrap();
}

#[test]
#[cfg(any(feature = "cuda", feature = "vulkan", feature = "wgpu"))]
fn pie_serve_pp_shards_two_process_http_64tok_3concurrent_matches_single_rank() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let (snap_dir, zt_path, home) = (
        tmp.path().join("qwen3-sim-snap"),
        tmp.path().join("qwen3-sim.zt"),
        tmp.path().join("home"),
    );
    std::fs::create_dir_all(&home).unwrap();
    write_qwen3_sim_snapshot(&snap_dir);

    let imp = Command::new(pie_bin())
        .args([
            "model",
            "import",
            &snap_dir.display().to_string(),
            "--deployment",
            "qwen3-sim-bf16-kv-bf16",
            "--out",
            &zt_path.display().to_string(),
        ])
        .env("PIE_HOME", &home)
        .output()
        .expect("pie model import");
    assert!(
        imp.status.success(),
        "import failed: {}",
        String::from_utf8_lossy(&imp.stderr)
    );

    let prompts = ["t10 t11 t12 t13", "t20 t21 t22 t23 t24", "t30 t31 t32"];
    let zt_str = zt_path.display().to_string();
    let base_addr = free_loopback_addr();
    let base_listen = base_addr.to_string();
    let mut base_proc = spawn_serve(
        &home,
        &[
            &zt_str,
            "--engine",
            "cpu",
            "--pp",
            "1",
            "--listen",
            &base_listen,
        ],
        "Server ready",
        "baseline CPU pie serve",
        Duration::from_secs(60),
    );
    let base_texts = query_chat_concurrent(base_addr, &prompts, 64)
        .unwrap_or_else(|e| panic!("baseline failed: {e}\n{}", base_proc.logs_raw()));
    base_proc.kill_now();
    assert!(
        base_texts
            .iter()
            .all(|(toks, txt)| *toks > 0 && !txt.is_empty())
    );

    let token_file = tmp.path().join("pp.token");
    std::fs::write(&token_file, "cli-pp-shards-token-2026\n").unwrap();
    let (mut shard_proc, shard_addr) = spawn_shard(
        &home,
        &token_file,
        "cpu",
        None,
        None,
        "remote CPU pie shard",
    );
    let pp_addr = free_loopback_addr();
    let (pp_spec, tok_str, pp_listen) = (
        format!("{shard_addr},local"),
        token_file.display().to_string(),
        pp_addr.to_string(),
    );
    let mut pp_proc = spawn_serve(
        &home,
        &[
            &zt_str,
            "--engine",
            "cpu",
            "--pp-shards",
            &pp_spec,
            "--auth-token-file",
            &tok_str,
            "--listen",
            &pp_listen,
        ],
        "Server ready",
        "CPU pie serve --pp-shards",
        Duration::from_secs(60),
    );
    let remote_texts = query_chat_concurrent(pp_addr, &prompts, 64)
        .unwrap_or_else(|e| panic!("pp-shards failed: {e}\n{}", pp_proc.logs_raw()));
    pp_proc.kill_now();
    shard_proc.kill_now();

    for i in 0..base_texts.len() {
        assert_eq!(
            remote_texts[i], base_texts[i],
            "2-process pp-shards HTTP mismatch on request {i}"
        );
    }
}

#[test]
fn common_strip_ansi_handles_csi_non_m_sequences_and_utf8() {
    let raw = "\x1b[2K\x1b[1G\x1b[32m✓ Server ready\x1b[0m \x1b]0;pie-title\x07ok";
    assert_eq!(common::strip_ansi(raw), "✓ Server ready ok");
}
