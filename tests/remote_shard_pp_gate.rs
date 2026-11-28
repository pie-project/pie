//! Gate (A): Authenticated TLS 1.3 remote `Shard::connect`, `pie shard --listen`,
//! and `pie serve --pp-shards 127.0.0.1:<port>,local` across 2 OS processes.
//!
//! Verifies:
//! 1. TLS 1.3 + `--auth-token-file` authentication over localhost between 2 processes.
//! 2. Rejection of invalid bearer token (`AuthFailed`) and mismatched ABI / IR schema
//!    hashes (`AbiMismatch`).
//! 3. `backend-cpu` `PP=2` with a remote `pie shard` stage running 3 concurrent requests
//!    × 64 tokens matches 1-rank `PP=1` text/tokens identically.
//! 4. Peer kill fault handling:
//!    - Killing the remote `pie shard` (`SIGKILL`) triggers immediate disconnect detection,
//!      zero sibling deadlock, fault isolation, and Eta-owner `DRAIN_GRACE` drain.
//!    - Killing the coordinator abruptly while `pie shard` is open triggers bounded
//!      `ABORT_GRACE` `_exit(2)` on the headless `pie shard` process.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader};
use std::net::{Ipv4Addr, SocketAddr, TcpListener};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use backend_cpu::{CpuBackend, deterministic_weights};
use comm::{
    CommAuth, CommChannelConfig, CommConfig, CommGroupKind, CommTransportKind, HandshakePolicy,
    HostCoordinator, PeerEndpoint, TransportAddr,
};
use engine::fire::{FrameSubmission, KvDelta, Lane, Readout, Step};
use engine::load::{Budgets, Checkpoint, LoadRequest, Residency};
use engine::wire::{
    CommId, MeshDims, ShardCoord, ShardGroupPlan, ShardHandshake, ShardLoadPlan, StageAssignment,
};
use engine::{Engine, StepRules};
use poem::{Dtype, ForwardHybrid, Input, Platform, Split, StateRows, Trace, Weight, ops};
use poem_compiler::project::{MeshPlan, project_all_stages};
use runtime::scheduler::ProcessId;
use runtime::scheduler::cohort::{CohortScheduler, StepKind};
use shard::Shard;
use shard::group::{DRAIN_GRACE, ShardGroup};
use shard::remote::RemoteConnectConfig;

fn pie_bin() -> &'static str {
    env!("CARGO_BIN_EXE_pie")
}

fn free_loopback_addr() -> SocketAddr {
    let l = TcpListener::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0))).expect("bind ephemeral");
    l.local_addr().expect("local addr")
}

fn w_cut(name: impl Into<String>, shape: &[u64], axis: u32) -> Weight {
    Weight {
        shard: Split::Cut {
            axis,
            segments: vec![shape[axis as usize]],
            heads: Vec::new(),
        },
        ..Weight::sym(name, shape.iter().copied(), Dtype::F32)
    }
}

fn four_layer_trace() -> Trace {
    struct FourLayer;
    impl ForwardHybrid for FourLayer {
        fn states(&self) -> StateRows {
            StateRows::new()
        }

        fn forward(&self, inputs: Input) {
            let (hidden, inter, vocab) = (16u64, 16u64, 32u64);
            let embed = Weight::sym("embed_tokens", [vocab, hidden], Dtype::F32);
            let mut h = ops::gather::embed(&inputs.tokens(), &embed, vocab as u32);
            for layer in 0..4u32 {
                let ln = Weight::sym(format!("layers.{layer}.norm"), [hidden], Dtype::F32);
                let x = ops::elemwise::rmsnorm(&h, &ln, 1e-6);
                let w1 = w_cut(format!("layers.{layer}.up"), &[inter, hidden], 0);
                let w2 = w_cut(format!("layers.{layer}.down"), &[hidden, inter], 1);
                let mid = ops::linear::matmul(&x, &w1);
                let delta = ops::linear::matmul(&mid, &w2);
                h = ops::elemwise::add(&h, &delta);
            }
            let head = Weight::sym("lm_head", [vocab, hidden], Dtype::F32);
            let logits = ops::linear::lm_head(&h, &head);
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
    let positions: Vec<u32> = (held..held + n).collect();
    FrameSubmission::of(Step {
        lanes: vec![Lane {
            slot,
            tokens: tokens.to_vec(),
            positions,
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

fn spawn_pie_shard(
    addr: SocketAddr,
    token_file: &Path,
    seed: u64,
    abort_grace_ms: u64,
    pie_home: &Path,
) -> (Child, String) {
    let mut child = Command::new(pie_bin())
        .args([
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
        .env("PIE_HOME", pie_home)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn pie shard child");

    let stdout = child.stdout.take().expect("shard stdout");
    let (tx, rx) = mpsc::channel::<String>();
    std::thread::spawn(move || {
        let reader = BufReader::new(stdout);
        for line in reader.lines().map_while(Result::ok) {
            if line.contains("Shard ready at tls://") {
                let _ = tx.send(line);
                break;
            }
        }
    });

    let ready = rx
        .recv_timeout(Duration::from_secs(15))
        .expect("pie shard did not print ready banner within 15s");
    (child, ready)
}

#[test]
fn remote_shard_tls13_auth_abi_pp2_64tok_3concurrent_and_drain_grace_gate() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let token_file = tmp.path().join("shard.token");
    let token = "pie-remote-shard-secret-token-2026";
    std::fs::write(&token_file, format!("{token}\n")).expect("write token file");
    let pie_home = tmp.path().join("home");
    std::fs::create_dir_all(&pie_home).expect("mkdir home");

    let shard_addr = free_loopback_addr();
    let (mut shard_child, banner) = spawn_pie_shard(shard_addr, &token_file, 4242, 500, &pie_home);
    assert!(banner.contains("tls://"), "unexpected banner: {banner}");
    let addr_str = shard_addr.to_string();

    // 1. Wrong auth token rejected over TLS 1.3.
    let bad_tok = Shard::connect(&addr_str, RemoteConnectConfig::new("wrong-secret"));
    assert!(bad_tok.is_err(), "wrong bearer token must be rejected");
    assert!(
        bad_tok.err().unwrap().to_string().contains("AuthFailed"),
        "expected AuthFailed rejection"
    );

    // 2. Mismatched poem-ir schema hash, eta-ir schema hash, and ABI stamp rejected.
    let mut bad_poem = RemoteConnectConfig::new(token);
    bad_poem.handshake.poem_ir_schema_hash ^= 0x1234_5678;
    assert!(
        Shard::connect(&addr_str, bad_poem)
            .err()
            .expect("poem schema mismatch must fail")
            .to_string()
            .contains("AbiMismatch")
    );

    let mut bad_eta = RemoteConnectConfig::new(token);
    bad_eta.handshake.eta_ir_schema_hash ^= 0xabcd_ef01;
    assert!(
        Shard::connect(&addr_str, bad_eta)
            .err()
            .expect("eta schema mismatch must fail")
            .to_string()
            .contains("AbiMismatch")
    );

    let mut bad_abi = RemoteConnectConfig::new(token);
    bad_abi.handshake.build_abi_stamp = "0.0.0-incompatible".into();
    assert!(
        Shard::connect(&addr_str, bad_abi)
            .err()
            .expect("abi stamp mismatch must fail")
            .to_string()
            .contains("AbiMismatch")
    );

    // 3. Build 1-rank PP=1 oracle vs 2-process remote PP=2 (Stage 0 remote `pie shard`,
    //    Stage 1 local `Shard::loopback`) wired over authenticated TCP `HostCoordinator`.
    let whole = four_layer_trace();

    let mut oracle_shards = BTreeMap::new();
    oracle_shards.insert(
        0u32,
        Shard::loopback(Box::new(CpuBackend::with_weights(deterministic_weights(
            4242,
        )))),
    );
    let mut oracle_plans = BTreeMap::new();
    oracle_plans.insert(
        0u32,
        ShardLoadPlan {
            handshake: ShardHandshake::default(),
            coord: ShardCoord::default(),
            request: load_req(whole.clone(), 1),
            comm: Default::default(),
            global_analysis: None,
        },
    );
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
    let mut oracle =
        ShardGroup::open(&oracle_plan, oracle_plans, oracle_shards).expect("open oracle");

    let edge_policy =
        HandshakePolicy::open_loopback(CommId(100), 2).with_shared_secret("shard-auth", token);
    let edge_coord = HostCoordinator::bind_tcp(
        SocketAddr::from((Ipv4Addr::LOCALHOST, 0)),
        edge_policy,
        None,
    )
    .expect("bind TCP PP edge coordinator");
    let TransportAddr::Tcp(edge_addr) = edge_coord.addr() else {
        unreachable!();
    };
    let edge_addr_str = edge_addr.to_string();

    let projections =
        project_all_stages(&whole, &MeshPlan::new(2, 1, 1)).expect("project PP=2 stages");
    assert_eq!(projections.len(), 2);

    let remote_stage0 =
        Shard::connect(&addr_str, RemoteConnectConfig::new(token)).expect("TLS 1.3 connect");
    let local_stage1 = Shard::loopback(Box::new(
        CpuBackend::with_weights(deterministic_weights(4242)).with_auth_token(token),
    ));

    let mut pp_shards = BTreeMap::new();
    pp_shards.insert(0u32, remote_stage0);
    pp_shards.insert(1u32, local_stage1);

    let mut pp_plans = BTreeMap::new();
    pp_plans.insert(
        0u32,
        ShardLoadPlan {
            handshake: ShardHandshake::default(),
            coord: ShardCoord {
                dp_rank: 0,
                ep_rank: 0,
                ep_size: 1,
                pp_stage: 0,
                pp_size: 2,
                tp_rank: 0,
                tp_size: 1,
            },
            request: load_req(projections[0].trace.clone(), 2),
            comm: CommConfig {
                channels: vec![CommChannelConfig {
                    id: CommId(100),
                    kind: CommGroupKind::PpEdge {
                        src_stage: 0,
                        dst_stage: 1,
                    },
                    transport: CommTransportKind::Tcp,
                    world_size: 2,
                    local_rank: 0,
                    peers: vec![PeerEndpoint {
                        rank: 1,
                        node_id: "coord".into(),
                        address: edge_addr_str.clone(),
                        device_ordinal: None,
                    }],
                    auth: CommAuth::SharedSecret {
                        token_id: "shard-auth".into(),
                    },
                }],
            },
            global_analysis: None,
        },
    );
    pp_plans.insert(
        1u32,
        ShardLoadPlan {
            handshake: ShardHandshake::default(),
            coord: ShardCoord {
                dp_rank: 0,
                ep_rank: 0,
                ep_size: 1,
                pp_stage: 1,
                pp_size: 2,
                tp_rank: 0,
                tp_size: 1,
            },
            request: load_req(projections[1].trace.clone(), 2),
            comm: CommConfig {
                channels: vec![CommChannelConfig {
                    id: CommId(100),
                    kind: CommGroupKind::PpEdge {
                        src_stage: 0,
                        dst_stage: 1,
                    },
                    transport: CommTransportKind::Tcp,
                    world_size: 2,
                    local_rank: 1,
                    peers: vec![PeerEndpoint {
                        rank: 0,
                        node_id: "coord".into(),
                        address: edge_addr_str,
                        device_ordinal: None,
                    }],
                    auth: CommAuth::SharedSecret {
                        token_id: "shard-auth".into(),
                    },
                }],
            },
            global_analysis: None,
        },
    );

    let pp_group_plan = ShardGroupPlan {
        replica_id: 0,
        mesh: MeshDims {
            dp: 1,
            ep: 1,
            pp: 2,
            tp: 1,
        },
        stages: vec![
            StageAssignment {
                pp_stage: 0,
                tp_size: 1,
                layer_start: projections[0].stage.layer_start,
                layer_end: projections[0].stage.layer_end,
                shard_ids: vec![0],
                backend_kind: "cpu".into(),
            },
            StageAssignment {
                pp_stage: 1,
                tp_size: 1,
                layer_start: projections[1].stage.layer_start,
                layer_end: projections[1].stage.layer_end,
                shard_ids: vec![1],
                backend_kind: "cpu".into(),
            },
        ],
        wave_depth: 2,
        comm: Default::default(),
    };
    let mut remote_pp2 = ShardGroup::open(&pp_group_plan, pp_plans, pp_shards)
        .expect("open 2-process remote PP=2 ShardGroup");
    remote_pp2.attach_comm_coordinators(vec![edge_coord]);

    let prompts: [&[u32]; 3] = [
        &[1, 4, 7, 10, 13],
        &[2, 5, 8, 11, 14, 17],
        &[3, 6, 9, 12],
    ];
    let decode_steps = 64usize;
    let argmax = |xs: &[f32]| -> u32 {
        xs.iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map_or(0, |(i, _)| i as u32)
    };

    let run_3_concurrent_64tok = |group: &mut ShardGroup| -> Vec<Vec<u32>> {
        let mut sched = CohortScheduler::new(group.pp_stages(), 1, 8, 128);
        let lanes: Vec<ProcessId> = (0..prompts.len())
            .map(|i| ProcessId::from_u128(900 + i as u128))
            .collect();
        for &l in &lanes {
            sched.admit_lane(l);
        }
        let mut generated: Vec<Vec<u32>> = vec![Vec::with_capacity(decode_steps); prompts.len()];
        let mut pos: Vec<u32> = prompts.iter().map(|p| p.len() as u32).collect();

        for (slot, (&prompt, &lane)) in prompts.iter().zip(&lanes).enumerate() {
            let (_, wave) = sched
                .start_step(lane, StepKind::PrefillChunk)
                .expect("prefill wave");
            let sub = make_submission(slot as u32, prompt, 0);
            let ack = group.submit_wave(wave.0, &sub).expect("prefill submit");
            generated[slot].push(argmax(&ack.steps[0].readouts[0].values));
            sched.on_wave_settled(wave, &[(lane, StepKind::PrefillChunk)]);
        }
        for _step in 1..decode_steps {
            for (slot, &lane) in lanes.iter().enumerate() {
                let (_, wave) = sched
                    .start_step(lane, StepKind::Decode)
                    .expect("decode wave");
                let prev = *generated[slot].last().unwrap();
                let sub = make_submission(slot as u32, &[prev], pos[slot]);
                let ack = group.submit_wave(wave.0, &sub).expect("decode submit");
                generated[slot].push(argmax(&ack.steps[0].readouts[0].values));
                pos[slot] += 1;
                sched.on_wave_settled(wave, &[(lane, StepKind::Decode)]);
            }
        }
        generated
    };

    let oracle_out = run_3_concurrent_64tok(&mut oracle);
    let remote_out = run_3_concurrent_64tok(&mut remote_pp2);
    for i in 0..prompts.len() {
        assert_eq!(remote_out[i].len(), decode_steps);
        assert_eq!(
            remote_out[i], oracle_out[i],
            "2-process remote PP=2 mismatch on concurrent prompt {i}"
        );
    }

    // 4. Peer kill (`SIGKILL`) of remote `pie shard`: coordinator detects disconnect,
    //    unblocks local Stage 1 with zero deadlock, and completes Eta-owner DRAIN_GRACE drain.
    let kill_start = Instant::now();
    shard_child.kill().expect("SIGKILL remote pie shard");
    let _ = shard_child.wait();

    let failed_wave = remote_pp2.submit_wave(0, &make_submission(0, &[1], 70));
    assert!(
        failed_wave.is_err(),
        "submit after remote shard SIGKILL must fail immediately"
    );
    let drain_elapsed = kill_start.elapsed();
    assert!(
        drain_elapsed < DRAIN_GRACE,
        "peer-kill detection + sibling unblock exceeded DRAIN_GRACE: {drain_elapsed:?}"
    );
    let report = remote_pp2.drain_on_fatal_fault(0, "remote shard SIGKILL", 1);
    assert_eq!(report.failed_cohorts, 1);
    assert_eq!(report.poisoned_shards, 2);
    let faults = remote_pp2.drain_faults();
    assert!(
        faults.iter().any(|f| f.shard_id == 0 && f.pp_stage == 0),
        "expected isolated Stage 0 fault record, got {faults:?}"
    );
}

/// Child helper test entry invoked in a separate OS process to test coordinator `SIGKILL`
/// triggering `ABORT_GRACE` `_exit(2)` on the remote headless `pie shard` daemon.
#[test]
fn remote_shard_abort_grace_helper_entry() {
    let Ok(addr) = std::env::var("PIE_TEST_COORDINATOR_TARGET") else {
        return;
    };
    let token = std::env::var("PIE_TEST_COORDINATOR_TOKEN").expect("token env");
    let mut shard =
        Shard::connect(&addr, RemoteConnectConfig::new(token)).expect("helper connect");
    let trace = four_layer_trace();
    shard
        .open(ShardLoadPlan {
            handshake: ShardHandshake::default(),
            coord: ShardCoord::default(),
            request: load_req(trace, 1),
            comm: Default::default(),
            global_analysis: None,
        })
        .expect("helper open");
    println!("HELPER_OPENED");
    // Park until parent kills us abruptly with SIGKILL (no graceful Shutdown frame).
    std::thread::sleep(Duration::from_secs(60));
}

#[test]
fn remote_shard_exits_within_abort_grace_when_coordinator_killed() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let token_file = tmp.path().join("shard.token");
    let token = "abort-grace-token-99";
    std::fs::write(&token_file, token).expect("write token");
    let pie_home = tmp.path().join("home");
    std::fs::create_dir_all(&pie_home).expect("mkdir home");

    let shard_addr = free_loopback_addr();
    let (mut shard_child, _) = spawn_pie_shard(shard_addr, &token_file, 77, 300, &pie_home);

    let test_exe = std::env::current_exe().expect("current test exe");
    let mut coord_child = Command::new(&test_exe)
        .args(["--exact", "remote_shard_abort_grace_helper_entry", "--nocapture"])
        .env("PIE_TEST_COORDINATOR_TARGET", shard_addr.to_string())
        .env("PIE_TEST_COORDINATOR_TOKEN", token)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn coordinator helper");

    let stdout = coord_child.stdout.take().expect("helper stdout");
    let (tx, rx) = mpsc::channel::<()>();
    std::thread::spawn(move || {
        let reader = BufReader::new(stdout);
        for line in reader.lines().map_while(Result::ok) {
            if line.contains("HELPER_OPENED") {
                let _ = tx.send(());
                break;
            }
        }
    });
    rx.recv_timeout(Duration::from_secs(15))
        .expect("coordinator helper did not open remote shard");

    // Abruptly SIGKILL the coordinator without sending TAG_SHUTDOWN.
    let killed_at = Instant::now();
    coord_child.kill().expect("SIGKILL coordinator helper");
    let _ = coord_child.wait();

    // Headless `pie shard` must exit automatically via ABORT_GRACE / `_exit(2)`.
    let deadline = Instant::now() + Duration::from_secs(5);
    let status = loop {
        if let Some(st) = shard_child.try_wait().expect("try_wait shard") {
            break st;
        }
        assert!(
            Instant::now() < deadline,
            "remote pie shard did not exit within ABORT_GRACE after coordinator SIGKILL"
        );
        std::thread::sleep(Duration::from_millis(20));
    };
    let elapsed = killed_at.elapsed();
    assert_eq!(
        status.code(),
        Some(2),
        "expected exit code 2 from AbortWatchdog/hard_exit, got {status:?} after {elapsed:?}"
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

    let mut header = String::from("{");
    let mut body = Vec::<u8>::new();
    let mut offset = 0u64;
    let mut rng_state = 0x51a7_cafe_beef_1234u64;
    for (idx, (name, shape)) in tensors.iter().enumerate() {
        let elems: usize = shape.iter().map(|&d| d as usize).product();
        let nbytes = (elems * 2) as u64; // BF16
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
        let is_norm = name.contains("norm");
        let is_embed = name == "model.embed_tokens.weight";
        for idx in 0..elems {
            let val: f32 = if is_norm {
                1.0
            } else {
                rng_state ^= rng_state << 13;
                rng_state ^= rng_state >> 7;
                rng_state ^= rng_state << 17;
                let u = ((rng_state >> 40) as f32) / ((1u32 << 24) as f32);
                let mut v = (u * 2.0 - 1.0) * 0.04;
                // Keep special/non-ASCII rows low-norm so greedy decoding emits
                // visible printable ASCII tokens rather than invisible control bytes.
                if is_embed {
                    let row = idx / (hidden as usize);
                    if !(3..97).contains(&row) {
                        v *= 0.05;
                    }
                }
                v
            };
            let bf16 = (val.to_bits() >> 16) as u16;
            body.extend_from_slice(&bf16.to_le_bytes());
        }
    }
    header.push('}');

    std::fs::create_dir_all(dir).expect("mkdir snapshot");
    let mut sf = Vec::with_capacity(8 + header.len() + body.len());
    sf.extend_from_slice(&(header.len() as u64).to_le_bytes());
    sf.extend_from_slice(header.as_bytes());
    sf.extend_from_slice(&body);
    std::fs::write(dir.join("model.safetensors"), sf).expect("write safetensors");

    std::fs::write(
        dir.join("config.json"),
        r#"{
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
            "num_hidden_layers": 2,
            "hidden_size": 256,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 128,
            "intermediate_size": 256,
            "vocab_size": 512,
            "max_position_embeddings": 2048,
            "rope_theta": 1000000.0,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": true
        }"#,
    )
    .expect("write config.json");

    // Minimal valid 512-token HuggingFace ByteLevel BPE tokenizer.json (tokens 0..512).
    // Include the complete 256 GPT-2 byte-level symbols so any UTF-8 prompt encodes cleanly.
    let mut byte_chars: Vec<char> = Vec::with_capacity(256);
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    for b in 33u8..=126 {
        bs.push(b);
    }
    for b in 161u8..=172 {
        bs.push(b);
    }
    for b in 174u8..=255 {
        bs.push(b);
    }
    let mut cs: Vec<u32> = bs.iter().map(|&b| u32::from(b)).collect();
    let mut n = 0u32;
    for b in 0u8..=255 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    for c in cs {
        byte_chars.push(char::from_u32(c).unwrap());
    }
    let mut vocab_entries = Vec::with_capacity(512);
    vocab_entries.push("\"<|endoftext|>\":0".to_string());
    vocab_entries.push("\"<|im_start|>\":1".to_string());
    vocab_entries.push("\"<|im_end|>\":2".to_string());
    for (idx, ch) in byte_chars.iter().enumerate() {
        let id = 3 + idx;
        let encoded = serde_json::to_string(&ch.to_string()).unwrap();
        vocab_entries.push(format!("{encoded}:{id}"));
    }
    let extra_specials = [
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
    ];
    let mut added_tokens_json = vec![
        r#"{"id": 0, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}"#.to_string(),
        r#"{"id": 1, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}"#.to_string(),
        r#"{"id": 2, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}"#.to_string(),
    ];
    for (offset, tok) in extra_specials.iter().enumerate() {
        let id = 3 + 256 + offset;
        vocab_entries.push(format!("\"{tok}\":{id}"));
        added_tokens_json.push(format!(
            r#"{{"id": {id}, "content": "{tok}", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}}"#
        ));
    }
    for id in (3 + 256 + extra_specials.len())..512 {
        vocab_entries.push(format!("\"tok{id}\":{id}"));
    }
    let tok_json = format!(
        r#"{{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [{}],
            "normalizer": null,
            "pre_tokenizer": {{
                "type": "Sequence",
                "pretokenizers": [
                    {{"type": "Split", "pattern": {{"Regex": "\\s+"}}, "behavior": "Isolated", "invert": false}},
                    {{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}}
                ]
            }},
            "post_processor": null,
            "decoder": {{"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true}},
            "model": {{
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": "",
                "end_of_word_suffix": "",
                "fuse_unk": false,
                "byte_fallback": false,
                "vocab": {{{}}},
                "merges": []
            }}
        }}"#,
        added_tokens_json.join(","),
        vocab_entries.join(",")
    );
    std::fs::write(dir.join("tokenizer.json"), tok_json).expect("write tokenizer.json");
}

#[cfg(any(feature = "cuda", feature = "vulkan", feature = "wgpu"))]
fn wait_pie_serve_ready(child: &mut Child) {
    let stdout = child.stdout.take().expect("serve stdout");
    let stderr = child.stderr.take().expect("serve stderr");
    let err_buf = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
    let err_ref = std::sync::Arc::clone(&err_buf);
    std::thread::spawn(move || {
        for line in BufReader::new(stderr).lines().map_while(Result::ok) {
            let mut g = err_ref.lock().unwrap();
            g.push_str(&line);
            g.push('\n');
        }
    });
    let (tx, rx) = mpsc::channel::<String>();
    std::thread::spawn(move || {
        let reader = BufReader::new(stdout);
        for line in reader.lines().map_while(Result::ok) {
            if line.contains("Server ready") {
                let _ = tx.send(line);
                break;
            }
        }
    });
    if let Err(e) = rx.recv_timeout(Duration::from_secs(60)) {
        std::thread::sleep(Duration::from_millis(100));
        panic!(
            "pie serve did not print Server ready ({e:?}); stderr:\n{}",
            err_buf.lock().unwrap()
        );
    }
}

#[cfg(any(feature = "cuda", feature = "vulkan", feature = "wgpu"))]
fn query_3_concurrent_64tok(base_url: &str) -> Vec<String> {
    let prompts = [
        "t10 t11 t12 t13",
        "t20 t21 t22 t23 t24",
        "t30 t31 t32",
    ];
    let handles: Vec<_> = prompts
        .iter()
        .map(|&prompt| {
            let url = format!("{base_url}/v1/chat/completions");
            let prompt = prompt.to_string();
            std::thread::spawn(move || {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .unwrap();
                rt.block_on(async move {
                    let client = reqwest::Client::new();
                    let body = serde_json::json!({
                        "model": "default",
                        "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": 64,
                        "temperature": 0.0,
                        "stream": false
                    });
                    let resp = client
                        .post(&url)
                        .header("content-type", "application/json")
                        .body(body.to_string())
                        .send()
                        .await
                        .expect("http post")
                        .error_for_status()
                        .expect("http status 200");
                    let raw = resp.bytes().await.expect("response bytes");
                    let val: serde_json::Value =
                        serde_json::from_slice(&raw).expect("json body");
                    let msg = &val["choices"][0]["message"];
                    let content = msg["content"].as_str().unwrap_or("");
                    let reasoning = msg["reasoning_content"]
                        .as_str()
                        .or_else(|| msg["reasoning"].as_str())
                        .unwrap_or("");
                    let completion_tokens = val["usage"]["completion_tokens"]
                        .as_u64()
                        .unwrap_or(0);
                    format!("[toks={completion_tokens}]<R>{reasoning}</R><C>{content}</C>")
                })
            })
        })
        .collect();
    handles
        .into_iter()
        .map(|h| h.join().expect("request thread"))
        .collect()
}

#[test]
#[cfg(any(feature = "cuda", feature = "vulkan", feature = "wgpu"))]
fn pie_serve_pp_shards_two_process_http_64tok_3concurrent_matches_single_rank() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let snap_dir = tmp.path().join("qwen3-sim-snap");
    let zt_path = tmp.path().join("qwen3-sim.zt");
    let home = tmp.path().join("home");
    std::fs::create_dir_all(&home).expect("mkdir home");
    write_qwen3_sim_snapshot(&snap_dir);

    // Import synthetic 2-layer qwen3-sim snapshot into canonical `.zt` artifact.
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
        .expect("run pie model import");
    assert!(
        imp.status.success(),
        "pie model import failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&imp.stdout),
        String::from_utf8_lossy(&imp.stderr)
    );

    // 1. Baseline: `pie serve <qwen3-sim.zt> --engine cpu --pp 1`
    let base_addr = free_loopback_addr();
    let mut base_proc = Command::new(pie_bin())
        .args([
            "serve",
            &zt_path.display().to_string(),
            "--engine",
            "cpu",
            "--pp",
            "1",
            "--listen",
            &base_addr.to_string(),
        ])
        .env("PIE_HOME", &home)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn baseline pie serve");
    wait_pie_serve_ready(&mut base_proc);
    let base_texts = query_3_concurrent_64tok(&format!("http://{base_addr}"));
    let _ = base_proc.kill();
    let _ = base_proc.wait();
    assert!(
        base_texts.iter().all(|t| !t.starts_with("[toks=0]") && t.len() > 24),
        "baseline completions must contain generated tokens: {base_texts:?}"
    );

    // 2. Two-process remote PP=2:
    //    - Process 1: `pie shard --listen 127.0.0.1:<sp> --auth-token-file <tok> --engine cpu`
    //    - Process 2: `pie serve <qwen3-sim.zt> --engine cpu --pp-shards 127.0.0.1:<sp>,local --auth-token-file <tok>`
    let token_file = tmp.path().join("pp.token");
    std::fs::write(&token_file, "cli-pp-shards-token-2026\n").expect("write token");
    let shard_addr = free_loopback_addr();
    let mut shard_proc = Command::new(pie_bin())
        .args([
            "shard",
            "--listen",
            &shard_addr.to_string(),
            "--auth-token-file",
            &token_file.display().to_string(),
            "--engine",
            "cpu",
        ])
        .env("PIE_HOME", &home)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn pie shard");
    {
        let stdout = shard_proc.stdout.take().expect("shard stdout");
        let (tx, rx) = mpsc::channel::<()>();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                if line.contains("Shard ready at tls://") {
                    let _ = tx.send(());
                    break;
                }
            }
        });
        rx.recv_timeout(Duration::from_secs(15))
            .expect("pie shard ready");
    }

    let pp_addr = free_loopback_addr();
    let pp_spec = format!("{shard_addr},local");
    let mut pp_proc = Command::new(pie_bin())
        .args([
            "serve",
            &zt_path.display().to_string(),
            "--engine",
            "cpu",
            "--pp-shards",
            &pp_spec,
            "--auth-token-file",
            &token_file.display().to_string(),
            "--listen",
            &pp_addr.to_string(),
        ])
        .env("PIE_HOME", &home)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn pie serve --pp-shards");
    wait_pie_serve_ready(&mut pp_proc);
    let remote_texts = query_3_concurrent_64tok(&format!("http://{pp_addr}"));

    let _ = pp_proc.kill();
    let _ = pp_proc.wait();
    let _ = shard_proc.kill();
    let _ = shard_proc.wait();

    for i in 0..base_texts.len() {
        assert_eq!(
            remote_texts[i], base_texts[i],
            "2-process `pie serve --pp-shards {pp_spec}` HTTP 64-tok output mismatch on request {i}"
        );
    }
}
