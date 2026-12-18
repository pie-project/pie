//! Gate (A): Authenticated TLS 1.3 Pull-Rendezvous (`--rendezvous` / `--join`),
//! multi-process `PP=2` shard serving, `ABORT_GRACE` fatal exit on coordinator
//! loss, and multi-process `--ep 2` coupled expert-parallel runtime serving.

mod common;

use std::collections::BTreeMap;
use std::net::{Ipv4Addr, SocketAddr};
use std::path::Path;
use std::process::Command;
use std::time::{Duration, Instant};

use backend_cpu::{CpuBackend, deterministic_weights};
use comm::{CommConfig, CommGroupKind, CommTransportKind};
use common::{
    ProcessGuard, TestCluster, argmax, bind_tcp_coord, comm_channel, free_loopback_addr,
    pack_snapshot_to_zt, pie_bin, query_chat_concurrent, spawn_join_follower, spawn_joined_shard,
    spawn_serve, write_cache_config,
};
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
use server::rendezvous::{
    FollowerBackendConfig, JoinHello, JoinWelcome, RendezvousListener, join_cluster,
    probe_node_facts,
};
use shard::Shard;
use shard::group::{DRAIN_GRACE, ShardGroup};
use shard::remote::{build_client_tls_config, read_msg, write_msg};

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
        contract: None,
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

#[test]
fn remote_shard_tls13_auth_abi_pp2_64tok_3concurrent_and_drain_grace_gate() {
    let _ = rustls::crypto::ring::default_provider().install_default();
    let tmp = tempfile::tempdir().expect("tempdir");
    let token_file = tmp.path().join("shard.token");
    let token = "pie-remote-shard-secret-token-2026";
    std::fs::write(&token_file, format!("{token}\n")).unwrap();

    // 1. Wrong auth token & mismatched ABI/schema hashes rejected over TLS 1.3 pull-rendezvous.
    {
        let rdv = RendezvousListener::bind(
            SocketAddr::from((Ipv4Addr::LOCALHOST, 0)),
            Some(token.to_string()),
        )
        .expect("bind rendezvous");
        let rdv_addr = rdv.local_addr();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let auth_err = rt
            .block_on(join_cluster(
                &rdv_addr.to_string(),
                FollowerBackendConfig {
                    engine: "cpu".into(),
                    auth_token: Some("wrong-secret".into()),
                    exit_on_fatal_disconnect: false,
                    ..FollowerBackendConfig::default()
                },
                None,
                Duration::from_secs(5),
            ))
            .err()
            .expect("wrong auth token must fail")
            .to_string();
        assert!(auth_err.contains("AuthFailed"), "got: {auth_err}");

        let facts = probe_node_facts("cpu", None, None).unwrap();
        for bad_hs in [
            {
                let mut h = ShardHandshake::default();
                h.poem_ir_schema_hash ^= 0x1234_5678;
                h
            },
            {
                let mut h = ShardHandshake::default();
                h.eta_ir_schema_hash ^= 0xabcd_ef01;
                h
            },
            ShardHandshake {
                build_abi_stamp: "0.0.0-incompatible".into(),
                ..ShardHandshake::default()
            },
        ] {
            let welcome = rt.block_on(async {
                let tcp = tokio::net::TcpStream::connect(rdv_addr).await.unwrap();
                let tls_cfg = build_client_tls_config(None).unwrap();
                let sn = "pie-shard.local".try_into().unwrap();
                let mut tls = tokio_rustls::TlsConnector::from(tls_cfg)
                    .connect(sn, tcp)
                    .await
                    .unwrap();
                write_msg(
                    &mut tls,
                    &JoinHello {
                        handshake: bad_hs,
                        auth_token: token.to_string(),
                        facts: facts.clone(),
                    },
                )
                .await
                .unwrap();
                read_msg::<_, JoinWelcome>(&mut tls).await.unwrap()
            });
            assert!(
                matches!(
                    welcome,
                    JoinWelcome::Rejected {
                        code: shard::remote::RejectCode::AbiMismatch,
                        ..
                    }
                ),
                "expected AbiMismatch, got {welcome:?}"
            );
        }
    }

    // 2. 1-rank PP=1 oracle vs 2-process pull-rendezvous PP=2 over authenticated TCP HostCoordinator.
    let (mut shard_guard, joined_shard) = spawn_joined_shard(
        &tmp.path().join("home"),
        &token_file,
        "cpu",
        None,
        None,
        Some(4242),
        "cpu pie serve --join",
    );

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
        (0u32, joined_shard),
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
    let Ok(bind_str) = std::env::var("PIE_TEST_COORDINATOR_BIND") else {
        return;
    };
    let _ = rustls::crypto::ring::default_provider().install_default();
    let bind_addr: SocketAddr = bind_str.parse().expect("bind addr");
    let token = std::env::var("PIE_TEST_COORDINATOR_TOKEN").expect("token env");
    let mut listener =
        RendezvousListener::bind(bind_addr, Some(token)).expect("helper bind rendezvous");
    let mut joined = common::http_runtime()
        .block_on(listener.collect_shards(1, Duration::from_secs(15)))
        .expect("helper collect follower");
    let mut shard = joined.remove(0).shard;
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
    let rdv_addr = free_loopback_addr();
    let home = tmp.path().join("home");
    let cfg_path = write_cache_config(&home, "[engine]\ntype = \"cpu\"\nseed = 77\n");

    // Start `--join` follower BEFORE coordinator helper binds `rdv_addr`!
    let mut shard_child = Command::new(pie_bin())
        .args([
            "-c",
            &cfg_path.display().to_string(),
            "--join",
            &rdv_addr.to_string(),
            "--auth-token-file",
            &token_file.display().to_string(),
            "--engine",
            "cpu",
        ])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .expect("spawn --join follower");

    let mut helper_cmd = Command::new(std::env::current_exe().unwrap());
    helper_cmd
        .args([
            "--exact",
            "remote_shard_abort_grace_helper_entry",
            "--nocapture",
        ])
        .env("PIE_TEST_COORDINATOR_BIND", rdv_addr.to_string())
        .env("PIE_TEST_COORDINATOR_TOKEN", token);
    let mut coord_guard = ProcessGuard::spawn_and_wait(
        &mut helper_cmd,
        "HELPER_OPENED",
        "coord helper",
        Duration::from_secs(20),
    );
    let killed_at = Instant::now();
    coord_guard.kill_now();

    let deadline = Instant::now() + Duration::from_secs(6);
    let status = loop {
        if let Some(st) = shard_child.try_wait().unwrap() {
            break st;
        }
        assert!(
            Instant::now() < deadline,
            "pie serve --join follower did not exit within ABORT_GRACE"
        );
        std::thread::sleep(Duration::from_millis(25));
    };
    assert_eq!(
        status.code(),
        Some(2),
        "expected exit code 2 after {:?}",
        killed_at.elapsed()
    );
}

/// Qwen 3 at the simulator's widths (two layers 256 wide, a 512-row table)
/// and the gate's own 512-token tokenizer ([`write_qwen3_sim_snapshot`]'s):
/// an entry of its own beside a copy of the shipped families, served by its
/// path.
const GATE_ENTRY: &str = r#"
load("./qwen3.poem", "qwen3")
load("./lib/text_tokenizers.poem", "QWEN2_SPLIT_REGEX")

GATE = struct(
    layers = 2,
    vocab = 512,
    hidden = 256,
    q_heads = 2,
    kv_heads = 1,
    head_dim = 128,
    inter = 256,
    tied = True,
    theta = 1000000.0,
    norm_eps = 1e-6,
    tokenizer = tokenizer.byte_bpe(
        vocab = 512,
        split = QWEN2_SPLIT_REGEX,
        nfc = True,
        specials = {
            "<|endoftext|>": 0,
            "<|im_start|>": 1,
            "<|im_end|>": 2,
            "<think>": 259,
            "</think>": 260,
            "<tool_call>": 261,
            "</tool_call>": 262,
            "<tool_response>": 263,
            "</tool_response>": 264,
        },
    ),
)

def model():
    return qwen3(GATE)
"#;

/// The gate's entry, written under `tmp` beside a copy of the shipped
/// `models` and `importers`, read as Qwen 3's importer reads: its path.
fn gate_entry(tmp: &Path) -> std::path::PathBuf {
    fn copy(from: &Path, to: &Path) {
        std::fs::create_dir_all(to).unwrap();
        for entry in std::fs::read_dir(from).unwrap() {
            let entry = entry.unwrap();
            let path = entry.path();
            if path.is_dir() {
                copy(&path, &to.join(entry.file_name()));
            } else {
                std::fs::copy(&path, to.join(entry.file_name())).unwrap();
            }
        }
    }
    let models = tmp.join("models");
    copy(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models"),
        &models,
    );
    let importers = tmp.join("importers");
    copy(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../importers"),
        &importers,
    );
    std::fs::write(
        importers.join("qwen3_gate.poem"),
        "load(\"./qwen3.poem\", qwen3 = \"checkpoints\")\n\n\
         # The gate's widths, as Qwen 3's arguments state them over its 0.6B.\n\
         GATE = {\"size\": \"0p6b\", \"layers\": 2, \"vocab\": 512, \"hidden\": 256, \
         \"q_heads\": 2, \"kv_heads\": 1, \"inter\": 256}\n\n\
         def checkpoints(b, s, m):\n    return qwen3(b, s, struct(args = GATE))\n",
    )
    .unwrap();
    let entry = models.join("qwen3_gate.poem");
    std::fs::write(&entry, GATE_ENTRY).unwrap();
    entry
}

/// The arguments serving the gate's artifact: `--arch` its entry's path,
/// `--weights` the artifact.
fn import_qwen3_sim_zt(tmp: &Path, home: &Path) -> Vec<String> {
    let snap_dir = tmp.join("qwen3-sim-snap");
    let zt_path = tmp.join("qwen3-sim.zt");
    std::fs::create_dir_all(home).unwrap();
    write_qwen3_sim_snapshot(&snap_dir);
    let entry = gate_entry(tmp);
    let entry = entry.to_str().unwrap();
    pack_snapshot_to_zt(&snap_dir, entry, &zt_path);
    vec![
        "--arch".to_string(),
        entry.to_string(),
        "--weights".to_string(),
        zt_path.display().to_string(),
    ]
}

/// A worker's config under `home` mounting the chat driver at `/` with the
/// format the gate's tokenizer spells.
fn chat_config(home: &Path) -> String {
    write_cache_config(
        home,
        "[routes.\"/\"]\ndriver = \"chatml.wasm\"\nargs = { format = \"qwen3\" }\n",
    )
    .display()
    .to_string()
}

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
fn pie_serve_pull_rendezvous_two_process_http_64tok_3concurrent_matches_single_rank() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let home = tmp.path().join("home");
    let served = import_qwen3_sim_zt(tmp.path(), &home);
    let config = chat_config(&home);
    let served: Vec<&str> = served.iter().map(String::as_str).collect();

    let prompts = ["t10 t11 t12 t13", "t20 t21 t22 t23 t24", "t30 t31 t32"];

    let base_cluster = TestCluster::start();
    let base_ctrl = base_cluster.controller_addr.to_string();
    let base_args: Vec<&str> = [&["-c", config.as_str()], served.as_slice()]
        .concat()
        .into_iter()
        .chain(["--engine", "cpu", "--pp", "1", "--controller", &base_ctrl])
        .collect();
    let mut base_proc = spawn_serve(
        &home,
        &base_args,
        "Cluster runtime ready",
        "baseline CPU pie serve",
        Duration::from_secs(90),
    );
    let base_texts = query_chat_concurrent(base_cluster.gateway_http_addr, &prompts, 64)
        .unwrap_or_else(|e| panic!("baseline failed: {e}\n{}", base_proc.logs_raw()));
    base_proc.kill_now();
    drop(base_cluster);
    assert!(
        base_texts
            .iter()
            .all(|(toks, txt)| *toks > 0 && !txt.is_empty())
    );

    let pp_cluster = TestCluster::start();
    let pp_ctrl = pp_cluster.controller_addr.to_string();
    let rdv_addr = free_loopback_addr();
    let rdv_str = rdv_addr.to_string();
    let token_file = tmp.path().join("pp.token");
    std::fs::write(&token_file, "cli-pull-rendezvous-token-2026\n").unwrap();
    let tok_str = token_file.display().to_string();

    // Start `--join` follower BEFORE `--rendezvous` leader to test startup-race retry!
    let mut shard_proc = spawn_join_follower(
        &tmp.path().join("follower-home"),
        &rdv_str,
        Some(&token_file),
        "cpu",
        None,
        None,
        None,
        "remote CPU pie serve --join",
    );
    let pp_args: Vec<&str> = [&["-c", config.as_str()], served.as_slice()]
        .concat()
        .into_iter()
        .chain([
            "--engine",
            "cpu",
            "--pp",
            "2",
            "--rendezvous",
            &rdv_str,
            "--auth-token-file",
            &tok_str,
            "--controller",
            &pp_ctrl,
        ])
        .collect();
    let mut pp_proc = spawn_serve(
        &home,
        &pp_args,
        "Cluster runtime ready",
        "CPU pie serve --pp 2 --rendezvous",
        Duration::from_secs(90),
    );
    let remote_texts = query_chat_concurrent(pp_cluster.gateway_http_addr, &prompts, 64)
        .unwrap_or_else(|e| {
            panic!(
                "pull-rendezvous PP=2 failed: {e}\n--- leader ---\n{}\n--- follower ---\n{}",
                pp_proc.logs_raw(),
                shard_proc.logs_raw()
            )
        });
    pp_proc.kill_now();
    shard_proc.kill_now();

    for i in 0..base_texts.len() {
        assert_eq!(
            remote_texts[i], base_texts[i],
            "2-process pull-rendezvous PP=2 HTTP mismatch on request {i}"
        );
    }
}

#[test]
fn pie_serve_ep2_pull_rendezvous_registers_both_ep_runtimes_and_serves() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let leader_home = tmp.path().join("ep-leader-home");
    let served = import_qwen3_sim_zt(tmp.path(), &leader_home);
    let config = chat_config(&leader_home);
    let served: Vec<&str> = served.iter().map(String::as_str).collect();

    let cluster = TestCluster::start();
    let ctrl_str = cluster.controller_addr.to_string();
    let rdv_addr = free_loopback_addr();
    let rdv_str = rdv_addr.to_string();
    let token_file = tmp.path().join("ep.token");
    std::fs::write(&token_file, "cli-ep2-rendezvous-token\n").unwrap();
    let tok_str = token_file.display().to_string();

    // Follower runs bare `pie-worker --engine cpu --join <rdv_addr> --auth-token-file <tok>`:
    // zero model, zero controller, zero --ep-group/--ep-rank/--ep-size flags!
    let follower_cfg = write_cache_config(&tmp.path().join("ep-follower-home"), "")
        .display()
        .to_string();
    let mut follower_cmd = Command::new(pie_bin());
    follower_cmd.args([
        "-c",
        &follower_cfg,
        "--engine",
        "cpu",
        // No `--driver`: the follower mounts the leader's routes, so each EP
        // runtime answers the chat route, either taking a turn.
        "--join",
        &rdv_str,
        "--auth-token-file",
        &tok_str,
    ]);
    let mut ep_follower = ProcessGuard::spawn_piped(&mut follower_cmd, "EP rank 1 follower");

    let leader_args: Vec<&str> = [&["-c", config.as_str()], served.as_slice()]
        .concat()
        .into_iter()
        .chain([
            "--engine",
            "cpu",
            "--ep",
            "2",
            "--rendezvous",
            &rdv_str,
            "--auth-token-file",
            &tok_str,
            "--controller",
            &ctrl_str,
        ])
        .collect();
    let mut ep_leader = spawn_serve(
        &leader_home,
        &leader_args,
        "Cluster runtime ready",
        "EP rank 0 leader",
        Duration::from_secs(90),
    );

    // Wait for EP follower to also print "Cluster runtime ready" so both EP runtimes
    // are registered with `pie-controller` and dialed by `pie-gateway`.
    let deadline = Instant::now() + Duration::from_secs(60);
    while !ep_follower
        .logs_stripped()
        .contains("Cluster runtime ready")
    {
        assert!(
            Instant::now() < deadline,
            "EP follower did not boot runtime within 60s:\n{}",
            ep_follower.logs_raw()
        );
        std::thread::sleep(Duration::from_millis(50));
    }

    let prompts = ["t10 t11 t12 t13", "t20 t21 t22 t23 t24", "t30 t31 t32"];
    let out = query_chat_concurrent(cluster.gateway_http_addr, &prompts, 16).unwrap_or_else(|e| {
        panic!(
            "EP=2 serving failed: {e}\n--- leader ---\n{}\n--- follower ---\n{}",
            ep_leader.logs_raw(),
            ep_follower.logs_raw()
        )
    });
    assert!(out.iter().all(|(toks, txt)| *toks > 0 && !txt.is_empty()));

    // Killing EP follower triggers atomic EpWatchGuard fatal fault exit on EP leader!
    ep_follower.kill_now();
    let status = ep_leader
        .wait_exit(server::DRAIN_GRACE + Duration::from_secs(10))
        .unwrap_or_else(|| {
            panic!(
                "EP leader did not exit after EP follower died:\n{}",
                ep_leader.logs_raw()
            )
        });
    assert!(
        !status.success(),
        "EP leader must exit non-zero when coupled EP peer dies, got {status:?}"
    );
}

#[test]
fn common_strip_ansi_handles_csi_non_m_sequences_and_utf8() {
    let raw = "\x1b[2K\x1b[1G\x1b[32m✓ Server ready\x1b[0m \x1b]0;pie-title\x07ok";
    assert_eq!(common::strip_ansi(raw), "✓ Server ready ok");
}
