//! Item (E) Gate: Sharded P/D Disaggregation Real Serving End-to-End.

mod common;

use std::net::{Ipv4Addr, SocketAddr};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use common::{
    bind_tcp_coord, comm_channel, extract_u64_field, free_loopback_addr, free_loopback_port_pair,
    post_chat_raw, query_chat_concurrent, rel_rmse, resolve_cuda_zt, spawn_serve, start_tcp_pool,
};

const PD_PROMPTS: [&str; 3] = [
    "In a distributed large language model serving system with disaggregated prefill and decode workers, explain clearly in three concise sentences how separating compute-bound prompt prefill from memory-bandwidth-bound token decode improves tail latency and GPU utilization across concurrent requests.",
    "Write a concise technical explanation of why tensor parallelism partitions attention KV heads evenly across ranks, and describe how an asymmetric prefill-to-decode resharding step gathers split KV heads from two prefill ranks into a single decode rank without recomputing prompt attention.",
    "Compare TCP-based shard-to-pool KV cache transfer against proxying raw KV page bytes through a central runtime control process, focusing on memory copies, head-of-line blocking, and why keeping the runtime control plane strictly metadata-only simplifies fault isolation.",
];

fn start_cluster_infra() -> (
    SocketAddr,
    SocketAddr,
    SocketAddr,
    SocketAddr,
    mpsc::Sender<()>,
) {
    let (ctrl_addr, gw_http_addr, gw_worker_addr, pool_addr) = (
        free_loopback_addr(),
        free_loopback_addr(),
        free_loopback_addr(),
        free_loopback_addr(),
    );
    let (ready_tx, ready_rx) = mpsc::channel();
    let (stop_tx, stop_rx) = mpsc::channel::<()>();
    std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("tokio rt");
        rt.block_on(async move {
            let ctrl = controller::run(controller::Config {
                listen: ctrl_addr.to_string(),
                ..Default::default()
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
            let pool_listener = tokio::net::TcpListener::bind(pool_addr)
                .await
                .expect("bind TCP pool");
            let pool_task = tokio::spawn(transport::tcp::serve(
                pool_listener,
                Arc::new(pool::Pool::new(512 << 20)),
            ));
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

fn assert_zero_runtime_proxy_logs(
    prefill_snap: &str,
    decode_snap: &str,
    expected_shards: Option<u64>,
) {
    let exports: Vec<&str> = prefill_snap
        .lines()
        .filter(|l| l.contains("exported KV pages directly from shard(s) to pool"))
        .collect();
    let imports: Vec<&str> = decode_snap
        .lines()
        .filter(|l| l.contains("imported resharded KV pages directly from pool into shard(s)"))
        .collect();
    assert!(
        exports.len() >= PD_PROMPTS.len(),
        "expected >= {} exports, got {}\n{prefill_snap}",
        PD_PROMPTS.len(),
        exports.len()
    );
    assert!(
        imports.len() >= PD_PROMPTS.len(),
        "expected >= {} imports, got {}\n{decode_snap}",
        PD_PROMPTS.len(),
        imports.len()
    );
    for line in &exports {
        if let Some(s) = expected_shards {
            assert_eq!(
                extract_u64_field(line, "shards"),
                Some(s),
                "unexpected shard count: {line}"
            );
        }
        assert_eq!(
            extract_u64_field(line, "runtime_kv_bytes_proxied"),
            Some(0),
            "{line}"
        );
        assert!(
            extract_u64_field(line, "shard_data_plane_kv_bytes").unwrap_or(0) > 0,
            "{line}"
        );
    }
    for line in &imports {
        assert_eq!(
            extract_u64_field(line, "runtime_kv_bytes_proxied"),
            Some(0),
            "{line}"
        );
        assert!(
            extract_u64_field(line, "shard_data_plane_kv_bytes").unwrap_or(0) > 0,
            "{line}"
        );
    }
}

#[test]
fn sharded_pd_asymmetric_cpu_tp2_to_tp1_serving_and_decode_fault_gate() {
    let Some(cuda_zt) = resolve_cuda_zt() else {
        eprintln!(
            "skipping sharded_pd_asymmetric_cpu_tp2_to_tp1_serving_and_decode_fault_gate: missing CUDA .zt"
        );
        return;
    };
    let tmp = tempfile::tempdir().expect("tempdir");
    let zt_str = cuda_zt.display().to_string();

    // 1. Solo single-runtime CPU baseline (`TP=1`).
    let solo_addr = free_loopback_addr();
    let solo_listen = solo_addr.to_string();
    let mut solo_proc = spawn_serve(
        &tmp.path().join("solo-home"),
        &[&zt_str, "--engine", "cpu", "--listen", &solo_listen],
        "Server ready",
        "solo CPU pie serve",
        Duration::from_secs(120),
    );
    let solo_out = query_chat_concurrent(solo_addr, &PD_PROMPTS, 64)
        .unwrap_or_else(|e| panic!("solo CPU failed: {e}\n{}", solo_proc.logs_raw()));
    solo_proc.kill_now();
    for (i, (toks, txt)) in solo_out.iter().enumerate() {
        assert!(
            *toks >= 8 && !txt.trim().is_empty(),
            "solo prompt[{i}] empty"
        );
    }

    // 2. Disaggregated cluster: Prefill (CPU TP=2) + Decode (CPU TP=1).
    let (ctrl_addr, gw_http_addr, gw_worker_addr, pool_addr, stop_infra) = start_cluster_infra();
    let (ctrl_s, gw_s, pool_s) = (
        ctrl_addr.to_string(),
        gw_worker_addr.to_string(),
        pool_addr.to_string(),
    );
    let (p_peer, d_peer) = (
        free_loopback_port_pair().to_string(),
        free_loopback_port_pair().to_string(),
    );
    let mut prefill_proc = spawn_serve(
        &tmp.path().join("prefill-home"),
        &[
            &zt_str,
            "--engine",
            "cpu",
            "--tp",
            "2",
            "--role",
            "prefill",
            "--controller",
            &ctrl_s,
            "--gateway",
            &gw_s,
            "--offload-listen",
            &p_peer,
            "--offload-pool",
            &pool_s,
        ],
        "Cluster runtime ready",
        "CPU TP=2 prefill runtime",
        Duration::from_secs(180),
    );
    let mut decode_proc = spawn_serve(
        &tmp.path().join("decode-home"),
        &[
            &zt_str,
            "--engine",
            "cpu",
            "--tp",
            "1",
            "--role",
            "decode",
            "--controller",
            &ctrl_s,
            "--gateway",
            &gw_s,
            "--offload-listen",
            &d_peer,
            "--offload-pool",
            &pool_s,
            "--offload-min-tokens",
            "16",
        ],
        "Cluster runtime ready",
        "CPU TP=1 decode runtime",
        Duration::from_secs(120),
    );
    std::thread::sleep(Duration::from_secs(2));

    let pd_out = query_chat_concurrent(gw_http_addr, &PD_PROMPTS, 64).unwrap_or_else(|e| {
        let _ = stop_infra.send(());
        panic!(
            "asymmetric CPU P/D failed: {e}\n--- prefill ---\n{}\n--- decode ---\n{}",
            prefill_proc.logs_raw(),
            decode_proc.logs_raw()
        );
    });
    for (i, ((_, solo_txt), (_, pd_txt))) in solo_out.iter().zip(pd_out.iter()).enumerate() {
        assert_eq!(
            pd_txt, solo_txt,
            "asymmetric CPU TP=2->TP=1 P/D prompt[{i}] diverged"
        );
    }
    assert_zero_runtime_proxy_logs(
        &prefill_proc.logs_stripped(),
        &decode_proc.logs_stripped(),
        Some(2),
    );

    // 4. Decode failure -> structured HTTP JSON 5xx without hang/panic.
    decode_proc.kill_now();
    std::thread::sleep(Duration::from_millis(500));
    let t_fail = Instant::now();
    let (status, err_body) = post_chat_raw(
        gw_http_addr,
        "Verify decode failure returns a structured error.",
        16,
        Duration::from_secs(20),
    )
    .expect("gateway must respond when decode worker dies");
    eprintln!(
        "pd_cpu decode-fault in {:?}: HTTP {status}",
        t_fail.elapsed()
    );
    assert!(
        matches!(status, 500 | 502 | 503),
        "expected 5xx, got {status}: {err_body}"
    );
    let err_json: serde_json::Value =
        serde_json::from_str(&err_body).expect("structured JSON error");
    assert!(
        err_json.get("error").is_some(),
        "expected error field: {err_json}"
    );
    prefill_proc.kill_now();
    let _ = stop_infra.send(());
}

#[test]
fn sharded_pd_hybrid_recurrent_windowed_continuation_gate() {
    use backend_cpu::{CpuBackend, deterministic_weights};
    use comm::{CommConfig, CommGroupKind, CommTransportKind};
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
            let w = |n: &str, o: u64, i: u64| Weight::sym(n, [o, i], Dtype::F32);
            let plane = u64::from(HEADS) * u64::from(HEAD_DIM);
            let table = w("embed", u64::from(VOCAB), WIDTH);
            let mut x = ops::gather::embed(&inputs.tokens(), &table, VOCAB);
            for (tag, row) in [("0", "kv_full"), ("1", "kv_win")] {
                let q = ops::linear::matmul(&x, &w(&format!("q{tag}"), plane, WIDTH));
                let k = ops::linear::matmul(&x, &w(&format!("k{tag}"), plane, WIDTH));
                let v = ops::linear::matmul(&x, &w(&format!("v{tag}"), plane, WIDTH));
                ops::attn::kv_append(
                    &k,
                    Some(&v),
                    inputs.kv(row),
                    &inputs.write_page(row),
                    &inputs.write_offset(row),
                );
                let a = ops::attn::attend(
                    &q, &inputs, row, HEADS, HEADS, HEAD_DIM, 0.25, None, None, None, true, None,
                    None, false, false,
                );
                let h = ops::linear::matmul(&a, &w(&format!("o{tag}"), WIDTH, plane));
                x = ops::elemwise::residual_add(&x, &h);
            }
            let c_out = ops::ssm::short_conv(
                &x,
                &w("conv_w", WIDTH, u64::from(CONV_W)),
                inputs.state("conv_state"),
                CONV_W,
                None,
            );
            let logits = ops::linear::lm_head(&ops::elemwise::residual_add(&x, &c_out), &table);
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
            page_size: 16,
            max_context: 128,
            slots: 4,
            ..Budgets::default()
        },
        residency: Residency::default(),
        ordinal: 0,
        frames_in_flight: 1,
        steps: engine::StepRules::default(),
    };
    let make_step = |tokens: &[u32], start_pos: u32, pages: &[u32]| Step {
        lanes: vec![Lane {
            slot: 0,
            tokens: tokens.to_vec(),
            positions: (start_pos..start_pos + tokens.len() as u32).collect(),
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
    };

    let trace = poem::trace_hybrid("tiny-hybrid-pd", &HybridModel, Platform::Cuda);
    let weights = deterministic_weights(1337);
    let prompt: Vec<u32> = (0..32).map(|i| (i * 7 + 3) % VOCAB).collect();
    let suffix: Vec<u32> = (0..16).map(|i| (i * 5 + 1) % VOCAB).collect();

    // 1. Solo TP=1 oracle.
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
        .unwrap();
    let oracle_logits: Vec<Vec<f32>> = suffix
        .iter()
        .enumerate()
        .map(|(i, &tok)| {
            oracle
                .submit(&FrameSubmission::of(make_step(
                    &[tok],
                    32 + i as u32,
                    &[0, 1, 2],
                )))
                .unwrap()
                .steps[0]
                .readouts[0]
                .values
                .clone()
        })
        .collect();

    // 2. Live TCP pool + Asymmetric Prefill TP=2 -> ExportKvToPool.
    let (pool_addr, pool_stop_tx) = start_tcp_pool(64 << 20);
    let projected = project_all_stages(&trace, &MeshPlan::new(1, 2, 1)).expect("project tp=2");
    let ps = &projected[0];
    let (tp_coord, tp_addr) = bind_tcp_coord(
        SocketAddr::from((Ipv4Addr::LOCALHOST, 0)),
        CommId::DEFAULT_TP,
        2,
        None,
    );
    let prefill_shards = (0u32..2)
        .map(|r| {
            (
                r,
                Shard::local(Box::new(CpuBackend::with_weights(Arc::clone(&weights)))),
            )
        })
        .collect();
    let prefill_plans = (0u32..2)
        .map(|r| {
            (
                r,
                ShardLoadPlan {
                    handshake: ShardHandshake::default(),
                    coord: ShardCoord {
                        dp_rank: 0,
                        ep_rank: 0,
                        ep_size: 1,
                        pp_stage: 0,
                        pp_size: 1,
                        tp_rank: r,
                        tp_size: 2,
                    },
                    request: make_req(ps.trace.clone()),
                    comm: CommConfig {
                        channels: vec![comm_channel(
                            CommId::DEFAULT_TP,
                            CommGroupKind::Tp,
                            CommTransportKind::Tcp,
                            2,
                            r,
                            1 - r,
                            &tp_addr,
                            false,
                        )],
                        overlay_root: None,
                    },
                    global_analysis: None,
                },
            )
        })
        .collect();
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
    prefill_group.alloc_pages(PageKind::Kv, &[10, 11]).unwrap();
    let _ = prefill_group
        .submit(&FrameSubmission::of(make_step(&prompt, 0, &[10, 11])))
        .unwrap();

    let logical_keys = [[0xA1u8; 32], [0xB2u8; 32]];
    let (exported_bytes, src_layouts) = prefill_group
        .export_kv_to_pool(&pool_addr.to_string(), &logical_keys, &[10, 11])
        .unwrap();
    assert_eq!(src_layouts.len(), 2);
    assert!(exported_bytes > 0);
    assert!(
        src_layouts[0]
            .layers
            .iter()
            .any(|l| matches!(l.kind, state::LayerKind::WindowedKv { window: 32 }))
    );
    assert!(
        src_layouts[0].layers.iter().any(
            |l| matches!(l.kind, state::LayerKind::Recurrent { state_bytes } if state_bytes > 0)
        )
    );

    // 3. Fresh Decode TP=1 -> ImportKvFromPool -> continue decode.
    let mut decode_shard = Shard::local(Box::new(CpuBackend::with_weights(Arc::clone(&weights))));
    decode_shard.load(make_req(trace)).unwrap();
    decode_shard
        .apply(vec![ShardMutation::AllocPages {
            kind: PageKind::Kv,
            pages: vec![20, 21, 22],
        }])
        .unwrap();
    let imported_bytes = decode_shard
        .import_kv_from_pool(
            &pool_addr.to_string(),
            &src_layouts,
            &logical_keys,
            &[20, 21],
        )
        .unwrap();
    assert!(imported_bytes > 0);

    let max_err = suffix
        .iter()
        .enumerate()
        .map(|(i, &tok)| {
            let got = &decode_shard
                .submit(&FrameSubmission::of(make_step(
                    &[tok],
                    32 + i as u32,
                    &[20, 21, 22],
                )))
                .unwrap()
                .steps[0]
                .readouts[0]
                .values;
            rel_rmse(&oracle_logits[i], got)
        })
        .fold(0.0f64, f64::max);
    eprintln!(
        "hybrid_pd TP=2->Pool->TP=1: exported={exported_bytes}B imported={imported_bytes}B max_rel_rmse={max_err:.2e}"
    );
    assert!(
        max_err < 1e-4,
        "hybrid P/D diverged: max_rel_rmse={max_err}"
    );
    let _ = pool_stop_tx.send(());
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
fn run_gpu_two_process_pd_teacher_forced_logits_gate(
    cuda_zt: &std::path::Path,
    tmp: &std::path::Path,
    backend: &str,
    dev_gib: u64,
) {
    use common::{
        argmax, build_load_req, kv_shape_id, make_recorded_step, single_token_word, spawn_shard,
        submit_recorded_step, test_budgets, test_residency,
    };
    use engine::wire::PageKind;
    use shard::Shard;
    use shard::remote::RemoteConnectConfig;

    const PROMPT: [u32; 32] = [
        151644, 872, 198, 3838, 374, 279, 6722, 315, 9625, 30, 151645, 198, 151644, 77091, 198,
        785, 6722, 315, 9625, 374, 12095, 13, 3838, 374, 220, 17, 489, 220, 17, 30, 151645, 198,
    ];
    const DECODE_STEPS: usize = 8;

    let token = "cuda-pd-logits-secret".to_string();
    let token_file = tmp.join("pd-logits.token");
    std::fs::write(&token_file, format!("{token}\n")).unwrap();
    let load_req = || {
        build_load_req(
            cuda_zt,
            poem::Platform::Cuda,
            test_budgets(16, 256, 512, 16),
            test_residency(dev_gib, 256, false),
            None,
            1,
        )
    };
    let (pool_addr, pool_stop_tx) = start_tcp_pool(128 << 20);

    // Process 1: Prefill CUDA shard + export to TCP pool + solo oracle continuation.
    let (_prefill_child, prefill_addr) = spawn_shard(
        &tmp.join("pd-shard-prefill"),
        &token_file,
        "cuda",
        Some("cuda:0"),
        None,
        &format!("{backend} prefill shard"),
    );
    let mut prefill_shard = Shard::connect(
        &prefill_addr.to_string(),
        RemoteConnectConfig::new(token.clone()),
    )
    .unwrap();
    let loaded = prefill_shard.load(load_req()).unwrap();
    let (stated, decode_word, kv_shape) = (
        loaded.caps.steps.clone(),
        single_token_word(&loaded),
        kv_shape_id(&loaded),
    );
    prefill_shard.alloc_pages(PageKind::Kv, &[0, 1, 2]).unwrap();
    let _ = submit_recorded_step(
        &mut prefill_shard,
        make_recorded_step(kv_shape, &PROMPT[..16], 0, &[0], 0, &stated),
    );
    let l_p1 = submit_recorded_step(
        &mut prefill_shard,
        make_recorded_step(kv_shape, &PROMPT[16..32], 16, &[0, 1], 0, &stated),
    );
    let mut cur_tok = argmax(&l_p1);

    let logical_keys = [[0xC1u8; 32], [0xD2u8; 32]];
    let (exported_bytes, src_layout) = prefill_shard
        .export_kv_to_pool(&pool_addr.to_string(), &logical_keys, &[0, 1])
        .unwrap();
    assert!(exported_bytes > 0);

    let mut teacher_tokens = Vec::with_capacity(DECODE_STEPS);
    let mut oracle_logits = Vec::with_capacity(DECODE_STEPS);
    for step_idx in 0..DECODE_STEPS {
        teacher_tokens.push(cur_tok);
        let l = submit_recorded_step(
            &mut prefill_shard,
            make_recorded_step(
                kv_shape,
                &[cur_tok],
                32 + step_idx as u32,
                &[0, 1, 2],
                decode_word,
                &stated,
            ),
        );
        cur_tok = argmax(&l);
        oracle_logits.push(l);
    }

    // Process 2: Fresh Decode CUDA shard -> import KV pages [0, 1] into [10, 11] -> compare logits.
    let (_decode_child, decode_addr) = spawn_shard(
        &tmp.join("pd-shard-decode"),
        &token_file,
        "cuda",
        Some("cuda:0"),
        None,
        &format!("{backend} decode shard"),
    );
    let mut decode_shard =
        Shard::connect(&decode_addr.to_string(), RemoteConnectConfig::new(token)).unwrap();
    let _ = decode_shard.load(load_req()).unwrap();
    decode_shard
        .alloc_pages(PageKind::Kv, &[10, 11, 12])
        .unwrap();
    let imported_bytes = decode_shard
        .import_kv_from_pool(
            &pool_addr.to_string(),
            &src_layout,
            &logical_keys,
            &[10, 11],
        )
        .unwrap();
    assert_eq!(imported_bytes, exported_bytes);

    let (mut max_rmse, mut sum_rmse, mut matches) = (0.0f64, 0.0f64, 0usize);
    for (step_idx, &tok) in teacher_tokens.iter().enumerate() {
        let got = submit_recorded_step(
            &mut decode_shard,
            make_recorded_step(
                kv_shape,
                &[tok],
                32 + step_idx as u32,
                &[10, 11, 12],
                decode_word,
                &stated,
            ),
        );
        let want = &oracle_logits[step_idx];
        let r = rel_rmse(want, &got);
        max_rmse = max_rmse.max(r);
        sum_rmse += r;
        if argmax(want) == argmax(&got) {
            matches += 1;
        }
    }
    eprintln!(
        "2-proc 1-GPU {backend} P/D logits (32p+{DECODE_STEPS}d, exported={exported_bytes}B): mean={:.6}, max={max_rmse:.6}, argmax={matches}/{DECODE_STEPS}",
        sum_rmse / DECODE_STEPS as f64
    );
    let _ = pool_stop_tx.send(());
    assert!(
        max_rmse < 1e-3,
        "2-proc {backend} P/D diverged: max_rel_rmse={max_rmse:.6}"
    );
    assert_eq!(
        matches, DECODE_STEPS,
        "2-proc {backend} P/D argmax mismatch: {matches}/{DECODE_STEPS}"
    );
}

#[cfg(feature = "cuda")]
#[test]
fn sharded_pd_single_gpu_cuda_two_process_gate() {
    run_single_gpu_two_process_pd_gate("CUDA", 6);
}

/// ROCm runs the same gate: its engine is `cuda` over HIP, on `cuda:0`. Its
/// working set is larger (MI300X's 304 CUs), so each shard is budgeted 8 GiB.
#[cfg(all(feature = "rocm", not(feature = "cuda")))]
#[test]
fn sharded_pd_single_gpu_rocm_two_process_gate() {
    run_single_gpu_two_process_pd_gate("ROCm", 8);
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
fn run_single_gpu_two_process_pd_gate(backend: &str, dev_gib: u64) {
    let Some(cuda_zt) = resolve_cuda_zt() else {
        eprintln!("skipping the 1-GPU {backend} two-process P/D gate: missing CUDA .zt");
        return;
    };
    let tmp = tempfile::tempdir().expect("tempdir");
    run_gpu_two_process_pd_teacher_forced_logits_gate(&cuda_zt, tmp.path(), backend, dev_gib);

    let (ctrl_addr, gw_http_addr, gw_worker_addr, pool_addr, stop_infra) = start_cluster_infra();
    let budget_device = (dev_gib << 30).to_string();
    let (zt_str, ctrl_s, gw_s, pool_s) = (
        cuda_zt.display().to_string(),
        ctrl_addr.to_string(),
        gw_worker_addr.to_string(),
        pool_addr.to_string(),
    );
    let (p_peer, d_peer) = (
        free_loopback_port_pair().to_string(),
        free_loopback_port_pair().to_string(),
    );
    let mut prefill_proc = spawn_serve(
        &tmp.path().join("cuda-prefill-home"),
        &[
            &zt_str,
            "--engine",
            "cuda",
            "--device",
            "cuda:0",
            "--budget-device",
            &budget_device,
            "--budget-host",
            "268435456",
            "--no-measure",
            "--role",
            "prefill",
            "--controller",
            &ctrl_s,
            "--gateway",
            &gw_s,
            "--offload-listen",
            &p_peer,
            "--offload-pool",
            &pool_s,
        ],
        "Cluster runtime ready",
        &format!("{backend} prefill runtime"),
        Duration::from_secs(120),
    );
    let mut decode_proc = spawn_serve(
        &tmp.path().join("cuda-decode-home"),
        &[
            &zt_str,
            "--engine",
            "cuda",
            "--device",
            "cuda:0",
            "--budget-device",
            &budget_device,
            "--budget-host",
            "268435456",
            "--no-measure",
            "--role",
            "decode",
            "--controller",
            &ctrl_s,
            "--gateway",
            &gw_s,
            "--offload-listen",
            &d_peer,
            "--offload-pool",
            &pool_s,
            "--offload-min-tokens",
            "16",
        ],
        "Cluster runtime ready",
        &format!("{backend} decode runtime"),
        Duration::from_secs(120),
    );
    std::thread::sleep(Duration::from_secs(2));

    let pd_out = query_chat_concurrent(gw_http_addr, &PD_PROMPTS, 64).unwrap_or_else(|e| {
        let _ = stop_infra.send(());
        panic!(
            "1-GPU {backend} P/D failed: {e}\n--- prefill ---\n{}\n--- decode ---\n{}",
            prefill_proc.logs_raw(),
            decode_proc.logs_raw()
        );
    });
    for (i, (toks, txt)) in pd_out.iter().enumerate() {
        eprintln!("pd_{backend} prompt[{i}]: pd_toks={toks} text={txt:?}");
        assert!(*toks >= 8 && !txt.trim().is_empty());
    }
    assert_zero_runtime_proxy_logs(
        &prefill_proc.logs_stripped(),
        &decode_proc.logs_stripped(),
        None,
    );
    decode_proc.kill_now();
    prefill_proc.kill_now();
    let _ = stop_infra.send(());
}
