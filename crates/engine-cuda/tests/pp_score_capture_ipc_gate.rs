//! Hardware Gate (Item 4): Cross-PP `ScoreCapture` (`attn.scores` and
//! `attn.scores.pages`) forwarding over `CudaIpc` inside CUDA Graphs.
//!
//! Spawns two OS processes sharing `cuda:0` forming a 2-stage pipeline (`PP=2`,
//! Stage 0 owning layers `0..2`, Stage 1 owning layers `2..4` + `ScorePages`):
//! 1. Computes 1-rank CUDA oracle `attn.scores`, `attn.scores.pages`, and
//!    `logits` on the 4-layer micro attention model.
//! 2. Runs 2-process `PP=2` with CUDA Graphs enabled (`Graphs::On`) over
//!    `GpuComm` (`CudaIpc`), where Stage 0 accumulates layers `0..2` into its
//!    staging slab and sends partial score rows via `Collective::Send`, and
//!    Stage 1 receives them via `Collective::Recv`, scatters into the guest
//!    reader's `score_rows`, accumulates layers `2..4` (`zero=false`), and runs
//!    `Attn::ScorePages`.
//! 3. Asserts `attn.scores`, `attn.scores.pages`, and `logits` match the 1-rank
//!    oracle (`rel_rmse < 1e-2`, total mass == 4.0 layers), and verifies
//!    `unrecorded == 0, eager == 0, host_syncs == 0` on BOTH stages.

#![cfg(all(feature = "cuda", unix))]

use std::net::{Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use checkpoint::contract::ModelContract;
use comm::{
    CommAuth, CommChannelConfig, CommConfig, CommGroupKind, CommTransportKind, GpuComm,
    GpuTransport as _, HandshakePolicy, HostCoordinator, PeerEndpoint,
};
use engine::ProgramRegistration;
use engine::chunk::SlotRole;
use engine::live::Tally;
use engine::program::RingSlots;
use engine_cuda::serve::Attached;
use engine_cuda::{Boot, Graphs, Lane, Seated, Shell};
use eta_compiler::codegen::program::{Backend, emit_program};
use eta_compiler::plan::compile_bound;
use eta_exec::Extents;
use eta_ir::container::{ChanDType, ChannelDecl, HostRole, StageProgram, TraceContainer};
use eta_ir::op::Op;
use eta_ir::registry::{Axis, EngineCaps, GeometryClass, OutputDecl, PortMask, Stage};
use eta_ir::types::{Dtype as EtaDtype, Shape};
use poem::{
    Dtype, ForwardHybrid, Input, Platform, Request, StateRows, Trace, Weight, ops, trace_hybrid,
};
use poem_compiler::Budget;
use poem_compiler::project::{MeshPlan, StageCut, project_all_stages};
use poem_ir::{CommId, ParamSource};

const VOCAB: u32 = 64;
const WIDTH: u64 = 128;
const HEAD_DIM: u32 = 64;
const Q_HEADS: u32 = 4;
const KV_HEADS: u32 = 2;
const LAYERS: usize = 4;
const LANES: u32 = 8;
const ROWS: u32 = 32;
const CONTEXT: u32 = 64;
const PAGE: u32 = 16;
const POOL_BYTES: u64 = 64 << 20;
const CAPTURING: u32 = 2;
const PP_EDGE_COMM: CommId = CommId(100);

struct ScoreMicro;

fn kv(layer: usize) -> String {
    format!("layers.{layer}.kv")
}

impl ForwardHybrid for ScoreMicro {
    fn states(&self) -> StateRows {
        let mut spec = StateRows::new();
        let plane = u64::from(KV_HEADS) * u64::from(HEAD_DIM);
        for layer in 0..LAYERS {
            spec.kv(kv(layer), Dtype::Bf16, [plane, plane], HEAD_DIM);
        }
        spec
    }

    fn forward(&self, inputs: Input) {
        let w = |name: &str, out: u64, inner: u64| Weight::sym(name, [out, inner], Dtype::Bf16);
        let q_plane = u64::from(Q_HEADS) * u64::from(HEAD_DIM);
        let kv_plane = u64::from(KV_HEADS) * u64::from(HEAD_DIM);
        let table = w("embed", u64::from(VOCAB), WIDTH);
        let mut x = ops::gather::embed(&inputs.tokens(), &table, VOCAB);
        for layer in 0..LAYERS {
            let at = |name: &str| format!("layers.{layer}.{name}");
            let q = ops::linear::matmul(&x, &w(&at("q"), q_plane, WIDTH));
            let k = ops::linear::matmul(&x, &w(&at("k"), kv_plane, WIDTH));
            let v = ops::linear::matmul(&x, &w(&at("v"), kv_plane, WIDTH));
            let row = kv(layer);
            let pages = inputs.kv(&row);
            ops::attn::kv_append(
                &k,
                Some(&v),
                pages,
                &inputs.write_page(&row),
                &inputs.write_offset(&row),
            );
            let a = ops::attn::attend(
                &q,
                &inputs,
                &row,
                Q_HEADS,
                KV_HEADS,
                HEAD_DIM,
                0.125,
                None,
                None,
                None,
                false,
                None,
                None,
                false,
                true,
            );
            x = ops::linear::matmul(&a, &w(&at("o"), WIDTH, q_plane));
        }
        let logits = ops::linear::lm_head(&x, &table);
        poem::output("logits", &logits, None);
    }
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

fn fnv(name: &str) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in name.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn write_micro_checkpoint(path: &Path, trace: &Trace) {
    let mut writer = ztensor::Writer::create(path).expect("create score-micro .zt");
    let mut params: Vec<_> = trace
        .params
        .iter()
        .filter(|p| p.source == ParamSource::Checkpoint)
        .collect();
    params.sort_by(|a, b| a.name.cmp(&b.name));
    for param in params {
        let count: usize = param.shape.iter().product::<u64>() as usize;
        let mut seed = fnv(&param.name);
        let bytes: Vec<u8> = (0..count)
            .flat_map(|_| {
                seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let unit = ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5;
                let bits = ((0.12 * unit).to_bits() >> 16) as u16;
                bits.to_le_bytes()
            })
            .collect();
        writer
            .add(
                param.name.as_str(),
                param.shape.clone(),
                ztensor::Leaf::BF16,
                &bytes,
            )
            .expect("write plane");
    }
    writer.finish().expect("finish score-micro .zt");
}

fn load_shell(trace: Trace, ckpt: &Path, gpu_comm: Option<Arc<GpuComm>>) -> Shell {
    let source = ztensor::Source::open(ckpt).expect("open ckpt");
    let contract: ModelContract =
        poem::import::own_contract(&source, &trace.params, 1, Platform::Cuda)
            .expect("own_contract");
    drop(source);

    engine_cuda::device::ctx::bind_thread(0).expect("bind cuda:0");
    let mut staged = Shell::stage(Boot {
        trace,
        contract: &contract,
        checkpoint: ckpt,
        budget: Budget::new(LANES, ROWS),
        patches: None,
        voxels: None,
        page_size: PAGE,
        context: CONTEXT,
        slots: LANES,
        kv_budget: Some(engine_cuda::store::KvSize::Bytes(POOL_BYTES)),
        allowance: engine::Allowance {
            budget: Some(2u64 << 30),
        },
        context_declared: false,
        ordinal: 0,
        knobs: engine_cuda::Knobs {
            measuring: engine::rates::Measuring::Skip,
            every_rung: Some(engine_cuda::EveryRung::To(ROWS)),
            pin: Some((Graphs::On, None)),
            ..engine_cuda::Knobs::default()
        },
        cache_dir: None,
        runahead: engine::runahead::Runahead::F1,
        residency: engine_cuda::experts::Plan::default(),
        world: engine_cuda::World::default(),
        expert: engine_cuda::World::default(),
        comm: core::ptr::null_mut(),
        steps: engine::StepRules::runtime(),
    })
    .expect("stage shell");
    if let Some(gc) = gpu_comm {
        staged.shell.set_gpu_comm(Some(gc));
    }
    let mut shell = staged.finish().expect("finish arming shell");
    shell
        .weight_residency(&engine::chunk::WeightResidency::default())
        .expect("settle starting weight residency");
    for slot in 0..LANES {
        shell.open(slot).expect("open slot");
    }
    shell
}

fn score_reader_container() -> TraceContainer {
    TraceContainer {
        names: vec!["attn.scores".to_string()],
        channels: vec![ChannelDecl {
            shape: Shape::vector(1),
            dtype: ChanDType::Concrete(EtaDtype::F32),
            capacity: 2,
            host_role: HostRole::None,
            seeded: false,
        }],
        ports: Vec::new(),
        stages: vec![StageProgram {
            stage: Stage::Epilogue,
            ops: vec![
                Op::Output {
                    index: 0,
                    lane: 0,
                    shape: Shape::matrix(1, CONTEXT),
                    dtype: EtaDtype::F32,
                },
                Op::ReduceSum(0),
                Op::ChanPut { chan: 0, value: 1 },
            ],
        }],
        externs: Vec::new(),
        inputs: Vec::new(),
    }
}

fn bind_score_reader(shell: &mut Shell, rows: u32) -> engine::InstanceId {
    let decl = OutputDecl {
        name: "attn.scores".into(),
        axis: Axis::Lane,
        width: CONTEXT,
        dtype: eta_ir::Dtype::F32,
        layers: 0,
        readout: false,
    };
    let bound = eta_ir::validate::bind(
        score_reader_container(),
        vec![vec![decl]],
        EngineCaps {
            lora: true,
            attn_page_mask: true,
        },
    )
    .expect("bind reader");
    let stages = compile_bound(&bound);
    let launch = eta_compiler::codegen::launch::build(&bound, &stages);
    let backend = Backend::parse(engine_cuda::api::CODEGEN).expect("codegen backend");
    let program = shell
        .register_program(&ProgramRegistration {
            program_hash: 0x5c07_e001,
            emitted_kernels: emit_program(backend, &stages, &bound),
            emitter_version: backend.emitter_version(),
            region_analysis: eta_compiler::codegen::cuda::region_analysis::analyze_program(&stages),
            launch,
            ..Default::default()
        })
        .expect("register score reader");
    let facts = shell.chunk_facts().expect("chunk facts");
    let segments = facts.segments.committed.max(1);
    shell
        .commit_segments(segments)
        .expect("commit first segment");
    let committed = (segments * facts.segment_chunks).min(facts.state_chunks() + 1);
    let inst_shape = facts
        .shapes
        .iter()
        .find(|s| s.role == SlotRole::Instance)
        .expect("instance shape");
    let chan_shape = facts
        .shapes
        .iter()
        .find(|s| s.role == SlotRole::Channel)
        .expect("channel shape");
    let pfacts = shell.program_facts(program).expect("program facts");
    let mut inst_next = (committed / 2 + 1) * inst_shape.slots_per_chunk;
    let inst_slots: Vec<u32> = (inst_next..inst_next + pfacts.instance.slots).collect();
    inst_next += pfacts.instance.slots;
    let mut chan_next = (committed / 2) * chan_shape.slots_per_chunk;
    let rings: Vec<RingSlots> = pfacts
        .rings
        .iter()
        .map(|r| {
            let first = chan_next;
            chan_next += r.footprint.slots;
            RingSlots {
                channel: r.channel,
                slots: (first..chan_next).collect(),
            }
        })
        .collect();
    let extents = Extents {
        row_count: rows,
        token_count: rows,
        sampled_rows: 1,
        query_len: rows,
        ..Extents::default()
    };
    let gstate = shell.guest_state(program, extents).expect("guest state");
    let mut chunk = committed / 2 + 2;
    let mut take_state = |bytes: u64| -> engine::ScratchPlace {
        if bytes == 0 {
            return engine::ScratchPlace::None;
        }
        let slots = u32::try_from(bytes.div_ceil(inst_shape.slot_bytes)).expect("slots");
        if slots * 2 <= inst_shape.slots_per_chunk {
            let first = inst_next;
            inst_next += slots;
            return engine::ScratchPlace::Run { first, slots };
        }
        let run = gstate.chunks_a_piece();
        let piece = u64::from(run) * facts.chunk_bytes;
        let pieces = (0..bytes.div_ceil(piece))
            .map(|_| {
                let first = chunk;
                chunk += run;
                first
            })
            .collect();
        engine::ScratchPlace::Chunks { run, pieces }
    };
    let scratch = take_state(gstate.instance_bytes());
    let pair = take_state(gstate.per_pair);
    shell
        .bind_program(
            program,
            &[],
            extents,
            GeometryClass::Host,
            PortMask::default(),
            &[None],
            &[engine::ChannelId(1)],
            engine_cuda::program::Slots {
                instance: inst_slots,
                rings,
                scratch,
                pair,
                pair_generation: 0,
            },
        )
        .expect("bind_program")
}

fn read_floats(at: u64, count: u32) -> Vec<f32> {
    let mut bytes = vec![0u8; count as usize * 4];
    engine_cuda::device::Buffer::over(at, bytes.len())
        .read(0, &mut bytes)
        .expect("read floats");
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| f32::from_le_bytes(*w))
        .collect()
}

fn prompt_tokens() -> Vec<u32> {
    (0..10u32).map(|i| (11 + i * 37) % VOCAB).collect()
}

fn pp_mesh() -> MeshPlan {
    MeshPlan {
        pp: 2,
        tp: 1,
        ep: 1,
        extra_experts: 0,
        stage_cuts: StageCut::Explicit(vec![(0, 2), (2, 4)]),
    }
}

fn open_pp_gpu_comm(stage: u32, addr: &str) -> Arc<GpuComm> {
    let mut cfg = CommConfig::default();
    cfg.channels.push(CommChannelConfig {
        id: PP_EDGE_COMM,
        kind: CommGroupKind::PpEdge {
            src_stage: 0,
            dst_stage: 1,
        },
        transport: CommTransportKind::CudaIpc,
        world_size: 2,
        local_rank: stage,
        peers: vec![PeerEndpoint {
            rank: 1 - stage,
            node_id: "coord".into(),
            address: addr.to_string(),
            device_ordinal: None,
        }],
        auth: CommAuth::None,
    });
    Arc::new(GpuComm::open(&cfg, None, 0).expect("open PP CudaIpc comm"))
}

fn tally_summary(shell: &Shell) -> (u64, u64, u64, u64, u64) {
    let live = shell.live();
    (
        live.tallied(Tally::Unrecorded),
        live.tallied(Tally::Eager),
        live.tallied(Tally::Compiled),
        live.tallied(Tally::BuiltInFire),
        live.tallied(Tally::HostSync),
    )
}

#[test]
fn pp_score_capture_stage1_child() {
    if std::env::var_os("PIE_PP_SCORE_CHILD").is_none() {
        return;
    }
    let ckpt = PathBuf::from(std::env::var("PIE_PP_SCORE_CKPT").expect("ckpt"));
    let coord_addr = std::env::var("PIE_PP_SCORE_ADDR").expect("addr");
    let out_path = PathBuf::from(std::env::var("PIE_PP_SCORE_OUT").expect("out"));

    let whole = trace_hybrid("score-micro-pp", &ScoreMicro, Platform::Cuda);
    let projections = project_all_stages(&whole, &pp_mesh()).expect("project PP=2");
    let stage1 = projections[1].trace.clone();

    let gc = open_pp_gpu_comm(1, &coord_addr);
    let mut shell = load_shell(stage1, &ckpt, Some(Arc::clone(&gc)));

    let prompt = prompt_tokens();
    let decode_tok = [42u32];
    let word = |tokens: &[u32], captures: bool| {
        whole
            .facts
            .word(&Request::new(tokens.len() as u32, false).capturing_scores(captures))
    };

    let instance = bind_score_reader(&mut shell, prompt.len() as u32);
    let prefill_lane = [Seated::of(Lane {
        slot: CAPTURING,
        word: word(&prompt, true),
        tokens: &prompt,
    })];
    let attached = [Attached {
        lane: 0,
        lanes: 1,
        instance,
        adapter_only: false,
    }];

    gc.reset_host_sync_count();
    let logits_prefill = shell
        .fire_media(&prefill_lane, &attached, &[])
        .expect("stage 1 PP score capture prefill fire");
    let at = shell.score_rows(instance).expect("stage 1 score_rows");
    let pages = CONTEXT.div_ceil(PAGE);
    let keys_prefill = read_floats(at, CONTEXT);
    let page_rows_prefill = read_floats(at + u64::from(CONTEXT) * 4, pages);

    let decode_lane = [Seated::of(Lane {
        slot: CAPTURING,
        word: word(&decode_tok, true),
        tokens: &decode_tok,
    })];
    let logits_decode = shell
        .fire_media(&decode_lane, &attached, &[])
        .expect("stage 1 PP score capture decode fire");
    let keys_decode = read_floats(at, CONTEXT);
    let page_rows_decode = read_floats(at + u64::from(CONTEXT) * 4, pages);

    let (unrec, eager, compiled, built, host_syncs) = tally_summary(&shell);
    let gc_syncs = gc.host_sync_count();
    eprintln!(
        "pp_score_capture stage=1: unrecorded={unrec} eager={eager} compiled={compiled} \
         built_in_fire={built} host_syncs={host_syncs} gc_syncs={gc_syncs}"
    );
    assert_eq!(unrec, 0, "stage 1 unrecorded fires");
    assert_eq!(eager, 0, "stage 1 eager fires");
    assert_eq!(compiled, 0, "stage 1 compiled in fire");
    assert_eq!(built, 0, "stage 1 built in fire");
    assert_eq!(host_syncs, 0, "stage 1 host syncs");
    assert_eq!(gc_syncs, 0, "stage 1 GpuComm host syncs");

    let mut out_bytes = Vec::new();
    for slice in [
        &keys_prefill[..],
        &page_rows_prefill[..],
        &logits_prefill[0][..],
        &keys_decode[..],
        &page_rows_decode[..],
        &logits_decode[0][..],
    ] {
        out_bytes.extend_from_slice(&(slice.len() as u32).to_le_bytes());
        for &v in slice {
            out_bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    std::fs::write(&out_path, &out_bytes).expect("write out");
}

#[test]
fn single_gpu_pp2_cuda_ipc_score_capture_graph_gate() {
    if !engine_cuda::device::present() {
        eprintln!("skipping: no CUDA device");
        return;
    }

    let tmp = tempfile::tempdir().expect("tempdir");
    let ckpt = tmp.path().join("score-micro.zt");
    let out_path = tmp.path().join("stage1_out.json");
    let whole = trace_hybrid("score-micro-pp", &ScoreMicro, Platform::Cuda);
    write_micro_checkpoint(&ckpt, &whole);

    let prompt = prompt_tokens();
    let decode_tok = [42u32];
    let word = |tokens: &[u32], captures: bool| {
        whole
            .facts
            .word(&Request::new(tokens.len() as u32, false).capturing_scores(captures))
    };

    // 1. Single-rank CUDA oracle (all 4 layers on one rank, prefill + decode).
    let (want_keys_p, want_pages_p, want_logits_p, want_keys_d, want_pages_d, want_logits_d) = {
        let mut one = load_shell(whole.clone(), &ckpt, None);
        let instance = bind_score_reader(&mut one, prompt.len() as u32);
        let attached = [Attached {
            lane: 0,
            lanes: 1,
            instance,
            adapter_only: false,
        }];
        let prefill_lane = [Seated::of(Lane {
            slot: CAPTURING,
            word: word(&prompt, true),
            tokens: &prompt,
        })];
        let logits_p = one
            .fire_media(&prefill_lane, &attached, &[])
            .expect("oracle prefill fire");
        let at = one.score_rows(instance).expect("oracle score_rows");
        let pages = CONTEXT.div_ceil(PAGE);
        let keys_p = read_floats(at, CONTEXT);
        let pages_p = read_floats(at + u64::from(CONTEXT) * 4, pages);

        let decode_lane = [Seated::of(Lane {
            slot: CAPTURING,
            word: word(&decode_tok, true),
            tokens: &decode_tok,
        })];
        let logits_d = one
            .fire_media(&decode_lane, &attached, &[])
            .expect("oracle decode fire");
        let keys_d = read_floats(at, CONTEXT);
        let pages_d = read_floats(at + u64::from(CONTEXT) * 4, pages);
        (
            keys_p,
            pages_p,
            logits_p[0].clone(),
            keys_d,
            pages_d,
            logits_d[0].clone(),
        )
    };

    // 2. Bind PP edge coordinator and spawn Stage 1 OS process sharing `cuda:0`.
    let coord = HostCoordinator::bind_tcp(
        SocketAddr::from((Ipv4Addr::LOCALHOST, 0)),
        HandshakePolicy::open_loopback(PP_EDGE_COMM, 2),
        None,
    )
    .expect("bind PP coordinator");
    let coord_addr = comm::format_transport_addr(coord.addr());

    let exe = std::env::current_exe().expect("current_exe");
    let mut child = Command::new(exe)
        .args(["--exact", "pp_score_capture_stage1_child", "--nocapture"])
        .env("PIE_PP_SCORE_CHILD", "1")
        .env("PIE_PP_SCORE_CKPT", &ckpt)
        .env("PIE_PP_SCORE_ADDR", &coord_addr)
        .env("PIE_PP_SCORE_OUT", &out_path)
        .spawn()
        .expect("spawn PP stage 1 child");

    // 3. Run Stage 0 (layers 0..2, no local guest reader attached!) in this process.
    let projections = project_all_stages(&whole, &pp_mesh()).expect("project PP=2");
    let stage0 = projections[0].trace.clone();
    let gc = open_pp_gpu_comm(0, &coord_addr);
    let mut shell0 = load_shell(stage0, &ckpt, Some(Arc::clone(&gc)));
    assert!(
        shell0.capture_is_intermediate(),
        "stage 0 must recognize intermediate cross-PP score capture"
    );

    let prefill_lane0 = [Seated::of(Lane {
        slot: CAPTURING,
        word: word(&prompt, true),
        tokens: &prompt,
    })];
    let decode_lane0 = [Seated::of(Lane {
        slot: CAPTURING,
        word: word(&decode_tok, true),
        tokens: &decode_tok,
    })];

    gc.reset_host_sync_count();
    let _ = shell0
        .fire_media(&prefill_lane0, &[], &[])
        .expect("stage 0 PP score capture prefill fire");
    let _ = shell0
        .fire_media(&decode_lane0, &[], &[])
        .expect("stage 0 PP score capture decode fire");
    let (unrec, eager, compiled, built, host_syncs) = tally_summary(&shell0);
    let gc_syncs = gc.host_sync_count();
    eprintln!(
        "pp_score_capture stage=0: unrecorded={unrec} eager={eager} compiled={compiled} \
         built_in_fire={built} host_syncs={host_syncs} gc_syncs={gc_syncs}"
    );
    assert_eq!(unrec, 0, "stage 0 unrecorded fires");
    assert_eq!(eager, 0, "stage 0 eager fires");
    assert_eq!(compiled, 0, "stage 0 compiled in fire");
    assert_eq!(built, 0, "stage 0 built in fire");
    assert_eq!(host_syncs, 0, "stage 0 host syncs");
    assert_eq!(gc_syncs, 0, "stage 0 GpuComm host syncs");

    let status = child.wait().expect("wait stage 1 child");
    assert!(status.success(), "stage 1 child failed: {status}");

    // 4. Compare Stage 1's cross-PP accumulated scores + pages + logits against 1-rank oracle.
    let raw = std::fs::read(&out_path).expect("read stage 1 output");
    let mut off = 0usize;
    let mut read_vec = || -> Vec<f32> {
        let len = u32::from_le_bytes(raw[off..off + 4].try_into().expect("len")) as usize;
        off += 4;
        let out: Vec<f32> = (0..len)
            .map(|i| {
                let b = &raw[off + i * 4..off + (i + 1) * 4];
                f32::from_le_bytes([b[0], b[1], b[2], b[3]])
            })
            .collect();
        off += len * 4;
        out
    };
    let got_keys_p = read_vec();
    let got_pages_p = read_vec();
    let got_logits_p = read_vec();
    let got_keys_d = read_vec();
    let got_pages_d = read_vec();
    let got_logits_d = read_vec();

    for (phase, wk, wp, wl, gk, gp, gl) in [
        (
            "prefill",
            &want_keys_p,
            &want_pages_p,
            &want_logits_p,
            &got_keys_p,
            &got_pages_p,
            &got_logits_p,
        ),
        (
            "decode",
            &want_keys_d,
            &want_pages_d,
            &want_logits_d,
            &got_keys_d,
            &got_pages_d,
            &got_logits_d,
        ),
    ] {
        let mass: f32 = gk.iter().sum();
        let keys_rmse = rel_rmse(wk, gk);
        let pages_rmse = rel_rmse(wp, gp);
        let logits_rmse = rel_rmse(wl, gl);
        eprintln!(
            "2-proc 1-GPU PP=2 CudaIpc ScoreCapture [{phase}] (4 layers = 2+2, Graphs::On): \
             mass={mass:.4} (want {LAYERS}.0), keys_rel_rmse={keys_rmse:.6}, \
             pages_rel_rmse={pages_rmse:.6}, logits_rel_rmse={logits_rmse:.6}"
        );
        assert!(
            (mass - LAYERS as f32).abs() < 2.0e-2,
            "[{phase}] cross-PP score mass {mass} did not sum all {LAYERS} layers"
        );
        assert!(
            keys_rmse < 1.0e-2,
            "[{phase}] cross-PP attn.scores diverged from 1-rank oracle: rel_rmse={keys_rmse:.6}"
        );
        assert!(
            pages_rmse < 1.0e-2,
            "[{phase}] cross-PP attn.scores.pages diverged from 1-rank oracle: rel_rmse={pages_rmse:.6}"
        );
        assert!(
            logits_rmse < 1.0e-2,
            "[{phase}] cross-PP logits diverged from 1-rank oracle: rel_rmse={logits_rmse:.6}"
        );
    }
}
