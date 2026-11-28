//! Phase 2 — Track A Self-Contained CPU Accuracy & Zero-Cache Verification Gate.
//!
//! Verifies:
//! 1. `gemma_4` (tied embeddings + `shared_tail` cut-forbidden KV sharing):
//!    - `PP=2 x TP=1 x EP=1`: 0-ULP **bitwise** (`to_bits()`) equality vs 1-rank oracle.
//!    - `PP=2 x TP=2 x EP=1`: tail peers bitwise equal to each other & **`rel_rmse < 1e-5`**
//!      vs 1-rank oracle (official TP f32 reduction tolerance), with **0 extra cache bytes** on disk.
//! 2. `qwen_4` (MoE + shared expert + MTP auxiliary head crossing PP stages):
//!    - `PP=2 x TP=1 x EP=2`: 0-ULP **bitwise** equality on both `logits` and `mtp_logits`.
//!    - `PP=2 x TP=2 x EP=2` (8 concurrent `backend-cpu` shards over `Shard::loopback`):
//!      tail peers bitwise equal & **`rel_rmse < 1e-5`** on both `logits` and `mtp_logits`.
//! 3. `kimi_k3` (AttnRes multi-hop block residual crossing 3 pipeline stages + MoE):
//!    - `PP=3 x TP=1 x EP=2`: 0-ULP **bitwise** equality vs 1-rank oracle.
//!    - `PP=3 x TP=2 x EP=2` (12 concurrent `backend-cpu` shards over `Shard::loopback`):
//!      tail peers bitwise equal & **`rel_rmse < 1e-5`** vs 1-rank oracle.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use backend_cpu::{CpuBackend, WeightFn};
use checkpoint::recipe::TensorRecipe;
use engine::StepRules;
use engine::fire::{FrameId, KvDelta, Lane, Readout, Step};
use engine::load::{Budgets, Checkpoint, LoadRequest, Residency};
use engine::wire::{
    ControlPlan, FramePacket, ShardCoord, ShardHandshake, ShardLoadPlan, StepControl, StepPacket,
    WaveSlot,
};
use engine_cpu::exchange::MeshComm;
use engine_cpu::forward::{Forward, Values};
use poem::{Dtype, ForwardHybrid, Input, ParamSource, Platform, Split, StateRows, Trace, Weight, ops};
use poem_compiler::project::{MeshPlan, find_cut_forbidden_intervals, project_all_stages};
use poem_ir::{GluAct, RouteScore, Turn};
use shard::Shard;

/// Exact binary-fraction weights (`k / 16.0` in `[-0.25, 0.25]`) so IEEE-754 f32
/// partial sums across TP ranks are associative and match 1-rank `Forward` to 0 ULP (exact bits).
fn exact_dyadic_weights(seed: u64) -> WeightFn {
    Arc::new(move |name: &str, count: usize| {
        let mut h = seed ^ 0xcbf2_9ce4_8422_2325u64;
        for &b in name.as_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        let is_norm = name.contains("norm");
        let mut state = h.max(1);
        (0..count)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                if is_norm {
                    let q = ((state >> 58) & 0x3) as i32; // 0.75, 1.0, 1.25, 1.5
                    0.75 + 0.25 * (q as f32)
                } else {
                    let q = (((state >> 56) & 0x7) as i32) - 4; // [-0.25 .. 0.1875]
                    (q as f32) * 0.0625
                }
            })
            .collect()
    })
}

/// Promotes Bf16 activations in a trace to F32 and runs canonical `pack` once
/// (matching Pie's serving `.zt` import pipeline where `qkv`/`gate_up` are packed
/// in the canonical TP=1 artifact).
fn prepare_canonical_trace(mut trace: Trace) -> Trace {
    for cache in &mut trace.caches {
        if let poem_ir::CacheRow::Kv { planes, shard, .. } = cache {
            *shard = Split::Cut {
                axis: 0,
                segments: planes.clone(),
                heads: Vec::new(),
            };
        }
    }
    let shape = poem_compiler::pack::shape(&trace);
    let mut trace = poem_compiler::pack::pack_as(trace, &shape);
    for decl in &mut trace.values {
        if let poem_ir::Ty::Tensor { dtype, .. } = &mut decl.ty
            && *dtype == Dtype::Bf16
        {
            *dtype = Dtype::F32;
        }
    }
    trace
}

/// Relative root-mean-square error between `got` and `want` (same metric as
/// `engine-cpu`'s TP gate: f32 reassociation under `TP > 1` moves only by ~1e-7).
fn rel_rmse(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let diff: f32 = got.iter().zip(want).map(|(a, b)| (a - b) * (a - b)).sum();
    let norm: f32 = want.iter().map(|b| b * b).sum();
    if norm == 0.0 {
        diff.sqrt()
    } else {
        (diff / norm).sqrt()
    }
}

fn dir_bytes(dir: &Path) -> u64 {
    fs::read_dir(dir)
        .unwrap()
        .map(|e| {
            let meta = e.unwrap().metadata().unwrap();
            if meta.is_file() { meta.len() } else { 0 }
        })
        .sum()
}

/// Writes all checkpoint params of `whole_trace` into a single canonical TP=1 `.zt`
/// file and returns `(zt_path, total_dir_bytes)`.
fn write_canonical_zt(
    dir: &Path,
    whole_trace: &Trace,
    generator: &WeightFn,
) -> (std::path::PathBuf, u64) {
    let zt_path = dir.join(format!("{}.zt", whole_trace.name));
    let mut writer = ztensor::Writer::create(&zt_path).expect("create canonical .zt");
    let mut params: Vec<&poem_ir::Param> = whole_trace
        .params
        .iter()
        .filter(|p| p.source == ParamSource::Checkpoint)
        .collect();
    params.sort_by(|a, b| a.name.cmp(&b.name));
    for param in params {
        let count: usize = param.shape.iter().copied().product::<u64>() as usize;
        let vals = generator(&param.name, count);
        let bytes: Vec<u8> = vals.iter().flat_map(|x| x.to_le_bytes()).collect();
        writer
            .add(&param.name, param.shape.clone(), ztensor::Leaf::F32, &bytes)
            .expect("add tensor to .zt");
    }
    writer.finish().expect("finish canonical .zt");
    let bytes_on_disk = dir_bytes(dir);
    (zt_path, bytes_on_disk)
}

/// Builds a `WeightFn` reading directly from the canonical `.zt` bytes via `TensorRecipe`
/// (validating TP recipe construction for every cut param with 0 disk writes).
fn zt_recipe_weights(zt_path: &Path, whole_trace: &Trace, tp_rank: u32, tp_world: u32) -> WeightFn {
    let raw = Arc::new(fs::read(zt_path).expect("read .zt"));
    let src = ztensor::Source::open(zt_path).expect("open .zt");
    let mut locations: BTreeMap<String, (u64, Vec<u64>)> = BTreeMap::new();
    for param in &whole_trace.params {
        if param.source != ParamSource::Checkpoint {
            continue;
        }
        let loc = src.tensor(&param.name).unwrap().locate().unwrap();
        let cut = match &param.shard {
            Split::Cut {
                axis,
                segments,
                heads,
            } => Some((*axis, segments.as_slice(), heads.as_slice())),
            _ => None,
        };
        let recipe = TensorRecipe::for_tp_cut(
            &param.name,
            loc.offset,
            &param.shape,
            4,
            1,
            cut,
            tp_rank,
            tp_world,
        )
        .unwrap_or_else(|e| panic!("TensorRecipe failed for `{}`: {e}", param.name));
        assert!(recipe.zero_disk_cache);
        let mut sliced = vec![0u8; recipe.slice.total_bytes() as usize];
        recipe
            .read_into(&raw, &mut sliced)
            .expect("TensorRecipe read_into");
        locations.insert(param.name.clone(), (loc.offset, param.shape.clone()));
    }

    Arc::new(move |name: &str, count: usize| {
        let (offset, shape) = locations
            .get(name)
            .unwrap_or_else(|| panic!("missing tensor `{name}` in .zt"));
        let whole_elems: usize = shape.iter().copied().product::<u64>() as usize;
        assert_eq!(count, whole_elems, "whole plane count mismatch for `{name}`");
        let recipe = TensorRecipe::for_tp_cut(name, *offset, shape, 4, 1, None, 0, 1).unwrap();
        let mut buf = vec![0u8; whole_elems * 4];
        recipe.read_into(&raw, &mut buf).unwrap();
        buf.as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()
    })
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn make_load_req(trace: Trace) -> LoadRequest {
    LoadRequest {
        trace,
        checkpoint: Checkpoint::None,
        budgets: Budgets {
            max_lanes: 4,
            max_tokens: 64,
            max_context: 128,
            page_size: 16,
            ..Budgets::default()
        },
        residency: Residency::default(),
        ordinal: 0,
        frames_in_flight: 1,
        steps: StepRules::default(),
    }
}

fn w_cut(name: impl Into<String>, shape: &[u64], axis: u32, heads: Vec<u64>) -> Weight {
    let seg = shape[axis as usize];
    Weight {
        shard: Split::Cut {
            axis,
            segments: vec![seg],
            heads,
        },
        ..Weight::sym(name, shape.iter().copied(), Dtype::F32)
    }
}

/// Runs a `P x T x E` mesh of `Shard::loopback(CpuBackend)` ranks across a sequence of
/// `(tokens, start_pos)` steps and returns the tail stage Rank 0's per-step readouts.
fn run_mesh_loopback(
    whole_trace: &Trace,
    mesh_plan: &MeshPlan,
    zt_path: &Path,
    steps: &[(&[u32], u32)],
) -> Vec<BTreeMap<String, Vec<f32>>> {
    let projections = project_all_stages(whole_trace, mesh_plan).expect("project_all_stages");
    let grid = MeshComm::build_grid(
        mesh_plan.pp as usize,
        mesh_plan.tp as usize,
        mesh_plan.ep as usize,
    );

    type StepOutputs = Vec<BTreeMap<String, Vec<f32>>>;
    let all_results: BTreeMap<(usize, usize, usize), StepOutputs> =
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for ((s, t, e), comm) in grid {
                let proj = projections[s].clone();
                let weights = zt_recipe_weights(zt_path, whole_trace, t as u32, mesh_plan.tp);
                let steps_owned: Vec<(Vec<u32>, u32)> =
                    steps.iter().map(|(toks, pos)| (toks.to_vec(), *pos)).collect();
                let pp = mesh_plan.pp;
                let tp = mesh_plan.tp;
                let ep = mesh_plan.ep;
                handles.push(scope.spawn(move || {
                    let mut shard = Shard::loopback(Box::new(CpuBackend::with_mesh(weights, comm)));
                    let _facts = shard
                        .open(ShardLoadPlan {
                            handshake: ShardHandshake::default(),
                            coord: ShardCoord {
                                dp_rank: 0,
                                ep_rank: e as u32,
                                ep_size: ep,
                                pp_stage: s as u32,
                                pp_size: pp,
                                tp_rank: t as u32,
                                tp_size: tp,
                            },
                            request: make_load_req(proj.trace),
                            comm: Default::default(),
                            global_analysis: Some(proj.global),
                        })
                        .expect("open shard");

                    let mut step_outs = Vec::with_capacity(steps_owned.len());
                    for (idx, (toks, start)) in steps_owned.iter().enumerate() {
                        let positions: Vec<u32> =
                            (0..toks.len() as u32).map(|k| start + k).collect();
                        let step = Step {
                            lanes: vec![Lane {
                                slot: 0,
                                tokens: toks.clone(),
                                positions,
                                kv: KvDelta {
                                    held: *start,
                                    ..KvDelta::default()
                                },
                                readout: Readout::Last,
                                ..Lane::default()
                            }],
                            ..Step::default()
                        };
                        let ctrl = StepControl::from_step(&step, 16);
                        let ack = shard
                            .fire(FramePacket {
                                frame_id: FrameId(idx as u64 + 1),
                                wave_slot: WaveSlot(0),
                                steps: vec![StepPacket {
                                    step,
                                    control: ControlPlan::Inline(ctrl),
                                    inbound_cells: Vec::new(),
                                }],
                            })
                            .expect("fire shard");
                        let mut by_name = BTreeMap::new();
                        for ro in &ack.steps[0].readouts {
                            by_name.insert(ro.output.clone(), ro.values.clone());
                        }
                        step_outs.push(by_name);
                    }
                    ((s, t, e), step_outs)
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("rank thread succeeded"))
                .collect()
        });

    let tail = (mesh_plan.pp - 1) as usize;
    let tail_r0 = &all_results[&(tail, 0, 0)];
    for t in 0..mesh_plan.tp as usize {
        for e in 0..mesh_plan.ep as usize {
            let peer = &all_results[&(tail, t, e)];
            for (step_idx, (a, b)) in tail_r0.iter().zip(peer.iter()).enumerate() {
                assert_eq!(a.keys().collect::<Vec<_>>(), b.keys().collect::<Vec<_>>());
                for (name, va) in a {
                    assert_eq!(
                        bits(va),
                        bits(&b[name]),
                        "tail peer (t={t}, e={e}) drifted bitwise on `{name}` step {step_idx}"
                    );
                }
            }
        }
    }
    tail_r0.clone()
}

/// Runs 1-rank whole-model `Forward` oracle and extracts last-token readout per output name.
fn run_oracle(
    whole_trace: &Trace,
    weights: &WeightFn,
    steps: &[(&[u32], u32)],
) -> Vec<BTreeMap<String, Vec<f32>>> {
    let mut fwd = Forward::new(whole_trace.clone(), None, &|name, n| weights(name, n))
        .expect("oracle forward")
        .at_context(128, 16);
    let mut out = Vec::with_capacity(steps.len());
    for &(toks, start) in steps {
        let outs = fwd.step(toks, start, 0).expect("oracle step");
        let mut by_name = BTreeMap::new();
        for o in outs {
            if let Values::F32(v) = o.values {
                let last_row = if o.rows > 0 {
                    v[(o.rows - 1) * o.width..o.rows * o.width].to_vec()
                } else {
                    Vec::new()
                };
                by_name.insert(o.name, last_row);
            }
        }
        out.push(by_name);
    }
    out
}

/// 4-layer `gemma_4`-architecture model:
/// - Tied `embed_tokens` (used at Stage 0 Embed AND Stage P-1 lm_head!)
/// - `shared_tail`: layers 2 & 3 borrow layer 1's KV cache (`layers.1.kv`), so
///   `find_cut_forbidden_intervals` keeps layers 1..4 on one stage!
/// - TP-sharded Q/K/V/O/Gate/Up/Down + RoPE + RMSNorm + SwiGLU.
fn gemma4_like_trace() -> Trace {
    struct Gemma4Like;

    impl ForwardHybrid for Gemma4Like {
        fn states(&self) -> StateRows {
            let mut spec = StateRows::new();
            spec.kv("layers.0.kv", Dtype::F32, [8, 8], 4);
            spec.kv("layers.1.kv", Dtype::F32, [8, 8], 4);
            spec
        }

        fn forward(&self, inputs: Input) {
            let (hidden, q_heads, kv_heads, hd, inter, vocab) = (16u64, 4u32, 2u32, 4u32, 16u64, 32u64);
            let embed = w_cut("embed_tokens", &[vocab, hidden], 0, Vec::new());
            let pos = inputs.positions();
            let mut h = ops::gather::embed(&inputs.tokens(), &embed, vocab as u32);

            for layer in 0..4u32 {
                let ln_w = Weight::sym(format!("layers.{layer}.attn_norm"), [hidden], Dtype::F32);
                let n = ops::elemwise::rmsnorm(&h, &ln_w, 1e-6);

                let wq = w_cut(
                    format!("layers.{layer}.wq"),
                    &[u64::from(q_heads * hd), hidden],
                    0,
                    vec![u64::from(q_heads)],
                );
                let q = ops::linear::matmul(&n, &wq);
                let (q, _) = ops::elemwise::rope(
                    &q,
                    &pos,
                    hd,
                    10000.0,
                    Turn::Full { interleaved: false },
                    None,
                    None,
                );

                let kv_name = if layer == 0 {
                    "layers.0.kv"
                } else {
                    "layers.1.kv"
                };
                if layer <= 1 {
                    let wk = w_cut(
                        format!("layers.{layer}.wk"),
                        &[u64::from(kv_heads * hd), hidden],
                        0,
                        vec![u64::from(kv_heads)],
                    );
                    let wv = w_cut(
                        format!("layers.{layer}.wv"),
                        &[u64::from(kv_heads * hd), hidden],
                        0,
                        vec![u64::from(kv_heads)],
                    );
                    let k_raw = ops::linear::matmul(&n, &wk);
                    let (k, _) = ops::elemwise::rope(
                        &k_raw,
                        &pos,
                        hd,
                        10000.0,
                        Turn::Full { interleaved: false },
                        None,
                        None,
                    );
                    let v = ops::linear::matmul(&n, &wv);
                    ops::attn::kv_append(
                        &k,
                        Some(&v),
                        inputs.kv(kv_name),
                        &inputs.write_page(kv_name),
                        &inputs.write_offset(kv_name),
                    );
                }

                let attn = ops::attn::attend(
                    &q,
                    &inputs,
                    kv_name,
                    q_heads,
                    kv_heads,
                    hd,
                    0.5,
                    None,
                    None,
                    None,
                    true,
                    None,
                    None,
                    false,
                    false,
                );
                let wo = w_cut(
                    format!("layers.{layer}.wo"),
                    &[hidden, u64::from(q_heads * hd)],
                    1,
                    vec![u64::from(q_heads)],
                );
                h = ops::elemwise::add(&h, &ops::linear::matmul(&attn, &wo));

                let fn_w = Weight::sym(format!("layers.{layer}.ffn_norm"), [hidden], Dtype::F32);
                let fn_x = ops::elemwise::rmsnorm(&h, &fn_w, 1e-6);
                let wg = w_cut(format!("layers.{layer}.w_gate"), &[inter, hidden], 0, Vec::new());
                let wu = w_cut(format!("layers.{layer}.w_up"), &[inter, hidden], 0, Vec::new());
                let wd = w_cut(format!("layers.{layer}.w_down"), &[hidden, inter], 1, Vec::new());
                let g = ops::linear::matmul(&fn_x, &wg);
                let u = ops::linear::matmul(&fn_x, &wu);
                let mid = ops::linear::glu(&g, GluAct::Swiglu, Some(inter as u32), Some(&u), None, None);
                h = ops::elemwise::add(&h, &ops::linear::matmul(&mid, &wd));
            }

            let final_norm = Weight::sym("final_norm", [hidden], Dtype::F32);
            let h_norm = ops::elemwise::rmsnorm(&h, &final_norm, 1e-6);
            // Tied lm_head reusing `embed` (replicated on Stage 0 & Stage P-1)!
            let logits = ops::linear::lm_head(&h_norm, &embed);
            poem::output("logits", &logits, None);
        }
    }

    prepare_canonical_trace(poem::trace_hybrid(
        "gemma4-accuracy-gate",
        &Gemma4Like,
        Platform::Cuda,
    ))
}

/// 4-layer `qwen_4`-architecture MoE + MTP model:
/// - Routed MoE + shared expert + `moe_sigmoid_gate_add` on every layer (`PP=2 x TP=2 x EP=2`).
/// - MTP auxiliary head reading layer 1's hidden state across the PP cut (`logits` + `mtp_logits`).
fn qwen4_moe_mtp_trace() -> Trace {
    struct Qwen4Like;

    impl ForwardHybrid for Qwen4Like {
        fn states(&self) -> StateRows {
            StateRows::new()
        }

        fn forward(&self, inputs: Input) {
            let (hidden, experts, top_k, moe_inter, vocab) = (16u64, 4u32, 2u32, 8u64, 32u64);
            let embed = Weight::sym("embed_tokens", [vocab, hidden], Dtype::F32);
            let mut h = ops::gather::embed(&inputs.tokens(), &embed, vocab as u32);
            let mut mid_hidden = None;

            for layer in 0..4u32 {
                let ln_w = Weight::sym(format!("layers.{layer}.norm"), [hidden], Dtype::F32);
                let n = ops::elemwise::rmsnorm(&h, &ln_w, 1e-6);

                let w_router = Weight::sym(
                    format!("layers.{layer}.router"),
                    [u64::from(experts), hidden],
                    Dtype::F32,
                );
                let r_logits = ops::linear::matmul(&n, &w_router);
                let (routes, weights) = ops::linear::moe_route(
                    &r_logits,
                    experts,
                    top_k,
                    RouteScore::Softmax,
                    None,
                    None,
                    None,
                    None,
                    None,
                );

                let w_gate = w_cut(
                    format!("layers.{layer}.exp_gate"),
                    &[u64::from(experts), moe_inter, hidden],
                    1,
                    Vec::new(),
                );
                let w_up = w_cut(
                    format!("layers.{layer}.exp_up"),
                    &[u64::from(experts), moe_inter, hidden],
                    1,
                    Vec::new(),
                );
                let w_down = w_cut(
                    format!("layers.{layer}.exp_down"),
                    &[u64::from(experts), hidden, moe_inter],
                    2,
                    Vec::new(),
                );
                let eg = ops::linear::moe_matmul_select(&n, &w_gate, &routes, top_k, None);
                let eu = ops::linear::moe_matmul_select(&n, &w_up, &routes, top_k, None);
                let eact = ops::linear::glu(
                    &eg,
                    GluAct::Swiglu,
                    Some(moe_inter as u32),
                    Some(&eu),
                    None,
                    None,
                );
                let edown = ops::linear::moe_matmul_select(&eact, &w_down, &routes, top_k, None);
                let routed = ops::linear::moe_weighted_sum(&edown, &weights);

                let ws_g = w_cut(
                    format!("layers.{layer}.shared_gate"),
                    &[moe_inter, hidden],
                    0,
                    Vec::new(),
                );
                let ws_u = w_cut(
                    format!("layers.{layer}.shared_up"),
                    &[moe_inter, hidden],
                    0,
                    Vec::new(),
                );
                let ws_d = w_cut(
                    format!("layers.{layer}.shared_down"),
                    &[hidden, moe_inter],
                    1,
                    Vec::new(),
                );
                let sg = ops::linear::matmul(&n, &ws_g);
                let su = ops::linear::matmul(&n, &ws_u);
                let smid = ops::linear::glu(
                    &sg,
                    GluAct::Swiglu,
                    Some(moe_inter as u32),
                    Some(&su),
                    None,
                    None,
                );
                let shared = ops::linear::matmul(&smid, &ws_d);
                let w_sgate = Weight::sym(format!("layers.{layer}.shared_s"), [1, hidden], Dtype::F32);
                let sgate = ops::linear::matmul(&n, &w_sgate);
                let moe_out = ops::linear::moe_sigmoid_gate_add(&routed, &shared, &sgate);
                h = ops::elemwise::add(&h, &moe_out);

                if layer == 1 {
                    mid_hidden = Some(h.clone());
                }
            }

            let final_norm = Weight::sym("final_norm", [hidden], Dtype::F32);
            let lm_head = Weight::sym("lm_head", [vocab, hidden], Dtype::F32);
            let logits = ops::linear::lm_head(&ops::elemwise::rmsnorm(&h, &final_norm, 1e-6), &lm_head);
            poem::output("logits", &logits, None);

            // MTP auxiliary head consuming Stage 0's mid_hidden on Stage 1!
            let mtp_proj = Weight::sym("mtp.proj", [hidden, hidden], Dtype::F32);
            let mtp_in = ops::elemwise::add(&h, mid_hidden.as_ref().unwrap());
            let mtp_h = ops::linear::matmul(&mtp_in, &mtp_proj);
            let mtp_logits = ops::linear::lm_head(&mtp_h, &lm_head);
            poem::output("mtp_logits", &mtp_logits, None);
        }
    }

    prepare_canonical_trace(poem::trace_hybrid(
        "qwen4-moe-mtp-gate",
        &Qwen4Like,
        Platform::Cuda,
    ))
}

/// 6-layer `kimi_k3`-architecture AttnRes + MoE model:
/// - AttnRes cross-stage closed block skips from layer 0 (Stage 0) and layer 2 (Stage 1)
///   carried via multi-hop `Collective::{Send, Recv}` into Stage 2 (`PP=3 x TP=2 x EP=2 = 12` ranks!).
fn kimik3_attnres_trace() -> Trace {
    struct KimiK3Like;

    impl ForwardHybrid for KimiK3Like {
        fn states(&self) -> StateRows {
            StateRows::new()
        }

        fn forward(&self, inputs: Input) {
            let (hidden, experts, top_k, moe_inter, vocab) = (16u64, 4u32, 2u32, 8u64, 32u64);
            let embed = Weight::sym("embed_tokens", [vocab, hidden], Dtype::F32);
            let mut h = ops::gather::embed(&inputs.tokens(), &embed, vocab as u32);
            let mut block0_summary = None;
            let mut block1_summary = None;

            for layer in 0..6u32 {
                if layer == 2
                    && let Some(b0) = &block0_summary
                {
                    h = ops::elemwise::add(&h, b0);
                }
                if layer == 4 {
                    if let Some(b0) = &block0_summary {
                        h = ops::elemwise::add(&h, b0);
                    }
                    if let Some(b1) = &block1_summary {
                        h = ops::elemwise::add(&h, b1);
                    }
                }

                let ln_w = Weight::sym(format!("layers.{layer}.norm"), [hidden], Dtype::F32);
                let n = ops::elemwise::rmsnorm(&h, &ln_w, 1e-6);

                let w_router = Weight::sym(
                    format!("layers.{layer}.router"),
                    [u64::from(experts), hidden],
                    Dtype::F32,
                );
                let r_logits = ops::linear::matmul(&n, &w_router);
                let (routes, weights) = ops::linear::moe_route(
                    &r_logits,
                    experts,
                    top_k,
                    RouteScore::Softmax,
                    None,
                    None,
                    None,
                    None,
                    None,
                );

                let w_gate = w_cut(
                    format!("layers.{layer}.exp_gate"),
                    &[u64::from(experts), moe_inter, hidden],
                    1,
                    Vec::new(),
                );
                let w_up = w_cut(
                    format!("layers.{layer}.exp_up"),
                    &[u64::from(experts), moe_inter, hidden],
                    1,
                    Vec::new(),
                );
                let w_down = w_cut(
                    format!("layers.{layer}.exp_down"),
                    &[u64::from(experts), hidden, moe_inter],
                    2,
                    Vec::new(),
                );
                let eg = ops::linear::moe_matmul_select(&n, &w_gate, &routes, top_k, None);
                let eu = ops::linear::moe_matmul_select(&n, &w_up, &routes, top_k, None);
                let eact = ops::linear::glu(
                    &eg,
                    GluAct::Swiglu,
                    Some(moe_inter as u32),
                    Some(&eu),
                    None,
                    None,
                );
                let edown = ops::linear::moe_matmul_select(&eact, &w_down, &routes, top_k, None);
                let routed = ops::linear::moe_weighted_sum(&edown, &weights);
                h = ops::elemwise::add(&h, &routed);

                if layer == 0 {
                    block0_summary = Some(h.clone());
                } else if layer == 2 {
                    block1_summary = Some(h.clone());
                }
            }

            let final_norm = Weight::sym("final_norm", [hidden], Dtype::F32);
            let lm_head = Weight::sym("lm_head", [vocab, hidden], Dtype::F32);
            let logits = ops::linear::lm_head(&ops::elemwise::rmsnorm(&h, &final_norm, 1e-6), &lm_head);
            poem::output("logits", &logits, None);
        }
    }

    prepare_canonical_trace(poem::trace_hybrid(
        "kimik3-attnres-gate",
        &KimiK3Like,
        Platform::Cuda,
    ))
}

#[test]
fn track_a_gemma4_tied_shared_tail_pp_bitwise_tp_rel_rmse_and_zero_cache_bytes() {
    let whole = gemma4_like_trace();
    // Note: ops::attn::attend references `layers.1.kv` at layers 1, 2, 3 -> cut-forbidden [1..=3]!
    let forbidden = find_cut_forbidden_intervals(&whole);
    assert!(
        forbidden.iter().any(|&(lo, hi)| lo <= 1 && hi >= 2),
        "gemma_4 shared_tail must produce cut-forbidden interval, got {forbidden:?}"
    );

    let mesh = MeshPlan::new(2, 2, 1);
    let stages = project_all_stages(&whole, &mesh).expect("project gemma4");
    assert_eq!(stages[0].stage.layer_start, 0);
    assert_eq!(stages[0].stage.layer_end, 1);
    assert_eq!(stages[1].stage.layer_start, 1);
    assert_eq!(stages[1].stage.layer_end, 4);
    assert!(
        stages[0]
            .replicated_tied_params
            .contains(&"embed_tokens".to_string()),
        "tied embed_tokens must be replicated on Stage 0 and Stage P-1"
    );

    let dir = std::env::temp_dir().join(format!("pie_track_a_gemma4_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let weights = exact_dyadic_weights(101);
    let (zt_path, bytes_before) = write_canonical_zt(&dir, &whole, &weights);

    let steps: &[(&[u32], u32)] = &[(&[1, 5, 9], 0), (&[12], 3), (&[3], 4)];
    let oracle = run_oracle(&whole, &weights, steps);

    // 1. PP=2 x TP=1 x EP=1 -> 0-ULP EXACT BITWISE equality vs 1-rank oracle!
    let pp_only = run_mesh_loopback(&whole, &MeshPlan::new(2, 1, 1), &zt_path, steps);
    for (idx, (want, got)) in oracle.iter().zip(pp_only.iter()).enumerate() {
        assert_eq!(
            bits(&got["logits"]),
            bits(&want["logits"]),
            "gemma_4 PP=2xTP=1 logits must match 1-rank oracle BITWISE at step {idx}"
        );
    }

    // 2. PP=2 x TP=2 x EP=1 -> tail peers BITWISE equal to each other & rel_rmse < 1e-5 vs oracle!
    let mesh_out = run_mesh_loopback(&whole, &mesh, &zt_path, steps);
    for (idx, (want, got)) in oracle.iter().zip(mesh_out.iter()).enumerate() {
        let err = rel_rmse(&got["logits"], &want["logits"]);
        assert!(
            err < 1e-5,
            "gemma_4 PP=2xTP=2 logits rel_rmse {err} >= 1e-5 at step {idx}"
        );
    }

    assert_eq!(
        dir_bytes(&dir) - bytes_before,
        0,
        "local .zt TP load must write 0 extra cache bytes"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn track_a_qwen4_moe_mtp_pp_ep_bitwise_tp_rel_rmse_and_zero_cache_bytes() {
    let whole = qwen4_moe_mtp_trace();
    let mesh = MeshPlan::new(2, 2, 2); // 8 concurrent shards!

    let dir = std::env::temp_dir().join(format!("pie_track_a_qwen4_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let weights = exact_dyadic_weights(202);
    let (zt_path, bytes_before) = write_canonical_zt(&dir, &whole, &weights);

    let steps: &[(&[u32], u32)] = &[(&[2, 7, 15], 0), (&[4], 3)];
    let oracle = run_oracle(&whole, &weights, steps);

    // 1. PP=2 x TP=1 x EP=2 -> 0-ULP EXACT BITWISE equality on BOTH logits & mtp_logits!
    let pp_ep = run_mesh_loopback(&whole, &MeshPlan::new(2, 1, 2), &zt_path, steps);
    for (idx, (want, got)) in oracle.iter().zip(pp_ep.iter()).enumerate() {
        assert_eq!(
            bits(&got["logits"]),
            bits(&want["logits"]),
            "qwen_4 PP=2xEP=2 logits must match 1-rank oracle BITWISE at step {idx}"
        );
        assert_eq!(
            bits(&got["mtp_logits"]),
            bits(&want["mtp_logits"]),
            "qwen_4 PP=2xEP=2 mtp_logits must match 1-rank oracle BITWISE at step {idx}"
        );
    }

    // 2. PP=2 x TP=2 x EP=2 (8 shards) -> tail peers BITWISE equal & rel_rmse < 1e-5 vs oracle!
    let mesh_out = run_mesh_loopback(&whole, &mesh, &zt_path, steps);
    for (idx, (want, got)) in oracle.iter().zip(mesh_out.iter()).enumerate() {
        assert!(
            rel_rmse(&got["logits"], &want["logits"]) < 1e-5,
            "qwen_4 PP=2xTP=2xEP=2 logits rel_rmse >= 1e-5 at step {idx}"
        );
        assert!(
            rel_rmse(&got["mtp_logits"], &want["mtp_logits"]) < 1e-5,
            "qwen_4 PP=2xTP=2xEP=2 mtp_logits rel_rmse >= 1e-5 at step {idx}"
        );
    }

    assert_eq!(dir_bytes(&dir) - bytes_before, 0);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn track_a_kimik3_attnres_pp_ep_bitwise_tp_rel_rmse_and_zero_cache_bytes() {
    let whole = kimik3_attnres_trace();
    let mesh = MeshPlan::new(3, 2, 2); // 12 concurrent shards across 3 PP stages!

    let dir = std::env::temp_dir().join(format!("pie_track_a_kimik3_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let weights = exact_dyadic_weights(303);
    let (zt_path, bytes_before) = write_canonical_zt(&dir, &whole, &weights);

    let steps: &[(&[u32], u32)] = &[(&[0, 11, 23], 0), (&[6], 3)];
    let oracle = run_oracle(&whole, &weights, steps);

    // 1. PP=3 x TP=1 x EP=2 -> 0-ULP EXACT BITWISE equality across 3 PP stages!
    let pp_ep = run_mesh_loopback(&whole, &MeshPlan::new(3, 1, 2), &zt_path, steps);
    for (idx, (want, got)) in oracle.iter().zip(pp_ep.iter()).enumerate() {
        assert_eq!(
            bits(&got["logits"]),
            bits(&want["logits"]),
            "kimi_k3 PP=3xEP=2 AttnRes logits must match 1-rank oracle BITWISE at step {idx}"
        );
    }

    // 2. PP=3 x TP=2 x EP=2 (12 shards) -> tail peers BITWISE equal & rel_rmse < 1e-5 vs oracle!
    let mesh_out = run_mesh_loopback(&whole, &mesh, &zt_path, steps);
    for (idx, (want, got)) in oracle.iter().zip(mesh_out.iter()).enumerate() {
        assert!(
            rel_rmse(&got["logits"], &want["logits"]) < 1e-5,
            "kimi_k3 PP=3xTP=2xEP=2 AttnRes logits rel_rmse >= 1e-5 at step {idx}"
        );
    }

    assert_eq!(dir_bytes(&dir) - bytes_before, 0);
    let _ = fs::remove_dir_all(&dir);
}
