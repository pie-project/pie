//! Phase 2 — Track A Self-Contained CPU Accuracy & Zero-Cache Verification Gate.
//!
//! Verifies `gemma_4` (tied embeddings + `shared_tail`), `qwen_4` (MoE + shared expert + MTP),
//! and `kimi_k3` (3-stage AttnRes + MoE): bitwise equality at TP=1, `rel_rmse < 1e-5` & bitwise
//! tail-peer equality at TP=2, and 0 extra disk cache bytes.

mod common;

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use backend_cpu::exchange::MeshComm;
use backend_cpu::{CpuBackend, WeightFn};
use checkpoint::slice_recipe::SliceRecipe;
use common::{
    bits, make_frame, make_load_req, moe_routed_block, promote_bf16_to_f32, rel_rmse, run_oracle,
    w_cut,
};
use engine::wire::{ShardCoord, ShardHandshake, ShardLoadPlan};
use poem::{
    Dtype, ForwardHybrid, Input, ParamSource, Platform, Split, StateRows, Trace, Weight, ops,
};
use poem_compiler::project::{MeshPlan, find_cut_forbidden_intervals, project_all_stages};
use poem_ir::{GluAct, Turn};
use shard::Shard;

fn exact_dyadic_weights(seed: u64) -> WeightFn {
    Arc::new(move |name: &str, count: usize| {
        let mut h = seed ^ 0xcbf2_9ce4_8422_2325u64;
        for &b in name.as_bytes() {
            h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
        let is_norm = name.contains("norm");
        let mut state = h.max(1);
        (0..count)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                if is_norm {
                    0.75 + 0.25 * (((state >> 58) & 0x3) as i32 as f32)
                } else {
                    ((((state >> 56) & 0x7) as i32) - 4) as f32 * 0.0625
                }
            })
            .collect()
    })
}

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
    promote_bf16_to_f32(&mut trace);
    trace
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

fn write_canonical_zt(
    dir: &Path,
    whole_trace: &Trace,
    generator: &WeightFn,
) -> (std::path::PathBuf, u64) {
    let zt_path = dir.join(format!("{}.zt", whole_trace.name));
    let mut writer = ztensor::Writer::create(&zt_path).expect("create canonical .zt");
    let mut params: Vec<_> = whole_trace
        .params
        .iter()
        .filter(|p| p.source == ParamSource::Checkpoint)
        .collect();
    params.sort_by(|a, b| a.name.cmp(&b.name));
    for param in params {
        let count: usize = param.shape.iter().copied().product::<u64>() as usize;
        let bytes: Vec<u8> = generator(&param.name, count)
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        writer
            .add(&param.name, param.shape.clone(), ztensor::Leaf::F32, &bytes)
            .expect("add tensor to .zt");
    }
    writer.finish().expect("finish canonical .zt");
    (zt_path, dir_bytes(dir))
}

fn zt_recipe_weights(zt_path: &Path, whole_trace: &Trace, tp_rank: u32, tp_world: u32) -> WeightFn {
    let raw = Arc::new(fs::read(zt_path).expect("read .zt"));
    let src = ztensor::Source::open(zt_path).expect("open .zt");
    let mut locations: BTreeMap<String, (u64, Vec<u64>)> = BTreeMap::new();
    for param in whole_trace
        .params
        .iter()
        .filter(|p| p.source == ParamSource::Checkpoint)
    {
        let loc = src.tensor(&param.name).unwrap().locate().unwrap();
        let cut = match &param.shard {
            Split::Cut {
                axis,
                segments,
                heads,
            } => Some((*axis, segments.as_slice(), heads.as_slice())),
            _ => None,
        };
        let recipe = SliceRecipe::for_tp_cut(
            &param.name,
            loc.offset,
            &param.shape,
            4,
            1,
            cut,
            tp_rank,
            tp_world,
        )
        .unwrap_or_else(|e| panic!("SliceRecipe failed for `{}`: {e}", param.name));
        assert!(recipe.zero_disk_cache);
        let mut sliced = vec![0u8; recipe.slice.total_bytes() as usize];
        recipe
            .read_into(&raw, &mut sliced)
            .expect("SliceRecipe read_into");
        locations.insert(param.name.clone(), (loc.offset, param.shape.clone()));
    }
    Arc::new(move |name: &str, count: usize| {
        let (offset, shape) = locations
            .get(name)
            .unwrap_or_else(|| panic!("missing tensor `{name}` in .zt"));
        let whole_elems: usize = shape.iter().copied().product::<u64>() as usize;
        assert_eq!(
            count, whole_elems,
            "whole plane count mismatch for `{name}`"
        );
        let recipe = SliceRecipe::for_tp_cut(name, *offset, shape, 4, 1, None, 0, 1).unwrap();
        let mut buf = vec![0u8; whole_elems * 4];
        recipe.read_into(&raw, &mut buf).unwrap();
        buf.as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()
    })
}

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
    let all_results: BTreeMap<(usize, usize, usize), StepOutputs> = std::thread::scope(|scope| {
        grid.into_iter()
            .map(|((s, t, e), comm)| {
                let proj = projections[s].clone();
                let weights = zt_recipe_weights(zt_path, whole_trace, t as u32, mesh_plan.tp);
                let steps_owned: Vec<(Vec<u32>, u32)> = steps
                    .iter()
                    .map(|(toks, pos)| (toks.to_vec(), *pos))
                    .collect();
                let (pp, tp, ep) = (mesh_plan.pp, mesh_plan.tp, mesh_plan.ep);
                scope.spawn(move || {
                    let mut shard = Shard::loopback(Box::new(CpuBackend::with_mesh(weights, comm)));
                    let _ = shard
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
                    let step_outs = steps_owned
                        .iter()
                        .enumerate()
                        .map(|(idx, (toks, start))| {
                            let ack = shard
                                .fire(make_frame(idx as u64 + 1, 0, toks, *start))
                                .expect("fire shard");
                            ack.steps[0]
                                .readouts
                                .iter()
                                .map(|ro| (ro.output.clone(), ro.values.clone()))
                                .collect()
                        })
                        .collect();
                    ((s, t, e), step_outs)
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|h| h.join().expect("rank thread succeeded"))
            .collect()
    });

    let tail = (mesh_plan.pp - 1) as usize;
    let tail_r0 = &all_results[&(tail, 0, 0)];
    for t in 0..mesh_plan.tp as usize {
        for e in 0..mesh_plan.ep as usize {
            for (step_idx, (a, b)) in tail_r0
                .iter()
                .zip(all_results[&(tail, t, e)].iter())
                .enumerate()
            {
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
            let (hidden, q_heads, kv_heads, hd, inter, vocab) =
                (16u64, 4u32, 2u32, 4u32, 16u64, 32u64);
            let embed = w_cut("embed_tokens", &[vocab, hidden], 0, Vec::new());
            let pos = inputs.positions();
            let mut h = ops::gather::embed(&inputs.tokens(), &embed, vocab as u32);
            for layer in 0..4u32 {
                let n = ops::elemwise::rmsnorm(
                    &h,
                    &Weight::sym(format!("layers.{layer}.attn_norm"), [hidden], Dtype::F32),
                    1e-6,
                );
                let q = ops::linear::matmul(
                    &n,
                    &w_cut(
                        format!("layers.{layer}.wq"),
                        &[u64::from(q_heads * hd), hidden],
                        0,
                        vec![u64::from(q_heads)],
                    ),
                );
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
                    let k_raw = ops::linear::matmul(
                        &n,
                        &w_cut(
                            format!("layers.{layer}.wk"),
                            &[u64::from(kv_heads * hd), hidden],
                            0,
                            vec![u64::from(kv_heads)],
                        ),
                    );
                    let (k, _) = ops::elemwise::rope(
                        &k_raw,
                        &pos,
                        hd,
                        10000.0,
                        Turn::Full { interleaved: false },
                        None,
                        None,
                    );
                    let v = ops::linear::matmul(
                        &n,
                        &w_cut(
                            format!("layers.{layer}.wv"),
                            &[u64::from(kv_heads * hd), hidden],
                            0,
                            vec![u64::from(kv_heads)],
                        ),
                    );
                    ops::attn::kv_append(
                        &k,
                        Some(&v),
                        inputs.kv(kv_name),
                        &inputs.write_page(kv_name),
                        &inputs.write_offset(kv_name),
                    );
                }
                let attn = ops::attn::attend(
                    &q, &inputs, kv_name, q_heads, kv_heads, hd, 0.5, None, None, None, true, None,
                    None, false, false,
                );
                h = ops::elemwise::add(
                    &h,
                    &ops::linear::matmul(
                        &attn,
                        &w_cut(
                            format!("layers.{layer}.wo"),
                            &[hidden, u64::from(q_heads * hd)],
                            1,
                            vec![u64::from(q_heads)],
                        ),
                    ),
                );
                let fn_x = ops::elemwise::rmsnorm(
                    &h,
                    &Weight::sym(format!("layers.{layer}.ffn_norm"), [hidden], Dtype::F32),
                    1e-6,
                );
                let g = ops::linear::matmul(
                    &fn_x,
                    &w_cut(
                        format!("layers.{layer}.w_gate"),
                        &[inter, hidden],
                        0,
                        Vec::new(),
                    ),
                );
                let u = ops::linear::matmul(
                    &fn_x,
                    &w_cut(
                        format!("layers.{layer}.w_up"),
                        &[inter, hidden],
                        0,
                        Vec::new(),
                    ),
                );
                let mid =
                    ops::linear::glu(&g, GluAct::Swiglu, Some(inter as u32), Some(&u), None, None);
                h = ops::elemwise::add(
                    &h,
                    &ops::linear::matmul(
                        &mid,
                        &w_cut(
                            format!("layers.{layer}.w_down"),
                            &[hidden, inter],
                            1,
                            Vec::new(),
                        ),
                    ),
                );
            }
            let h_norm =
                ops::elemwise::rmsnorm(&h, &Weight::sym("final_norm", [hidden], Dtype::F32), 1e-6);
            poem::output("logits", &ops::linear::lm_head(&h_norm, &embed), None);
        }
    }
    prepare_canonical_trace(poem::trace_hybrid(
        "gemma4-accuracy-gate",
        &Gemma4Like,
        Platform::Cuda,
    ))
}

fn qwen4_moe_mtp_trace() -> Trace {
    struct Qwen4Like;
    impl ForwardHybrid for Qwen4Like {
        fn states(&self) -> StateRows {
            StateRows::new()
        }
        fn forward(&self, inputs: Input) {
            let (hidden, experts, top_k, moe_inter, vocab) = (16u64, 4u32, 2u32, 8u64, 32u64);
            let mut h = ops::gather::embed(
                &inputs.tokens(),
                &Weight::sym("embed_tokens", [vocab, hidden], Dtype::F32),
                vocab as u32,
            );
            let mut mid_hidden = None;
            for layer in 0..4u32 {
                let n = ops::elemwise::rmsnorm(
                    &h,
                    &Weight::sym(format!("layers.{layer}.norm"), [hidden], Dtype::F32),
                    1e-6,
                );
                let routed = moe_routed_block(&n, layer, hidden, experts, top_k, moe_inter);
                let sg = ops::linear::matmul(
                    &n,
                    &w_cut(
                        format!("layers.{layer}.shared_gate"),
                        &[moe_inter, hidden],
                        0,
                        Vec::new(),
                    ),
                );
                let su = ops::linear::matmul(
                    &n,
                    &w_cut(
                        format!("layers.{layer}.shared_up"),
                        &[moe_inter, hidden],
                        0,
                        Vec::new(),
                    ),
                );
                let smid = ops::linear::glu(
                    &sg,
                    GluAct::Swiglu,
                    Some(moe_inter as u32),
                    Some(&su),
                    None,
                    None,
                );
                let shared = ops::linear::matmul(
                    &smid,
                    &w_cut(
                        format!("layers.{layer}.shared_down"),
                        &[hidden, moe_inter],
                        1,
                        Vec::new(),
                    ),
                );
                let sgate = ops::linear::matmul(
                    &n,
                    &Weight::sym(format!("layers.{layer}.shared_s"), [1, hidden], Dtype::F32),
                );
                let gated_shared = ops::elemwise::mul(&shared, &ops::elemwise::sigmoid(&sgate));
                let moe_out = ops::elemwise::add(&routed, &gated_shared);
                h = ops::elemwise::add(&h, &moe_out);
                if layer == 1 {
                    mid_hidden = Some(h.clone());
                }
            }
            let lm_head = Weight::sym("lm_head", [vocab, hidden], Dtype::F32);
            let logits = ops::linear::lm_head(
                &ops::elemwise::rmsnorm(&h, &Weight::sym("final_norm", [hidden], Dtype::F32), 1e-6),
                &lm_head,
            );
            poem::output("logits", &logits, None);
            let mtp_in = ops::elemwise::add(&h, mid_hidden.as_ref().unwrap());
            let mtp_h = ops::linear::matmul(
                &mtp_in,
                &Weight::sym("mtp.proj", [hidden, hidden], Dtype::F32),
            );
            poem::output("mtp_logits", &ops::linear::lm_head(&mtp_h, &lm_head), None);
        }
    }
    prepare_canonical_trace(poem::trace_hybrid(
        "qwen4-moe-mtp-gate",
        &Qwen4Like,
        Platform::Cuda,
    ))
}

fn kimik3_attnres_trace() -> Trace {
    struct KimiK3Like;
    impl ForwardHybrid for KimiK3Like {
        fn states(&self) -> StateRows {
            StateRows::new()
        }
        fn forward(&self, inputs: Input) {
            let (hidden, experts, top_k, moe_inter, vocab) = (16u64, 4u32, 2u32, 8u64, 32u64);
            let mut h = ops::gather::embed(
                &inputs.tokens(),
                &Weight::sym("embed_tokens", [vocab, hidden], Dtype::F32),
                vocab as u32,
            );
            let (mut b0, mut b1) = (None, None);
            for layer in 0..6u32 {
                if layer == 2
                    && let Some(s0) = &b0
                {
                    h = ops::elemwise::add(&h, s0);
                }
                if layer == 4 {
                    if let Some(s0) = &b0 {
                        h = ops::elemwise::add(&h, s0);
                    }
                    if let Some(s1) = &b1 {
                        h = ops::elemwise::add(&h, s1);
                    }
                }
                let n = ops::elemwise::rmsnorm(
                    &h,
                    &Weight::sym(format!("layers.{layer}.norm"), [hidden], Dtype::F32),
                    1e-6,
                );
                h = ops::elemwise::add(
                    &h,
                    &moe_routed_block(&n, layer, hidden, experts, top_k, moe_inter),
                );
                if layer == 0 {
                    b0 = Some(h.clone());
                } else if layer == 2 {
                    b1 = Some(h.clone());
                }
            }
            let logits = ops::linear::lm_head(
                &ops::elemwise::rmsnorm(&h, &Weight::sym("final_norm", [hidden], Dtype::F32), 1e-6),
                &Weight::sym("lm_head", [vocab, hidden], Dtype::F32),
            );
            poem::output("logits", &logits, None);
        }
    }
    prepare_canonical_trace(poem::trace_hybrid(
        "kimik3-attnres-gate",
        &KimiK3Like,
        Platform::Cuda,
    ))
}

fn verify_model_gate(
    tag: &str,
    whole: &Trace,
    seed: u64,
    pp: u32,
    ep: u32,
    steps: &[(&[u32], u32)],
    outputs: &[&str],
) {
    let dir = std::env::temp_dir().join(format!("pie_track_a_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let weights = exact_dyadic_weights(seed);
    let (zt_path, bytes_before) = write_canonical_zt(&dir, whole, &weights);
    let oracle = run_oracle(whole, &weights, steps);

    let tp1 = run_mesh_loopback(whole, &MeshPlan::new(pp, 1, ep), &zt_path, steps);
    for (idx, (want, got)) in oracle.iter().zip(tp1.iter()).enumerate() {
        for &k in outputs {
            assert_eq!(
                bits(&got[k]),
                bits(&want[k]),
                "{tag} PP={pp}xTP=1xEP={ep} `{k}` must match oracle BITWISE at step {idx}"
            );
        }
    }

    let tp2 = run_mesh_loopback(whole, &MeshPlan::new(pp, 2, ep), &zt_path, steps);
    for (idx, (want, got)) in oracle.iter().zip(tp2.iter()).enumerate() {
        for &k in outputs {
            let err = rel_rmse(&got[k], &want[k]);
            assert!(
                err < 1e-5,
                "{tag} PP={pp}xTP=2xEP={ep} `{k}` rel_rmse {err} >= 1e-5 at step {idx}"
            );
        }
    }

    assert_eq!(
        dir_bytes(&dir) - bytes_before,
        0,
        "{tag} local .zt TP load must write 0 extra cache bytes"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn track_a_gemma4_tied_shared_tail_pp_bitwise_tp_rel_rmse_and_zero_cache_bytes() {
    let whole = gemma4_like_trace();
    let forbidden = find_cut_forbidden_intervals(&whole);
    assert!(
        forbidden.iter().any(|&(lo, hi)| lo <= 1 && hi >= 2),
        "gemma_4 shared_tail must produce cut-forbidden interval, got {forbidden:?}"
    );
    let stages = project_all_stages(&whole, &MeshPlan::new(2, 2, 1)).expect("project gemma4");
    assert_eq!(
        (stages[0].stage.layer_start, stages[0].stage.layer_end),
        (0, 1)
    );
    assert_eq!(
        (stages[1].stage.layer_start, stages[1].stage.layer_end),
        (1, 4)
    );
    assert!(
        stages[0]
            .replicated_tied_params
            .contains(&"embed_tokens".to_string()),
        "tied embed_tokens must be replicated on Stage 0 and Stage P-1"
    );
    verify_model_gate(
        "gemma4",
        &whole,
        101,
        2,
        1,
        &[(&[1, 5, 9], 0), (&[12], 3), (&[3], 4)],
        &["logits"],
    );
}

#[test]
fn track_a_qwen4_moe_mtp_pp_ep_bitwise_tp_rel_rmse_and_zero_cache_bytes() {
    verify_model_gate(
        "qwen4",
        &qwen4_moe_mtp_trace(),
        202,
        2,
        2,
        &[(&[2, 7, 15], 0), (&[4], 3)],
        &["logits", "mtp_logits"],
    );
}

#[test]
fn track_a_kimik3_attnres_pp_ep_bitwise_tp_rel_rmse_and_zero_cache_bytes() {
    verify_model_gate(
        "kimik3",
        &kimik3_attnres_trace(),
        303,
        3,
        2,
        &[(&[0, 11, 23], 0), (&[6], 3)],
        &["logits"],
    );
}
