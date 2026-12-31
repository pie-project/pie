#![allow(dead_code)]

use std::collections::BTreeMap;

use backend_cpu::WeightFn;
use backend_cpu::forward::{Forward, Values};
use engine::StepRules;
use engine::fire::{FrameId, KvDelta, Lane, Readout, Step};
use engine::load::{Budgets, Checkpoint, LoadRequest, Residency};
use engine::wire::{ControlPlan, FramePacket, StepControl, StepPacket, WaveSlot};
use poem::{Dtype, ForwardHybrid, Input, Platform, Split, StateRows, Trace, Weight, ops};
use poem_ir::{GluAct, RouteScore};

pub fn w_cut(name: impl Into<String>, shape: &[u64], axis: u32, heads: Vec<u64>) -> Weight {
    Weight {
        shard: Split::Cut {
            axis,
            segments: vec![shape[axis as usize]],
            heads,
        },
        ..Weight::sym(name, shape.iter().copied(), Dtype::F32)
    }
}

pub fn promote_bf16_to_f32(trace: &mut Trace) {
    for decl in &mut trace.values {
        if let poem_ir::Ty::Tensor { dtype, .. } = &mut decl.ty
            && *dtype == Dtype::Bf16
        {
            *dtype = Dtype::F32;
        }
    }
}

pub fn rel_rmse(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let diff: f32 = got.iter().zip(want).map(|(a, b)| (a - b) * (a - b)).sum();
    let norm: f32 = want.iter().map(|b| b * b).sum();
    if norm == 0.0 {
        diff.sqrt()
    } else {
        (diff / norm).sqrt()
    }
}

pub fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

pub fn make_load_req(trace: Trace) -> LoadRequest {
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
        contract: None,
    }
}

pub fn make_frame(frame_id: u64, slot: u32, tokens: &[u32], start: u32) -> FramePacket {
    let step = Step {
        lanes: vec![Lane {
            slot,
            tokens: tokens.to_vec(),
            positions: (0..tokens.len() as u32).map(|i| start + i).collect(),
            kv: KvDelta {
                held: start,
                ..KvDelta::default()
            },
            readout: Readout::Last,
            ..Lane::default()
        }],
        ..Step::default()
    };
    let ctrl = StepControl::from_step(&step, 16);
    FramePacket {
        frame_id: FrameId(frame_id),
        wave_slot: WaveSlot(0),
        steps: vec![StepPacket {
            step,
            control: ControlPlan::Inline(ctrl),
            inbound_cells: Vec::new(),
        }],
        barrier: false,
        cleared: engine::fire::TOP_RUNG,
    }
}

pub fn run_oracle(
    whole_trace: &Trace,
    weights: &WeightFn,
    steps: &[(&[u32], u32)],
) -> Vec<BTreeMap<String, Vec<f32>>> {
    let mut fwd = Forward::new(whole_trace.clone(), None, &|name, n| weights(name, n))
        .expect("oracle forward")
        .at_context(128, 16);
    steps
        .iter()
        .map(|&(toks, start)| {
            fwd.step(toks, start, 0)
                .expect("oracle step")
                .into_iter()
                .filter_map(|o| match o.values {
                    Values::F32(v) => Some((
                        o.name,
                        if o.rows > 0 {
                            v[(o.rows - 1) * o.width..o.rows * o.width].to_vec()
                        } else {
                            Vec::new()
                        },
                    )),
                    _ => None,
                })
                .collect()
        })
        .collect()
}

pub fn moe_routed_block(
    n: &poem::Value,
    layer: u32,
    hidden: u64,
    experts: u32,
    top_k: u32,
    moe_inter: u64,
) -> poem::Value {
    let w_router = Weight::sym(
        format!("layers.{layer}.router"),
        [u64::from(experts), hidden],
        Dtype::F32,
    );
    let r_logits = ops::linear::matmul(n, &w_router);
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
    let eg = ops::linear::indexed_matmul(n, &w_gate, &routes, top_k, None);
    let eu = ops::linear::indexed_matmul(n, &w_up, &routes, top_k, None);
    let eact = ops::linear::glu(
        &eg,
        GluAct::Swiglu,
        Some(moe_inter as u32),
        Some(&eu),
        None,
        None,
    );
    let edown = ops::linear::indexed_matmul(&eact, &w_down, &routes, top_k, None);
    ops::linear::weighted_sum(&edown, &weights)
}

pub fn three_stage_trace(name: &str, emit_voxels: bool) -> Trace {
    n_layer_trace(name, 3, emit_voxels)
}

pub fn n_layer_trace(name: &str, layers: u32, emit_voxels: bool) -> Trace {
    struct NLayer(u32, bool);
    impl ForwardHybrid for NLayer {
        fn states(&self) -> StateRows {
            StateRows::new()
        }
        fn forward(&self, inputs: Input) {
            let (hidden, inter, vocab) = (16u64, 16u64, 32u64);
            let embed = Weight::sym("embed_tokens", [vocab, hidden], Dtype::F32);
            let mut h = ops::gather::embed(&inputs.tokens(), &embed, vocab as u32);
            for layer in 0..self.0 {
                let x = ops::elemwise::rmsnorm(
                    &h,
                    &Weight::sym(format!("layers.{layer}.norm"), [hidden], Dtype::F32),
                    1e-6,
                );
                let mid = ops::linear::matmul(
                    &x,
                    &w_cut(
                        format!("layers.{layer}.up"),
                        &[inter, hidden],
                        0,
                        Vec::new(),
                    ),
                );
                h = ops::elemwise::add(
                    &h,
                    &ops::linear::matmul(
                        &mid,
                        &w_cut(
                            format!("layers.{layer}.down"),
                            &[hidden, inter],
                            1,
                            Vec::new(),
                        ),
                    ),
                );
                if self.1 && layer == 0 {
                    poem::output("voxels", &h, None);
                }
            }
            poem::output(
                "logits",
                &ops::linear::lm_head(&h, &Weight::sym("lm_head", [vocab, hidden], Dtype::F32)),
                None,
            );
        }
    }
    let mut trace = poem::trace_hybrid(name, &NLayer(layers, emit_voxels), Platform::Cuda);
    promote_bf16_to_f32(&mut trace);
    trace
}
