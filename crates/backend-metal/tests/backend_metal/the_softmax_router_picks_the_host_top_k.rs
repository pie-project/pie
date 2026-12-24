#![cfg(target_vendor = "apple")]

//! Pins the softmax router (`router_topk`, plain and scaled) to a host top-k:
//! each row's experts ranked by score, the lowest-numbered first among equal
//! scores, and their weights the softmax over the chosen (or over every
//! expert), times the expert's scale where one is given, of bf16 logits and of
//! f32 ones. Expert counts that
//! are and are not whole simdgroups, fan-outs from 1 to the most it stages,
//! and rows of many tied scores.

use crate::common::bf16;
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::Tensor;
use backend_metal::kernels_metal::encode::{Arg, Encode, Fire, Grid};
use poem_ir::Dtype;

fn seen(v: f32) -> f32 {
    f32::from_bits(v.to_bits() & 0xFFFF_0000)
}

#[test]
fn the_softmax_router_picks_the_host_top_k() {
    let _device = crate::device_alone();
    let Ok(device) = Context::bind() else {
        eprintln!("not asked: no Metal device");
        return;
    };
    let pipelines = Pipelines::new();
    let rows = 5u32;
    let mut failures = Vec::new();
    for experts in [8u32, 60, 128, 256, 512, 1000] {
        for top_k in [1u32, 2, 8, 32] {
            if top_k > experts {
                continue;
            }
            for over_all in [0u32, 1] {
                for (scaled, wide) in [(false, false), (true, false), (false, true)] {
                    let mut logits = Vec::new();
                    let mut scores = Vec::new();
                    let mut state = u64::from(experts * 131 + top_k * 7 + over_all);
                    for r in 0..rows {
                        for e in 0..experts {
                            state = state
                                .wrapping_mul(6_364_136_223_846_793_005)
                                .wrapping_add(1_442_695_040_888_963_407);
                            // Row 1 draws from 4 values: ties everywhere.
                            let span = if r == 1 { 4 } else { 4096 };
                            let v = ((state >> 33) % span) as f32 / span as f32 * 8.0 - 4.0;
                            let _ = e;
                            if wide {
                                logits.extend(v.to_le_bytes());
                            } else {
                                logits.extend(bf16(v));
                            }
                            scores.push(if wide { v } else { seen(v) });
                        }
                    }
                    let scale: Vec<f32> = (0..experts)
                        .map(|e| seen(0.5 + (e % 7) as f32 * 0.25))
                        .collect();
                    let scale_bytes: Vec<u8> = scale.iter().flat_map(|s| bf16(*s)).collect();

                    let handles = Handles::new();
                    let mut lb = Buffer::zeroed(&device, logits.len() as u64).expect("logits");
                    lb.write(0, &logits).expect("write");
                    let mut sb = Buffer::zeroed(&device, scale_bytes.len() as u64).expect("scale");
                    sb.write(0, &scale_bytes).expect("write");
                    let ib = Buffer::zeroed(&device, u64::from(rows * top_k) * 4).expect("ids");
                    let wb = Buffer::zeroed(&device, u64::from(rows * top_k) * 4).expect("weights");
                    let h = |b: &Buffer| handles.bind(b, 0, b.bytes()).expect("a handle");
                    let (hl, hs, hi, hw) = (h(&lb), h(&sb), h(&ib), h(&wb));

                    let frame = device.frame().expect("a frame");
                    let sink = Sink::new(&device, &frame, &pipelines, &handles);
                    let lanes = experts.min(1024).div_ceil(32) * 32;
                    let entry = if scaled {
                        "router_topk_scaled_f32w_bfloat16"
                    } else if wide {
                        "router_topk_f32w_float32"
                    } else {
                        "router_topk_f32w_bfloat16"
                    };
                    let scale_arg = if scaled {
                        Tensor::new(hs, 1, experts, Dtype::Bf16).arg()
                    } else {
                        sink.absent().expect("absent")
                    };
                    sink.fire(
                        Fire::at("linear/moe/route.metal", entry)
                            .apply(Grid::of([lanes, rows, 1], [lanes, 1, 1])),
                        &[
                            Tensor::new(
                                hl,
                                rows,
                                experts,
                                if wide { Dtype::F32 } else { Dtype::Bf16 },
                            )
                            .arg(),
                            Tensor::new(hi, rows, top_k, Dtype::I32).arg_mut(),
                            Tensor::new(hw, rows, top_k, Dtype::F32).arg_mut(),
                            scale_arg,
                            experts.arg(),
                            top_k.arg(),
                            over_all.arg(),
                            experts.arg(),
                        ],
                    )
                    .expect("the router");
                    frame.commit().expect("commit");
                    let ids: Vec<i32> = handles
                        .read(hi, u64::from(rows * top_k) * 4)
                        .expect("read")
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| i32::from_le_bytes(*c))
                        .collect();
                    let weights: Vec<f32> = handles
                        .read(hw, u64::from(rows * top_k) * 4)
                        .expect("read")
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| f32::from_le_bytes(*c))
                        .collect();

                    for r in 0..rows as usize {
                        let row = &scores[r * experts as usize..(r + 1) * experts as usize];
                        let mut order: Vec<usize> = (0..experts as usize).collect();
                        order.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
                        let chosen = &order[..top_k as usize];
                        let mx = row.iter().copied().fold(f32::MIN, f32::max);
                        let denom: f64 = if over_all == 1 {
                            row.iter().map(|&s| f64::from(s - mx).exp()).sum()
                        } else {
                            chosen.iter().map(|&e| f64::from(row[e] - mx).exp()).sum()
                        };
                        for (j, &e) in chosen.iter().enumerate() {
                            let at = r * top_k as usize + j;
                            let mut want = f64::from(row[e] - mx).exp() / denom;
                            if scaled {
                                want *= f64::from(scale[e]);
                            }
                            let got_id = ids[at];
                            let got_w = f64::from(weights[at]);
                            if (got_id != e as i32 || (got_w - want).abs() > 1e-4 * want.max(1e-3))
                                && failures.len() < 16
                            {
                                failures.push(format!(
                                    "{entry} experts {experts} top {top_k} all {over_all} \
                                     row {r} pick {j}: want {e} ({want:.6}) got {got_id} \
                                     ({got_w:.6})"
                                ));
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "the router misses the host top-k:\n  {}",
        failures.join("\n  ")
    );
}
