#![cfg(feature = "device")]
//! `attn.dense` over one stream's lanes where another stream's lane comes
//! first in the fire: the selection's lane bounds count its rows packed, so
//! its rows are packed, read between them, and laid back where the fire has
//! them. An image lane, then two text lanes (the fire lays the
//! image class's rows first), each text lane's rows attending its own:
//! against the host, at a head the tensor-core kernel takes (64) and one the
//! plain kernel takes (128). An attending lane's answer is bit for bit the
//! same whatever the lane in front holds, the lane behind it holds, or the
//! fire before it held.

use crate::common_dit::{Lcg, Rig, WIDTH, Weights, attach, bf, lane, matmul_bf16};
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Value, Weight, fact, ops};
use poem_ir::InputAxis;

struct Behind {
    head_dim: u32,
}

impl ForwardHybrid for Behind {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        inputs
            .recorder()
            .declare_switch("stream", &["text", "image"]);
        let text = fact::switch_is("stream", "text");
        let attending = inputs.on(text.clone());
        let x = inputs.input("latents", Dtype::Bf16, InputAxis::Row, WIDTH, None);
        let hd = self.head_dim;
        let w = |name: &str, out: u32, inner: u32| {
            Weight::sym(name, [u64::from(out), u64::from(inner)], Dtype::Bf16)
        };
        let perm = attending.row_permutation();
        let x_att = ops::gather::pack_rows(&x.on(text.clone()), &perm);
        let q = ops::linear::matmul(&x_att, &w("q", hd, WIDTH));
        let k = ops::linear::matmul(&x_att, &w("k", hd, WIDTH));
        let v = ops::linear::matmul(&x_att, &w("v", hd, WIDTH));
        let o = ops::attn::dense(
            &q,
            &k,
            &v,
            &attending.lane_indptr(),
            hd,
            1.0 / (hd as f32).sqrt(),
        );
        let o = ops::gather::unpack_rows(&o, &perm);
        let y_att = ops::linear::matmul(&o, &w("o", WIDTH, hd));
        let x_front = x.on(!text);
        let out = Value::merge(vec![ops::elemwise::add(&x_front, &x_front), y_att]);
        poem::output("velocity", &out, None);
    }
}

fn rows_of(rng: &mut Lcg, rows: u32) -> Vec<f32> {
    (0..rows * WIDTH).map(|_| bf(rng.unit())).collect()
}

/// An attending lane's answer on the host: its own rows' attention, projected
/// back, added to the latent it was fed.
fn reference(weights: &Weights, hd: usize, x: &[f32]) -> Vec<f32> {
    let width = WIDTH as usize;
    let rows = x.len() / width;
    let q = matmul_bf16(x, rows, width, weights.get("q"), hd);
    let k = matmul_bf16(x, rows, width, weights.get("k"), hd);
    let v = matmul_bf16(x, rows, width, weights.get("v"), hd);
    let scale = 1.0 / (hd as f32).sqrt();
    let mut o = vec![0f32; rows * hd];
    for i in 0..rows {
        let scores: Vec<f32> = (0..rows)
            .map(|j| (0..hd).map(|d| q[i * hd + d] * k[j * hd + d]).sum::<f32>() * scale)
            .collect();
        let peak = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let weights: Vec<f32> = scores.iter().map(|s| (s - peak).exp()).collect();
        let mass: f32 = weights.iter().sum();
        for d in 0..hd {
            let acc: f32 = (0..rows).map(|j| weights[j] / mass * v[j * hd + d]).sum();
            o[i * hd + d] = bf(acc);
        }
    }
    let y = matmul_bf16(&o, rows, hd, weights.get("o"), width);
    y.iter().zip(x).map(|(y, x)| y + x).collect()
}

#[test]
fn a_selection_s_dense_attention_keeps_to_its_own_lanes_past_another_stream_s() {
    if !crate::common::require_device() {
        return;
    }
    for head_dim in [64u32, 128] {
        let plan = poem::trace_hybrid("behind", &Behind { head_dim }, Platform::Cuda);
        let weights = Weights::random(&plan, 11);
        let mut rig = Rig::load_plan(plan, &weights, 32, vec![32]);
        let (text_rows, first_rows, second_rows) = (5u32, 7u32, 9u32);
        let (ht, h1, h2) = (
            rig.lane(text_rows),
            rig.lane(first_rows),
            rig.lane(second_rows),
        );
        let mut rng = Lcg::seeded(u64::from(head_dim));
        let (t_a, t_b) = (rows_of(&mut rng, text_rows), rows_of(&mut rng, text_rows));
        let (p1, p2) = (
            rows_of(&mut rng, first_rows),
            rows_of(&mut rng, second_rows),
        );
        let (p1_b, p2_b) = (
            rows_of(&mut rng, first_rows),
            rows_of(&mut rng, second_rows),
        );
        // Fires the front lane and both attending lanes with these rows; each
        // lane's answer.
        let fire = |rig: &mut Rig, t: &[f32], a: &[f32], b: &[f32]| -> [Vec<f32>; 3] {
            for (h, x) in [(&ht, t), (&h1, a), (&h2, b)] {
                rig.publish(h.instance, 0, x);
            }
            let lanes = vec![
                lane(rig, 0, &ht, "image", 0),
                lane(rig, 1, &h1, "text", 1),
                lane(rig, 2, &h2, "text", 2),
            ];
            rig.fire(lanes, vec![attach(0, &ht), attach(1, &h1), attach(2, &h2)]);
            [ht.instance, h1.instance, h2.instance].map(|instance| rig.take(instance, 3))
        };
        let base = fire(&mut rig, &t_a, &p1, &p2);
        let text_want: Vec<f32> = t_a.iter().map(|x| 3.0 * x).collect();
        for (got, want, what) in [
            (&base[0], &text_want, "the front lane"),
            (
                &base[1],
                &reference(&weights, head_dim as usize, &p1),
                "the first attending lane",
            ),
            (
                &base[2],
                &reference(&weights, head_dim as usize, &p2),
                "the second attending lane",
            ),
        ] {
            assert_eq!(got.len(), want.len(), "{what}: rows");
            for (i, (g, w)) in got.iter().zip(want).enumerate() {
                assert!(
                    (g - w).abs() <= 4e-2 * w.abs().max(1.0),
                    "head {head_dim}: {what}, row {}, column {}: {g}, where its own rows' \
                     attention makes {w}",
                    i / WIDTH as usize,
                    i % WIDTH as usize
                );
            }
        }
        // Another lane in front: the attending lanes' bits stand.
        let other_text = fire(&mut rig, &t_b, &p1, &p2);
        // Another lane behind: the first attending lane's bits stand.
        let other_behind = fire(&mut rig, &t_a, &p1, &p2_b);
        // Another fire before: the attending lanes' bits stand.
        let _ = fire(&mut rig, &t_b, &p1_b, &p2_b);
        let after_another = fire(&mut rig, &t_a, &p1, &p2);
        for (got, which, what) in [
            (
                &other_text[1],
                &base[1],
                "the first attending lane beside another front lane",
            ),
            (
                &other_text[2],
                &base[2],
                "the second attending lane beside another front lane",
            ),
            (
                &other_behind[1],
                &base[1],
                "the first attending lane before another lane",
            ),
            (
                &after_another[1],
                &base[1],
                "the first attending lane after another fire",
            ),
            (
                &after_another[2],
                &base[2],
                "the second attending lane after another fire",
            ),
        ] {
            let same = got
                .iter()
                .zip(which)
                .all(|(a, b)| a.to_bits() == b.to_bits());
            assert!(same, "head {head_dim}: {what} moved");
        }
    }
}
