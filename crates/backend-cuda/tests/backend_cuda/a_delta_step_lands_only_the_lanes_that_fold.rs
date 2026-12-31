//! A Kimi delta attention's step of two lanes, one folding its row and one
//! not: the unfolded lane answers as if it folded while its state stays as it
//! was to the byte, and the step after answers both as lanes that only ever
//! fired what was folded.

use super::a_gated_delta_answers_the_host_reference::{fire, halves};
use super::a_gated_delta_product_answers_the_host_reference::i32_tensor;
use crate::common::card::{read_f32, tensor, upload};
use crate::common::{Lcg, bf16_bytes, f32_bytes};
use backend_cuda::device::Buffer;
use backend_cuda::device::ctx::Context;
use backend_cuda::kernels_cuda::ssm;
use backend_cuda::kernels_cuda::tuning::Tuning;
use backend_cuda::kernels_cuda::{RecurrentPool, Segments, Snapshots, Tensor};
use poem_ir::Dtype;

const HEADS: usize = 2;

/// Slots 2 and 3 start as 0 and 1 do. Slot 1 folds a step slot 0 does not.
fn steps(device: &Context, rng: &mut Lcg, width: usize) {
    let (plane, cells) = (HEADS * width, HEADS * width * width);
    let stated = |n: usize| u32::try_from(n).unwrap();
    let half: Vec<f32> = (0..2 * cells).map(|_| 0.1 * rng.wide()).collect();
    let state = upload(&f32_bytes(&[half.clone(), half.clone()].concat()));
    let dt_bias = upload(&f32_bytes(&halves(rng, plane)));
    let a_log = upload(&f32_bytes(&halves(rng, HEADS)));
    let mut held = Vec::new();
    // Rows of two steps, slot 0's before slot 1's.
    let rows: Vec<[Vec<f32>; 3]> = (0..4)
        .map(|_| [3 * plane, plane, HEADS].map(|n| halves(rng, n)))
        .collect();
    let mut step = |lanes: &[(usize, i32)], folds: Option<&[u8]>| -> Vec<f32> {
        let of = |part: usize| {
            let rows: Vec<f32> = (lanes.iter())
                .flat_map(|&(row, _)| rows[row][part].clone())
                .collect();
            upload(&bf16_bytes(&rows))
        };
        let (n, parts) = (lanes.len(), [of(0), of(1), of(2)]);
        let y = Buffer::zeroed(4 * n * plane).expect("an output");
        let mask = folds.map(upload);
        let slots: Vec<i32> = lanes.iter().map(|&(_, slot)| slot).collect();
        let pool = RecurrentPool {
            slab: tensor(&state, 4, cells, Dtype::F32),
            slot_ids: i32_tensor(&slots, &mut held),
            slot_stride_elems: i64::try_from(cells).unwrap(),
            conv_slab: Tensor::ABSENT,
            conv_stride: 0,
            write_state: true,
            write_state_mask: (mask.as_ref())
                .map_or(Tensor::ABSENT, |mask| tensor(mask, n, 1, Dtype::U8)),
            commit_len: Tensor::ABSENT,
            begin_at: Tensor::ABSENT,
            snapshots: Snapshots::NONE,
            segments: Segments::ONE,
        };
        let _scratch = fire(|| {
            ssm::kda(
                device.ctx(),
                tensor(&parts[0], n, 3 * plane, Dtype::Bf16),
                tensor(&parts[1], n, plane, Dtype::Bf16),
                tensor(&parts[2], n, HEADS, Dtype::Bf16),
                tensor(&dt_bias, HEADS, width, Dtype::F32),
                tensor(&a_log, 1, HEADS, Dtype::F32),
                &pool,
                stated(HEADS),
                stated(width),
                1e-6,
                0.0,
                &mut tensor(&y, n, plane, Dtype::F32),
            )
        });
        device.synchronize().expect("the stream drains");
        read_f32(&y, n * plane)
    };
    let one = step(&[(0, 0), (1, 1)], Some(&[0, 1]));
    let after = read_f32(&state, 4 * cells);
    assert!(
        after[..cells] == half[..cells],
        "{width}: unfolded, yet it moved"
    );
    assert!(
        after[cells..2 * cells] != half[cells..],
        "{width}: it never folded"
    );
    let alone = step(&[(1, 3)], None);
    assert!(one[plane..] == alone, "{width}: beside an unfolded lane");
    let next = step(&[(2, 0), (3, 1)], None);
    let want = step(&[(2, 2), (3, 3)], None);
    assert!(next == want, "{width}: the step after");
    let states = read_f32(&state, 4 * cells);
    assert!(
        states[..2 * cells] == states[2 * cells..],
        "{width}: the states after"
    );
    // What an unfolded row answers is what it answers folding.
    let unfolded = step(&[(0, 0)], Some(&[0]));
    assert!(
        unfolded == step(&[(0, 0)], None),
        "{width}: an unfolded row's answer"
    );
}

#[test]
fn a_delta_step_lands_only_the_lanes_that_fold() {
    if !crate::common::require_device() {
        return;
    }
    let mut rng = Lcg(0x5eed_cafe_0dd5_ba11);
    let mut device = Context::bind(0, None).expect("the device binds");
    for fused in [false, true] {
        let stated = format!("[kernel]\nssm.kda_step_fused = {fused}\n");
        device.set_tuning(Tuning::of(&backend_cuda::chip::profile(&stated)));
        for width in [128, 64] {
            steps(&device, &mut rng, width);
        }
    }
}
