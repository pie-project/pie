//! Kimi delta attention's lanes behind another window of the same fire
//! (the planes and the slot table the fire's whole) land what the lanes
//! walked as one window do: the step and the chunked walk, the outputs and
//! every slot's state.

use backend_gpu::kernels_slang::ssm::StatePool;
use backend_gpu::kernels_slang::ssm::kda::{Gates, kda, kda_chunked};
use backend_gpu::kernels_slang::{Tensor, Tier};
use poem_ir::Dtype;

use crate::gpu::{Gpu, csr_at, lane_cuts, noise, row_cuts};

const HEADS: usize = 2;
const D: usize = 32;
const PLANE: usize = HEADS * D;
const SLOTS: usize = 4;

#[test]
fn kda_lanes_behind_another_window_land_what_they_do_alone() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let t = |buf: u32, r: usize, w: usize, d: Dtype| Tensor::new(buf, r as u32, w as u32, d);
    let rows = 5;
    let mixed = t(
        gpu.up(&noise(1, rows * 3 * PLANE)).0,
        rows,
        3 * PLANE,
        Dtype::Bf16,
    );
    let gates = Gates {
        f: t(gpu.up(&noise(2, rows * PLANE)).0, rows, PLANE, Dtype::Bf16),
        b: t(gpu.up(&noise(3, rows * HEADS)).0, rows, HEADS, Dtype::Bf16),
        dt_bias: t(gpu.up_f32(&noise(4, PLANE)), 1, PLANE, Dtype::F32),
        a_log: t(gpu.up_f32(&noise(5, HEADS)), 1, HEADS, Dtype::F32),
        heads: HEADS as u32,
        head_dim: D as u32,
        norm_eps: 1e-6,
        gate_floor: 0.0,
    };
    let bank0 = noise(6, SLOTS * PLANE * D);
    // The outputs and the bank a walk lands, from a fresh bank.
    let landed = |gpu: &mut Gpu, slots: u32, fire: &dyn Fn(&Gpu, StatePool, Tensor)| {
        let bank = gpu.up_f32(&bank0);
        let y = gpu.up_f32(&vec![0.0; rows * PLANE]);
        let pool = StatePool::bank(
            t(bank, SLOTS, PLANE * D, Dtype::F32),
            t(slots, rows, 1, Dtype::U32),
        );
        fire(gpu, pool, t(y, rows, PLANE, Dtype::F32));
        (
            gpu.down_f32(y, rows * PLANE),
            gpu.down_f32(bank, bank0.len()),
        )
    };

    // The decode step: five lanes on slots 2, 0, 1, none (a padding row)
    // and 3, the second window from row 1.
    let slots = gpu.up_u32(&[2, 0, 1, u32::MAX, 3]);
    let walks: Vec<_> = row_cuts(rows as u32)
        .into_iter()
        .map(|spans| {
            landed(&mut gpu, slots, &|g, pool, y| {
                g.run(|c| {
                    for &span in &spans {
                        kda(c, Tier::Baseline, mixed, &gates, &pool, y, span)?;
                    }
                    Ok(())
                });
            })
        })
        .collect();
    assert_eq!(walks.len(), 2);
    assert_eq!(walks[1], walks[0], "the step's lanes behind another window");

    // The chunked walk: requests of two and three rows on slots 1 and 2.
    let indptr = [0i32, 2, 5];
    let slots = gpu.up_u32(&[1, 1, 2, 2, 2]);
    let mut walks = Vec::new();
    for cuts in lane_cuts(&indptr) {
        let windows: Vec<(u32, _)> = cuts
            .iter()
            .map(|(row0, csr)| (*row0, csr_at(&mut gpu, csr, 0)))
            .collect();
        walks.push(landed(&mut gpu, slots, &|g, pool, y| {
            g.run(|c| {
                for &(row0, csr) in &windows {
                    kda_chunked(c, Tier::Baseline, mixed, csr, &gates, &pool, y, row0)?;
                }
                Ok(())
            });
        }));
    }
    assert_eq!(walks.len(), 2);
    assert_eq!(
        walks[1], walks[0],
        "the chunked lanes behind another window"
    );
}
