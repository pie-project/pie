//! `gather.grid_taps` over the stills of a window behind another's patches:
//! each patch taps by its own still's grid, the segments counting the fire's
//! rows and the positions the window's.

use backend_gpu::kernels_slang::Tensor;
use backend_gpu::kernels_slang::gather::pixels;
use backend_gpu::kernels_slang::tensor::Placed;
use poem_ir::{Dtype, TapKind};

use crate::gpu::Gpu;

/// The table's side, and each still's `(rows, cols)` of patches.
const SIDE: i32 = 5;
const STILLS: [(i32, i32); 3] = [(3, 3), (5, 9), (9, 2)];

#[test]
fn a_window_behind_other_patches_taps_by_its_own_stills() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    for kind in [TapKind::Corners, TapKind::CentresEdge] {
        taps(&mut gpu, kind);
    }
}

fn taps(gpu: &mut Gpu, kind: TapKind) {
    let (mut positions, mut grids, mut segments, mut want) = (vec![], vec![], vec![700], vec![]);
    for (rows, cols) in STILLS {
        grids.extend([1, rows, cols]);
        for (row, col) in (0..rows).flat_map(|r| (0..cols).map(move |c| (r, c))) {
            positions.extend([0, row, col]);
            // Each axis's place on the table: stretched corner to corner, or
            // the patch's centre held to the table's edge.
            let place = |at: i32, size: i32| match kind {
                TapKind::Corners => at as f32 * (SIDE - 1) as f32 / (size - 1) as f32,
                _ => ((at as f32 + 0.5) * SIDE as f32 / size as f32 - 0.5)
                    .clamp(0.0, (SIDE - 1) as f32),
            };
            want.push([place(row, rows), place(col, cols)]);
        }
        segments.push(segments.last().unwrap() + rows * cols);
    }
    let n = want.len();
    let t = |b: u32, r: usize, w: usize, d: Dtype| Tensor::new(b, r as u32, w as u32, d);
    let (p, g, s) = (
        gpu.up_i32(&positions),
        gpu.up_i32(&grids),
        gpu.up_i32(&segments),
    );
    let (ids, weights) = (gpu.up_i32(&vec![0; 4 * n]), gpu.up_f32(&vec![0.0; 4 * n]));
    // The first still alone, then the other two, over the planes bound whole.
    let own = (STILLS[0].0 * STILLS[0].1) as usize;
    for (still, stills, first, held) in [(0, 1, 0, own), (1, 2, own, n - own)] {
        let from = |b: u32, (at, rows): (usize, usize), w: usize, d: Dtype| -> Placed {
            (t(b, rows, w, d), (at * w) as u32).into()
        };
        let patches = (first, held);
        gpu.run(|c| {
            pixels::grid_taps(
                c,
                from(p, patches, 3, Dtype::I32),
                from(g, (still, stills), 3, Dtype::I32),
                from(s, (still, stills + 1), 1, Dtype::I32),
                kind.code(),
                SIDE as u32,
                from(ids, patches, 4, Dtype::I32),
                from(weights, patches, 4, Dtype::F32),
            )
        });
    }
    let (ids, weights) = (gpu.down_u32(ids, 4 * n), gpu.down_f32(weights, 4 * n));
    for (patch, want) in want.iter().enumerate() {
        // The taps' mean place, which a bilinear tap's is.
        let mut got = [0.0f32; 2];
        for tap in 4 * patch..4 * patch + 4 {
            got[0] += weights[tap] * (ids[tap] / SIDE as u32) as f32;
            got[1] += weights[tap] * (ids[tap] % SIDE as u32) as f32;
        }
        assert!(
            (got[0] - want[0]).abs() < 1e-4 && (got[1] - want[1]).abs() < 1e-4,
            "{kind:?}, patch {patch}: {got:?}, not {want:?}"
        );
    }
}
