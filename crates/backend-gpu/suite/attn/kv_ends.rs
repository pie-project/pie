//! `attn.kv_ends` against a host reference, exact.

use backend_gpu::kernels_slang::Tensor;
use backend_gpu::kernels_slang::attn::kv_ends::kv_ends;
use backend_gpu::kernels_slang::ssm::RowSpan;
use poem_ir::Dtype;

use crate::gpu::Gpu;

/// A row's lane's last key: the one before the count the lane holds, none (-1)
/// for a lane of none and a row of no lane.
fn reference(lane: i32, kv_len: &[i32]) -> i32 {
    usize::try_from(lane).map_or(-1, |lane| kv_len[lane] - 1)
}

#[test]
fn kv_ends_answers_the_reference_window_by_window() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    const HELD: i32 = -9;
    let kv_len = [17, 0, 4096, 1];
    let lanes: Vec<i32> = [vec![0; 3], vec![1], vec![2; 300], vec![-1; 2], vec![3]].concat();
    let rows = lanes.len();
    let plane = |buf, rows: usize| Tensor::new(buf, rows as u32, 1, Dtype::I32);
    let of_row = plane(gpu.up_i32(&lanes), rows);
    let lens = plane(gpu.up_i32(&kv_len), kv_len.len());
    let want: Vec<i32> = lanes.iter().map(|&l| reference(l, &kv_len)).collect();
    // The fire whole, and two classes' windows of it in either order.
    for order in [
        vec![(0, rows)],
        vec![(0, 5), (5, rows)],
        vec![(5, rows), (0, 5)],
    ] {
        let ends = gpu.up_i32(&vec![HELD; rows + 1]);
        let mut landed = vec![HELD; rows + 1];
        for &(first, end) in &order {
            let span = RowSpan {
                row0: first as u32,
                rows: (end - first) as u32,
            };
            gpu.run(|c| kv_ends(c, of_row, lens, plane(ends, rows), span));
            landed[first..end].copy_from_slice(&want[first..end]);
            let got: Vec<i32> = (gpu.down_u32(ends, rows + 1).into_iter())
                .map(u32::cast_signed)
                .collect();
            assert_eq!(got, landed, "{order:?}, at {first}");
        }
    }
}
