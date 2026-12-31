//! The packed rows of a lane's group read by each of its rows
//! (`gather.group_first`, `gather.group_rows`), over windows of the rows
//! bound whole: the second starts behind the first's.

use backend_gpu::kernels_slang::Tensor;
use backend_gpu::kernels_slang::conv::rule;
use backend_gpu::kernels_slang::tensor::Placed;
use poem_ir::Dtype;

use crate::gpu::Gpu;

/// A row's lane (one none), a lane's group (one none), and the packed rows
/// each group starts at, the second group's none.
const LANES: [i32; 7] = [0, 0, 1, -1, 2, 3, 3];
const GROUPS: [i32; 4] = [2, 0, -1, 1];
const STARTS: [i32; 4] = [0, 2, 2, 5];
const WIDE: usize = 3;

#[test]
fn a_windows_rows_read_their_own_groups() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let t = |b: u32, r: usize, w: usize, d: Dtype| Tensor::new(b, r as u32, w as u32, d);
    let packed: Vec<f32> = (0..5 * WIDE).map(|i| 1.0 + i as f32).collect();
    let (x, csr) = (gpu.up_f32(&packed), gpu.up_i32(&STARTS));
    let (groups, lanes) = (gpu.up_i32(&GROUPS), gpu.up_i32(&LANES));
    let rows = LANES.len();
    let first = gpu.up_f32(&vec![-1.0; rows * WIDE]);
    let count = gpu.up_f32(&vec![-1.0; rows]);
    let (csr, groups) = (t(csr, 4, 1, Dtype::I32), t(groups, 4, 1, Dtype::I32));
    for (at, held) in [(0, 3), (3, rows - 3)] {
        let from =
            |b: u32, w: usize, d: Dtype| -> Placed { (t(b, held, w, d), (at * w) as u32).into() };
        let own = from(lanes, 1, Dtype::I32);
        let (y, n) = (from(first, WIDE, Dtype::F32), from(count, 1, Dtype::F32));
        gpu.run(|c| rule::group_first(c, t(x, 5, WIDE, Dtype::F32), csr, groups, own, y));
        gpu.run(|c| rule::group_rows(c, csr, groups, own, n));
    }
    let (mut firsts, mut counts) = (Vec::new(), Vec::new());
    for lane in LANES {
        let group = usize::try_from(lane).ok().map_or(-1, |lane| GROUPS[lane]);
        let held =
            usize::try_from(group).map_or(0..0, |g| STARTS[g] as usize..STARTS[g + 1] as usize);
        counts.push(held.len() as f32);
        for column in 0..WIDE {
            firsts.push(
                held.clone()
                    .next()
                    .map_or(0.0, |row| packed[row * WIDE + column]),
            );
        }
    }
    assert_eq!(
        gpu.down_f32(first, rows * WIDE),
        firsts,
        "each row's group's first"
    );
    assert_eq!(
        gpu.down_f32(count, rows),
        counts,
        "each row's group's count"
    );
}
