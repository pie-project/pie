//! The hyper-connection gates of the independent form against an f64 host
//! reference: a mix row holds the pre and post logits alone, each stream
//! combines with itself, and a row reads its own mixes at every row.

use backend_gpu::kernels_slang::Tensor;
use backend_gpu::kernels_slang::elemwise::hc;
use poem_ir::Dtype;

use crate::gpu::{Gpu, close, noise};

const ROWS: usize = 3;
const STREAMS: usize = 4;
const HIDDEN: usize = 128;

#[test]
fn independent_gates_read_each_row_s_own_mixes() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let t =
        |b: u32, rows: usize, width: usize, dtype| Tensor::new(b, rows as u32, width as u32, dtype);
    let (eps, alpha) = (1e-3f32, 2.0f32);
    let mixes = noise(60, ROWS * 2 * STREAMS);
    let scale = [0.7f32, -1.3];
    let base = noise(61, 2 * STREAMS);
    let (streams, s) = gpu.up(&noise(62, ROWS * STREAMS * HIDDEN));
    let (mixes_at, scale_at, base_at) = (gpu.up_f32(&mixes), gpu.up_f32(&scale), gpu.up_f32(&base));
    let post = gpu.up_f32(&[9.0; ROWS * STREAMS]);
    let comb = gpu.up_f32(&[9.0; ROWS * STREAMS * STREAMS]);
    let x = gpu.zeros(ROWS * HIDDEN);
    gpu.run(|c| {
        hc::gates(
            c,
            t(mixes_at, ROWS, 2 * STREAMS, Dtype::F32).into(),
            t(streams, ROWS, STREAMS * HIDDEN, Dtype::Bf16).into(),
            t(scale_at, 1, 2, Dtype::F32),
            t(base_at, 1, 2 * STREAMS, Dtype::F32),
            true,
            STREAMS as u32,
            eps,
            alpha,
            0,
            t(x, ROWS, HIDDEN, Dtype::Bf16).into(),
            t(post, ROWS, STREAMS, Dtype::F32).into(),
            t(comb, ROWS, STREAMS * STREAMS, Dtype::F32).into(),
        )
    });
    let gate = |row: usize, at: usize| {
        let logit = f64::from(mixes[row * 2 * STREAMS + at]) * f64::from(scale[at / STREAMS])
            + f64::from(base[at]);
        1.0 / (1.0 + (-logit).exp())
    };
    let (mut want_x, mut want_post, mut want_comb) = (Vec::new(), Vec::new(), Vec::new());
    for row in 0..ROWS {
        want_x.extend((0..HIDDEN).map(|c| {
            (0..STREAMS)
                .map(|m| {
                    (gate(row, m) + f64::from(eps)) * f64::from(s[(row * STREAMS + m) * HIDDEN + c])
                })
                .sum::<f64>()
        }));
        want_post.extend(
            (0..STREAMS).map(|m| gate(row, STREAMS + m) * f64::from(alpha) + f64::from(eps)),
        );
        want_comb.extend((0..STREAMS * STREAMS).map(|at| {
            if at / STREAMS == at % STREAMS {
                1.0
            } else {
                0.0
            }
        }));
    }
    close(&gpu.down(x, ROWS * HIDDEN), &want_x, "the mixed streams");
    close(
        &gpu.down_f32(post, ROWS * STREAMS),
        &want_post,
        "the post gate",
    );
    let landed = gpu.down_f32(comb, ROWS * STREAMS * STREAMS);
    close(&landed, &want_comb, "the combine");
}

/// A row's streams normed, mixed, gated, folded and collapsed: rows in two
/// windows over planes bound whole, the second behind the first's, land bit
/// for bit what they land in one.
#[test]
fn streams_land_in_windows_what_they_land_whole() {
    use backend_gpu::kernels_slang::elemwise::hc_project;
    use backend_gpu::kernels_slang::tensor::Placed;
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    const WIDE: usize = STREAMS * HIDDEN;
    const MIX: usize = 2 * STREAMS + STREAMS * STREAMS;
    let t = |b: u32, rows: usize, width: usize, d| Tensor::new(b, rows as u32, width as u32, d);
    let (bf16, f32) = (Dtype::Bf16, Dtype::F32);
    let (x, hyper) = (gpu.up(&noise(63, ROWS * HIDDEN)).0, noise(64, ROWS * WIDE));
    let streams = gpu.up(&hyper).0;
    let logits = gpu.up(&noise(68, ROWS * STREAMS)).0;
    let plane = t(gpu.up_f32(&noise(65, MIX * WIDE)), MIX, WIDE, f32);
    let trunk = t(gpu.up_f32(&noise(66, STREAMS * WIDE)), STREAMS, WIDE, f32);
    let scale = t(gpu.up_f32(&[0.7, -1.3, 0.4]), 1, 3, f32);
    let base = t(gpu.up_f32(&noise(67, MIX)), 1, MIX, f32);
    let m = STREAMS as u32;
    let landed = [vec![(0, ROWS)], vec![(0, 1), (1, ROWS - 1)]].map(|windows| {
        let floats = |gpu: &mut Gpu, width: usize| gpu.up_f32(&vec![0.0; ROWS * width]);
        let [normed, mixes, post, comb, last] =
            [WIDE, MIX, STREAMS, STREAMS * STREAMS, STREAMS].map(|width| floats(&mut gpu, width));
        let [input, folded, down, spread, mixed, gated] =
            [HIDDEN, WIDE, HIDDEN, WIDE, HIDDEN, WIDE].map(|width| gpu.zeros(ROWS * width));
        let injected = gpu.up(&hyper).0;
        for (first, rows) in windows {
            let of = |b: u32, width: usize, d| -> Placed {
                (t(b, rows, width, d), (first * width) as u32).into()
            };
            let own = of(streams, WIDE, bf16);
            let row = of(x, HIDDEN, bf16);
            let (norm, mix) = (of(normed, WIDE, f32), of(mixes, MIX, f32));
            let (after, both) = (of(post, STREAMS, f32), of(comb, STREAMS * STREAMS, f32));
            gpu.run(|c| hc::rmsnorm_f32(c, own, 1e-6, norm));
            gpu.run(|c| hc_project::project(c, norm, plane, m, mix));
            gpu.run(|c| {
                let to = of(input, HIDDEN, bf16);
                hc::gates(
                    c, mix, own, scale, base, false, m, 1e-3, 2.0, 3, to, after, both,
                )
            });
            gpu.run(|c| hc::fold(c, row, own, after, both, of(folded, WIDE, bf16)));
            gpu.run(|c| hc_project::project(c, norm, trunk, m, of(last, STREAMS, f32)));
            gpu.run(|c| {
                let to = of(down, HIDDEN, bf16);
                hc::collapse(c, of(last, STREAMS, f32), own, scale, base, m, 1e-3, to)
            });
            gpu.run(|c| hc::expand(c, row, m, of(spread, WIDE, bf16)));
            gpu.run(|c| hc::mix(c, own, of(spread, WIDE, bf16), m, of(mixed, HIDDEN, bf16)));
            gpu.run(|c| hc::ple_gate(c, own, own, row, m, of(gated, WIDE, bf16)));
            gpu.run(|c| {
                hc::inject(
                    c,
                    row,
                    of(logits, STREAMS, bf16),
                    m,
                    of(injected, WIDE, bf16),
                )
            });
        }
        let halves = [
            (input, HIDDEN),
            (folded, WIDE),
            (down, HIDDEN),
            (spread, WIDE),
            (mixed, HIDDEN),
            (gated, WIDE),
            (injected, WIDE),
        ]
        .map(|(b, width)| gpu.down(b, ROWS * width));
        let floats = [(mixes, MIX), (post, STREAMS), (comb, STREAMS * STREAMS)]
            .map(|(b, width)| gpu.down_f32(b, ROWS * width));
        (halves, floats)
    });
    for of in landed[0].0.iter().chain(&landed[0].1) {
        assert!(of.iter().any(|v| *v != 0.0), "nothing landed");
        assert!(of.iter().all(|v| v.is_finite()), "not a number landed");
    }
    assert_eq!(landed[0], landed[1]);
}
