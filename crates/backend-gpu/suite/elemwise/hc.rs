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
            t(mixes_at, ROWS, 2 * STREAMS, Dtype::F32),
            t(streams, ROWS, STREAMS * HIDDEN, Dtype::Bf16),
            t(scale_at, 1, 2, Dtype::F32),
            t(base_at, 1, 2 * STREAMS, Dtype::F32),
            true,
            STREAMS as u32,
            eps,
            alpha,
            0,
            t(x, ROWS, HIDDEN, Dtype::Bf16),
            t(post, ROWS, STREAMS, Dtype::F32),
            t(comb, ROWS, STREAMS * STREAMS, Dtype::F32),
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
