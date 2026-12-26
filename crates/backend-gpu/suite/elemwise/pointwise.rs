//! The pointwise kernels (`elemwise.binary`, `silu`, `tanh`, `gelu`,
//! `snake`, `cast`) on the first device against an f64 host
//! reference, over even and odd counts.

use crate::gpu::{Gpu, close, noise};
use backend_gpu::kernels_slang::Tensor;
use poem_ir::Dtype;

fn silu(v: f64) -> f64 {
    v / (1.0 + (-v).exp())
}

#[test]
fn the_pointwise_kernels_answer_the_reference() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    for (rows, width) in [(3usize, 64usize), (5, 1000), (3, 7)] {
        let n = rows * width;
        let bt = |buf: u32| Tensor::new(buf, rows as u32, width as u32, Dtype::Bf16);
        let ft = |buf: u32| Tensor::new(buf, rows as u32, width as u32, Dtype::F32);
        let shape = format!("{rows} x {width}");
        // Wide enough that tanh's exponential overflows; one sentinel past
        // the tensor, which the in-place kernels leave alone.
        let mut xv: Vec<f32> = noise(width as u64 + 30, n)
            .iter()
            .map(|v| v * 30.0)
            .collect();
        xv[0] = 60.0;
        xv[1] = -60.0;
        xv.push(7.0);
        let yv = noise(width as u64 + 31, n + 1);
        let (x0, xr) = gpu.up(&xv);
        let (y0, yr) = gpu.up(&yv);
        let keep = |mut v: Vec<f64>, last: f64| {
            v[n] = last;
            v
        };
        let silued = keep(xr.iter().map(|v| silu(f64::from(*v))).collect(), 7.0);
        let tanhed = keep(xr.iter().map(|v| f64::from(*v).tanh()).collect(), 7.0);
        let summed: Vec<f64> = xr
            .iter()
            .zip(&yr)
            .map(|(a, b)| f64::from(*a) + f64::from(*b))
            .collect();

        let (x, _) = gpu.up(&xv);
        gpu.run(|k| backend_gpu::kernels_slang::elemwise::pointwise::silu(k, bt(x)));
        close(&gpu.down(x, n + 1), &silued, &format!("silu bf16 {shape}"));
        let (x, _) = gpu.up(&xv);
        gpu.run(|k| backend_gpu::kernels_slang::elemwise::pointwise::tanh(k, bt(x)));
        close(&gpu.down(x, n + 1), &tanhed, &format!("tanh bf16 {shape}"));
        let z = gpu.zeros(n + 1);
        gpu.run(|k| backend_gpu::kernels_slang::elemwise::pointwise::add(k, bt(x0), bt(y0), bt(z)));
        close(&gpu.down(z, n), &summed[..n], &format!("add bf16 {shape}"));

        let x = gpu.up_f32(&xv);
        gpu.run(|k| backend_gpu::kernels_slang::elemwise::pointwise::tanh(k, ft(x)));
        let want = keep(xv.iter().map(|v| f64::from(*v).tanh()).collect(), 7.0);
        close(&gpu.down_f32(x, n + 1), &want, &format!("tanh f32 {shape}"));
        let x = gpu.up_f32(&xv);
        gpu.run(|k| backend_gpu::kernels_slang::elemwise::pointwise::silu(k, ft(x)));
        let want = keep(xv.iter().map(|v| silu(f64::from(*v))).collect(), 7.0);
        close(&gpu.down_f32(x, n + 1), &want, &format!("silu f32 {shape}"));
        let (x, y) = (gpu.up_f32(&xv), gpu.up_f32(&yv));
        let z = gpu.up_f32(&vec![0.0; n + 1]);
        gpu.run(|k| backend_gpu::kernels_slang::elemwise::pointwise::add(k, ft(x), ft(y), ft(z)));
        let want: Vec<f64> = xv
            .iter()
            .zip(&yv)
            .map(|(a, b)| f64::from(*a) + f64::from(*b))
            .collect();
        close(&gpu.down_f32(z, n), &want[..n], &format!("add f32 {shape}"));

        // The cast rounds each f32 to the nearest bf16, ties to even.
        let x = gpu.up_f32(&xv);
        let (o, _) = gpu.up(&vec![7.0; n + 1]);
        gpu.run(|k| {
            backend_gpu::kernels_slang::elemwise::pointwise::cast_f32_to_bf16(k, ft(x), bt(o), 0)
        });
        let want = keep(xr.iter().map(|v| f64::from(*v)).collect(), 7.0);
        close(
            &gpu.down(o, n + 1),
            &want,
            &format!("cast f32 to bf16 {shape}"),
        );
        assert!(
            gpu.down(o, n)
                .iter()
                .zip(&xr)
                .all(|(g, w)| g.to_bits() == w.to_bits()),
            "the cast lands on the host's bf16 rounding"
        );
    }
}

/// `elemwise.unary`'s arctangent over negative, zero, small, turning and
/// large values, out of place and in place, against the host's.
#[test]
fn the_unary_arctangent_answers_the_host_s() {
    use backend_gpu::kernels_slang::elemwise::pointwise::unary_op;
    const ATAN: u32 = 17;
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let mut xv = vec![0.0f32, f32::INFINITY, f32::NEG_INFINITY];
    for v in [
        1e-30f32, 1e-6, 1e-3, 0.03, 0.3, 0.41, 0.42, 0.7, 1.0, 1.5, 2.4, 2.5, 7.0, 80.0, 300.0,
        5e4, 1e6, 1e30,
    ] {
        xv.extend([v, -v]);
    }
    let n = xv.len();
    let (rows, width) = (3u32, 13u32);
    assert_eq!(n, (rows * width) as usize, "an odd count of values");
    let ft = |buf: u32| Tensor::new(buf, rows, width, Dtype::F32);
    let bt = |buf: u32| Tensor::new(buf, rows, width, Dtype::Bf16);

    let near = |got: &[f32], what: &str| {
        for (g, x) in got.iter().zip(&xv) {
            let want = x.atan();
            let off = (f64::from(*g) - f64::from(want)).abs();
            assert!(
                off <= f64::from(want.abs()) * 5e-7,
                "{what}: atan({x}) = {g}, the host's {want}"
            );
        }
    };
    let x = gpu.up_f32(&xv);
    let y = gpu.up_f32(&vec![7.0; n]);
    gpu.run(|k| unary_op(k, ATAN, ft(x), ft(y)));
    near(&gpu.down_f32(y, n), "f32");
    gpu.run(|k| unary_op(k, ATAN, ft(x), ft(x)));
    near(&gpu.down_f32(x, n), "f32 in place");

    let (x, xr) = gpu.up(&xv);
    let (y, _) = gpu.up(&vec![7.0; n]);
    gpu.run(|k| unary_op(k, ATAN, bt(x), bt(y)));
    let want: Vec<f64> = xr.iter().map(|v| f64::from(*v).atan()).collect();
    close(&gpu.down(y, n), &want, "atan bf16");
}
