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

/// A whole number's multiples divide by it to whole numbers, so that a floor
/// after the division (`//`) is the count, whatever the device's division
/// rounds: a stream's column by every width up to a wide row's.
#[test]
fn a_multiple_divides_to_a_whole_number() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    use backend_gpu::kernels_slang::elemwise::pointwise::binary_broadcast;
    let (rows, width) = (4096usize, 8usize);
    let times = |k: usize| (k % width + 1) as f32;
    let by: Vec<f32> = (1..=rows).map(|b| b as f32).collect();
    let xv: Vec<f32> = (0..rows * width)
        .map(|k| by[k / width] * times(k))
        .collect();
    let (x, y) = (gpu.up_f32(&xv), gpu.up_f32(&by));
    let z = gpu.up_f32(&vec![7.0; rows * width]);
    let at = |buf: u32, width: usize| Tensor::new(buf, rows as u32, width as u32, Dtype::F32);
    gpu.run(|k| {
        let (r, w, xt, yt) = (rows as u32, width as u32, at(x, width), at(y, 1));
        binary_broadcast(k, 3, xt, r, w, false, yt, r, 1, false, at(z, width))
    });
    let want: Vec<f32> = (0..rows * width).map(times).collect();
    assert_eq!(gpu.down_f32(z, rows * width), want);
}

/// `elemwise.binary` over i32 rows is whole-number arithmetic: sums and
/// products past 2^24, which an f32 rounds, negatives and the widest ones,
/// row against row, against one row, one column and one number, a value
/// against itself (a floor of zeros), and in place.
#[test]
fn a_binary_op_of_i32_rows_is_of_whole_numbers() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    use backend_gpu::kernels_slang::elemwise::pointwise::binary_broadcast;
    type Op = (u32, fn(i32, i32) -> i32);
    let ops: [Op; 5] = [
        (0, i32::wrapping_add),
        (1, i32::wrapping_sub),
        (2, i32::wrapping_mul),
        (5, i32::max),
        (6, i32::min),
    ];
    let at = |k: usize, scale: i32| {
        let edges = [0, -1, 16_777_217, -16_777_219, i32::MAX, i32::MIN + 1];
        (edges.get(k).copied()).unwrap_or((k as i32 * 7_919 - 40_000) * scale)
    };
    for (rows, width) in [(9usize, 1usize), (5, 6), (3, 7)] {
        let n = rows * width;
        let xv: Vec<i32> = (0..n).map(|k| at(k, 1_001)).collect();
        let x = gpu.up_i32(&xv);
        let int = |buf: u32, rows: usize, width: usize| {
            Tensor::new(buf, rows as u32, width as u32, Dtype::I32)
        };
        for (y_rows, y_width) in [(rows, width), (1, width), (rows, 1), (1, 1)] {
            let yv: Vec<i32> = (0..y_rows * y_width).map(|k| at(k + 2, -13)).collect();
            let y = gpu.up_i32(&yv);
            for (code, op) in ops {
                let want: Vec<i32> = (0..n)
                    .map(|k| {
                        let row = if y_rows == 1 { 0 } else { k / width };
                        let col = if y_width == 1 { 0 } else { k % width };
                        op(xv[k], yv[row * y_width + col])
                    })
                    .collect();
                let fires = |gpu: &mut Gpu, x: u32, z: u32| {
                    gpu.run(|k| {
                        let (yr, yw) = (y_rows as u32, y_width as u32);
                        let (xt, yt) = (int(x, rows, width), int(y, y_rows, y_width));
                        let (r, w, z) = (rows as u32, width as u32, int(z, rows, width));
                        binary_broadcast(k, code, xt, r, w, false, yt, yr, yw, false, z)
                    });
                    let got = gpu.down_u32(z, n);
                    got.into_iter().map(|v| v as i32).collect::<Vec<_>>()
                };
                let shape = format!("op {code}, {rows} x {width} by {y_rows} x {y_width}");
                let z = gpu.up_i32(&vec![7; n]);
                assert_eq!(fires(&mut gpu, x, z), want, "{shape}");
                let own = gpu.up_i32(&xv);
                assert_eq!(fires(&mut gpu, own, own), want, "{shape}, in place");
            }
        }
        let z = gpu.up_i32(&vec![7; n]);
        gpu.run(|k| {
            let (r, w, xt) = (rows as u32, width as u32, int(x, rows, width));
            binary_broadcast(k, 1, xt, r, w, false, xt, r, w, false, int(z, rows, width))
        });
        assert_eq!(gpu.down_u32(z, n), vec![0; n], "a floor of zeros");
    }
}
