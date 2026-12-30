//! The norm kernels on the first device (a software one such as
//! lavapipe will do) against an f64 host reference: each variant the IR's
//! `elemwise.rmsnorm` folds, over rows wider and narrower than a workgroup.

use crate::gpu::{Gpu, close, noise};
use backend_gpu::kernels_slang::Tensor;
use poem_ir::Dtype;

/// `x / rms(x)` over each `run`-wide slice, times `scale(i)` at column `i`
/// of the row.
fn reference(
    x: &[f32],
    width: usize,
    run: usize,
    eps: f32,
    scale: impl Fn(usize) -> f64,
) -> Vec<f64> {
    let mut out = vec![0.0; x.len()];
    for (r, row) in x.chunks_exact(width).enumerate() {
        for (g, slice) in row.chunks_exact(run).enumerate() {
            let ms = slice.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / run as f64;
            let inv = 1.0 / (ms + f64::from(eps)).sqrt();
            for (i, v) in slice.iter().enumerate() {
                let col = g * run + i;
                out[r * width + col] = f64::from(*v) * inv * scale(col);
            }
        }
    }
    out
}

/// A learned plane of `values` on the device as `of` holds them, and what it
/// holds.
fn plane(gpu: &mut Gpu, values: Vec<f32>, of: Dtype) -> (u32, Vec<f32>) {
    if of == Dtype::F32 {
        (gpu.up_f32(&values), values)
    } else {
        gpu.up(&values)
    }
}

/// A slang case: its name, the run it norms over, the scale at a column.
type Case<'a> = (&'a str, usize, Box<dyn Fn(usize) -> f64 + 'a>);

#[test]
fn the_norms_answer_the_reference() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let eps = 1e-6;
    for ((rows, width, head), of) in [(3usize, 64usize, 16usize), (5, 4096, 128), (2, 2560, 256)]
        .into_iter()
        .flat_map(|shape| [(shape, Dtype::Bf16), (shape, Dtype::F32)])
    {
        let n = rows * width;
        let (x, xv) = gpu.up(&noise(rows as u64 * 31 + width as u64, n));
        let (w, wv) = plane(&mut gpu, noise(width as u64, width), of);
        let (hw, hwv) = plane(&mut gpu, noise(head as u64 + 7, head), of);
        let shape = format!("{rows} x {width}, planes {of:?}");

        // The same norms from the one Slang tree (kernels-slang), on the
        // same device.
        use backend_gpu::kernels_slang::elemwise::norm as slang;
        let st = |buf: u32, rows: usize, width: usize| {
            backend_gpu::kernels_slang::Tensor::new(buf, rows as u32, width as u32, Dtype::Bf16)
        };
        let learned = |buf: u32, width: usize| Tensor::new(buf, 1, width as u32, of);
        let cases: [Case<'_>; 6] = [
            ("rmsnorm", width, Box::new(|c| f64::from(wv[c]))),
            ("rmsnorm +1", width, Box::new(|c| 1.0 + f64::from(wv[c]))),
            (
                "rmsnorm per head",
                head,
                Box::new(|c| f64::from(hwv[c % head])),
            ),
            (
                "rmsnorm per head +1",
                head,
                Box::new(|c| 1.0 + f64::from(hwv[c % head])),
            ),
            (
                "rmsnorm grouped +1",
                head,
                Box::new(|c| 1.0 + f64::from(wv[c])),
            ),
            ("rmsnorm no scale", head, Box::new(|_| 1.0)),
        ];
        for (i, (what, run, scale)) in cases.iter().enumerate() {
            let y = gpu.zeros(n);
            let (xs, ys) = (st(x, rows, width), st(y, rows, width));
            gpu.run(|s| match i {
                0 => slang::rmsnorm(
                    s,
                    xs,
                    learned(w, width),
                    eps,
                    ys,
                    backend_gpu::kernels_slang::ssm::RowSpan::whole(xs),
                ),
                1 => slang::rmsnorm_plus_one(
                    s,
                    xs,
                    learned(w, width),
                    eps,
                    ys,
                    backend_gpu::kernels_slang::ssm::RowSpan::whole(xs),
                ),
                2 => slang::rmsnorm_per_head(
                    s,
                    xs,
                    learned(hw, head),
                    head as u32,
                    eps,
                    ys,
                    backend_gpu::kernels_slang::ssm::RowSpan::whole(xs),
                ),
                3 => slang::rmsnorm_per_head_plus_one(
                    s,
                    xs,
                    learned(hw, head),
                    head as u32,
                    eps,
                    ys,
                    backend_gpu::kernels_slang::ssm::RowSpan::whole(xs),
                ),
                4 => slang::rmsnorm_grouped_plus_one(
                    s,
                    xs,
                    learned(w, width),
                    head as u32,
                    eps,
                    ys,
                    backend_gpu::kernels_slang::ssm::RowSpan::whole(xs),
                ),
                _ => slang::rmsnorm_no_scale(
                    s,
                    xs,
                    head as u32,
                    eps,
                    ys,
                    backend_gpu::kernels_slang::ssm::RowSpan::whole(xs),
                ),
            });
            close(
                &gpu.down(y, n),
                &reference(&xv, width, *run, eps, scale),
                &format!("{what} {shape}"),
            );
        }
    }
}

/// `(x - mean) / sqrt(var + eps)` over each row, times `w` plus `b` when given.
fn layernorm_reference(
    x: &[f32],
    width: usize,
    eps: f32,
    affine: Option<(&[f32], &[f32])>,
) -> Vec<f64> {
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks_exact(width) {
        let mean = row.iter().map(|v| f64::from(*v)).sum::<f64>() / width as f64;
        let var = row
            .iter()
            .map(|v| (f64::from(*v) - mean).powi(2))
            .sum::<f64>()
            / width as f64;
        let inv = 1.0 / (var + f64::from(eps)).sqrt();
        for (c, v) in row.iter().enumerate() {
            let n = (f64::from(*v) - mean) * inv;
            out.push(match affine {
                Some((w, b)) => n * f64::from(w[c]) + f64::from(b[c]),
                None => n,
            });
        }
    }
    out
}

#[test]
fn the_layernorms_answer_the_reference() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let eps = 1e-5;
    for ((rows, width), of) in [(3usize, 64usize), (5, 1000), (2, 4096)]
        .into_iter()
        .flat_map(|shape| [(shape, Dtype::Bf16), (shape, Dtype::F32)])
    {
        let n = rows * width;
        let bt = |buf: u32, rows: usize| Tensor::new(buf, rows as u32, width as u32, Dtype::Bf16);
        // Off-centre rows, so a missed mean shows.
        let xv: Vec<f32> = noise(width as u64 + 7, n).iter().map(|v| v + 1.5).collect();
        let (x, xr) = gpu.up(&xv);
        let (w, wr) = plane(&mut gpu, noise(width as u64 + 8, width), of);
        let (b, br) = plane(&mut gpu, noise(width as u64 + 9, width), of);
        let learned = |buf: u32| Tensor::new(buf, 1, width as u32, of);
        let shape = format!("{rows} x {width}, planes {of:?}");
        let want = layernorm_reference(&xr, width, eps, Some((&wr, &br)));
        let y = gpu.zeros(n);
        gpu.run(|s| {
            backend_gpu::kernels_slang::elemwise::norm::layernorm(
                s,
                bt(x, rows),
                learned(w),
                learned(b),
                eps,
                bt(y, rows),
                backend_gpu::kernels_slang::ssm::RowSpan::whole(bt(x, rows)),
            )
        });
        close(&gpu.down(y, n), &want, &format!("layernorm {shape}"));
        let want = layernorm_reference(&xr, width, eps, None);
        let y = gpu.zeros(n);
        gpu.run(|s| {
            backend_gpu::kernels_slang::elemwise::norm::layernorm_no_scale(
                s,
                bt(x, rows),
                eps,
                bt(y, rows),
                backend_gpu::kernels_slang::ssm::RowSpan::whole(bt(x, rows)),
            )
        });
        close(
            &gpu.down(y, n),
            &want,
            &format!("layernorm no scale {shape}"),
        );
    }
    for (rows, width) in [(3usize, 7usize), (4, 1001)] {
        let n = rows * width;
        let ft = |buf: u32| Tensor::new(buf, rows as u32, width as u32, Dtype::F32);
        let xv: Vec<f32> = noise(width as u64 + 10, n)
            .iter()
            .map(|v| v - 0.75)
            .collect();
        let x = gpu.up_f32(&xv);
        let y = gpu.zeros(2 * n);
        gpu.run(|s| {
            backend_gpu::kernels_slang::elemwise::norm::layernorm_no_scale(
                s,
                ft(x),
                eps,
                ft(y),
                backend_gpu::kernels_slang::ssm::RowSpan::whole(ft(x)),
            )
        });
        let want = layernorm_reference(&xv, width, eps, None);
        close(
            &gpu.down_f32(y, n),
            &want,
            &format!("layernorm no scale f32 {rows} x {width}"),
        );
    }
}

/// A window's first row is a row, as every windowed kernel reads it (a
/// pass's `WINDOW`): a norm over rows `1..` of three leaves row 0 and lands
/// each of the others as the whole-row norm does. Read as an element, the
/// window normed the first row's tail and the next row's head.
#[test]
fn a_windowed_norm_lands_from_its_first_row() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    use backend_gpu::kernels_slang::elemwise::norm as slang;
    use backend_gpu::kernels_slang::ssm::RowSpan;
    let (rows, width, head, eps) = (3usize, 64usize, 16usize, 1e-5f32);
    let n = rows * width;
    let (x, xv) = gpu.up(&noise(41, n));
    let (hw, hwv) = gpu.up(&noise(43, head));
    let st = |buf: u32, rows: usize, width: usize| {
        Tensor::new(buf, rows as u32, width as u32, Dtype::Bf16)
    };
    let xs = st(x, rows, width);
    let window = RowSpan {
        row0: 1,
        rows: rows as u32 - 1,
    };
    let past_row0 = |mut want: Vec<f64>| {
        want[..width].fill(0.0);
        want
    };
    let y = gpu.zeros(n);
    gpu.run(|s| {
        slang::rmsnorm_per_head(
            s,
            xs,
            st(hw, 1, head),
            head as u32,
            eps,
            st(y, rows, width),
            window,
        )
    });
    close(
        &gpu.down(y, n),
        &past_row0(reference(&xv, width, head, eps, |c| {
            f64::from(hwv[c % head])
        })),
        "windowed rmsnorm per head",
    );
    let y = gpu.zeros(n);
    gpu.run(|s| slang::rmsnorm_no_scale(s, xs, head as u32, eps, st(y, rows, width), window));
    close(
        &gpu.down(y, n),
        &past_row0(reference(&xv, width, head, eps, |_| 1.0)),
        "windowed rmsnorm no scale",
    );
    let y = gpu.zeros(n);
    gpu.run(|s| slang::layernorm_no_scale(s, xs, eps, st(y, rows, width), window));
    close(
        &gpu.down(y, n),
        &past_row0(layernorm_reference(&xv, width, eps, None)),
        "windowed layernorm no scale",
    );
}

/// A per-head RMS norm of more runs than one dimension launches (4,095
/// rows of 32 heads: 131,040 workgroups, a text encoder's queries at a top
/// of 4,096): its runs ride y, each normed as the reference, and the
/// workgroups past the last write nothing.
#[test]
fn a_per_head_norm_past_one_dimension_of_workgroups_answers_the_reference() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    use backend_gpu::kernels_slang::elemwise::norm as slang;
    use backend_gpu::kernels_slang::ssm::RowSpan;
    let (rows, head, heads, eps) = (4095usize, 4usize, 32usize, 1e-6f32);
    let width = head * heads;
    let n = rows * width;
    let (x, xv) = gpu.up(&noise(47, n));
    let (hw, hwv) = gpu.up(&noise(53, head));
    let st = |buf: u32, rows: usize, width: usize| {
        Tensor::new(buf, rows as u32, width as u32, Dtype::Bf16)
    };
    let xs = st(x, rows, width);
    // One row past the output's rows, kept zero: no idle workgroup writes.
    let y = gpu.zeros(n + width);
    gpu.run(|s| {
        slang::rmsnorm_per_head(
            s,
            xs,
            st(hw, 1, head),
            head as u32,
            eps,
            st(y, rows, width),
            RowSpan::whole(xs),
        )
    });
    let got = gpu.down(y, n + width);
    close(
        &got[..n],
        &reference(&xv, width, head, eps, |c| f64::from(hwv[c % head])),
        "rmsnorm per head, 131040 runs",
    );
    assert!(
        got[n..].iter().all(|&v| v == 0.0),
        "the workgroups past the last run write nothing"
    );
}

/// Two lanes' rows in one plane, each normed by its own window as a fire
/// of two classes is: one past one dimension of workgroups (3,000 rows of
/// 32 heads, 96,000 runs) beside one within it (1,095 rows), in either
/// order. Each window lands its own rows as the reference, from its first
/// row, and leaves the other lane's rows as they were.
#[test]
fn a_folded_norm_lands_its_own_window_beside_another_lane_in_either_order() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    use backend_gpu::kernels_slang::elemwise::norm as slang;
    use backend_gpu::kernels_slang::ssm::RowSpan;
    let (wide, narrow, head, heads, eps) = (3000usize, 1095usize, 4usize, 32usize, 1e-6f32);
    let width = head * heads;
    let rows = wide + narrow;
    let n = rows * width;
    let (x, xv) = gpu.up(&noise(61, n));
    let (hw, hwv) = gpu.up(&noise(67, head));
    let st = |buf: u32, rows: usize, width: usize| {
        Tensor::new(buf, rows as u32, width as u32, Dtype::Bf16)
    };
    let want = reference(&xv, width, head, eps, |c| f64::from(hwv[c % head]));
    for order in [[wide, narrow], [narrow, wide]] {
        let y = gpu.zeros(n);
        let mut row0 = 0usize;
        for (at, &lane) in order.iter().enumerate() {
            let span = RowSpan {
                row0: row0 as u32,
                rows: lane as u32,
            };
            gpu.run(|s| {
                slang::rmsnorm_per_head(
                    s,
                    st(x, rows, width),
                    st(hw, 1, head),
                    head as u32,
                    eps,
                    st(y, rows, width),
                    span,
                )
            });
            let got = gpu.down(y, n);
            let (from, to) = (row0 * width, (row0 + lane) * width);
            close(
                &got[from..to],
                &want[from..to],
                &format!("rmsnorm per head, lane {at} of {order:?} rows"),
            );
            // The rows no window has normed yet are as they were.
            assert!(
                got[to..].iter().all(|&v| v == 0.0),
                "lane {at} of {order:?} rows writes past its window"
            );
            assert!(
                at > 0 || got[..from].iter().all(|&v| v == 0.0),
                "lane {at} of {order:?} rows writes before its window"
            );
            row0 += lane;
        }
    }
}

/// Rows standardized by a bias and a scale at their own element, or both in
/// f32: there by digits a bf16 drops. Rows of odd width start or end inside a
/// word, `lead` halves into the first, and the values about them are kept.
#[test]
fn rows_are_standardized_by_the_planes_digits() {
    use backend_gpu::kernels_slang::elemwise::norm::standardize;

    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    for (width, lead, rows) in [
        (2usize, 0usize, 1usize),
        (16, 0, 3),
        (514, 0, 5),
        (3, 0, 1),
        (3, 0, 34),
        (3, 1, 1),
        (3, 1, 34),
    ] {
        for wide in [false, true] {
            let even = width.next_multiple_of(2);
            let (mut bias, mut scale) = (noise(3, even), noise(5, even));
            let n = rows * width;
            let size = (lead + n + 1).next_multiple_of(2);
            let mut held = noise(7, size);
            let mut plane = |values: &mut Vec<f32>, about: f32, by: f32| {
                if !wide {
                    let (plane, held) = gpu.up(values);
                    *values = held;
                    return plane;
                }
                values.iter_mut().for_each(|v| *v = about + *v * by);
                gpu.up_u32(&values.iter().map(|v| v.to_bits()).collect::<Vec<_>>())
            };
            let b = plane(&mut bias, 1.0, 1.0 / 1024.0);
            let s = plane(&mut scale, 1024.0, 1.0);
            if wide {
                // What is left of a one once most of it is taken off.
                held.fill(1.0);
            }
            let (out, x) = gpu.up(&held);
            let from = gpu.window(out, 0, lead + n);
            let of = if wide { Dtype::F32 } else { Dtype::Bf16 };
            let at = |buf, rows: usize, of| Tensor::new(buf, rows as u32, width as u32, of);
            gpu.run(|c| {
                let y = at(from, rows, Dtype::Bf16);
                standardize(c, at(b, 1, of), at(s, 1, of), (y, lead as u32))
            });
            let want: Vec<f64> = (0..n)
                .map(|i| {
                    let (x, c) = (f64::from(x[lead + i]), i % width);
                    (x - f64::from(bias[c])) * f64::from(scale[c])
                })
                .collect();
            let what = format!("{rows} rows of {width} {lead} halves in, planes {of:?}");
            let got = gpu.down(out, size);
            assert!(got.iter().all(|v| v.is_finite()), "{what}");
            close(&got[lead..lead + n], &want, &what);
            assert_eq!(got[..lead], x[..lead], "before {what}");
            assert_eq!(got[lead + n..], x[lead + n..], "past {what}");
        }
    }
}

/// A launch that binds a plane of another element than its kernel reads is
/// refused by the kernel, the binding and both elements, fired or named: an
/// f32 weight where bf16 pairs are read would scale by its halves, and say
/// nothing.
#[test]
fn a_plane_of_another_element_than_its_kernel_reads_is_refused_by_name() {
    use backend_gpu::kernels_slang::{Arg, Ctx, Error, Fire, Target};
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let target = if crate::backend::SPIRV {
        Target::Spirv
    } else {
        Target::Wgsl
    };
    let t = |buf, dtype| Tensor::new(buf, 1, 16, dtype);
    let (halves, words) = (gpu.zeros(16), gpu.up_f32(&[1.0; 16]));
    let norm = |c: &Ctx<'_>| -> Result<(), Error> {
        let (x, y) = (t(halves, Dtype::Bf16), t(halves, Dtype::Bf16));
        c.fire(
            Fire::at("elemwise/norm.slang", "elemwise_norm_rms_bf16"),
            &[x.arg(), t(words, Dtype::F32).arg(), y.arg_mut()],
        )
    };
    let cast = |c: &Ctx<'_>| -> Result<(), Error> {
        let (x, y) = (t(halves, Dtype::Bf16), t(halves, Dtype::Bf16));
        c.fire(
            Fire::at(
                "elemwise/pointwise.slang",
                "elemwise_pointwise_cast_f32_to_bf16",
            ),
            &[x.arg(), y.arg_mut(), 16u32.arg(), 0u32.arg(), 0u32.arg()],
        )
    };
    let names = backend_gpu::naming::Names::new(target);
    // Named by a host that picks among kernels by a fire's rows, too.
    let picked = backend_gpu::kernels_slang::Naming::either(
        &names,
        &[Fire::at("elemwise/norm.slang", "elemwise_norm_rms_bf16")],
        &[t(halves, Dtype::Bf16).arg(), t(words, Dtype::F32).arg()],
    );
    for (refused, said) in [
        (picked, "`w` is bound F32 values"),
        (gpu.fires(|c| norm(c)), "`w` is bound F32 values"),
        (norm(&names), "`w` is bound F32 values"),
        (gpu.fires(|c| cast(c)), "`x` is bound Bf16 values"),
        (cast(&names), "`x` is bound Bf16 values"),
    ] {
        let refused = refused.expect_err("another element").to_string();
        assert!(refused.contains(said), "{refused}");
    }
    assert!(names.is_empty(), "a refused launch names no kernel");
}
