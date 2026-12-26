//! Pointwise activations and binaries against host references.

use backend_xla::bench::{Bench, assert_close, round_bf16};
use backend_xla::lower::stablehlo::elemwise::act;
use dtype::Dtype;

fn data(n: usize, seed: u32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let h = (i as u32)
                .wrapping_mul(2_654_435_761)
                .wrapping_add(seed.wrapping_mul(40503));
            round_bf16(((h >> 8) % 2000) as f32 / 1000.0 - 1.0)
        })
        .collect()
}

fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

fn erf(x: f32) -> f32 {
    // Abramowitz–Stegun 7.1.26 in f64: 1.5e-7, far under bf16.
    let x = f64::from(x);
    let t = 1.0 / (1.0 + 0.327_591_1 * x.abs());
    let y = 1.0
        - (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736) * t
            + 0.254_829_592)
            * t
            * (-x * x).exp();
    (x.signum() * y) as f32
}

#[test]
fn activations_and_binaries_answer_the_host() {
    let (rows, width) = (5u32, 72u32);
    let xs: Vec<f32> = data((rows * width) as usize, 1)
        .iter()
        .map(|v| round_bf16(v * 4.0))
        .collect();
    let ys = data((rows * width) as usize, 2);
    let mut b = Bench::new();
    let x = b.bf16(rows, width, &xs);
    let y = b.bf16(rows, width, &ys);
    let outs: Vec<_> = (0..6).map(|_| b.zeros(Dtype::Bf16, rows, width)).collect();
    let xf = b.f32(rows, width, &xs);
    let of = b.zeros(Dtype::F32, rows, width);
    if !b
        .run(|ctx| {
            backend_xla::lower::lower(ctx, |l| {
                let x_v = l.read(x)?;
                let o_o = outs[0];
                let v = act::silu(l.f(), x_v, o_o.landing())?;
                l.land(o_o, v)
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let x_v = l.read(x)?;
                let o_o = outs[1];
                let v = act::tanh(l.f(), x_v, o_o.landing())?;
                l.land(o_o, v)
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let x_v = l.read(x)?;
                let o_o = outs[2];
                let v = act::gelu_tanh(l.f(), x_v, o_o.landing())?;
                l.land(o_o, v)
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let x_v = l.read(x)?;
                let o_o = outs[3];
                let v = act::gelu_erf(l.f(), x_v, o_o.landing())?;
                l.land(o_o, v)
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let x_v = l.read(x)?;
                let y_v = l.read(y)?;
                let o_z = outs[4];
                let v = act::add(l.f(), x_v, y_v, o_z.landing())?;
                l.land(o_z, v)
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let x_v = l.read(x)?;
                let y_v = l.read(y)?;
                let o_z = outs[5];
                let v = act::mul(l.f(), x_v, y_v, o_z.landing())?;
                l.land(o_z, v)
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let x_v = l.read(xf)?;
                let o_o = of;
                let v = act::silu(l.f(), x_v, o_o.landing())?;
                l.land(o_o, v)
            })
        })
        .unwrap()
    {
        return;
    }
    let k = (2.0f32 / std::f32::consts::PI).sqrt();
    let fs: [Box<dyn Fn(f32, f32) -> f32>; 6] = [
        Box::new(|v, _| v * sigmoid(v)),
        Box::new(|v, _| v.tanh()),
        Box::new(move |v, _| 0.5 * v * (1.0 + (k * (v + 0.044715 * v * v * v)).tanh())),
        Box::new(|v, _| 0.5 * v * (1.0 + erf(v / std::f32::consts::SQRT_2))),
        Box::new(|v, w| v + w),
        Box::new(|v, w| v * w),
    ];
    for (o, f) in outs.iter().zip(&fs) {
        let want: Vec<f32> = xs
            .iter()
            .zip(&ys)
            .map(|(&v, &w)| round_bf16(f(v, w)))
            .collect();
        assert_close(&b.read_f32(*o), &want, 1e-2, 1e-2);
    }
    let want: Vec<f32> = xs.iter().map(|&v| v * sigmoid(v)).collect();
    assert_close(&b.read_f32(of), &want, 1e-5, 1e-5);
}

/// A binary's operand spread over its result: `g` values a row each over
/// its own `width / g` adjacent columns, and a vector declared `[width]`
/// laid as an `[width, 1]` column (a weight's) over the columns, here at as
/// many rows as columns, where its handle alone would read a value a row.
#[test]
fn a_binary_operand_spreads_by_groups_and_by_its_declared_columns() {
    use backend_xla::lower::stablehlo::elemwise::spread::spread;
    let (rows, width, g) = (8u32, 8u32, 2u32);
    let xs = data((rows * width) as usize, 3);
    let gs = data((rows * g) as usize, 4);
    let cs = data(width as usize, 5);
    let mut b = Bench::new();
    let x = b.f32(rows, width, &xs);
    let grouped = b.f32(rows, g, &gs);
    let column = b.f32(width, 1, &cs);
    let by_group = b.zeros(Dtype::F32, rows, width);
    let by_column = b.zeros(Dtype::F32, rows, width);
    let (r, w) = (i64::from(rows), i64::from(width));
    if !b
        .run(|ctx| {
            backend_xla::lower::lower(ctx, |l| {
                let x_v = l.read(x)?;
                let g_v = l.read(grouped)?;
                let s = spread(l.f(), g_v.val, r, w, None, true, "elemwise.binary")?;
                let v = l.f().mul(x_v.val, s)?;
                l.land(by_group, v)
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let x_v = l.read(x)?;
                let c_v = l.read(column)?;
                let s = spread(l.f(), c_v.val, r, w, Some(w), true, "elemwise.binary")?;
                let v = l.f().sub(x_v.val, s)?;
                l.land(by_column, v)
            })
        })
        .unwrap()
    {
        return;
    }
    let rep = (width / g) as usize;
    let at = |i: usize| (i / width as usize, i % width as usize);
    let want_group: Vec<f32> = (0..xs.len())
        .map(|i| {
            let (row, col) = at(i);
            xs[i] * gs[row * g as usize + col / rep]
        })
        .collect();
    let want_column: Vec<f32> = (0..xs.len()).map(|i| xs[i] - cs[at(i).1]).collect();
    assert_close(&b.read_f32(by_group), &want_group, 1e-6, 1e-6);
    assert_close(&b.read_f32(by_column), &want_column, 1e-6, 1e-6);
}

/// A declared vector shorter than its row is repeated along it where the op
/// tiles it, and refused where it does not; a plane carved for more rows or
/// fewer is read at its first; a capped F32 row: the host's answers.
#[test]
fn a_short_vector_tiles_its_row_and_a_wider_plane_is_read_at_its_first_rows() {
    use backend_xla::bench::{Bench, assert_close};
    use backend_xla::lower::stablehlo::attn::paged::logit_softcap;
    use backend_xla::lower::stablehlo::elemwise::spread::{first_rows, spread};
    use dtype::Dtype;
    let (rows, width, n) = (3usize, 12usize, 4usize);
    let gains: Vec<f32> = (0..n).map(|i| i as f32 - 1.5).collect();
    let plane: Vec<f32> = (0..5 * width).map(|i| i as f32 * 0.5 - 7.0).collect();
    let mut b = Bench::new();
    let g = b.f32(n as u32, 1, &gains);
    let p = b.f32(5, width as u32, &plane);
    let (r, w) = (rows as u32, width as u32);
    let [tiled, fewer, capped] = [(); 3].map(|()| b.zeros(Dtype::F32, r, w));
    let more = b.zeros(Dtype::F32, 7, w);
    if !b
        .run(|ctx| {
            backend_xla::lower::lower(ctx, |l| {
                let (gv, pv) = (l.read(g)?, l.read(p)?);
                let along = Some(n as i64);
                let (rows, width) = (rows as i64, width as i64);
                assert!(spread(l.f(), gv.val, rows, width, along, false, "select").is_err());
                let v = spread(l.f(), gv.val, rows, width, along, true, "binary")?;
                l.land(tiled, v)?;
                let v = first_rows(l.f(), pv.val, rows)?;
                l.land(fewer, v)?;
                let v = first_rows(l.f(), pv.val, 7)?;
                l.land(more, v)
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let x = l.read(fewer)?;
                let v = logit_softcap(l.f(), x, 3.0)?;
                l.land(capped, v)
            })
        })
        .unwrap()
    {
        return;
    }
    let want: Vec<f32> = (0..rows * width).map(|i| gains[i % width % n]).collect();
    assert_eq!(b.read_f32(tiled), want);
    assert_eq!(b.read_f32(fewer), plane[..rows * width]);
    let zeros = vec![0.0f32; 2 * width];
    assert_eq!(b.read_f32(more), [plane.clone(), zeros].concat());
    let want: Vec<f32> = plane[..rows * width]
        .iter()
        .map(|x| 3.0 * (x / 3.0).tanh())
        .collect();
    assert_close(&b.read_f32(capped), &want, 1e-5, 1e-5);
}

/// The arctangent over its whole range, signs and the ends included.
#[test]
fn an_arctangent_answers_the_host() {
    let xs: Vec<f32> = [0.0, 1e-4, 0.3, 1.0, 2.5, 40.0, 1e6, f32::INFINITY]
        .into_iter()
        .flat_map(|v| [v, -v])
        .collect();
    let mut b = Bench::new();
    let x = b.f32(4, 4, &xs);
    let y = b.zeros(dtype::Dtype::F32, 4, 4);
    if !b
        .run(|ctx| {
            backend_xla::lower::lower(ctx, |l| {
                let v = l.read(x)?.val;
                let v = l.f().atan(v)?;
                l.land(y, v)
            })
        })
        .unwrap()
    {
        return;
    }
    let want: Vec<f32> = xs.iter().map(|v| v.atan()).collect();
    assert_close(&b.read_f32(y), &want, 1e-6, 1e-6);
}
