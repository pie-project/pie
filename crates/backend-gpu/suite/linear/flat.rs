//! Kernels that launch a workgroup each so many elements of a rectangle: past
//! the 65535 one axis launches they ride a second, and each lane reads its
//! place over both.

use crate::gpu::{Gpu, noise};
use backend_gpu::kernels_slang::attn::mla;
use backend_gpu::kernels_slang::elemwise::{hc, hc_project, norm};
use backend_gpu::kernels_slang::gather::rows::merge_rows;
use backend_gpu::kernels_slang::linear::{glu, moe::combine};
use backend_gpu::kernels_slang::ssm::RowSpan;
use backend_gpu::kernels_slang::{Ctx, Error, Tensor};
use poem_ir::Dtype::{self, Bf16, F32};

/// A plane's values, its width and its element.
type Plane<'a> = (&'a [f32], usize, Dtype);

/// `elems` values of `dtype` bound as `of` states them, or zeros.
fn bound(gpu: &mut Gpu, of: Option<&[f32]>, elems: usize, dtype: Dtype) -> u32 {
    match (of, dtype) {
        (Some(values), F32) => gpu.up_f32(values),
        (Some(values), _) => gpu.up(values).0,
        (None, F32) => gpu.up_f32(&vec![0.0; elems]),
        (None, _) => gpu.zeros(elems),
    }
}

/// What `fire` lands in `out` from `ins` over `rows` rows, and over each half
/// of them, which one axis launches: the same.
fn as_its_halves(
    gpu: &mut Gpu,
    what: &str,
    rows: usize,
    ins: &[Plane],
    out: (usize, Dtype),
    fire: impl Fn(&Ctx<'_>, &[Tensor], Tensor) -> Result<(), Error>,
) {
    let mut over = |first: usize, held: usize| -> Vec<f32> {
        let ins: Vec<Tensor> = (ins.iter())
            .map(|&(values, width, dtype)| {
                let of = &values[first * width..(first + held) * width];
                let buf = bound(gpu, Some(of), of.len(), dtype);
                Tensor::new(buf, held as u32, width as u32, dtype)
            })
            .collect();
        let elems = held * out.0;
        let y = bound(gpu, None, elems, out.1);
        gpu.run(|sink| fire(sink, &ins, Tensor::new(y, held as u32, out.0 as u32, out.1)));
        match out.1 {
            F32 => gpu.down_f32(y, elems),
            _ => gpu.down(y, elems),
        }
    };
    let whole = over(0, rows);
    let halves = [over(0, rows / 2), over(rows / 2, rows / 2)].concat();
    assert!(whole.iter().any(|&v| v != 0.0), "{what}: nothing landed");
    let first = (whole.iter().zip(&halves)).position(|(w, h)| w.to_bits() != h.to_bits());
    assert_eq!(first, None, "{what}: an element of {rows} rows");
}

#[test]
fn a_flat_kernel_past_an_axis_answers_as_its_halves() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let gpu = &mut gpu;
    // A lane two elements, 256 a workgroup: more than an axis launches.
    let (rows, width) = (8_194, 4_096);
    assert!(rows * width > 65_535 * 512 && rows / 2 * width < 65_535 * 512);
    let (a, b) = (noise(1, rows * width), noise(2, rows * width));
    let (gate, weights) = (noise(3, rows), noise(4, rows));
    let (a, b) = ((&a[..], width, Bf16), (&b[..], width, Bf16));
    let out = (width, Bf16);
    as_its_halves(gpu, "gelu", rows, &[a], out, |s, x, y| {
        glu::gelu_tanh(s, x[0].into(), y.into())
    });
    as_its_halves(gpu, "geglu", rows, &[a, b], out, |s, x, y| {
        glu::geglu_tanh(s, x[0].into(), x[1].into(), y.into())
    });
    let routed = [a, (&weights[..], 1, F32)];
    as_its_halves(gpu, "routed sum", rows, &routed, out, |s, x, y| {
        combine::weighted_sum(s, x[0], x[1], y, 0)
    });
    let shared = [a, b, (&gate[..], 1, Bf16)];
    as_its_halves(gpu, "shared expert", rows, &shared, out, |s, x, y| {
        combine::sigmoid_gate_add(s, x[0], x[1], x[2], y, RowSpan::whole(y))
    });
    // The kernel's other landing lies beside: the rope half.
    let half = (width / 2, Bf16);
    as_its_halves(gpu, "mla split", rows, &[a, b], half, |s, x, y| {
        let rope = Tensor::new(x[1].buf, x[1].rows, y.width, Bf16);
        mla::split_q_b(s, x[0], 16, 128, 128, y, rope, RowSpan::whole(y))
    });
    // Four rows of `a` a row: a lane a word of them.
    let four = [(a.0, 4 * width, Bf16)];
    let merged = (4 * width, Bf16);
    as_its_halves(gpu, "merged rows", 2_048, &four, merged, |s, x, y| {
        let x = Tensor::new(x[0].buf, 4 * x[0].rows, width as u32, Bf16);
        merge_rows(s, x, 2, y)
    });

    // A workgroup a head, a mix and a stream of a row.
    let (rows, heads) = (2_050, 32);
    let (x, z) = (noise(5, rows * heads * 2), noise(6, rows * heads * 2));
    let scale = Tensor::new(gpu.up_f32(&noise(7, 2)), 1, 2, F32);
    let ins = [(&x[..], heads * 2, F32), (&z[..], heads * 2, Bf16)];
    as_its_halves(
        gpu,
        "gated norm",
        rows,
        &ins,
        (heads * 2, Bf16),
        |s, x, y| {
            norm::rmsnorm_gated(
                s,
                x[0],
                x[1],
                Some(scale),
                2,
                1e-6,
                false,
                y,
                RowSpan::whole(y),
            )
        },
    );
    let mixes = 8 * 2 + 8 * 8;
    let plane = Tensor::new(gpu.up_f32(&noise(8, mixes * 64)), mixes as u32, 64, F32);
    as_its_halves(
        gpu,
        "stream mix",
        rows,
        &[(&x[..], 64, F32)],
        (mixes, F32),
        |s, x, y| hc_project::project(s, x[0].into(), plane, 8, y.into()),
    );
    let (rows, streams) = (rows * 4, 8);
    let wide = |of| noise(of, rows * streams * 2);
    let (key, query, value) = (wide(9), wide(10), noise(11, rows * 2));
    let ins = [
        (&key[..], streams * 2, Bf16),
        (&query[..], streams * 2, Bf16),
        (&value[..], 2, Bf16),
    ];
    let out = (streams * 2, Bf16);
    as_its_halves(gpu, "stream gate", rows, &ins, out, |s, x, y| {
        hc::ple_gate(
            s,
            x[0].into(),
            x[1].into(),
            x[2].into(),
            streams as u32,
            y.into(),
        )
    });
}
