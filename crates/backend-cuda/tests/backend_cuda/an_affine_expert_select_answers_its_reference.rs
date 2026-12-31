//! The routed select over a 4-bit affine bank, on each kernel its routes may
//! take, against an f64 host reference: the ones that read the codes exactly
//! err as rounding the reference to bf16 does, the tensor-core one, which
//! widens each weight to bf16, by one rounding more. Over f32 rows each reads
//! the codes exactly and rounds nothing to bf16.

use super::a_gated_delta_product_answers_the_host_reference::{
    Lcg, bf16_bits, bf16_value, f32_bytes, i32_bytes, read_f32, tensor, upload,
};
use backend_cuda::device::Buffer;
use backend_cuda::device::ctx::Context;
use backend_cuda::kernels_cuda::linear::moe;
use backend_cuda::kernels_cuda::tuning::Tuning;
use backend_cuda::sizing;
use poem_ir::Dtype;

const EXPERTS: usize = 8;
const N: usize = 128;
const K: usize = 1024;
const GROUP: usize = 64;
const TOP_K: usize = 4;

/// Each output's error over the reference's rms, squared and averaged.
fn error(got: &[f64], want: &[f64]) -> f64 {
    let size: f64 = want.iter().map(|w| w * w).sum();
    let off: f64 = got.iter().zip(want).map(|(g, w)| (g - w).powi(2)).sum();
    (off / size).sqrt()
}

fn bf16(xs: impl Iterator<Item = f32>) -> Vec<u8> {
    xs.flat_map(|x| bf16_bits(x).to_le_bytes()).collect()
}

#[test]
fn an_affine_expert_select_answers_its_reference() {
    if !crate::common::require_device() {
        return;
    }
    let mut rng = Lcg(0x9e37_79b9_7f4a_7c15);
    // A group's gain, its offset and its codes, two a byte.
    let (mut scales, mut biases, mut codes) = (Vec::new(), Vec::new(), Vec::new());
    let mut weights = Vec::new();
    for _ in 0..EXPERTS * N * K / GROUP {
        let scale = bf16_value(bf16_bits(0.004 + 0.001 * rng.next()));
        let bias = bf16_value(bf16_bits(-7.5 * scale));
        scales.push(scale);
        biases.push(bias);
        for _ in 0..GROUP / 2 {
            let pair = [(); 2].map(|()| ((rng.next() + 1.0) * 8.0) as u8 & 15);
            weights.extend(pair.map(|c| f64::from(c) * f64::from(scale) + f64::from(bias)));
            codes.push(pair[0] | pair[1] << 4);
        }
    }
    let bank = |bytes: &Buffer, width| tensor(bytes, EXPERTS, width, Dtype::U8);
    let factors = 2 * N * K / GROUP;
    let codes = upload(&codes);
    let scales = upload(&bf16(scales.into_iter()));
    let biases = upload(&bf16(biases.into_iter()));
    let mut device = Context::bind(0, None).expect("the device binds");
    // The up's rows, a token's under each of its routes, and the down's, a
    // route's own: fewer than a slice of the grouped kernel's, and several.
    for (tokens, a_row) in [(6, TOP_K), (90, 1)] {
        let count = tokens * TOP_K;
        let rows = count / a_row;
        let x: Vec<f32> = (0..rows * K)
            .map(|_| bf16_value(bf16_bits(rng.next())))
            .collect();
        let routes: Vec<i32> = (0..count)
            .map(|r| i32::try_from((r / TOP_K * 5 + r % TOP_K * 3) % EXPERTS).unwrap())
            .collect();
        let mut want = Vec::new();
        for (r, &expert) in routes.iter().enumerate() {
            let x = &x[r / a_row * K..][..K];
            let expert = &weights[usize::try_from(expert).unwrap() * N * K..][..N * K];
            want.extend(expert.as_chunks::<K>().0.iter().map(|w| {
                let terms = w.iter().zip(x).map(|(w, x)| w * f64::from(*x));
                terms.sum::<f64>()
            }));
        }
        #[allow(clippy::cast_possible_truncation)]
        let rounded: Vec<f64> = (want.iter())
            .map(|&w| f64::from(bf16_value(bf16_bits(w as f32))))
            .collect();
        let floor = error(&rounded, &want);
        let wide = upload(&f32_bytes(&x));
        let (x, routes) = (upload(&bf16(x.into_iter())), upload(&i32_bytes(&routes)));
        for (words, within) in [
            ("moe.affine_grouped = false", 1.05),
            (
                "moe.affine_grouped_reuse = 0\nmoe.affine_wmma = false",
                1.05,
            ),
            ("moe.affine_grouped_reuse = 0", 1.6),
        ] {
            let chip = backend_cuda::chip::profile(&format!("[kernel]\n{words}\n"));
            device.set_tuning(Tuning::of(&chip));
            for (x, held) in [(&x, Dtype::Bf16), (&wide, Dtype::F32)] {
                let y = Buffer::zeroed(4 * count * N).expect("an output");
                let select = || {
                    moe::matmul_select_quant(
                        device.ctx(),
                        tensor(x, rows, K, held),
                        bank(&codes, N * K / 2),
                        bank(&scales, factors),
                        Some(bank(&biases, factors)),
                        tensor(&routes, tokens, TOP_K, Dtype::I32),
                        &mut tensor(&y, count, N, held),
                        moe::GroupSeat::RESIDENT,
                        moe::ExpertTable::RESIDENT,
                    )
                };
                let _scratch = sizing::laid(|| {
                    let _ = select();
                });
                select().expect("the kernel launches");
                device.synchronize().expect("the stream drains");
                let (got, most): (Vec<f64>, f64) = if held == Dtype::F32 {
                    let got = read_f32(&y, count * N);
                    (got.into_iter().map(f64::from).collect(), 1e-5)
                } else {
                    let mut bytes = vec![0u8; 2 * count * N];
                    y.read(0, &mut bytes).expect("the output reads");
                    let got = (bytes.as_chunks::<2>().0.iter())
                        .map(|&b| f64::from(bf16_value(u16::from_le_bytes(b))));
                    (got.collect(), within * floor)
                };
                let off = error(&got, &want);
                assert!(
                    off <= most,
                    "{words}, {tokens} tokens in {held:?}: off by {off:.7} of the answers' size, \
                     where {most:.7} is the most"
                );
            }
        }
    }
}
