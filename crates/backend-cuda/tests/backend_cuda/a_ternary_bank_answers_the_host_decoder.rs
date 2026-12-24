//! A PTQ1_0 bank (28-byte ternary blocks, their fp16 scale inline) decoded
//! on the device against the host decoder: in the dot for a decode row and a
//! few, and to a dense tile and one gemm for a prompt's many rows, over a row
//! count no whole tile of either kernel's.

use backend_cuda::device::Buffer;
use backend_cuda::kernels_cuda::Tensor;
use checkpoint::codec::ptq1_0::{BLOCK_BYTES, QK_PTQ1_0, decode_block};
use poem_ir::Dtype;

const N: usize = 21;
const K: usize = 3 * QK_PTQ1_0;

fn upload(bytes: &[u8]) -> Buffer {
    let mut buffer = Buffer::zeroed(bytes.len()).expect("a device buffer");
    buffer.write(0, bytes).expect("the bytes land");
    buffer
}

fn check(rows: usize, seed: u64, dense: bool) {
    let device = backend_cuda::device::ctx::Context::bind(0, None).expect("the device binds");
    let mut state = seed;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as u32
    };
    let mut bank = vec![0u8; N * K / QK_PTQ1_0 * BLOCK_BYTES];
    for block in bank.chunks_mut(BLOCK_BYTES) {
        for byte in &mut block[..26] {
            *byte = (next() % 243) as u8;
        }
        let scale = half::f16::from_f32(0.01 + (next() % 100) as f32 / 1000.0);
        block[26..].copy_from_slice(&scale.to_bits().to_le_bytes());
    }
    let act: Vec<half::bf16> = (0..rows * K)
        .map(|_| half::bf16::from_f32((next() % 2001) as f32 / 1000.0 - 1.0))
        .collect();
    let act_bytes: Vec<u8> = act.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect();
    let (w_buf, a_buf) = (upload(&bank), upload(&act_bytes));
    let y_buf = Buffer::zeroed(2 * rows * N).expect("an output");
    let u = |n: usize| u32::try_from(n).unwrap();
    let mut y = Tensor::new(y_buf.ptr(), u(rows), u(N), Dtype::Bf16);
    let a = Tensor::new(a_buf.ptr(), u(rows), u(K), Dtype::Bf16);
    let w = Tensor::new(w_buf.ptr(), u(N), u(K), Dtype::Ptq1_0);
    let kquant = backend_cuda::kernels_cuda::linear::kquant::matmul;
    let via_dense = backend_cuda::kernels_cuda::linear::kquant::ptq1_0_via_dense;
    let product = if dense { via_dense } else { kquant };
    // The dense path's tiles: sized by a walk, then laid.
    let _scratch = backend_cuda::sizing::laid(|| {
        product(device.ctx(), a, w, &mut y).expect("the product sizes");
    })
    .expect("the scratch is laid");
    product(device.ctx(), a, w, &mut y).expect("the product launches");
    device.synchronize().expect("the stream drains");
    let mut got = vec![0u8; 2 * rows * N];
    y_buf.read(0, &mut got).expect("the output reads");

    let row_bytes = K / QK_PTQ1_0 * BLOCK_BYTES;
    for t in 0..rows {
        for n in 0..N {
            let weights: Vec<f32> = bank[n * row_bytes..(n + 1) * row_bytes]
                .chunks(BLOCK_BYTES)
                .flat_map(decode_block)
                .collect();
            let want: f32 = (0..K).map(|k| weights[k] * act[t * K + k].to_f32()).sum();
            let at = 2 * (t * N + n);
            // Prompt and decode rows weigh each element `trit * d` alike.
            let have = half::bf16::from_bits(u16::from_le_bytes([got[at], got[at + 1]])).to_f32();
            assert!(
                (have - want).abs() <= 1e-2 * want.abs().max(0.5),
                "token {t}, row {n}: the device answers {have}, the host decoder {want}"
            );
        }
    }
}

#[test]
fn a_ternary_bank_answers_the_host_decoder() {
    if !crate::common::require_device() {
        return;
    }
    check(1, 7, false);
    check(5, 11, false);
    check(77, 13, true);
}
