//! The short conv (`ConvOut::Residual`, its input added back, and
//! `ConvOut::Plain`, the conv alone) on the device against a host
//! reference: a decode step (a lane a row) and a prompt (each lane's rows in
//! order, an empty lane among them), with and without each row's own taps,
//! over bf16 state rows named out of order. Outputs and carried states are
//! compared. The plain conv's taps are a tenth of its input's, as LFM3's are:
//! the sum less its input would not pass.

use backend_cuda::device::Buffer;
use backend_cuda::kernels_cuda::{RaggedTensor, RecurrentPool, Segments, Snapshots, Tensor};
use poem_ir::Dtype;

const K: usize = 4;
const SLOTS: usize = 3;

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        #[allow(clippy::cast_precision_loss)]
        let unit = (self.0 >> 40) as f32 / (1u64 << 24) as f32;
        2.0 * unit - 1.0
    }
}

fn bf16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

fn bf16_value(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// `n` bf16 draws of `scale`: their bits and values.
fn draw(rng: &mut Lcg, n: usize, scale: f32) -> (Vec<u16>, Vec<f32>) {
    let bits: Vec<u16> = (0..n).map(|_| bf16_bits(rng.next() * scale)).collect();
    let values = bits.iter().map(|&b| bf16_value(b)).collect();
    (bits, values)
}

fn upload(bits: &[u16]) -> Buffer {
    let bytes: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
    let mut buffer = Buffer::zeroed(bytes.len().max(16)).expect("a device buffer");
    buffer.write(0, &bytes).expect("the bytes land");
    buffer
}

fn upload_i32(xs: &[i32]) -> Buffer {
    let bytes: Vec<u8> = xs.iter().flat_map(|x| x.to_le_bytes()).collect();
    let mut buffer = Buffer::zeroed(bytes.len().max(16)).expect("a device buffer");
    buffer.write(0, &bytes).expect("the bytes land");
    buffer
}

fn read_bf16(buffer: &Buffer, n: usize) -> Vec<f32> {
    let mut bytes = vec![0u8; 2 * n];
    buffer.read(0, &mut bytes).expect("the buffer reads");
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| bf16_value(u16::from_le_bytes(b)))
        .collect()
}

fn tensor(buf: &Buffer, rows: usize, width: usize, dtype: Dtype) -> Tensor {
    Tensor::new(
        buf.ptr(),
        u32::try_from(rows).unwrap(),
        u32::try_from(width).unwrap(),
        dtype,
    )
}

/// Lanes of `lens` rows over `slots`: (step, adds_input, channels, groups of own taps).
fn check(lens: Option<&[usize]>, slots: &[i32], adds_input: bool, c: usize, groups: usize) {
    let device = backend_cuda::device::ctx::Context::bind(0, None).expect("the device binds");
    let mut rng = Lcg(0x5eed ^ (c as u64) ^ ((groups as u64) << 8) ^ u64::from(adds_input));
    let lane_rows: Vec<usize> = lens.map_or_else(|| vec![1; slots.len()], <[usize]>::to_vec);
    let rows: usize = lane_rows.iter().sum();
    let taps_scale = if adds_input { 0.6 } else { 0.06 };
    let (x_bits, x) = draw(&mut rng, rows * c, 2.0);
    let (w_bits, w) = draw(&mut rng, c * K, taps_scale);
    let (own_bits, own) = draw(&mut rng, rows * groups.max(1) * K, taps_scale);
    let (s_bits, s0) = draw(&mut rng, SLOTS * K * c, 1.0);

    let x_buf = upload(&x_bits);
    let w_buf = upload(&w_bits);
    let own_buf = upload(&own_bits);
    let s_buf = upload(&s_bits);
    let ids_buf = upload_i32(slots);
    let y_buf = upload(&vec![0u16; rows * c]);
    let mut indptr = vec![0i32];
    for &len in &lane_rows {
        indptr.push(indptr.last().copied().unwrap_or(0) + i32::try_from(len).unwrap());
    }
    let indptr_buf = upload_i32(&indptr);
    let pool = RecurrentPool {
        slab: Tensor::ABSENT,
        slot_ids: tensor(&ids_buf, slots.len(), 1, Dtype::I32),
        slot_stride_elems: 0,
        conv_slab: tensor(&s_buf, SLOTS, K * c, Dtype::Bf16),
        conv_stride: i64::try_from(K * c).unwrap(),
        write_state: true,
        write_state_mask: Tensor::ABSENT,
        commit_len: Tensor::ABSENT,
        begin_at: Tensor::ABSENT,
        fused_decay: false,
        snapshots: Snapshots::NONE,
        segments: Segments::ONE,
    };
    let xt = tensor(&x_buf, rows, c, Dtype::Bf16);
    let wt = tensor(&w_buf, c, K, Dtype::Bf16);
    let coeff = tensor(&own_buf, rows, groups * K, Dtype::Bf16);
    let mut y = tensor(&y_buf, rows, c, Dtype::Bf16);
    let ragged = RaggedTensor {
        data: xt,
        indptr: tensor(&indptr_buf, slots.len() + 1, 1, Dtype::I32),
    };
    use backend_cuda::kernels_cuda::ssm;
    let ctx = device.ctx();
    match (lens.is_some(), groups > 0) {
        (false, false) => ssm::short_conv(ctx, xt, wt, &pool, K as u32, adds_input, &mut y),
        (false, true) => {
            ssm::short_conv_own(ctx, xt, wt, coeff, &pool, K as u32, adds_input, &mut y)
        }
        (true, false) => {
            ssm::short_conv_chunked(ctx, ragged, wt, &pool, K as u32, adds_input, &mut y)
        }
        (true, true) => {
            ssm::short_conv_own_chunked(ctx, ragged, wt, coeff, &pool, K as u32, adds_input, &mut y)
        }
    }
    .expect("the conv launches");
    device.synchronize().expect("the stream drains");

    // Each lane's window: its slot's K rows, then its own rows, each row's
    // sum over the window's last K.
    let mut want_y = vec![0f32; rows * c];
    let mut want_s = s0.clone();
    let mut row = 0;
    for (lane, &len) in lane_rows.iter().enumerate() {
        let slot = usize::try_from(slots[lane]).unwrap();
        let slab = &mut want_s[slot * K * c..(slot + 1) * K * c];
        for _ in 0..len {
            for ch in 0..c {
                let mut window: Vec<f32> = (1..K).map(|k| slab[k * c + ch]).collect();
                window.push(x[row * c + ch]);
                let acc: f32 = (0..K)
                    .map(|k| {
                        let own_tap = if groups > 0 {
                            own[(row * groups + ch / (c / groups)) * K + k]
                        } else {
                            0.0
                        };
                        window[k] * (w[ch * K + k] + own_tap)
                    })
                    .sum();
                want_y[row * c + ch] = if adds_input {
                    acc + x[row * c + ch]
                } else {
                    acc
                };
                for (k, v) in window.into_iter().enumerate() {
                    slab[k * c + ch] = v;
                }
            }
            row += 1;
        }
    }
    let what = format!(
        "{} {}, {c} channels, {groups} groups of own taps",
        if lens.is_some() { "prompt" } else { "step" },
        if adds_input {
            "with its input"
        } else {
            "alone"
        }
    );
    for (at, (g, want)) in read_bf16(&y_buf, rows * c).iter().zip(&want_y).enumerate() {
        assert!(
            (g - want).abs() <= 1e-2 * want.abs().max(0.05),
            "{what}: output {at}: {g} where the host answers {want}"
        );
    }
    for (at, (g, want)) in read_bf16(&s_buf, want_s.len())
        .iter()
        .zip(&want_s)
        .enumerate()
    {
        assert!(
            (g - want).abs() <= 1e-6,
            "{what}: state {at}: {g} where the host carries {want}"
        );
    }
}

#[test]
fn a_short_conv_answers_the_host_reference() {
    if !crate::common::require_device() {
        return;
    }
    for adds_input in [true, false] {
        for c in [6usize, 256] {
            check(None, &[2, 0, 1], adds_input, c, 0);
            check(Some(&[5, 0, 3]), &[1, 2, 0], adds_input, c, 0);
        }
        check(None, &[2, 0], adds_input, 256, 8);
        check(Some(&[3, 20]), &[0, 2], adds_input, 256, 8);
    }
}
