#![cfg(target_vendor = "apple")]
//! The short conv (`ssm.short_conv`, no activation, its input added back or
//! the conv alone) answers a running reference: each lane's rows convolved from its carried state as a decode
//! runs them, a prompt's rows at once and a step's one, with and without each
//! row's own taps (Inkling 2's dynamic conv, a run of taps for each of
//! `groups` runs of channels), and the state each lane carries out.

use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::ssm;
use backend_metal::kernels_metal::tensor::{RaggedTensor, RecurrentPool};
use backend_metal::kernels_metal::{StateMap, Tensor};
use poem_ir::{ConvOut, Dtype};

const WIDTH: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Form {
    Step,
    Prompt,
    /// A buffering fire's, its lanes carrying no row and committing all.
    Committed,
    Verify,
}

fn unit(at: u64) -> f32 {
    let mut x = at.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x1234_5678_9ABC_DEF0;
    x ^= x >> 33;
    x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    ((x >> 32) as u32 as f32 / u32::MAX as f32) * 2.0 - 1.0
}

fn bf(v: f32) -> f32 {
    let bits = v.to_bits();
    f32::from_bits(((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) << 16)
}

fn bf_bytes(v: &[f32]) -> Vec<u8> {
    v.iter()
        .flat_map(|f| ((f.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

/// Each lane's conv from its carried state, the taps a row's own added per
/// group where given; and the state each lane carries out.
fn reference(
    x: &[f32],
    weight: &[f32],
    coeff: Option<(&[f32], usize)>,
    state: &[f32],
    spans: &[usize],
    channels: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut y = vec![0.0f32; x.len()];
    let mut out = state.to_vec();
    let mut begin = 0;
    for (lane, &span) in spans.iter().enumerate() {
        let slab = lane * WIDTH * channels;
        for c in 0..channels {
            let mut window: Vec<f32> = (0..WIDTH).map(|s| state[slab + s * channels + c]).collect();
            for t in 0..span {
                let row = begin + t;
                window.remove(0);
                window.push(x[row * channels + c]);
                let mut acc = 0.0f32;
                for k in 0..WIDTH {
                    let mut w = weight[c * WIDTH + k];
                    if let Some((own, groups)) = coeff {
                        w += own[(row * groups + c / (channels / groups)) * WIDTH + k];
                    }
                    acc += window[k] * w;
                }
                y[row * channels + c] = acc;
            }
            for (s, v) in window.iter().enumerate() {
                out[slab + s * channels + c] = *v;
            }
        }
        begin += span;
    }
    (y, out)
}

#[test]
fn every_short_conv_row_and_carried_state_answers_a_running_reference() {
    let _device = crate::device_alone();
    let Ok(device) = Context::bind() else {
        return;
    };
    let handles = Handles::new();
    let pipelines = Pipelines::new();
    let upload = |bytes: &[u8]| {
        let mut buffer = Buffer::zeroed(&device, bytes.len() as u64).expect("a plane");
        buffer.write(0, bytes).expect("upload");
        buffer
    };
    for (channels, spans, groups, form, adds_input) in [
        (2304usize, vec![5usize], 0usize, Form::Prompt, true),
        (1024, vec![3, 20, 1], 8, Form::Prompt, true),
        (2304, vec![1, 1, 1], 0, Form::Step, true),
        (1024, vec![1, 1], 8, Form::Step, true),
        (2048, vec![3, 20, 1], 0, Form::Prompt, false),
        (2048, vec![1, 1, 1], 0, Form::Step, false),
        (2048, vec![3, 20, 1], 0, Form::Committed, true),
        (2048, vec![3, 20, 1], 0, Form::Committed, false),
        (2048, vec![3, 20, 1], 0, Form::Verify, true),
        (2048, vec![3, 20, 1], 0, Form::Verify, false),
    ] {
        // A conv landed alone is about a tenth of its input here, as LFM3's
        // are: `conv(x) + x` less `x` keeps too few of its bits.
        let taps = if adds_input { 0.6 } else { 0.06 };
        let rows: usize = spans.iter().sum();
        let lanes = spans.len();
        let x: Vec<f32> = (0..rows * channels)
            .map(|at| bf(unit(at as u64) * 2.0))
            .collect();
        let weight: Vec<f32> = (0..channels * WIDTH)
            .map(|at| bf(unit(at as u64 ^ 0x77) * taps))
            .collect();
        let own: Vec<f32> = (0..rows * groups.max(1) * WIDTH)
            .map(|at| bf(unit(at as u64 ^ 0x99) * 0.4))
            .collect();
        let state: Vec<f32> = (0..lanes * WIDTH * channels)
            .map(|at| unit(at as u64 ^ 0x5151))
            .collect();
        let coeff = (groups > 0).then_some((own.as_slice(), groups));
        let (conv, want_state) = reference(&x, &weight, coeff, &state, &spans, channels);

        let mut indptr = vec![0i32];
        let mut slots: Vec<u32> = Vec::new();
        for (lane, &span) in spans.iter().enumerate() {
            indptr.push(indptr[lane] + span as i32);
            slots.extend(std::iter::repeat_n(lane as u32, span));
        }
        let x_b = upload(&bf_bytes(&x));
        let w_b = upload(&bf_bytes(&weight));
        let k_b = upload(&bf_bytes(&own));
        let s_b = upload(
            &state
                .iter()
                .flat_map(|f| f.to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        let i_b = upload(
            &indptr
                .iter()
                .flat_map(|i| i.to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        let slot_b = upload(
            &slots
                .iter()
                .flat_map(|i| i.to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        let y_bytes = (rows * channels * 2) as u64;
        let y_b = upload(&vec![0xa5; y_bytes as usize + 64]);
        let ext_b = upload(&vec![0; y_bytes as usize]);
        let bind = |b: &Buffer| handles.bind(b, 0, b.bytes()).expect("bind");
        let bank = Tensor::new(
            bind(&s_b),
            lanes as u32,
            (WIDTH * channels) as u32,
            Dtype::F32,
        );
        let map = StateMap::whole((WIDTH * channels) as u64);
        let map_b = upload(&map.bytes());
        let pool = RecurrentPool {
            state: bank,
            slots: Tensor::new(bind(&slot_b), rows as u32, 1, Dtype::U32),
            conv_state: bank,
            new_conv_state: bank,
            segments: Tensor::new(bind(&map_b), 1, map.words().len() as u32, Dtype::U64),
        };
        let yh = bind(&y_b);
        let x_t = Tensor::new(bind(&x_b), rows as u32, channels as u32, Dtype::Bf16);
        let w_t = Tensor::new(bind(&w_b), channels as u32, WIDTH as u32, Dtype::Bf16);
        let k_t = (groups > 0).then(|| {
            Tensor::new(
                bind(&k_b),
                rows as u32,
                (groups * WIDTH) as u32,
                Dtype::Bf16,
            )
        });
        let y_t = Tensor::new(yh, rows as u32, channels as u32, Dtype::Bf16);
        let frame = device.frame().expect("frame");
        let sink = Sink::new(&device, &frame, &pipelines, &handles);
        let indptr_t = Tensor::new(bind(&i_b), lanes as u32 + 1, 1, Dtype::I32);
        let per_lane = |values: Vec<i32>| {
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            Tensor::new(bind(&upload(&bytes)), lanes as u32, 1, Dtype::I32)
        };
        let committed = ssm::Committed {
            replay: per_lane(vec![0; lanes]),
            commit: per_lane(spans.iter().map(|&span| span as i32).collect()),
            slots: per_lane((0..lanes as i32).collect()),
            lane0: 0,
            ext_replay: per_lane(vec![0; lanes]),
        };
        let epilogue = if adds_input {
            ConvOut::Residual
        } else {
            ConvOut::Plain
        };
        match form {
            Form::Step => {
                ssm::short_conv(&sink, x_t, w_t, k_t, &pool, WIDTH as u32, adds_input, y_t)
                    .expect("conv")
            }
            Form::Prompt => ssm::short_conv_chunked(
                &sink,
                RaggedTensor {
                    data: x_t,
                    indptr: indptr_t,
                },
                w_t,
                k_t,
                &pool,
                WIDTH as u32,
                adds_input,
                y_t,
                None,
            )
            .expect("conv"),
            Form::Committed => ssm::causal_conv1d_committed(
                &sink,
                x_t,
                indptr_t,
                &committed,
                w_t,
                None,
                &pool,
                WIDTH as u32,
                1,
                epilogue,
                y_t,
            )
            .expect("conv"),
            Form::Verify => ssm::causal_conv1d_verify(
                &sink,
                x_t,
                None,
                indptr_t,
                &committed,
                w_t,
                None,
                &pool,
                WIDTH as u32,
                1,
                epilogue,
                Tensor::new(bind(&ext_b), rows as u32, channels as u32, Dtype::Bf16),
                y_t,
                None,
                false,
            )
            .expect("conv"),
        }
        frame.commit().expect("commit");
        let got = handles.read(yh, y_bytes + 64).expect("read");
        assert!(
            got[y_bytes as usize..].iter().all(|&b| b == 0xa5),
            "write beyond the output"
        );
        let near = |a: f32, want: f32| {
            (a - want).abs() <= 0.008 * want.abs() + if adds_input { 1e-3 } else { 1e-6 }
        };
        assert!(
            adds_input || conv.iter().zip(&x).any(|(c, x)| !near(bf(c + x) - x, *c)),
            "the sum less the input would pass too"
        );
        for (at, (conv, x)) in conv.iter().zip(&x).enumerate() {
            let want = if adds_input { conv + x } else { *conv };
            let actual =
                f32::from_bits(u32::from(u16::from_le_bytes([got[2 * at], got[2 * at + 1]])) << 16);
            assert!(
                near(actual, want),
                "{channels} channels, {spans:?}, groups {groups}, {form:?}, adds input {adds_input}: row {} channel {}: {actual} vs {want}",
                at / channels,
                at % channels
            );
        }
        let carried = handles
            .read(bank.buf, (lanes * WIDTH * channels * 4) as u64)
            .expect("state");
        for (at, want) in want_state.iter().enumerate() {
            let actual = f32::from_le_bytes(carried[4 * at..4 * at + 4].try_into().unwrap());
            assert_eq!(actual, *want, "{spans:?} {form:?}: carried state at {at}");
        }
    }
}
