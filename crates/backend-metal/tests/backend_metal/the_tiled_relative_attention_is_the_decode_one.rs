#![cfg(target_vendor = "apple")]
//! Inkling's attention over a prompt (`attn.paged` with a relative bias and
//! a log scale) takes the simdgroup-matrix tiled kernel when its rows a
//! request reach the tile threshold, and lands what the per-row vector
//! decode lands for the same rows: the outputs and the base-2 log-sum-exp,
//! over sliding windows and none, short and long bias extents, a log scale,
//! a user mask, interleaved requests and 16- and 32-token pages.

use crate::common::{bytes, f32s, mask_bits, mask_words, u32s, vals};
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::{KvPool, PrefillPlan, RaggedTensor, Tensor, attn};
use poem_ir::{Dtype, Relative};

#[test]
fn the_tiled_relative_attention_is_the_decode_one() {
    let _device = crate::device_alone();
    let Ok(dev) = Context::bind() else {
        return;
    };
    let handles = Handles::new();
    let pipes = Pipelines::new();
    let tiled = backend_metal::chip::tuning("[kernel]\nsdpa.prefill = \"tiled\"", false);
    let vector = backend_metal::chip::tuning(
        "[kernel]\nsdpa.prefill = \"tiled\"\nsdpa.mma = false",
        false,
    );
    struct Case {
        d: usize,
        m: usize,
        qh: usize,
        kh: usize,
        requests: usize,
        np: usize,
        base: usize,
        page: usize,
        window: Option<u32>,
        rel: Relative,
        masked: bool,
    }
    let rel = |extent: u32, log_floor: u32, log_alpha: f32| Relative {
        extent,
        log_floor,
        log_alpha,
    };
    let cases = [
        // A prompt from 0, Inkling 2's window and extent.
        Case {
            d: 128,
            m: 300,
            qh: 8,
            kh: 2,
            requests: 1,
            np: 10,
            base: 0,
            page: 32,
            window: Some(1024),
            rel: rel(1024, 0, 0.0),
            masked: false,
        },
        // Past the window: the earliest keys drop out.
        Case {
            d: 128,
            m: 256,
            qh: 4,
            kh: 1,
            requests: 1,
            np: 40,
            base: 900,
            page: 32,
            window: Some(1024),
            rel: rel(1024, 0, 0.0),
            masked: false,
        },
        // Interleaved requests, a short window and extent, a log scale.
        Case {
            d: 128,
            m: 210,
            qh: 6,
            kh: 2,
            requests: 3,
            np: 10,
            base: 65,
            page: 16,
            window: Some(19),
            rel: rel(40, 8, 0.1),
            masked: false,
        },
        // No window, a log scale past its floor, a user mask.
        Case {
            d: 128,
            m: 190,
            qh: 4,
            kh: 2,
            requests: 2,
            np: 6,
            base: 40,
            page: 32,
            window: None,
            rel: rel(64, 64, 0.1),
            masked: true,
        },
        // A 256-wide head.
        Case {
            d: 256,
            m: 100,
            qh: 4,
            kh: 2,
            requests: 2,
            np: 6,
            base: 70,
            page: 32,
            window: Some(1024),
            rel: rel(1024, 32, 0.05),
            masked: true,
        },
    ];
    for Case {
        d,
        m,
        qh,
        kh,
        requests,
        np,
        base,
        page,
        window,
        rel,
        masked,
    } in cases
    {
        let extent = rel.extent as usize;
        let slots = np * requests * page;
        let last = base + (m - 1) / requests;
        assert!(last < np * page, "the case's pages hold its last position");
        let pages: Vec<u32> = (0..(np * requests) as u32).rev().collect();
        let k = vals(slots * kh * d, 7);
        // Slots past the last row's position hold NaN: a read past a lane's
        // keys poisons its rows.
        let mut v = vals(k.len(), 19);
        for r in 0..requests {
            for t in last + 1..np * page {
                let slot = pages[r * np + t / page] as usize * page + t % page;
                for x in &mut v[slot * kh * d..(slot + 1) * kh * d] {
                    *x = f32::NAN;
                }
            }
        }
        let q = vals(m * qh * d, 41);
        let bias: Vec<f32> = vals(m * qh * extent, 53).iter().map(|x| x * 3.0).collect();
        let owners: Vec<u32> = (0..m).map(|i| (i % requests) as u32).collect();
        let pos: Vec<u32> = (0..m).map(|i| (base + i / requests) as u32).collect();
        let ptr: Vec<u32> = (0..=requests).map(|i| (i * np) as u32).collect();
        let stride = np * page;
        // A row's mask admits its own key and about seven in eight others.
        let plane: Vec<u8> = (0..m * stride)
            .map(|at| {
                let (row, key) = (at / stride, at % stride);
                let h = (at as u64).wrapping_mul(0x9e3779b97f4a7c15) >> 61;
                u8::from(key == pos[row] as usize || h != 0)
            })
            .collect();
        let words: Vec<u32> = (0..m).map(|_| u32::from(masked)).collect();
        let upload = |v: &[u8]| {
            let mut b = Buffer::zeroed(&dev, v.len() as u64).unwrap();
            b.write(0, v).unwrap();
            b
        };
        let kp = upload(&bytes(&k));
        let vp = upload(&bytes(&v));
        let qb = upload(&bytes(&q));
        let bb = upload(
            &bias
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        let pb = upload(&u32s(&pages));
        let ip = upload(&u32s(&ptr));
        let po = upload(&u32s(&pos));
        let ow = upload(&u32s(&owners));
        let qp = upload(&u32s(&[0, m as u32]));
        let mb = upload(&mask_bits(&plane, stride));
        let eb = upload(&mask_words(&words));
        let bind = |b: &Buffer| handles.bind(b, 0, b.bytes()).unwrap();
        let tensor =
            |b: &Buffer, r: usize, c: usize, t: Dtype| Tensor::new(bind(b), r as u32, c as u32, t);
        let pool = KvPool {
            keys: tensor(&kp, slots, kh * d, Dtype::Bf16),
            values: tensor(&vp, slots, kh * d, Dtype::Bf16),
            page_indices: tensor(&pb, np * requests, 1, Dtype::U32),
            page_indptr: tensor(&ip, requests + 1, 1, Dtype::U32),
            page_size: page as i32,
            seq_stride: (kh * d) as u64,
            head_stride: d as u64,
            q8: false,
            page_stride: [0; 2],
        }
        .paged_densely();
        let plan = PrefillPlan {
            positions: tensor(&po, m, 1, Dtype::I32),
            last_page_len: tensor(&po, m, 1, Dtype::I32),
            request_of_token: tensor(&ow, m, 1, Dtype::I32),
            mask: tensor(&mb, m * stride / 8, 1, Dtype::U8),
            mask_enabled: tensor(&eb, m, 1, Dtype::U32),
            mask_stride: stride as u32,
        };
        let scale = 1. / (d as f32).sqrt();
        let run = |tuning, with_lse: bool| {
            let y = upload(&vec![0xa5; q.len() * 2 + 64]);
            let lse = upload(&vec![0u8; m * qh * 4]);
            let frame = dev.frame().unwrap();
            attn::arbiter::relative_prefill_lse(
                &Sink::new(&dev, &frame, &pipes, &handles),
                RaggedTensor {
                    data: tensor(&qb, m, qh * d, Dtype::Bf16),
                    indptr: tensor(&qp, 2, 1, Dtype::I32),
                },
                &plan,
                &pool,
                window,
                d as u32,
                kh as u32,
                scale,
                tensor(&bb, m, qh * extent, Dtype::F32),
                rel,
                tensor(&y, m, qh * d, Dtype::Bf16),
                with_lse.then(|| tensor(&lse, m, qh, Dtype::F32)),
                requests as u32,
                tuning,
            )
            .unwrap();
            frame.commit().unwrap();
            let raw = handles.read(bind(&y), y.bytes()).unwrap();
            assert!(
                raw[q.len() * 2..].iter().all(|x| *x == 0xa5),
                "the kernel wrote past its rows"
            );
            let lse: Vec<f32> = handles
                .read(bind(&lse), lse.bytes())
                .unwrap()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            (raw[..q.len() * 2].to_vec(), lse)
        };
        let what =
            format!("d={d} rows={m} requests={requests} window={window:?} {rel:?} masked={masked}");
        let (want, want_lse) = run(&vector, true);
        let (got, got_lse) = run(&tiled, true);
        let want = f32s(&want);
        let got = f32s(&got);
        assert!(
            got.iter().all(|x| x.is_finite()),
            "{what}: a non-finite output"
        );
        let mut worst = 0f64;
        let mut err = 0f64;
        let mut norm = 0f64;
        for (a, b) in got.iter().zip(&want) {
            let e = f64::from(a - b);
            worst = worst.max(e.abs());
            err += e * e;
            norm += f64::from(*b) * f64::from(*b);
        }
        let rms = (err / norm.max(1e-30)).sqrt();
        assert!(rms < 0.01, "{what}: relative rms {rms} against the decode");
        assert!(
            worst < 0.05,
            "{what}: worst element {worst} against the decode"
        );
        for (at, (a, b)) in got_lse.iter().zip(&want_lse).enumerate() {
            assert!(
                (a - b).abs() < 0.01,
                "{what} at {at}: lse {a} against the decode's {b}"
            );
        }
        // Inkling 1's form, no log-sum-exp landed: the same rows.
        let (bare, _) = run(&tiled, false);
        assert_eq!(
            f32s(&bare),
            got,
            "{what}: the lse-free form lands other rows"
        );
        eprintln!("{what}: relative rms {rms:.2e}, worst {worst:.2e}");
    }
}
