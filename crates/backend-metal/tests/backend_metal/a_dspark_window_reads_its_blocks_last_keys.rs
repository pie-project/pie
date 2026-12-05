#![cfg(target_vendor = "apple")]

//! DSpark's window (`attn.window_sink`) and the ends it reads (`attn.kv_ends`)
//! against fp64: every row of a drafted block reads the `window` keys of its
//! lane that end at the lane's last, its sink in the denominator, over one
//! latent plane its keys and values share (DeepSeek's MLA cache).

use crate::common::{bytes, f32s, u32s, vals};
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::{KvPool, Tensor, attn};
use poem_ir::Dtype;

#[test]
fn a_dspark_window_reads_its_blocks_last_keys() {
    let _device = crate::device_alone();
    let Ok(dev) = Context::bind() else {
        return;
    };
    let handles = Handles::new();
    let pipes = Pipelines::new();
    let (d, qh, page, window) = (512usize, 8usize, 16usize, 133usize);
    // Lane 0 holds 300 keys (the window cuts it), lane 1 holds 50.
    let kv_lens = [300usize, 50];
    let np: Vec<usize> = kv_lens.iter().map(|n| n.div_ceil(page)).collect();
    let slots = np.iter().sum::<usize>() * page;
    // Lane 0's pages laid backwards after lane 1's, so a lane's pages are its table's.
    let mut pages: Vec<u32> = Vec::new();
    let lane1_base = np[0] as u32;
    pages.extend((0..np[0] as u32).rev());
    pages.extend((0..np[1] as u32).map(|p| lane1_base + p));
    let ptr: Vec<u32> = vec![0, np[0] as u32, (np[0] + np[1]) as u32];
    let last_lens: Vec<u32> = kv_lens
        .iter()
        .map(|&n| (n - (n.div_ceil(page) - 1) * page) as u32)
        .collect();
    // Rows: lane 0's block of five, lane 1's one, a row of no lane.
    let owners: Vec<i32> = vec![0, 0, 0, 0, 0, 1, -1];
    let m = owners.len();

    let latent = vals(slots * d, 7);
    let q = vals(m * qh * d, 41);
    let sink: Vec<f32> = vals(qh, 99);
    let upload = |v: &[u8]| {
        let mut b = Buffer::zeroed(&dev, v.len().max(4) as u64).unwrap();
        b.write(0, v).unwrap();
        b
    };
    let i32s = |v: &[i32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let lp = upload(&bytes(&latent));
    let qb = upload(&bytes(&q));
    let sb = upload(&bytes(&sink));
    let y = upload(&vec![0u8; q.len() * 2]);
    let pb = upload(&u32s(&pages));
    let ip = upload(&u32s(&ptr));
    let lb = upload(&u32s(&last_lens));
    let ow = upload(&i32s(&owners));
    let eb = upload(&vec![0xffu8; m * 4]);
    let bind = |b: &Buffer| handles.bind(b, 0, b.bytes()).unwrap();
    let tensor =
        |b: &Buffer, r: usize, c: usize, t: Dtype| Tensor::new(bind(b), r as u32, c as u32, t);
    let pool = KvPool {
        keys: tensor(&lp, slots, d, Dtype::Bf16),
        values: tensor(&lp, slots, d, Dtype::Bf16),
        page_indices: tensor(&pb, pages.len(), 1, Dtype::U32),
        page_indptr: tensor(&ip, 3, 1, Dtype::U32),
        page_size: page as i32,
        seq_stride: d as u64,
        head_stride: d as u64,
        q8: false,
        page_stride: [0; 2],
    }
    .paged_densely();
    let ends = tensor(&eb, m, 1, Dtype::I32);
    let o = tensor(&y, m, qh * d, Dtype::Bf16);
    let scale = 1. / (d as f32).sqrt();
    let frame = dev.frame().unwrap();
    let sink_enc = Sink::new(&dev, &frame, &pipes, &handles);
    attn::kv_ends(
        &sink_enc,
        tensor(&ow, m, 1, Dtype::I32),
        &pool,
        tensor(&lb, 2, 1, Dtype::U32),
        ends,
    )
    .unwrap();
    attn::window_sink(
        &sink_enc,
        tensor(&qb, m, qh * d, Dtype::Bf16),
        ends,
        tensor(&ow, m, 1, Dtype::I32),
        &pool,
        tensor(&sb, qh, 1, Dtype::Bf16),
        window as u32,
        d as u32,
        scale,
        o,
    )
    .unwrap();
    frame.commit().unwrap();

    let got_ends: Vec<i32> = handles
        .read(bind(&eb), (m * 4) as u64)
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| i32::from_le_bytes(*c))
        .collect();
    assert_eq!(
        got_ends,
        vec![299, 299, 299, 299, 299, 49, -1],
        "each row's lane's last key"
    );

    let got = f32s(&handles.read(bind(&y), (q.len() * 2) as u64).unwrap());
    let mut worst = 0f64;
    for row in 0..m {
        let Ok(lane) = usize::try_from(owners[row]) else {
            assert!(
                got[row * qh * d..(row + 1) * qh * d]
                    .iter()
                    .all(|&x| x == 0.0),
                "a row of no lane is not written"
            );
            continue;
        };
        let end = kv_lens[lane] - 1;
        let first = (end + 1).saturating_sub(window);
        for head in 0..qh {
            let mut scores = vec![];
            for t in first..=end {
                let slot = pages[ptr[lane] as usize + t / page] as usize * page + t % page;
                let dot = (0..d)
                    .map(|j| q[(row * qh + head) * d + j] as f64 * latent[slot * d + j] as f64)
                    .sum::<f64>()
                    * scale as f64;
                scores.push((dot, slot));
            }
            let max = scores.iter().map(|x| x.0).fold(sink[head] as f64, f64::max);
            let denom = scores.iter().map(|x| (x.0 - max).exp()).sum::<f64>()
                + (sink[head] as f64 - max).exp();
            for j in 0..d {
                let want = scores
                    .iter()
                    .map(|(s, slot)| (s - max).exp() / denom * latent[slot * d + j] as f64)
                    .sum::<f64>();
                worst = worst.max((got[(row * qh + head) * d + j] as f64 - want).abs());
            }
        }
    }
    assert!(worst < 2e-2, "the window's rows are fp64's: off by {worst}");
}
