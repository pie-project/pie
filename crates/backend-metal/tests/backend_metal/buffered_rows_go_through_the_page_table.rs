#![cfg(target_vendor = "apple")]

//! A buffering fire's extended rows laid through its page table
//! (`runtime/blit.metal`'s `rs_extend_paged`, `rs_scatter_paged`): each
//! lane's carried rows from the pages its table row names, across a page's
//! end, then its own rows, which land there too. Beside a lane that carries
//! rows its scratch takes none of, and one that buffers nothing.

use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::Tensor;
use backend_metal::kernels_metal::runtime::blit;
use backend_metal::kernels_metal::ssm::{Committed, Paged};
use poem_ir::Dtype;

const WORDS: usize = 5;
const PAGE: usize = 4;
const PAGES: usize = 8;
/// A lane before the window, then its four: own rows, carried rows, those
/// its scratch takes, and its page table row.
const LANES: [(usize, i32, i32, [i32; 4]); 5] = [
    (0, 9, 9, [-1, 0, 0, 0]),
    (2, 5, 5, [3, 6, 1, 4]),
    (1, 5, 5, [3, 2, 7, 5]),
    (1, 2, 0, [0, 3, 0, 0]),
    (2, 0, 0, [-1, 0, 0, 0]),
];

#[test]
fn buffered_rows_go_through_the_page_table() {
    let Ok(device) = Context::bind() else {
        eprintln!("skipping: no Metal device");
        return;
    };
    let device = &device;
    let (handles, pipelines) = (Handles::new(), Pipelines::new());
    let window = &LANES[1..];
    let own_rows: usize = window.iter().map(|lane| lane.0).sum();
    let ext_rows = own_rows + window.iter().map(|lane| lane.2 as usize).sum::<usize>();
    let mut indptr = vec![0i32];
    for lane in window {
        indptr.push(indptr.last().unwrap() + lane.0 as i32);
    }
    let own: Vec<i32> = (0..(own_rows * WORDS) as i32).map(|w| 10_000 + w).collect();
    let slab: Vec<i32> = (0..(PAGES * PAGE * WORDS) as i32).collect();

    // The host's walk.
    let (mut ext_want, mut slab_want) = (Vec::new(), slab.clone());
    for (r, &(rows, carried, taken, table)) in window.iter().enumerate() {
        let place = |e: usize| {
            let at = table[0] as usize + e;
            (table[1 + at / PAGE] as usize * PAGE + at % PAGE) * WORDS
        };
        for e in 0..taken as usize {
            ext_want.extend_from_slice(&slab[place(e)..place(e) + WORDS]);
        }
        for e in 0..rows {
            let from = (indptr[r] as usize + e) * WORDS;
            let row = &own[from..from + WORDS];
            ext_want.extend_from_slice(row);
            if table[0] >= 0 {
                let at = place(carried as usize + e);
                slab_want[at..at + WORDS].copy_from_slice(row);
            }
        }
    }

    let upload = |words: &[i32]| {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut b = Buffer::zeroed(device, bytes.len() as u64).expect("a buffer");
        b.write(0, &bytes).expect("the bytes land");
        b
    };
    let bind = |b: &Buffer| handles.bind(b, 0, b.bytes()).expect("a handle");
    let table = |words: Vec<i32>| upload(&words);
    let own_b = upload(&own);
    let ext_b = upload(&vec![-7; ext_rows * WORDS]);
    let slabs = [upload(&slab), upload(&slab)];
    let indptr_b = upload(&indptr);
    let pages_b = table(LANES.iter().flat_map(|lane| lane.3).collect());
    let replay_b = table(LANES.iter().map(|lane| lane.1).collect());
    let taken_b = table(LANES.iter().map(|lane| lane.2).collect());
    let i32s = |b: &Buffer, rows: usize| Tensor::new(bind(b), rows as u32, 1, Dtype::I32);
    let row_bytes = (WORDS * 4) as u32;
    let paged = |b: &Buffer| Paged {
        slab: Tensor::new(bind(b), 1, 1, Dtype::U8),
        pages: i32s(&pages_b, LANES.len()),
        page_tokens: PAGE as u32,
        page_bytes: PAGE as u32 * row_bytes,
        row_bytes,
        page_ints: 4,
    };
    let replay = i32s(&replay_b, LANES.len());
    let committed = Committed {
        replay,
        commit: replay,
        slots: replay,
        lane0: 1,
        ext_replay: i32s(&taken_b, LANES.len()),
    };
    let own_t = i32s(&own_b, own_rows);
    let ext_t = i32s(&ext_b, ext_rows);
    let indptr_t = i32s(&indptr_b, indptr.len());
    let planes = slabs.each_ref().map(paged);

    let frame = device.frame().expect("a frame");
    let sink = Sink::new(device, &frame, &pipelines, &handles);
    blit::extend_paged(&sink, own_t, ext_t, planes[0], indptr_t, &committed, 7)
        .expect("the rows extend");
    blit::scatter_paged(&sink, own_t, planes[1], indptr_t, &committed, 2)
        .expect("the rows scatter");
    frame.commit().expect("the commit");

    let read = |t: Tensor, words: usize| -> Vec<i32> {
        let bytes = handles.read(t.buf, words as u64 * 4).expect("a read");
        let (words, _) = bytes.as_chunks::<4>();
        words.iter().map(|w| i32::from_le_bytes(*w)).collect()
    };
    assert_eq!(read(ext_t, ext_want.len()), ext_want, "the extended rows");
    for plane in planes {
        assert_eq!(read(plane.slab, slab.len()), slab_want, "the buffer");
    }
}
