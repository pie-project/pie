#![cfg(target_vendor = "apple")]

//! `gather.grid_taps`'s kernel (`kernels/metal/gather/grid_taps.metal`)
//! against the host reference, each kind over stills smaller and larger
//! than the table: corners (the grid stretched corner to corner), axes (a
//! unit tap a coordinate) and centres (sampled at each patch's centre, a
//! tap off the table weighing nothing or reading its edge).

use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::Tensor;
use backend_metal::kernels_metal::gather;
use poem_ir::{Dtype, TapKind};

const SIDE: i32 = 32;
/// Each still's `(rows, cols)` of patches: one patch, small, and past the table.
const GRIDS: [(i32, i32); 4] = [(1, 1), (3, 5), (40, 24), (32, 32)];

fn i32_bytes(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|n| n.to_le_bytes()).collect()
}

/// An axis's two taps and weights, as Transformers' interpolation helper
/// computes them.
fn axis(index: i32, size: i32, kind: TapKind) -> ([i32; 2], [f32; 2]) {
    let src = if kind == TapKind::Corners {
        index as f32 * (SIDE - 1) as f32 / (size - 1).max(1) as f32
    } else {
        (index as f32 + 0.5) * SIDE as f32 / size as f32 - 0.5
    };
    let floor = src.floor();
    let (mut taps, mut weights) = ([0; 2], [0f32; 2]);
    for t in 0..2 {
        let raw = floor as i32 + t as i32;
        taps[t] = raw.clamp(0, SIDE - 1);
        weights[t] = (1.0 - (src - floor - t as f32).abs()).max(0.0);
        if kind == TapKind::CentresZeros && !(0..SIDE).contains(&raw) {
            weights[t] = 0.0;
        }
    }
    (taps, weights)
}

fn reference(kind: TapKind, row: i32, col: i32, rows: i32, cols: i32) -> (Vec<i32>, Vec<f32>) {
    if kind == TapKind::Axes {
        return (
            vec![col.min(SIDE - 1), SIDE + row.min(SIDE - 1)],
            vec![1.0, 1.0],
        );
    }
    let (h, hw) = axis(row, rows, kind);
    let (w, ww) = axis(col, cols, kind);
    let (mut ids, mut weights) = (Vec::new(), Vec::new());
    for a in 0..2 {
        for b in 0..2 {
            ids.push(h[a] * SIDE + w[b]);
            weights.push(hw[a] * ww[b]);
        }
    }
    (ids, weights)
}

#[test]
fn a_grid_tap_answers_the_host_reference() {
    let _device = crate::device_alone();
    let Ok(device) = Context::bind() else {
        eprintln!("not asked: no Metal device");
        return;
    };
    let handles = Handles::new();
    let pipelines = Pipelines::new();
    let mut keep = Vec::new();
    let mut bound = |bytes: &[u8], rows: u32, cols: u32| {
        let mut buffer = Buffer::zeroed(&device, (bytes.len() as u64).max(16)).expect("a buffer");
        buffer.write(0, bytes).expect("written");
        let handle = handles.bind(&buffer, 0, buffer.bytes()).expect("a handle");
        keep.push(buffer);
        Tensor::new(handle, rows, cols, Dtype::I32)
    };

    // Each still's patches row by row, `(t, row, col)`, after the last's, the
    // first's behind 700 of the fire's that the kernel is not bound.
    let (mut positions, mut grids, mut segments, mut owner) = (vec![], vec![], vec![700], vec![]);
    for (i, &(rows, cols)) in GRIDS.iter().enumerate() {
        grids.extend([1, rows, cols]);
        for r in 0..rows {
            for c in 0..cols {
                positions.extend([0, r, c]);
                owner.push(i);
            }
        }
        segments.push(segments.last().unwrap() + rows * cols);
    }
    let patches = owner.len() as u32;
    let positions_t = bound(&i32_bytes(&positions), patches, 3);
    let grids_t = bound(&i32_bytes(&grids), GRIDS.len() as u32, 3);
    let segments_t = bound(&i32_bytes(&segments), segments.len() as u32, 1);

    for kind in [
        TapKind::Corners,
        TapKind::Axes,
        TapKind::CentresZeros,
        TapKind::CentresEdge,
    ] {
        let taps = kind.taps();
        let bytes = u64::from(patches) * u64::from(taps) * 4;
        let ids_buffer = Buffer::zeroed(&device, bytes.next_multiple_of(16384)).expect("ids");
        let ids = Tensor::new(
            handles.bind(&ids_buffer, 0, bytes).expect("ids"),
            patches,
            taps,
            Dtype::I32,
        );
        let w_buffer = Buffer::zeroed(&device, bytes.next_multiple_of(16384)).expect("weights");
        let weights = Tensor::new(
            handles.bind(&w_buffer, 0, bytes).expect("weights"),
            patches,
            taps,
            Dtype::F32,
        );
        let frame = device.frame().expect("a frame");
        let sink = Sink::new(&device, &frame, &pipelines, &handles);
        gather::grid_taps(
            &sink,
            positions_t,
            grids_t,
            segments_t,
            kind.code(),
            SIDE as u32,
            ids,
            weights,
        )
        .expect("grid_taps launches");
        frame.commit().expect("the frame lands");
        let got_ids: Vec<i32> = handles
            .read(ids.buf, bytes)
            .expect("ids read back")
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i32::from_le_bytes(*b))
            .collect();
        let got_w: Vec<f32> = handles
            .read(weights.buf, bytes)
            .expect("weights read back")
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();

        let taps = taps as usize;
        for (p, &image) in owner.iter().enumerate() {
            let (rows, cols) = GRIDS[image];
            let (row, col) = (positions[p * 3 + 1], positions[p * 3 + 2]);
            let (want_ids, want_w) = reference(kind, row, col, rows, cols);
            let at = p * taps..(p + 1) * taps;
            assert_eq!(
                got_ids[at.clone()],
                want_ids[..],
                "{kind:?} patch ({row}, {col}) of {rows}x{cols}"
            );
            // A weight is a place on the table less a whole tap, so it errs by
            // the place's rounding: a last bit or two of a number near `SIDE`.
            let bound = 2.0 * SIDE as f32 * f32::EPSILON;
            for (g, w) in got_w[at].iter().zip(&want_w) {
                assert!(
                    (g - w).abs() <= bound,
                    "{kind:?} patch ({row}, {col}) of {rows}x{cols}: weight {g} against {w}"
                );
            }
        }
    }
}
