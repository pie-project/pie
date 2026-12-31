//! A video VAE's decoder and its encoder each keep the frames of a clip their
//! convolutions carry, and no reading touches both: a record holds them in
//! one place, as large as the decoder's. Where a reading touches rows of two
//! others, the three are one group and nothing is shared.

use poem_compiler::chunk::{self, RowId};
use poem_compiler::{Budget, Budgets, DeviceProfile, frames};
use poem_ir::{CacheRow, Platform, Trace};

fn trace(id: &str) -> Trace {
    poem_compiler::testing::deployment(id).trace(Platform::Cuda)
}

fn bytes(trace: &Trace, row: usize) -> u64 {
    match &trace.caches[row] {
        CacheRow::State { slab, dtype, .. } => {
            slab.iter().product::<u64>() * poem_compiler::arena::elem_bytes(*dtype).unwrap()
        }
        CacheRow::Kv { .. } => 0,
    }
}

#[test]
fn a_decoder_s_frames_lie_where_the_encoder_s_do() {
    let wan = trace("wan2(size=t2v_1p3b)-bf16-kv-bf16");
    let groups = frames::groups(&wan);
    let of = |part: &str| {
        let rows = wan
            .caches
            .iter()
            .enumerate()
            .filter_map(|(at, row)| match row {
                CacheRow::State { name, .. } if name.starts_with(part) => Some(at),
                _ => None,
            });
        rows.collect::<Vec<_>>()
    };
    let (decoder, encoder) = (of("vae.dec."), of("vae.enc."));
    assert!(!decoder.is_empty() && !encoder.is_empty());
    assert!(decoder.iter().all(|&row| groups[row] == groups[decoder[0]]));
    assert!(encoder.iter().all(|&row| groups[row] == groups[encoder[0]]));
    assert!(groups[decoder[0]].is_some() && groups[decoder[0]] != groups[encoder[0]]);
    assert!(frames::alone(&wan));
    let sum = |rows: &[usize]| rows.iter().map(|&row| bytes(&wan, row)).sum::<u64>();
    let record = frames::record_bytes(&wan, |row| bytes(&wan, row));
    assert_eq!(record, sum(&decoder).max(sum(&encoder)));

    // The slots a record takes hold that and little more, and no two rows of
    // one group lie over each other.
    let budgets = Budgets::of(Budget::new(1, 512));
    let recipe = chunk::plan(&wan, &budgets, &DeviceProfile::default()).expect("it plans");
    let Some(chunk::SlotLayout::Fixed {
        bytes: slot,
        pieces_per_ws,
        rows,
        ..
    }) = recipe.fixed()
    else {
        panic!("a record of its own");
    };
    assert!(slot * u64::from(*pieces_per_ws) < record + record / 10);
    let laid: Vec<(Option<u32>, u32, u64, u64)> = (rows.iter())
        .flat_map(|run| {
            let RowId::Cache(row) = run.row else {
                panic!("a cache row");
            };
            let piece = run.piece_bytes(&recipe.atoms[&run.row]);
            (run.slots.iter()).map(move |&at| (row, at, run.offset, run.offset + piece))
        })
        .map(|(row, at, from, to)| (groups[row as usize], at, from, to))
        .collect();
    for (i, a) in laid.iter().enumerate() {
        for b in &laid[i + 1..] {
            let over = a.1 == b.1 && a.2 < b.3 && b.2 < a.3;
            assert!(!over || a.0 != b.0, "{a:?} lies over {b:?}");
        }
    }

    let joined = trace("haru(size=4b)-bf16-kv-bf16");
    assert!(frames::groups(&joined).iter().all(Option::is_none));
    assert!(!frames::alone(&joined));
}
