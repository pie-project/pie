//! Muse Glimmer 1.5's tower resamples its learned position table at each
//! patch's centre, and merges its patch rows 2x2 into the rows it lands.

use poem::Platform;
use poem::star::Knobs;
use poem_ir::ops::{Gather, Operation, TapKind};

#[test]
fn muse_glimmer_1p5_s_tower_reads_its_table_at_patch_centres() {
    let entry = "muse_glimmer(layers=2,size=1p5_30b).poem";
    let trace = crate::programs::program(entry)
        .trace(entry, Platform::Cuda, &Knobs::default())
        .unwrap_or_else(|e| panic!("{entry}: {e:#}"));
    let centred = trace.nodes.iter().any(|node| {
        matches!(
            node.op,
            Operation::Gather(Gather::GridTaps {
                kind: TapKind::CentresZeros,
                ..
            })
        )
    });
    assert!(centred, "the tower reads its table at patch centres");
    assert_eq!(trace.patch_fold(), 4);
}
