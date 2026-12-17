//! A vision tower that merges its patch rows 2x2 at its output, and again
//! 2x2 at each DeepStack tap reading the same blocks side by side, folds
//! four patch rows into each row it lands: the taps do not compound.

use poem::Platform;
use poem::star::Knobs;

#[test]
fn a_tower_s_side_by_side_merges_fold_each_patch_once() {
    let entry = "qwen3_vl(layers=2,size=2b).poem";
    let trace = crate::programs::program(entry)
        .trace(entry, Platform::Cuda, &Knobs::default())
        .unwrap_or_else(|e| panic!("{entry}: {e:#}"));
    assert_eq!(trace.patch_fold(), 4);
}
