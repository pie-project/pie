//! A speech encoder's lane reads out every row its stem makes of a clip,
//! so its program states the most: the rows the stem's convolutions make
//! of the longest clip one pass hears. A load reserves that many readout
//! rows, and a longer `largest` reserves more.

use poem::Platform;
use poem_compiler::arena::lane_readouts;

fn reserved(name: &str) -> u32 {
    let row = poem_compiler::catalog::deployment(name)
        .unwrap_or_else(|| panic!("the catalog lists {name}"));
    lane_readouts(&row.trace(Platform::Cuda))
}

#[test]
fn a_speech_encoder_reads_out_the_rows_its_longest_clip_makes() {
    // 64 s at 16 kHz through k127/s64, k7/s3 and k3/s2: 15999, 5331, 2665.
    assert_eq!(reserved("moonshine(size=tiny)-bf16-kv-bf16"), 2665);
    // 32 s: 7999, 2665, 1332.
    assert_eq!(
        reserved("moonshine(size=tiny,largest=32)-bf16-kv-bf16"),
        1332
    );
}
