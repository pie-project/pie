//! A fire computes a value whose rows are its readouts over every row it
//! reads out, whichever lane's: a float lane reading out its every row (an
//! encoder's, a DiT's latents, context and references) included. Only a
//! value too wide to be carved for every token (a vocab-wide head) is
//! carved at the readouts ceiling, and only a program holding one bounds
//! the rows a fire reads out by it. A DiT's velocity, a segmenter's
//! masks and a flow speaker's features are carved for the fire's tokens, so
//! their lanes read out every row they carry, past the logit readouts a load
//! reserves.

use poem::Platform;
use poem_compiler::arena::{plane_readouts, readouts_ceiling};

fn planes(name: &str) -> (u64, u64) {
    let row = poem_compiler::catalog::deployment(name)
        .unwrap_or_else(|| panic!("the catalog lists {name}"));
    let trace = row.trace(Platform::Cuda);
    let budget = poem_compiler::Budget::new(256, 65_536);
    (plane_readouts(&trace, &budget), readouts_ceiling(&budget))
}

#[test]
fn a_float_lane_reads_out_through_a_plane_only_where_its_program_carves_one() {
    for name in [
        "qwen3(size=0p6b)-bf16-kv-bf16",
        "whisper(size=base)-bf16-kv-bf16",
    ] {
        let (planes, ceiling) = planes(name);
        assert_eq!(
            planes, ceiling,
            "{name}: a vocab-wide head over the fire's readout rows holds them to its ceiling"
        );
        assert!(ceiling < 65_536, "{name}: the ceiling is under the tokens");
    }
    for name in [
        "flux2(size=klein_4b)-bf16-kv-bf16",
        "sam2(size=tiny)-bf16-kv-bf16",
        "f5_tts(size=base)-bf16-kv-bf16",
    ] {
        assert_eq!(
            planes(name).0,
            0,
            "{name}: no value over the readouts is carved short of the fire's tokens"
        );
    }
}
