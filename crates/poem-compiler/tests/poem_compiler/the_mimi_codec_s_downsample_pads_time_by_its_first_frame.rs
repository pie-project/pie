//! The Mimi codec halves its frame rate with a causal conv whose release
//! pads the front of time with copies of the first frame, not zeros: the
//! frames it reads before the clip's first are that frame. Mimi served
//! alone and CSM's bundled copy both build it so.

use poem::star::Knobs;
use poem_ir::{Conv, Def, Operation, PadMode, Platform};

fn downsample_pads(entry: &str) -> Vec<PadMode> {
    let trace = crate::programs::program(entry)
        .trace(entry, Platform::Cuda, &Knobs::default())
        .unwrap_or_else(|e| panic!("{entry}: {e:#}"));
    (trace.nodes.iter())
        .filter_map(|n| match &n.op {
            Operation::Conv(Conv::Conv3d { w, pad_mode, .. }) => {
                match trace.values[w.0 as usize].def {
                    Def::Weight(i)
                        if trace.params[i as usize]
                            .name
                            .as_str()
                            .contains("downsample") =>
                    {
                        Some(pad_mode[0])
                    }
                    _ => None,
                }
            }
            _ => None,
        })
        .collect()
}

#[test]
fn the_mimi_codec_s_downsample_pads_time_by_its_first_frame() {
    for entry in ["mimi(size=24khz)", "csm(size=1b)"] {
        let pads = downsample_pads(entry);
        assert_eq!(
            pads,
            vec![PadMode::Replicate],
            "{entry}'s downsample pads time as {pads:?}"
        );
    }
}
