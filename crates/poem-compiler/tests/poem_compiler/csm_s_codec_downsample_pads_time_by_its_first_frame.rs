//! CSM's codec halves its frame rate with a causal conv whose release pads
//! the front of time with copies of the first frame, not zeros: the frames
//! it reads before the clip's first are that frame.

use poem::star::Knobs;
use poem_ir::{Conv, Def, Operation, Platform, TimePad};

#[test]
fn csm_s_codec_downsample_pads_time_by_its_first_frame() {
    let entry = "csm(size=1b)";
    let trace = crate::programs::program(entry)
        .trace(entry, Platform::Cuda, &Knobs::default())
        .unwrap_or_else(|e| panic!("{entry}: {e:#}"));
    let pads: Vec<TimePad> = (trace.nodes.iter())
        .filter_map(|n| match &n.op {
            Operation::Conv(Conv::Conv3d { w, time_pad, .. }) => {
                match trace.values[w.0 as usize].def {
                    Def::Weight(i)
                        if trace.params[i as usize]
                            .name
                            .as_str()
                            .contains("downsample") =>
                    {
                        Some(*time_pad)
                    }
                    _ => None,
                }
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        pads,
        vec![TimePad::Replicate],
        "the downsample's convs pad time as {pads:?}"
    );
}
