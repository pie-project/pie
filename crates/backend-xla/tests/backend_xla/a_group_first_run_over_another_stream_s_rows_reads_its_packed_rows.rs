//! `gather.group_first` run over one stream's rows reads another stream's
//! packed rows: the packing's indptr counts fire rows, so the packed value
//! is read fire-wide, not through the window its own rows are run in. A
//! context lane, then an audio lane, then a video lane, one group: every
//! non-context row reads the video lane's first position, each stream
//! answering through its own arm.

use crate::common_dit::{self, Rig, WIDTH, Weights, attach, lane};
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Value, fact, ops, trace_hybrid};
use poem_ir::InputAxis;

struct Peer;

impl ForwardHybrid for Peer {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        inputs
            .recorder()
            .declare_switch("stream", &["context", "video", "audio"]);
        let context = fact::switch_is("stream", "context");
        let video = fact::switch_is("stream", "video");
        let audio = fact::switch_is("stream", "audio");
        let rest = inputs.on(!context.clone());
        let videos = rest.on(video.clone());
        let _x = inputs.input("latents", Dtype::Bf16, InputAxis::Row, WIDTH, None);
        let _t = inputs.input("timestep", Dtype::F32, InputAxis::Lane, 1, None);
        let pos = inputs.input("positions", Dtype::F32, InputAxis::Row, 2, None);
        let packed = ops::gather::pack_rows(
            &pos.on(!context.clone()).on(video.clone()),
            &videos.row_permutation(),
        );
        let peer = ops::gather::group_first(
            &packed,
            &videos.group_indptr(),
            &rest.group_of_lane(),
            &rest.request_of_token(),
        );
        let on_video = peer.on(video);
        let on_audio = peer.on(audio);
        let peer = Value::merge(vec![
            ops::elemwise::fill_width(&pos.on(context), 2, -1.0),
            ops::elemwise::add(&on_video, &on_video),
            ops::elemwise::sqrt(&on_audio),
        ]);
        let pad = ops::elemwise::fill_width(&peer, WIDTH - 2, 0.0);
        let out = ops::gather::concat_cols(&[&peer, &pad]);
        poem::output("velocity", &ops::elemwise::cast(&out, Dtype::Bf16), None);
    }
}

#[test]
fn a_group_first_run_over_another_stream_s_rows_reads_its_packed_rows() {
    let Some(_device) = common_dit::device() else {
        return;
    };
    let plan = trace_hybrid("peer", &Peer, Platform::Xla);
    let weights = Weights::random(&plan, 7);
    let mut rig = Rig::load(plan, &weights, 32, vec![32], None);
    let rows = 3u32;
    let (hc, ha, hv) = (rig.lane(rows), rig.lane(rows), rig.lane(rows));
    for (h, base) in [(&hc, 100.0f32), (&ha, 50.0), (&hv, 5.0)] {
        rig.publish(h.instance, 0, &vec![0.0; (rows * WIDTH) as usize]);
        rig.publish(h.instance, 1, &[0.3]);
        let p: Vec<f32> = (0..rows * 2).map(|i| base + i as f32).collect();
        rig.publish(h.instance, 2, &p);
    }
    let lanes = vec![
        lane(&rig, 0, &hc, "context", 0),
        lane(&rig, 1, &ha, "audio", 0),
        lane(&rig, 2, &hv, "video", 0),
    ];
    let attachments = vec![
        attach(0, hc.instance),
        attach(1, ha.instance),
        attach(2, hv.instance),
    ];
    let readouts = rig.fire(lanes, attachments, Vec::new());
    assert_eq!(readouts.len(), 3);
    let width = WIDTH as usize;
    for (readout, want) in readouts.iter().zip([
        [-1.0f32, -1.0],
        [5.0f32.sqrt(), 6.0f32.sqrt()],
        [10.0, 12.0],
    ]) {
        for r in 0..rows as usize {
            let row = &readout.values[r * width..r * width + 2];
            for (g, w) in row.iter().zip(want) {
                assert!(
                    (g - w).abs() <= 0.02 * w.abs().max(1.0),
                    "row {r}: {row:?}, the video lane's first position {want:?}"
                );
            }
        }
    }
}
