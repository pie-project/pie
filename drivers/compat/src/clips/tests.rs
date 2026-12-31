use serde_json::json;

use super::*;

fn qwen() -> Eye {
    Eye::stated(&json!({
        "sampled": {"spread": {"fps": 2.0, "least": 4, "most": 768}},
        "together": 2,
        "frame": {"smart": {"factor": 32, "min_pixels": 4096, "max_pixels": 25_165_824, "raised": "cut"}},
        "whole": true,
        "filter": "bicubic",
        "stamp": {"text": "<{s} seconds>", "middle": true},
        "span": ["<|vision_start|>", "<|video_pad|>", "<|vision_end|>"],
    }))
    .unwrap()
}

/// Each rule against its processor's answer for a clip of 2422 frames at 30
/// a second, 2160 x 3840 (transformers 5.27.1).
#[test]
fn a_clip_is_sampled_and_sized_as_its_processor_does() {
    let (total, rate, size) = (2422, 30.0, (2160, 3840));
    let eye = qwen();
    let at = eye.sampled.of(total, rate, 2);
    assert_eq!(at[..8], [0, 15, 30, 45, 61, 76, 91, 106]);
    assert_eq!((at.len(), at.last()), (161, Some(&2421)));
    let stamps: Vec<String> = eye
        .times(&at, rate)
        .iter()
        .map(|&s| eye.stamp.at(s))
        .collect();
    assert_eq!(stamps[..2], ["<0.2 seconds>", "<1.2 seconds>"]);
    // An odd frame out is its own pair.
    assert_eq!(stamps.last().unwrap(), "<80.7 seconds>");
    let laid = eye.frame.laid(size, 162, 0).unwrap();
    assert_eq!(laid.still, (288, 512));
    // What one pass takes bounds a frame, where the clip's share is more.
    assert_eq!(eye.frame.laid(size, 162, 40).unwrap().still, (128, 256));

    let glm = Sampled::Paced {
        fps: 2.0,
        most: 2048,
    };
    assert_eq!(glm.of(total, rate, 2)[..6], [0, 14, 29, 44, 59, 74]);
    let laid = Frame::Ceil {
        factor: 28,
        min_pixels: 16 * 2 * 28 * 28,
        max_pixels: 240_000 * 2 * 28 * 28,
        padded: true,
    };
    let laid = laid.laid(size, 162, 0).unwrap();
    assert_eq!(
        (laid.canvas, laid.still, laid.at),
        ((1148, 2016), (1134, 2016), (0, 0))
    );

    let muse = Sampled::Grouped { fps: 2.0, most: 96 };
    assert_eq!(muse.of(total, rate, 2)[..6], [0, 25, 50, 76, 101, 127]);
    let gemma = Sampled::Even {
        frames: Some(32),
        fps: None,
        least: None,
        most: None,
    };
    assert_eq!(gemma.of(total, rate, 1)[..4], [0, 75, 151, 227]);
    assert_eq!(gemma.of(3, rate, 1), [0, 1, 2]);
    let minimax = Sampled::Even {
        frames: None,
        fps: Some(1.0),
        least: Some(4),
        most: Some(768),
    };
    assert_eq!(minimax.of(total, rate, 2)[..4], [0, 30, 60, 90]);
    assert_eq!(minimax.of(30, rate, 2), [0, 7, 15, 22]);
    let rows = Frame::Rows {
        factor: 32,
        max_pixels: 61_440_000,
        max_frame_pixels: 1024 * 1024,
    };
    assert_eq!(rows.laid(size, 161, 0).unwrap().still, (448, 800));
}

#[test]
fn a_request_may_ask_for_fewer_frames_and_a_time_is_written_as_its_release_does() {
    let spread = qwen().sampled;
    let by = |fps, frames| {
        spread
            .asked(Pace { fps, frames }, 900, 30.0)
            .of(900, 30.0, 2)
    };
    assert_eq!(by(None, None).len(), 60);
    assert_eq!(by(Some(0.5), None).len(), 15);
    assert_eq!(by(None, Some(8)).len(), 8);
    assert_eq!(by(None, Some(2)).len(), 2);
    let at = |text: &str, seconds| {
        Stamp {
            text: text.into(),
            ..Stamp::default()
        }
        .at(seconds)
    };
    assert_eq!(at("{mm}:{ss} ", 3725.9), "62:05 ");
    assert_eq!(at("{hms}", 3725.5), "01:02:05.500");
    assert_eq!(at("Time: {s}s", 0.25), "Time: 0.2s");
}

#[test]
fn a_clip_is_written_as_its_release_writes_it() {
    let said = |text: &str| Part::Said(Mark::Control, text.into());
    let pair = [0.25, 1.25];
    assert_eq!(
        qwen().written(&pair, 1),
        [
            said("<0.2 seconds>"),
            Part::Image(1),
            said("<1.2 seconds>"),
            Part::Image(2)
        ]
    );
    let after = Eye {
        open: "<v>".into(),
        between: "|".into(),
        close: "</v>".into(),
        stamp: Stamp {
            text: "{mm}:{ss}".into(),
            after: true,
            ..Stamp::default()
        },
        ..qwen()
    };
    let written = [
        said("<v>"),
        Part::Image(0),
        said("00:00"),
        said("|"),
        Part::Image(1),
        said("00:01"),
        said("</v>"),
    ];
    assert_eq!(after.written(&pair, 0), written);
}

/// MOSS-VL's `MossVLVideoProcessor`: a frame a second, each cut down, within
/// 256 and 201,326,592 pixels that several clips share.
#[test]
fn a_clip_is_cut_down_to_its_frames_and_shares_its_budget() {
    let each = Some((4096, 16_777_216));
    let frame = Frame::Smart {
        factor: 32,
        min_pixels: 4096,
        max_pixels: 201_326_592,
        raised: None,
        each,
    };
    let of = |total, most| {
        let (fps, least, cut) = (1.0, 1, true);
        let rule = Sampled::Spread {
            fps,
            least,
            most,
            cut,
        };
        rule.of(total, 30.0, 1)
    };
    let at = of(2422, 256);
    assert_eq!((at.len(), at.last()), (81, Some(&2421)));
    assert_eq!(at[..6], [0, 30, 60, 90, 121, 151]);
    assert_eq!(of(9000, 256)[..5], [0, 35, 70, 105, 141]);
    assert_eq!((of(3, 256), of(61, 256)), (vec![0], vec![0, 30, 60]));
    let size = |frame: &Frame, count, size| frame.laid(size, count, 0).unwrap().still;
    assert_eq!(size(&frame, 81, (2160, 3840)), (1152, 2080));
    assert_eq!(size(&frame, 1, (4320, 7680)), (3072, 5440));
    assert_eq!(size(&frame, 10, (48, 40)), (96, 64));
    assert_eq!(parted(256, &[2422.0 / 30.0, 300.0]), [55, 201]);
    let volumes = [55 * 1080 * 1920, 201 * 720 * 1280];
    let own = volumes.map(|v| crate::vision::shared(201_326_592, v, volumes[0] + volumes[1]));
    assert_eq!(own, [76_717_985, 124_608_606]);
    assert_eq!(size(&frame.within(own[0]), 55, (1080, 1920)), (864, 1568));
    assert_eq!(size(&frame.within(own[1]), 201, (720, 1280)), (576, 1024));
}
