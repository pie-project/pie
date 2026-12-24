use runtime::inferlet::{Frames, ImageFormat, Pcm};

fn gradient(w: u32, h: u32, count: u32) -> Vec<u8> {
    let mut v = Vec::with_capacity((w * h * count * 3) as usize);
    for f in 0..count {
        for y in 0..h {
            for x in 0..w {
                v.push((x * 255 / w) as u8);
                v.push((y * 255 / h) as u8);
                v.push((f * 255 / count) as u8);
            }
        }
    }
    v
}

#[test]
fn every_frames_format_says_what_it_encoded_every_case() {
    a_clip_encodes_as_y4m_and_refuses_the_still_formats_by_name();
    a_handle_whose_bytes_do_not_match_its_extent_is_refused_at_construction();
    clips_concatenate_in_order_and_refuse_a_mismatch_by_name();
    pcm_carries_its_own_rate_and_channels_into_the_wav_header();
    a_sound_beside_a_format_that_carries_none_is_refused_by_name();
}

fn a_sound_beside_a_format_that_carries_none_is_refused_by_name() {
    let (w, h) = (8, 4);
    let sound = Pcm::from_f32(vec![0.25; 4800], 24_000, 2).expect("build");
    let clip = Frames::from_rgb8(gradient(w, h, 2), w, h, 2, 24.0).expect("build");
    let still = Frames::from_rgb8(gradient(w, h, 1), w, h, 1, 0.0).expect("build");
    for (frames, format, word) in [
        (&clip, ImageFormat::Y4m, "y4m"),
        (&clip, ImageFormat::RawRgb8, "rgb"),
        (&still, ImageFormat::Png, "png"),
        (&still, ImageFormat::Jpeg, "jpg"),
        (&still, ImageFormat::Webp, "webp"),
    ] {
        let err = frames.encode(format, Some(&sound)).unwrap_err();
        assert!(
            err.contains(word) && err.contains("no sound track") && err.contains("mp4-h264"),
            "{err}"
        );
    }
}

fn clips_concatenate_in_order_and_refuse_a_mismatch_by_name() {
    let (w, h) = (8, 4);
    let head = gradient(w, h, 1);
    let tail = gradient(w, h, 2);
    let a = Frames::from_rgb8(head.clone(), w, h, 1, 24.0).expect("build");
    let b = Frames::from_rgb8(tail.clone(), w, h, 2, 24.0).expect("build");
    let clip = Frames::concat(&[&a, &b]).expect("concat");
    assert_eq!(
        (clip.width, clip.height, clip.count, clip.fps),
        (w, h, 3, 24.0)
    );
    assert_eq!(
        clip.encode(ImageFormat::RawRgb8, None).expect("raw"),
        [head, tail].concat(),
        "parts land in the order they are given"
    );

    let wide = Frames::from_rgb8(gradient(16, h, 1), 16, h, 1, 24.0).expect("build");
    let err = Frames::concat(&[&a, &wide]).expect_err("width mismatch");
    assert!(err.contains("16x4") && err.contains("8x4"), "{err}");
    let slow = Frames::from_rgb8(gradient(w, h, 1), w, h, 1, 12.0).expect("build");
    let err = Frames::concat(&[&a, &slow]).expect_err("fps mismatch");
    assert!(err.contains("12 fps") && err.contains("24 fps"), "{err}");
    let err = Frames::concat(&[]).expect_err("no parts");
    assert!(err.contains("no parts"), "{err}");
}

fn a_clip_encodes_as_y4m_and_refuses_the_still_formats_by_name() {
    let (w, h, n) = (8, 4, 3);
    let clip = Frames::from_rgb8(gradient(w, h, n), w, h, n, 24.0).expect("build");

    let y4m = clip.encode(ImageFormat::Y4m, None).expect("y4m");
    assert!(y4m.starts_with(b"YUV4MPEG2 W8 H4 F24000:1000 "));
    assert_eq!(
        y4m.windows(6).filter(|c| *c == b"FRAME\n").count(),
        n as usize,
        "one FRAME marker per frame"
    );

    for (format, word) in [
        (ImageFormat::Png, "png"),
        (ImageFormat::Jpeg, "jpeg"),
        (ImageFormat::Webp, "webp"),
    ] {
        let err = clip.encode(format, None).unwrap_err();
        assert!(err.contains(word) && err.contains("3 frames"), "{err}");
    }
}

fn a_handle_whose_bytes_do_not_match_its_extent_is_refused_at_construction() {
    let err = Frames::from_rgb8(vec![0; 10], 4, 4, 1, 0.0).unwrap_err();
    assert!(err.contains("expected 48"), "{err}");
    let err = Frames::from_rgb8(Vec::new(), 0, 4, 1, 0.0).unwrap_err();
    assert!(err.contains("non-zero extent"), "{err}");
}

fn pcm_carries_its_own_rate_and_channels_into_the_wav_header() {
    let samples: Vec<f32> = (0..64).map(|i| (i as f32 / 32.0) - 1.0).collect();
    let pcm = Pcm::from_f32(samples.clone(), 24_000, 2).expect("build");
    let wav = pcm.encode(runtime::inferlet::AudioFormat::Wav);
    assert_eq!(&wav[..4], b"RIFF");
    assert_eq!(u32::from_le_bytes(wav[24..28].try_into().unwrap()), 24_000);
    assert_eq!(u16::from_le_bytes(wav[22..24].try_into().unwrap()), 2);
    assert_eq!(wav.len(), 44 + samples.len() * 2);

    let err = Pcm::from_f32(vec![0.0; 3], 24_000, 2).unwrap_err();
    assert!(err.contains("do not divide"), "{err}");
}
