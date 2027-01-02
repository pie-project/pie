use media::{Error, Job, Limits};

#[test]
fn a_single_requested_frame_may_cost_many_decodes() {
    let limits = Limits {
        input_bytes: 100,
        output_bytes: 24,
        peak_bytes: 100,
        pixels: 12,
        samples: 0,
        frames: 4,
    };
    let mut job = Job::new(limits, &|| false);
    for _ in 0..3 {
        job.charge_pixels(4).unwrap();
    }
    assert_eq!(job.charge_pixels(4), Err(Error::Limit));
    assert_eq!(
        Job::new(limits, &|| true).charge_pixels(0),
        Err(Error::Cancelled)
    );
}

#[cfg(any(feature = "image", feature = "video"))]
#[test]
fn alpha_counts_and_products_are_checked() {
    let size = media::Size {
        width: 2,
        height: 3,
    };
    assert_eq!(size.bytes(2, false), Ok(36));
    assert_eq!(size.bytes(2, true), Ok(48));
    assert_eq!(size.bytes(0, true), Err(Error::Invalid));
    assert_eq!(
        media::Size {
            width: u32::MAX,
            height: u32::MAX
        }
        .bytes(2, true),
        Err(Error::Limit)
    );
}

#[cfg(feature = "video")]
#[test]
fn even_dimensions_are_independent_of_the_maximum() {
    let s = |width, height| media::Size { width, height };
    let bounds = media::Bounds {
        min: s(2, 2),
        max: s(64, 64),
        multiple: s(2, 2),
    };
    assert!(bounds.admits(s(2, 64)));
    assert!(!bounds.admits(s(3, 32)));
    assert!(!bounds.admits(s(32, 63)));
    assert!(!bounds.admits(s(66, 64)));
}

#[cfg(any(feature = "audio", feature = "video", feature = "dsp"))]
#[test]
fn count_pcm_time_steps_instead_of_interleaved_values() {
    let pcm = |n, valid| {
        media::Pcm::new(
            vec![0.; n].into(),
            48000.try_into().unwrap(),
            2.try_into().unwrap(),
            valid,
        )
    };
    assert_eq!(pcm(8, 3).unwrap().valid(), 3);
    assert!(matches!(pcm(7, 3), Err(Error::Invalid)));
    assert!(matches!(pcm(8, 5), Err(Error::Invalid)));
}
