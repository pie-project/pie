//! A coded sound read: FLAC, MP3, AAC (bare or in an MP4), and Vorbis and
//! Opus (in Ogg or WebM), mixed to mono a packet at a time. The bytes are a
//! client's: one that is broken or never ends is refused.

use crate::clip::{LONGEST, RATES, refuse};
use crate::front::Result;
use std::panic::{AssertUnwindSafe, catch_unwind};
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::codecs::audio::well_known::CODEC_ID_OPUS;
use symphonia::core::codecs::registry::CodecRegistry;
use symphonia::core::errors::Error;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;

/// The packets a sound cut out of a longer one may open with that lean on
/// what went before them.
const LEANING: usize = 8;

/// What `bytes` open as, of the kinds read here.
pub(crate) fn kind(bytes: &[u8]) -> Option<&'static str> {
    Some(match bytes {
        [b'f', b'L', b'a', b'C', ..] => "FLAC",
        [b'O', b'g', b'g', b'S', ..] => "Ogg",
        // (a frame of layer 0 is AAC's own)
        [0xff, b, ..] if b & 0xf6 == 0xf0 => "AAC",
        [b'I', b'D', b'3', ..] | [0xff, 0xe0..=0xff, ..] => "MP3",
        [0x1a, 0x45, 0xdf, 0xa3, ..] => "WebM",
        _ if crate::demux::is_mp4(bytes) => "MP4",
        _ => return None,
    })
}

/// Gives `take` the samples of `bytes`, a file of `kind`, as they are
/// decoded, and their rate.
pub(crate) fn decode(bytes: &[u8], kind: &str, mut take: impl FnMut(&[f32], u32)) -> Result<()> {
    let read = catch_unwind(AssertUnwindSafe(|| packets(bytes, kind, &mut take)));
    read.unwrap_or_else(|_| Err("it is malformed".into()))
        .map_err(|why| refuse(format!("the {kind} file does not read: {why}")))
}

fn packets(
    bytes: &[u8],
    kind: &str,
    take: &mut dyn FnMut(&[f32], u32),
) -> std::result::Result<(), String> {
    let said = |why: Error| match why {
        Error::IoError(_) => "it is cut short".to_string(),
        why => why.to_string(),
    };
    let source = MediaSourceStream::new(Box::new(std::io::Cursor::new(bytes)), Default::default());
    let (format, meta) = (FormatOptions::default(), MetadataOptions::default());
    let mut file = symphonia::default::get_probe()
        .probe(&Hint::new(), source, format, meta)
        .map_err(said)?;
    let mut codecs = CodecRegistry::new();
    symphonia::default::register_enabled_codecs(&mut codecs);
    codecs.register_audio_decoder::<symphonia_opus::OpusDecoder>();

    let track = (file.first_track(TrackType::Audio)).ok_or("it holds no sound")?;
    let (id, stated) = (track.id, track.num_frames.filter(|_| kind == "FLAC"));
    let coding = (track.codec_params.as_ref())
        .and_then(|params| params.audio())
        .ok_or("it does not say how its sound is coded")?;
    let mut decoder = codecs
        .make_audio_decoder(coding, &AudioDecoderOptions::default())
        .map_err(|_| "its sound is of a coding not read here")?;

    // What is played of it: an MP4 says itself, and Opus how long its coder
    // led in, in samples of 48 kHz whatever its rate.
    let opus = coding.codec == CODEC_ID_OPUS;
    let lead = (coding.extra_data.as_deref().filter(|_| opus))
        .and_then(|head| head.get(10..12))
        .map_or(0.0, |n| {
            f64::from(u16::from_le_bytes([n[0], n[1]])) / 48_000.0
        });
    let played = match kind {
        "MP4" => crate::demux::played(bytes),
        _ => Some((lead, f64::INFINITY)),
    };
    let (mut rate, mut at, mut leaning) = (0u32, 0usize, 0);
    let (mut mixed, mut each) = (Vec::new(), Vec::new());
    loop {
        let packet = match file.next_packet() {
            Ok(Some(packet)) => packet,
            Ok(None) => break,
            // (a stream of frames alone ends where it was cut)
            Err(Error::IoError(_)) if matches!(kind, "MP3" | "AAC") => break,
            Err(why) => return Err(said(why)),
        };
        if packet.track_id != id {
            continue;
        }
        let part = match decoder.decode(&packet) {
            Ok(part) => part,
            Err(_) if kind == "MP3" && at == 0 && leaning < LEANING => {
                leaning += 1;
                continue;
            }
            Err(why) => return Err(said(why)),
        };
        if part.frames() == 0 {
            continue;
        }
        let of = part.spec().rate();
        if rate == 0 {
            rate = of;
        }
        if of != rate || !RATES.contains(&rate) {
            return Err(format!("its sound of {of} Hz is not read"));
        }
        let channels = part.num_planes().max(1);
        part.copy_to_vec_interleaved::<f32>(&mut each);
        mixed.clear();
        mixed.extend(
            each.chunks_exact(channels)
                .map(|frame| frame.iter().sum::<f32>() / channels as f32),
        );
        if opus {
            // (its last frame's padding, which its decoder leaves on)
            let padding = packet.trim_end.get() * u64::from(rate) / 48_000;
            mixed.truncate(mixed.len().saturating_sub(padding as usize));
        }
        let (from, to) = played.map_or((0, usize::MAX), |(from, to)| {
            let samples = |seconds: f64| (seconds * f64::from(rate)).round() as usize;
            (samples(from), samples(to))
        });
        let of = |edge: usize| edge.saturating_sub(at).min(mixed.len());
        if of(from) < of(to) {
            take(&mixed[of(from)..of(to)], rate);
        }
        at += mixed.len();
        if at / rate as usize > LONGEST {
            return Err(format!("it lasts over {} hours", LONGEST / 3600));
        }
    }
    if at == 0 {
        return Err("it holds no sound".into());
    }
    if stated.is_some_and(|stated| (at as u64) < stated) {
        return Err("it is cut short".into());
    }
    Ok(())
}
