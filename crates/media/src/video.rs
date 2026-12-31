//! A client's clip read a few pictures at a time: what it holds is found
//! first, and only the pictures asked for are decoded and kept, each at the
//! size asked for. A y4m, a GIF and an mp4 or QuickTime file of progressive
//! 8-bit H.264 are read here, on any host, and one of AV1 on a native one;
//! what else `ffmpeg` reads is read
//! by the one installed ([`crate::ffmpeg`]), and refused where there is none.

use std::sync::atomic::{AtomicBool, Ordering};

use crate::front::Rgb8;
use crate::still::{Filter, resize};
use crate::{demux, gif, h264, y4m};

/// The most bytes the pictures of one reading may take.
const MOST: usize = 1 << 30;

#[derive(Debug)]
enum Source {
    Y4m(y4m::Stream),
    Gif,
    /// A picture: a clip of one.
    Still(Rgb8),
    Mp4(Box<(demux::Track, Coded)>),
    #[cfg(not(target_arch = "wasm32"))]
    Ffmpeg(crate::ffmpeg::Clip),
}

/// A track's stream, by what reads it.
#[derive(Debug)]
enum Coded {
    H264(h264::Stream),
    #[cfg(not(target_arch = "wasm32"))]
    Av1(crate::av1_in::Stream),
}

/// A clip: its pictures' size, upright, how many it holds and how many a
/// second, 0 where it states none.
#[derive(Debug)]
pub struct Clip {
    pub width: u32,
    pub height: u32,
    pub count: u32,
    pub fps: f64,
    /// Whether its file holds sound beside them.
    pub sound: bool,
    source: Source,
}

/// The name by which `ffmpeg` reads the container `bytes` open as.
fn container(bytes: &[u8]) -> Option<&'static str> {
    if demux::is_mp4(bytes) {
        return Some("mov");
    }
    match bytes {
        [0x1a, 0x45, 0xdf, 0xa3, ..] => Some("matroska"),
        [
            b'R',
            b'I',
            b'F',
            b'F',
            _,
            _,
            _,
            _,
            b'A',
            b'V',
            b'I',
            b' ',
            ..,
        ] => Some("avi"),
        _ => None,
    }
}

/// The most pixels decoded for one reading, the pictures decoded to reach
/// those asked for among them: two minutes of 1920 x 1080 at 60 a second.
const MOST_DECODED: u64 = 1920 * 1080 * 60 * 120;

/// Refuses a reading that decodes `count` pictures of `width` x `height` to
/// reach those asked for over `seconds` of a clip, where they are more than
/// one may cost, naming how much of it would pass.
pub(crate) fn affordable(
    count: usize,
    (width, height): (u32, u32),
    seconds: f64,
) -> Result<(), String> {
    let pixels = (count as u64).saturating_mul(u64::from(width) * u64::from(height));
    if pixels <= MOST_DECODED {
        return Ok(());
    }
    let passes = (seconds * MOST_DECODED as f64 / pixels as f64).floor();
    Err(format!(
        "{seconds:.0} s of {width} x {height} ({count} pictures) are more than is decoded for one \
         clip: {passes:.0} s of it would pass, or all of it at a smaller size"
    ))
}

/// Ends a reading no one waits for: nothing else does, what one may cost
/// being bounded before it starts ([`affordable`]).
fn still_wanted(gone: &AtomicBool) -> Result<(), String> {
    match gone.load(Ordering::Relaxed) {
        true => Err("no one waits for the clip".into()),
        false => Ok(()),
    }
}

impl Clip {
    /// The clip `bytes` hold; its reading ends as `gone` is set.
    ///
    /// # Errors
    ///
    /// Bytes that are no clip, or one no decoder here reads.
    pub fn open(bytes: &[u8], gone: &AtomicBool) -> Result<Clip, String> {
        if bytes.starts_with(b"YUV4MPEG2 ") {
            let stream = y4m::read(bytes)?;
            return Ok(Clip {
                width: stream.width,
                height: stream.height,
                count: stream.frames.len() as u32,
                fps: stream.fps,
                sound: false,
                source: Source::Y4m(stream),
            });
        }
        if bytes.starts_with(b"GIF8") {
            return Clip::gif(bytes, gone);
        }
        if demux::is_mp4(bytes) {
            return Clip::mp4(bytes).or_else(|why| Clip::installed(bytes, gone, &why));
        }
        if container(bytes).is_some() {
            return Clip::installed(bytes, gone, "the file");
        }
        let (data, width, height) = crate::still::decode(bytes).map_err(
            |_| "the bytes are no clip: send an mp4, a QuickTime file, a WebM, a GIF or a y4m",
        )?;
        Ok(Clip {
            width,
            height,
            count: 1,
            fps: 0.0,
            sound: false,
            source: Source::Still(Rgb8 {
                h: height,
                w: width,
                data,
            }),
        })
    }

    fn mp4(bytes: &[u8]) -> Result<Clip, String> {
        let track = demux::pictures(bytes)?;
        let coded = match &track.codec {
            b"avc1" | b"avc3" => {
                let stream = h264::Stream::of(&track.config)?;
                if stream.size() != track.size {
                    return Err("H.264 of another size than its file states".into());
                }
                (stream.size(), Coded::H264(stream))
            }
            #[cfg(not(target_arch = "wasm32"))]
            b"av01" => (
                track.size,
                Coded::Av1(crate::av1_in::Stream::of(&track.config)?),
            ),
            other => return Err(coding(*other)),
        };
        let ((w, h), stream) = coded;
        let lies = track.turns % 2 == 1;
        Ok(Clip {
            width: if lies { h } else { w },
            height: if lies { w } else { h },
            count: track.shown,
            fps: track.fps,
            sound: track.sound,
            source: Source::Mp4(Box::new((track, stream))),
        })
    }

    fn gif(bytes: &[u8], gone: &AtomicBool) -> Result<Clip, String> {
        let (mut size, mut count, mut lasts) = ((0, 0), 0u32, 0.0f64);
        gif::each(bytes, gone, |rgb, ms| {
            size = (rgb.w, rgb.h);
            count += 1;
            lasts += f64::from(ms);
            affordable(count as usize, size, lasts / 1000.0)?;
            still_wanted(gone)
        })?;
        let fps = if lasts > 0.0 {
            f64::from(count) * 1000.0 / lasts
        } else {
            0.0
        };
        Ok(Clip {
            width: size.0,
            height: size.1,
            count,
            fps,
            sound: false,
            source: Source::Gif,
        })
    }

    /// The clip by the `ffmpeg` installed; `what`, why it is not read here.
    #[cfg(not(target_arch = "wasm32"))]
    fn installed(bytes: &[u8], gone: &AtomicBool, what: &str) -> Result<Clip, String> {
        let container = container(bytes).ok_or("the bytes are no clip")?;
        let clip = crate::ffmpeg::Clip::open(bytes, container, gone)
            .map_err(|why| format!("{what}: {why}"))?;
        Ok(Clip {
            width: clip.width,
            height: clip.height,
            count: clip.count,
            fps: clip.fps,
            sound: clip.sound,
            source: Source::Ffmpeg(clip),
        })
    }

    #[cfg(target_arch = "wasm32")]
    fn installed(_: &[u8], _: &AtomicBool, what: &str) -> Result<Clip, String> {
        Err(format!(
            "{what} is not read in a browser: send an mp4 of H.264, a GIF or a y4m"
        ))
    }

    /// The pictures at the places `at` holds, in its order and as often as
    /// it does, each resampled by `filter` to `width` x `height`: RGB, one
    /// after the next. `bytes` are those it was opened on.
    ///
    /// # Errors
    ///
    /// A place past the last, a size of nothing or of too much, or pictures
    /// that do not decode.
    pub fn pictures(
        &self,
        bytes: &[u8],
        at: &[u32],
        (width, height): (u32, u32),
        filter: Filter,
        gone: &AtomicBool,
    ) -> Result<Vec<u8>, String> {
        let one = (width as usize)
            .checked_mul(height as usize)
            .and_then(|pixels| pixels.checked_mul(3))
            .filter(|&one| one > 0)
            .ok_or_else(|| format!("pictures of {width} x {height}"))?;
        let whole = one
            .checked_mul(at.len())
            .filter(|&whole| whole <= MOST)
            .ok_or_else(|| {
                format!(
                    "{} pictures of {width} x {height} are past {MOST} bytes",
                    at.len()
                )
            })?;
        if let Some(past) = at.iter().find(|&&place| place >= self.count) {
            return Err(format!("picture {past} of a clip of {}", self.count));
        }
        let mut wanted = at.to_vec();
        wanted.sort_unstable();
        wanted.dedup();
        let mut out = vec![0; whole];
        let mut put = |place: u32, rgb: &Rgb8| {
            let sized = resize(&rgb.data, rgb.w, rgb.h, width, height, filter)?;
            for (slot, _) in at.iter().enumerate().filter(|(_, p)| **p == place) {
                out[slot * one..][..one].copy_from_slice(&sized);
            }
            still_wanted(gone)
        };
        match &self.source {
            Source::Y4m(stream) => {
                for &place in &wanted {
                    let mut data = Vec::new();
                    stream.frame(bytes, place as usize, &mut data);
                    let (w, h) = (stream.width, stream.height);
                    put(place, &Rgb8 { h, w, data })?;
                }
            }
            Source::Still(rgb) => put(0, rgb)?,
            Source::Gif => {
                let mut place = 0;
                gif::each(bytes, gone, |rgb, _| {
                    let is = wanted.binary_search(&place).is_ok();
                    let read = if is {
                        put(place, &rgb)
                    } else {
                        still_wanted(gone)
                    };
                    place += 1;
                    read
                })?;
            }
            Source::Mp4(read) => {
                let (track, stream) = &**read;
                let mut each = |place, rgb: Option<Rgb8>| match rgb {
                    Some(rgb) => put(place, &turned(rgb, track.turns)),
                    None => still_wanted(gone),
                };
                match stream {
                    Coded::H264(stream) => stream.pictures(bytes, track, &wanted, &mut each)?,
                    #[cfg(not(target_arch = "wasm32"))]
                    Coded::Av1(stream) => stream.pictures(bytes, track, &wanted, &mut each)?,
                }
            }
            #[cfg(not(target_arch = "wasm32"))]
            Source::Ffmpeg(clip) => {
                clip.pictures(&wanted, gone, &mut |place, rgb| put(place, &rgb))?
            }
        }
        Ok(out)
    }
}

/// A coding as people name it, by the name of its mp4 entry.
fn coding(entry: [u8; 4]) -> String {
    match &entry {
        b"hvc1" | b"hev1" | b"dvh1" | b"dvhe" => "HEVC".into(),
        b"av01" => "AV1".into(),
        b"vp09" => "VP9".into(),
        b"mp4v" => "MPEG-4 part 2".into(),
        other => format!("`{}`", String::from_utf8_lossy(other)),
    }
}

/// `rgb` turned clockwise by `turns` quarters.
fn turned(rgb: Rgb8, turns: u8) -> Rgb8 {
    if turns == 0 {
        return rgb;
    }
    let (h, w) = (rgb.h as usize, rgb.w as usize);
    let (th, tw) = if turns == 2 { (h, w) } else { (w, h) };
    let mut data = Vec::with_capacity(rgb.data.len());
    for y in 0..th {
        for x in 0..tw {
            let (sy, sx) = match turns {
                1 => (h - 1 - x, y),
                2 => (h - 1 - y, w - 1 - x),
                _ => (x, w - 1 - y),
            };
            data.extend_from_slice(&rgb.data[(sy * w + sx) * 3..][..3]);
        }
    }
    Rgb8 {
        h: th as u32,
        w: tw as u32,
        data,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_clip_is_read_where_asked_and_no_further_than_it_may_cost() {
        let mut clip = b"YUV4MPEG2 W2 H2 F10:1\n".to_vec();
        for level in [16, 126, 235] {
            clip.extend(b"FRAME\n");
            clip.extend([level, level, level, level, 128, 128]);
        }
        let here = AtomicBool::new(false);
        let read = Clip::open(&clip, &here).unwrap();
        assert_eq!((read.count, read.fps), (3, 10.0));
        let at = |places: &[u32]| read.pictures(&clip, places, (1, 1), Filter::Bilinear, &here);
        assert_eq!(
            at(&[2, 0, 2]).unwrap(),
            [255, 255, 255, 0, 0, 0, 255, 255, 255]
        );
        assert!(at(&[3]).is_err());
        here.store(true, Ordering::Relaxed);
        assert!(at(&[0]).is_err());
        assert!(affordable(7200, (1920, 1080), 120.0).is_ok());
        let why = affordable(14_400, (1920, 1080), 240.0).unwrap_err();
        assert!(why.contains("120 s of it would pass"), "{why}");
        let wide = Rgb8 {
            h: 1,
            w: 2,
            data: vec![1, 1, 1, 2, 2, 2],
        };
        assert_eq!(turned(wide, 1).data, [1, 1, 1, 2, 2, 2]);
    }
}
