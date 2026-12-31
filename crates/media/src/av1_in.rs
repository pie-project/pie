//! AV1 read in software, on any native host: an mp4 track's samples to the
//! pictures asked for, no others kept. 4:2:0 of 8 or 10 bits, the latter cut
//! to eight; what else a stream may be is refused by name.

use re_rav1d::dav1d::pixel::YUVRange;
use re_rav1d::dav1d::{Decoder, Picture, PixelLayout, PlanarImageComponent as Plane, Settings};

use crate::color::{Matrix, yuv420_to_rgb8};
use crate::demux::{Sample, Track};
use crate::front::Rgb8;
use crate::video::affordable;

/// The most pixels of a picture (8192 x 4352).
const MOST_PIXELS: u32 = 8192 * 4352;

/// A track of AV1, read.
#[derive(Clone, Debug)]
pub struct Stream {
    /// The units its `av1C` states ahead of its first sample.
    ahead: Vec<u8>,
}

impl Stream {
    /// The stream of a track whose `av1C` is `config`.
    ///
    /// # Errors
    ///
    /// A configuration that is malformed, or a stream not read here, by name.
    pub fn of(config: &[u8]) -> Result<Stream, String> {
        let [_, _, coding, _, ahead @ ..] = config else {
            return Err("mp4: its `av1C` is malformed".into());
        };
        // Twelve bits, no chroma, or chroma not halved both ways.
        if coding & 0x20 != 0 || coding & 0x1c != 0x0c {
            return Err("AV1 of other than 4:2:0 at 8 or 10 bits".into());
        }
        Ok(Stream {
            ahead: ahead.to_vec(),
        })
    }

    /// The pictures of `track` shown at the places `wanted` holds
    /// (ascending, none twice), each given `each` as it is decoded, with its
    /// place; every other one decoded is given it as none. Runs of pictures
    /// none of them needs are passed over.
    ///
    /// # Errors
    ///
    /// What `each` refuses, or pictures that do not decode.
    pub fn pictures(
        &self,
        bytes: &[u8],
        track: &Track,
        wanted: &[u32],
        each: &mut dyn FnMut(u32, Option<Rgb8>) -> Result<(), String>,
    ) -> Result<(), String> {
        let failed = |e| format!("AV1: {e}");
        let is_wanted = |at: Option<u32>| at.is_some_and(|at| wanted.binary_search(&at).is_ok());
        let runs = || track.samples.chunk_by(|_, next| !next.sync);
        let reach = |run: &[Sample]| {
            run.iter()
                .rposition(|s| is_wanted(s.shown))
                .map_or(0, |at| at + 1)
        };
        affordable(runs().map(reach).sum(), track.size, track.seconds())?;
        let mut given = 0;
        for run in runs() {
            let run = &run[..reach(run)];
            if run.is_empty() {
                continue;
            }
            let mut settings = Settings::new();
            settings.set_n_threads(2);
            settings.set_max_frame_delay(1);
            settings.set_frame_size_limit(MOST_PIXELS);
            let mut decoder = Decoder::with_settings(&settings).map_err(failed)?;
            let mut take = |decoder: &mut Decoder| -> Result<(), String> {
                while let Some(picture) = next(decoder)? {
                    let index = picture.timestamp().and_then(|t| usize::try_from(t).ok());
                    let shown = index.and_then(|i| run.get(i)).and_then(|s| s.shown);
                    let place = shown.filter(|_| is_wanted(shown));
                    given += usize::from(place.is_some());
                    let rgb = place.map(|_| rgb(&picture)).transpose()?;
                    each(place.unwrap_or(0), rgb)?;
                }
                Ok(())
            };
            for (i, sample) in run.iter().enumerate() {
                let coded = &bytes[sample.at..sample.at + sample.size];
                let ahead = if i == 0 { &self.ahead[..] } else { &[] };
                let unit = [ahead, coded].concat();
                let mut sent = decoder.send_data(unit, None, Some(i as i64), None);
                loop {
                    let waits = match sent {
                        Ok(()) => false,
                        Err(e) if e.is_again() => true,
                        Err(e) => return Err(failed(e)),
                    };
                    take(&mut decoder)?;
                    if !waits {
                        break;
                    }
                    sent = decoder.send_pending_data();
                }
            }
            take(&mut decoder)?;
        }
        if given != wanted.len() {
            return Err("AV1: some of its pictures do not decode".into());
        }
        Ok(())
    }
}

/// The next picture `decoder` has ready.
fn next(decoder: &mut Decoder) -> Result<Option<Picture>, String> {
    match decoder.get_picture() {
        Ok(picture) => Ok(Some(picture)),
        Err(e) if e.is_again() => Ok(None),
        Err(e) => Err(format!("AV1: {e}")),
    }
}

fn rgb(picture: &Picture) -> Result<Rgb8, String> {
    if picture.pixel_layout() != PixelLayout::I420 {
        return Err("AV1 of other than 4:2:0".into());
    }
    let (w, h) = (picture.width() as usize, picture.height() as usize);
    let bits = picture.bits_per_component().map_or(8, |b| b.0);
    let plane = |of: Plane, w: usize, h: usize| -> Vec<u8> {
        let (stride, data) = (picture.stride(of) as usize, picture.plane(of));
        let rows = data.chunks(stride.max(1)).take(h);
        match bits {
            8 => rows.flat_map(|row| &row[..w]).copied().collect(),
            _ => rows
                .flat_map(|row| row[..2 * w].as_chunks::<2>().0)
                .map(|&two| (u16::from_ne_bytes(two) >> (bits - 8)).min(255) as u8)
                .collect(),
        }
    };
    let half = (w.div_ceil(2), h.div_ceil(2));
    let planes = [
        plane(Plane::Y, w, h),
        plane(Plane::U, half.0, half.1),
        plane(Plane::V, half.0, half.1),
    ];
    let full = picture.color_range() == YUVRange::Full;
    let matrix = Matrix::of(picture.matrix_coefficients() as u32, full);
    let mut data = Vec::with_capacity(w * h * 3);
    yuv420_to_rgb8(
        [&planes[0], &planes[1], &planes[2]],
        (w, h),
        matrix,
        &mut data,
    );
    Ok(Rgb8 {
        h: h as u32,
        w: w as u32,
        data,
    })
}
