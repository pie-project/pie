//! H.264 read in software, on any host: an mp4 track's samples to the
//! pictures asked for, no others kept. Progressive 8-bit 4:2:0; what else a
//! stream may be is refused by name.

use rusty_h264_decoder::Decoder;

use crate::color::{Matrix, yuv420_to_rgb8};
use crate::demux::{Sample, Track};
use crate::front::Rgb8;
use crate::video::affordable;

/// The most macroblocks a picture may have (level 6's half: 8192 x 4352): a
/// decoder keeps up to sixteen.
const MOST_MBS: u64 = 139_264;

/// What a stream's parameter set states of its pictures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Sps {
    width: u32,
    height: u32,
    matrix: Matrix,
}

/// A raw byte sequence payload, bit by bit; past its end, nothing.
struct Bits<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Bits<'_> {
    fn bit(&mut self) -> Option<u32> {
        let byte = self.bytes.get(self.at / 8)?;
        let bit = u32::from(byte >> (7 - self.at % 8) & 1);
        self.at += 1;
        Some(bit)
    }

    fn bits(&mut self, n: u32) -> Option<u32> {
        (0..n).try_fold(0u32, |v, _| Some(v << 1 | self.bit()?))
    }

    /// Exp-Golomb, unsigned.
    fn ue(&mut self) -> Option<u32> {
        let mut zeros = 0;
        while self.bit()? == 0 {
            zeros += 1;
            if zeros > 31 {
                return None;
            }
        }
        Some(((1u64 << zeros) - 1) as u32 + self.bits(zeros)?)
    }

    fn se(&mut self) -> Option<i32> {
        let v = i64::from(self.ue()?);
        Some(if v & 1 == 1 { (v + 1) / 2 } else { -v / 2 } as i32)
    }
}

/// A sequence parameter set (its NAL unit): `None` where it is malformed.
fn sps(nal: &[u8]) -> Option<Result<Sps, String>> {
    // Emulation prevention: the 3 of every 0 0 3 is no part of it.
    let (mut raw, mut zeros) = (Vec::with_capacity(nal.len()), 0);
    for &byte in nal.get(1..)? {
        if zeros >= 2 && byte == 3 {
            zeros = 0;
            continue;
        }
        zeros = if byte == 0 { zeros + 1 } else { 0 };
        raw.push(byte);
    }
    let mut r = Bits { bytes: &raw, at: 0 };
    let profile = r.bits(8)?;
    r.bits(16)?;
    r.ue()?;
    if [100, 110, 122, 244, 44, 83, 86, 118, 128, 138, 139, 134, 135].contains(&profile) {
        let chroma = r.ue()?;
        if chroma != 1 {
            let names = ["4:0:0", "4:2:0", "4:2:2", "4:4:4"];
            let name = names.get(chroma as usize)?;
            return Some(Err(format!("H.264 of {name} colour")));
        }
        let depth = 8 + r.ue()?.max(r.ue()?);
        if depth != 8 {
            return Some(Err(format!("H.264 of {depth} bits")));
        }
        r.bit()?;
        if r.bit()? == 1 {
            for list in 0..8 {
                if r.bit()? == 0 {
                    continue;
                }
                let (mut last, mut next) = (8i32, 8i32);
                for _ in 0..if list < 6 { 16 } else { 64 } {
                    if next != 0 {
                        next = (last + r.se()?).rem_euclid(256);
                    }
                    last = if next == 0 { last } else { next };
                }
            }
        }
    }
    r.ue()?;
    match r.ue()? {
        0 => {
            r.ue()?;
        }
        1 => {
            r.bit()?;
            r.se()?;
            r.se()?;
            for _ in 0..r.ue()?.min(256) {
                r.se()?;
            }
        }
        _ => {}
    }
    r.ue()?;
    r.bit()?;
    let (across, down) = (u64::from(r.ue()?) + 1, u64::from(r.ue()?) + 1);
    if r.bit()? == 0 {
        return Some(Err("interlaced H.264".into()));
    }
    if across * down > MOST_MBS {
        return Some(Err(format!(
            "H.264 pictures of {} x {}",
            across * 16,
            down * 16
        )));
    }
    r.bit()?;
    let mut cut = [0u32; 4];
    if r.bit()? == 1 {
        for side in &mut cut {
            *side = r.ue()?.checked_mul(2)?;
        }
    }
    let side = |mbs: u64, a: u32, b: u32| (mbs as u32 * 16).checked_sub(a.checked_add(b)?);
    let width = side(across, cut[0], cut[1])?;
    let height = side(down, cut[2], cut[3])?;
    if width == 0 || height == 0 {
        return None;
    }
    // The usability information: what matters of it is the colours'.
    let mut matrix = Matrix::BT601;
    if r.bit()? == 1 {
        if r.bit()? == 1 && r.bits(8)? == 255 {
            r.bits(32)?;
        }
        if r.bit()? == 1 {
            r.bit()?;
        }
        if r.bit()? == 1 {
            r.bits(3)?;
            let full = r.bit()? == 1;
            let coefficients = match r.bit()? {
                1 => {
                    r.bits(16)?;
                    r.bits(8)?
                }
                _ => 2,
            };
            matrix = Matrix::of(coefficients, full);
        }
    }
    Some(Ok(Sps {
        width,
        height,
        matrix,
    }))
}

/// The units of an mp4 sample, each behind its length of `wide` bytes.
fn units(mut sample: &[u8], wide: usize) -> impl Iterator<Item = &[u8]> {
    std::iter::from_fn(move || {
        let (size, rest) = sample.split_at_checked(wide)?;
        let size = size.iter().fold(0usize, |n, &b| n << 8 | usize::from(b));
        let (unit, rest) = rest.split_at_checked(size)?;
        sample = rest;
        Some(unit)
    })
}

/// A track of H.264, read.
#[derive(Clone, Debug)]
pub struct Stream {
    sps: Sps,
    /// Its parameter sets, each behind a start code.
    sets: Vec<u8>,
    /// The bytes a unit's length is stated in.
    wide: usize,
}

const START: [u8; 4] = [0, 0, 0, 1];

impl Stream {
    /// The stream of a track whose `avcC` is `config`.
    ///
    /// # Errors
    ///
    /// A configuration that is malformed, or a stream this decoder does not
    /// read, by name.
    pub fn of(config: &[u8]) -> Result<Stream, String> {
        let malformed = || "mp4: its `avcC` is malformed".to_string();
        let (&lengths, mut rest) = config
            .get(4..)
            .and_then(<[u8]>::split_first)
            .ok_or_else(malformed)?;
        let (mut sets, mut first) = (Vec::new(), None);
        // The sequence sets, then the picture sets.
        for mask in [0x1f, 0xff] {
            let (&count, left) = rest.split_first().ok_or_else(malformed)?;
            rest = left;
            for _ in 0..count & mask {
                let unit = units(rest, 2).next().ok_or_else(malformed)?;
                rest = &rest[2 + unit.len()..];
                if mask == 0x1f {
                    let read = sps(unit).ok_or_else(malformed)??;
                    if *first.get_or_insert(read) != read {
                        return Err("H.264 whose pictures change size".into());
                    }
                }
                sets.extend(START);
                sets.extend(unit);
            }
        }
        Ok(Stream {
            sps: first.ok_or_else(malformed)?,
            sets,
            wide: usize::from(lengths & 3) + 1,
        })
    }

    #[must_use]
    pub fn size(&self) -> (u32, u32) {
        (self.sps.width, self.sps.height)
    }

    /// The pictures of `track` shown at the places `wanted` holds
    /// (ascending, none twice), each given `each` as it is decoded, with its
    /// place. Runs of pictures none of them needs are passed over.
    ///
    /// # Errors
    ///
    /// What `each` refuses, a stream that is not as it states, or one of the
    /// pictures not decoded.
    pub fn pictures(
        &self,
        bytes: &[u8],
        track: &Track,
        wanted: &[u32],
        each: &mut dyn FnMut(u32, Option<Rgb8>) -> Result<(), String>,
    ) -> Result<(), String> {
        let is_wanted = |s: &Sample| s.shown.is_some_and(|at| wanted.binary_search(&at).is_ok());
        let coded = |s: &Sample| units(&bytes[s.at..s.at + s.size], self.wide);
        // (a sample files say to start at may lead pictures decoded from
        // those before it, but for an instant refresh)
        let refreshes =
            |s: &Sample| s.sync && coded(s).any(|nal| nal.first().is_some_and(|b| b & 0x1f == 5));
        // What is decoded: up to the last asked for of each run, but the
        // pictures no other is decoded from.
        let slice = |nal: &&[u8]| nal.first().is_some_and(|b| (1..=5).contains(&(b & 0x1f)));
        let referred = |s: &Sample| coded(s).filter(slice).any(|nal| nal[0] & 0x60 != 0);
        let mut runs: Vec<Vec<&Sample>> = Vec::new();
        for run in track.samples.chunk_by(|_, next| !refreshes(next)) {
            let reach = run.iter().rposition(is_wanted).map_or(0, |at| at + 1);
            let run = run[..reach].iter().filter(|s| is_wanted(s) || referred(s));
            runs.push(run.collect());
        }
        let count = runs.iter().map(Vec::len).sum();
        affordable(count, self.size(), track.seconds())?;
        // The fewest bytes a picture is coded in: a few for one that repeats
        // another, and an eighth of a bit a macroblock for one that starts.
        let blocks = (self.sps.width / 16 * (self.sps.height / 16)) as usize;
        let least = |s: &Sample| {
            if refreshes(s) {
                (blocks / 64).max(8)
            } else {
                8
            }
        };
        if runs.iter().flatten().any(|s| s.size < least(s)) {
            return Err("H.264 whose bytes hold no pictures of its size".into());
        }
        // A sample is one picture (the slice of its first macroblock is one),
        // in slices no more than cost a few of the largest.
        let whole = |s: &Sample| {
            let slices = || coded(s).filter(slice);
            let starts = slices().filter(|nal| nal.get(1).is_some_and(|b| b & 0x80 != 0));
            starts.count() == 1 && slices().count() * blocks <= 64 * MOST_MBS as usize
        };
        if !runs.iter().flatten().all(|s| whole(s)) {
            return Err("H.264 whose samples are not a picture each".into());
        }
        let mut unit = Vec::new();
        let mut given = 0;
        for run in runs.iter().filter(|run| !run.is_empty()) {
            let mut decoder = Decoder::new();
            unit.clear();
            unit.extend_from_slice(&self.sets);
            for &sample in run {
                let wanted = is_wanted(sample);
                for nal in coded(sample).filter(|nal| !nal.is_empty()) {
                    if nal[0] & 0x1f == 7 {
                        let read = sps(nal).ok_or("H.264: a malformed parameter set")??;
                        if (read.width, read.height) != self.size() {
                            return Err("H.264 whose pictures change size".into());
                        }
                    }
                    unit.extend(START);
                    unit.extend(nal);
                }
                let read = decoder.decode(&unit).map_err(|e| format!("H.264: {e}"))?;
                unit.clear();
                let Some(frame) = read else { continue };
                let place = sample.shown.filter(|_| wanted);
                let picture = place.map(|_| {
                    let mut rgb = Vec::with_capacity(frame.width * frame.height * 3);
                    yuv420_to_rgb8(
                        [&frame.y, &frame.u, &frame.v],
                        (frame.width, frame.height),
                        self.sps.matrix,
                        &mut rgb,
                    );
                    Rgb8 {
                        h: frame.height as u32,
                        w: frame.width as u32,
                        data: rgb,
                    }
                });
                given += usize::from(picture.is_some());
                each(place.unwrap_or(0), picture)?;
                decoder.recycle_frame(frame);
            }
        }
        if given != wanted.len() {
            return Err("H.264: some of its pictures do not decode".into());
        }
        Ok(())
    }
}
