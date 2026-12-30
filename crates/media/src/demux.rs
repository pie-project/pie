//! An mp4 or a QuickTime file read: its first picture track, each sample
//! where it lies, when it is shown and whether decoding may start at it.
//! The bytes are a client's: every table is bounded by the file that holds
//! it before a sample of it is written down.

use crate::mp4::{Node, find, parse_boxes};

/// A coded picture of a track.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sample {
    pub at: usize,
    pub size: usize,
    /// When it is shown, in the track's ticks from the first shown.
    pub pts: i64,
    /// Whether decoding may start at it.
    pub sync: bool,
    /// Its place among those shown; none where the file cuts it out.
    pub shown: Option<u32>,
}

/// A track of pictures, its samples in the order they are decoded.
#[derive(Clone, Debug, PartialEq)]
pub struct Track {
    /// Its samples' coding, as its entry names it (`avc1`).
    pub codec: [u8; 4],
    /// The coding's own header (`avcC`'s body), empty where it has none.
    pub config: Vec<u8>,
    /// Its pictures' width and height, before they are turned.
    pub size: (u32, u32),
    pub samples: Vec<Sample>,
    /// The pictures shown, and how many a second.
    pub shown: u32,
    pub fps: f64,
    /// Whether the file holds sound beside them.
    pub sound: bool,
    /// The quarter turns clockwise its pictures are shown at.
    pub turns: u8,
}

impl Track {
    /// How long its pictures are shown, in seconds.
    #[must_use]
    pub fn seconds(&self) -> f64 {
        if self.fps > 0.0 {
            return f64::from(self.shown) / self.fps;
        }
        0.0
    }
}

/// Whether `bytes` open as an mp4 or a QuickTime file does.
#[must_use]
pub fn is_mp4(bytes: &[u8]) -> bool {
    matches!(
        bytes.get(4..8),
        Some(b"ftyp" | b"moov" | b"mdat" | b"wide" | b"free" | b"skip")
    )
}

/// Big-endian fields of a box's body, none past its end.
struct Fields<'a>(&'a [u8]);

impl Fields<'_> {
    fn u32(&self, at: usize) -> Option<u32> {
        let bytes = self.0.get(at..at.checked_add(4)?)?;
        Some(u32::from_be_bytes(bytes.try_into().ok()?))
    }

    fn u64(&self, at: usize) -> Option<u64> {
        let bytes = self.0.get(at..at.checked_add(8)?)?;
        Some(u64::from_be_bytes(bytes.try_into().ok()?))
    }

    /// The rows of a full box's table, `width` bytes each from `at` on, as
    /// many as it states and no more than it holds.
    fn rows(&self, count_at: usize, width: usize) -> impl Iterator<Item = Fields<'_>> {
        let stated = self.u32(count_at).unwrap_or(0) as usize;
        let rows = self.0.get(count_at + 4..).unwrap_or(&[]);
        rows.chunks_exact(width).take(stated).map(Fields)
    }
}

/// The first picture track of `bytes`.
///
/// # Errors
///
/// A file of no such track, one whose tables do not agree with it, or one
/// whose samples lie in fragments.
pub fn pictures(bytes: &[u8]) -> Result<Track, String> {
    let nodes = parse_boxes(bytes).map_err(|why| format!("mp4: {why}"))?;
    let moov = find(&nodes, "moov").ok_or("mp4: the file has no `moov`: it is cut short")?;
    if find(&moov.children, "mvex").is_some() {
        return Err("mp4: its pictures lie in fragments".into());
    }
    let kind = |trak: &Node| {
        find(&trak.children, "mdia/hdlr").and_then(|hdlr| bytes.get(hdlr.body + 8..hdlr.body + 12))
    };
    let mut tracks = moov.children.iter().filter(|node| node.name() == "trak");
    let sound = tracks.clone().any(|trak| kind(trak) == Some(&b"soun"[..]));
    let trak = tracks
        .find(|trak| kind(trak) == Some(&b"vide"[..]))
        .ok_or("mp4: the file holds no pictures")?;
    let ticks = find(&moov.children, "mvhd").and_then(|mvhd| {
        let body = Fields(bytes.get(mvhd.body..mvhd.offset + mvhd.size)?);
        body.u32(if body.0.first() == Some(&1) { 20 } else { 12 })
    });
    track(bytes, trak, f64::from(ticks.unwrap_or(0)))
        .map(|track| Track { sound, ..track })
        .ok_or_else(|| "mp4: the track's tables are malformed".to_string())
}

/// The seconds of its first sound track an mp4 plays, from and to, where it
/// says: what a coder led in with and padded the last frame by lie outside.
pub(crate) fn played(bytes: &[u8]) -> Option<(f64, f64)> {
    let nodes = parse_boxes(bytes).ok()?;
    let body = |node: &Node| Some(Fields(bytes.get(node.body..node.offset + node.size)?));
    let moov = find(&nodes, "moov")?;
    let trak = moov.children.iter().find(|node| {
        let hdlr = find(&node.children, "mdia/hdlr").and_then(body);
        node.name() == "trak" && hdlr.is_some_and(|hdlr| hdlr.0.get(8..12) == Some(b"soun"))
    })?;
    let ticks = per_second(&body(find(&trak.children, "mdia/mdhd")?)?)?;
    let movie = per_second(&body(find(&moov.children, "mvhd")?)?)?;
    let (from, to) = edit(
        &body(find(&trak.children, "edts/elst")?)?,
        ticks,
        movie,
        0.0,
    )?;
    let seconds = |at: i64| at as f64 / ticks;
    Some((seconds(from), seconds(to)))
}

/// The ticks a second an `mdhd` or an `mvhd` counts in.
fn per_second(header: &Fields) -> Option<f64> {
    let at = if header.0.first() == Some(&1) { 20 } else { 12 };
    header.u32(at).filter(|&n| n > 0).map(f64::from)
}

/// The ticks, `ticks` a second, a track is shown from and to: its first edit
/// that holds any. `movie`: the ticks a second an edit's length is stated in,
/// and `more` of them it is taken to last past it.
fn edit(elst: &Fields, ticks: f64, movie: f64, more: f64) -> Option<(i64, i64)> {
    let wide = elst.0.first() == Some(&1);
    let (lasts, at) = elst.rows(4, if wide { 20 } else { 12 }).find_map(|r| {
        let (lasts, at) = match wide {
            true => (r.u64(0)?, r.u64(8)? as i64),
            false => (u64::from(r.u32(0)?), i64::from(r.u32(4)? as i32)),
        };
        (at >= 0).then_some((lasts, at))
    })?;
    let to = match lasts > 0 && movie > 0.0 {
        true => at.saturating_add(((lasts as f64 + more) / movie * ticks) as i64),
        false => i64::MAX,
    };
    Some((at, to))
}

/// `movie`: the ticks a second an edit's length is stated in.
fn track(bytes: &[u8], trak: &Node, movie: f64) -> Option<Track> {
    let body = |node: &Node| Fields(&bytes[node.body..node.offset + node.size]);
    let of = |path: &str| find(&trak.children, path).map(body);
    let stbl = |name: &str| of(&format!("mdia/minf/stbl/{name}"));

    let entry = find(&trak.children, "mdia/minf/stbl/stsd")?
        .children
        .first()?;
    let config = (entry.children.iter())
        .find(|node| matches!(&node.kind, b"avcC" | b"hvcC" | b"av1C"))
        .map_or(Vec::new(), |node| body(node).0.to_vec());

    let sides = Fields(&bytes[entry.body..]).u32(24)?;
    let size = (sides >> 16, sides & 0xffff);

    // How each is laid: its size, then the chunk it is in.
    let stsz = stbl("stsz")?;
    let (every, count) = (stsz.u32(4)? as usize, stsz.u32(8)? as usize);
    // (a sample is a byte at least)
    if count == 0 || count > bytes.len() || count.checked_mul(every)? > bytes.len() {
        return None;
    }
    let mut samples = Vec::with_capacity(count);
    let sizes: Vec<usize> = match every {
        0 => stsz
            .rows(8, 4)
            .filter_map(|r| r.u32(0))
            .map(|n| n as usize)
            .collect(),
        every => vec![every; count],
    };
    // (no two share a byte: all of them are read)
    if sizes.len() != count || sizes.iter().sum::<usize>() > bytes.len() {
        return None;
    }
    let chunks: Vec<u64> = match (stbl("stco"), stbl("co64")) {
        (Some(stco), _) => stco
            .rows(4, 4)
            .filter_map(|r| r.u32(0))
            .map(u64::from)
            .collect(),
        (None, Some(co64)) => co64.rows(4, 8).filter_map(|r| r.u64(0)).collect(),
        (None, None) => return None,
    };
    let stsc = stbl("stsc")?;
    let runs: Vec<(usize, u32)> = (stsc.rows(4, 12))
        .filter_map(|r| Some(((r.u32(0)? as usize).checked_sub(1)?, r.u32(4)?)))
        .collect();
    let mut run = 0;
    for (chunk, &from) in chunks.iter().enumerate() {
        while runs.get(run + 1).is_some_and(|next| next.0 <= chunk) {
            run += 1;
        }
        let mut at = usize::try_from(from).ok()?;
        for _ in 0..runs.get(run)?.1 {
            let Some(&size) = sizes.get(samples.len()) else {
                break;
            };
            if at.checked_add(size)? > bytes.len() {
                return None;
            }
            samples.push(Sample {
                at,
                size,
                pts: 0,
                sync: false,
                shown: None,
            });
            at += size;
        }
    }
    if samples.len() != count {
        return None;
    }

    // When each is shown.
    let mdhd = of("mdia/mdhd")?;
    let ticks = f64::from(mdhd.u32(if mdhd.0.first() == Some(&1) { 20 } else { 12 })?);
    let mut deltas = Vec::with_capacity(count);
    for run in stbl("stts")?.rows(4, 8) {
        let left = count - deltas.len();
        deltas.extend(std::iter::repeat_n(
            run.u32(4)?,
            left.min(run.u32(0)? as usize),
        ));
    }
    let (mut dts, mut each) = (0i64, samples.iter_mut());
    for delta in deltas {
        each.next()?.pts = dts;
        dts += i64::from(delta);
    }
    if each.next().is_some() {
        return None;
    }
    if let Some(ctts) = stbl("ctts") {
        let mut each = samples.iter_mut();
        for run in ctts.rows(4, 8) {
            let (many, by) = (run.u32(0)? as usize, run.u32(4)? as i32);
            each.by_ref()
                .take(many)
                .for_each(|s| s.pts += i64::from(by));
        }
    }
    match stbl("stss") {
        None => samples.iter_mut().for_each(|s| s.sync = true),
        Some(stss) => {
            for sample in stss.rows(4, 4).filter_map(|r| r.u32(0)) {
                samples.get_mut((sample as usize).checked_sub(1)?)?.sync = true;
            }
        }
    }

    // The part of the track the file shows.
    // (rounded in the movie's coarser ticks: a picture at its end is in it)
    let (from, to) = (of("edts/elst").and_then(|elst| edit(&elst, ticks, movie, 0.5)))
        .unwrap_or((i64::MIN, i64::MAX));
    let mut order: Vec<usize> = (0..count)
        .filter(|&i| (from..to).contains(&samples[i].pts))
        .collect();
    order.sort_by_key(|&i| samples[i].pts);
    let first = samples[*order.first()?].pts;
    for (place, &i) in (0u32..).zip(&order) {
        samples[i].shown = Some(place);
    }
    samples.iter_mut().for_each(|s| s.pts -= first);
    let mean = dts as f64 / count as f64;
    let fps = if mean > 0.0 { ticks / mean } else { 0.0 };

    // The matrix's first row, 16.16: where the picture's own right goes.
    let tkhd = of("tkhd")?;
    let matrix = if tkhd.0.first() == Some(&1) { 52 } else { 40 };
    let (a, b) = (tkhd.u32(matrix)? as i32, tkhd.u32(matrix + 4)? as i32);
    let turns = match (a.signum(), b.signum()) {
        (0, 1) => 1,
        (-1, 0) => 2,
        (0, -1) => 3,
        _ => 0,
    };
    Some(Track {
        codec: entry.kind,
        config,
        size,
        shown: order.len() as u32,
        fps,
        sound: false,
        turns,
        samples,
    })
}
