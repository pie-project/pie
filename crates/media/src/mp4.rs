use super::y4m::frame_rate;

const MOVIE_TIMESCALE: u32 = 1000;

struct Writer {
    buf: Vec<u8>,
}

impl Writer {
    fn new() -> Self {
        Self { buf: Vec::new() }
    }

    fn open(&mut self, kind: &[u8; 4]) -> usize {
        let at = self.buf.len();
        self.buf.extend_from_slice(&[0, 0, 0, 0]);
        self.buf.extend_from_slice(kind);
        at
    }

    fn close(&mut self, at: usize) {
        let size = (self.buf.len() - at) as u32;
        self.buf[at..at + 4].copy_from_slice(&size.to_be_bytes());
    }

    fn full(&mut self, version: u8, flags: u32) {
        self.u32(((version as u32) << 24) | (flags & 0x00ff_ffff));
    }

    fn u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_be_bytes());
    }

    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_be_bytes());
    }

    fn zeros(&mut self, n: usize) {
        self.buf.resize(self.buf.len() + n, 0);
    }

    fn bytes(&mut self, v: &[u8]) {
        self.buf.extend_from_slice(v);
    }

    fn unity_matrix(&mut self) {
        for v in [0x0001_0000u32, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000] {
            self.u32(v);
        }
    }
}

/// A coded picture as a sample holds it: H.264's NAL units with their
/// lengths (avcC), or an AV1 temporal unit without its delimiters.
#[derive(Debug, Clone)]
pub struct Sample {
    pub data: Vec<u8>,
    pub is_sync: bool,
}

/// What a video track's samples are coded by: H.264, its parameter sets,
/// or AV1, its `av1C` payload.
#[derive(Debug, Clone)]
pub enum Codec {
    H264 { sps: Vec<u8>, pps: Vec<u8> },
    Av1 { config: Vec<u8> },
}

#[derive(Debug, Clone)]
pub struct Track {
    pub width: u32,
    pub height: u32,
    pub timescale: u32,
    pub sample_delta: u32,
    pub codec: Codec,
}

fn avcc_payload(sps: &[u8], pps: &[u8]) -> Result<Vec<u8>, String> {
    if sps.len() < 4 {
        return Err(format!("avcC: SPS is {} bytes, need at least 4", sps.len()));
    }
    if pps.is_empty() {
        return Err("avcC: no PPS".to_string());
    }
    let mut v = Vec::with_capacity(11 + sps.len() + pps.len());
    v.push(1);
    v.push(sps[1]);
    v.push(sps[2]);
    v.push(sps[3]);
    v.push(0xff);
    v.push(0xe1);
    v.extend_from_slice(&(sps.len() as u16).to_be_bytes());
    v.extend_from_slice(sps);
    v.push(1);
    v.extend_from_slice(&(pps.len() as u16).to_be_bytes());
    v.extend_from_slice(pps);
    Ok(v)
}

/// A clip's sound: interleaved f32 samples in [-1, 1], `channels` to a
/// frame, at `rate` Hz.
#[derive(Debug, Clone, Copy)]
pub struct Sound<'a> {
    pub samples: &'a [f32],
    pub rate: u32,
    pub channels: u32,
}

/// A sound as one codec writes it into a track: its sample entry (the
/// whole `stsd` child box), its samples' bytes, back to back, and their
/// timing. Every sample is `sample_size` bytes and lasts `sample_delta`
/// ticks of `timescale`.
struct Coded {
    entry: Vec<u8>,
    data: Vec<u8>,
    timescale: u32,
    sample_delta: u32,
    sample_size: u32,
    sample_count: u32,
}

/// The codec step, the one place a sound's encoding is chosen: 16-bit
/// little-endian PCM in an ISO/IEC 23003-5 `ipcm` entry, one sample a
/// sound frame. It is cut, or padded with silence, to `frames` sound
/// frames, so the track lasts what the pictures last to the sample.
fn coded(sound: &Sound<'_>, frames: u64) -> Result<Coded, String> {
    let (rate, channels) = (sound.rate, sound.channels);
    if rate == 0 || channels == 0 {
        return Err(format!(
            "mp4: a sound of {channels} channels at {rate} Hz is no sound"
        ));
    }
    if rate > u32::from(u16::MAX) || channels > u32::from(u16::MAX) {
        return Err(format!(
            "mp4: a sound at {rate} Hz on {channels} channels is past what a \
             version-0 audio sample entry states (65535 of each)"
        ));
    }
    if !sound.samples.len().is_multiple_of(channels as usize) {
        return Err(format!(
            "mp4: {} samples do not divide into {channels} channels",
            sound.samples.len()
        ));
    }
    let count = u32::try_from(frames)
        .map_err(|_| format!("mp4: {frames} sound frames are past a track's count"))?;
    let wanted = frames as usize * channels as usize;
    let mut data = Vec::with_capacity(wanted * 2);
    for i in 0..wanted {
        let s = sound.samples.get(i).copied().unwrap_or(0.0);
        let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        data.extend_from_slice(&v.to_le_bytes());
    }

    let mut w = Writer::new();
    let entry = w.open(b"ipcm");
    w.zeros(6);
    w.u16(1); // data_reference_index
    w.zeros(8);
    w.u16(channels as u16);
    w.u16(16);
    w.u16(0);
    w.u16(0);
    w.u32(rate << 16);
    let pcmc = w.open(b"pcmC");
    w.full(0, 0);
    w.bytes(&[0x01, 16]); // little endian, 16 bits a sample
    w.close(pcmc);
    w.close(entry);
    Ok(Coded {
        entry: w.buf,
        data,
        timescale: rate,
        sample_delta: 1,
        sample_size: 2 * channels,
        sample_count: count,
    })
}

/// How many sound frames at `rate` Hz last as long as `pictures` pictures
/// of `sample_delta` ticks of `timescale`, to the nearest.
fn sound_frames(pictures: u64, track: &Track, rate: u32) -> u64 {
    let ticks = pictures * u64::from(track.sample_delta);
    let scale = u64::from(track.timescale);
    (ticks * u64::from(rate) + scale / 2) / scale
}

pub fn mux(track: &Track, samples: &[Sample]) -> Result<Vec<u8>, String> {
    mux_with(track, samples, None)
}

/// [`mux`], with `sound` as a second track beside the pictures: both start
/// at 0, and the sound lasts what the pictures last.
pub fn mux_with(
    track: &Track,
    samples: &[Sample],
    sound: Option<&Sound<'_>>,
) -> Result<Vec<u8>, String> {
    if samples.is_empty() {
        return Err("mp4: no samples to mux".to_string());
    }
    if track.timescale == 0 || track.sample_delta == 0 {
        return Err(format!(
            "mp4: degenerate timing (timescale {}, delta {})",
            track.timescale, track.sample_delta
        ));
    }
    if track.width > u16::MAX as u32 || track.height > u16::MAX as u32 {
        return Err(format!(
            "mp4: {}x{} exceeds the container's 16-bit frame size",
            track.width, track.height
        ));
    }
    // (the sample entry: its kind, the box its stream's configuration rides
    // in, that configuration, its compressor's name, and the file's brand)
    let (entry_kind, config_kind, config, compressor, brand) = match &track.codec {
        Codec::H264 { sps, pps } => (
            b"avc1",
            b"avcC",
            avcc_payload(sps, pps)?,
            &b"pie H.264"[..],
            b"avc1",
        ),
        Codec::Av1 { config } => {
            if config.len() < 4 || config[0] != 0x81 {
                return Err(
                    "mp4: an av1C that does not start with its marker and version".to_string(),
                );
            }
            (
                b"av01",
                b"av1C",
                config.clone(),
                &b"pie AV1 (rav1e)"[..],
                b"av01",
            )
        }
    };
    let n = samples.len() as u32;
    let sound = match sound {
        Some(sound) => Some(coded(sound, sound_frames(u64::from(n), track, sound.rate))?),
        None => None,
    };

    let mut w = Writer::new();

    let b = w.open(b"ftyp");
    w.bytes(b"isom");
    w.u32(512);
    for brand in [b"isom", b"iso2", brand, b"mp41"] {
        w.bytes(brand);
    }
    w.close(b);

    let mdat = w.open(b"mdat");
    let data_offset = w.buf.len();
    let mut sizes = Vec::with_capacity(samples.len());
    for s in samples {
        sizes.push(s.data.len() as u32);
        w.bytes(&s.data);
    }
    let sound_offset = w.buf.len();
    if let Some(sound) = &sound {
        w.bytes(&sound.data);
    }
    w.close(mdat);
    if w.buf.len() > u32::MAX as usize {
        return Err(format!(
            "mp4: {} bytes are past what a 32-bit chunk offset reaches",
            w.buf.len()
        ));
    }

    let media_duration = (n as u64) * track.sample_delta as u64;
    let movie_duration = media_duration * MOVIE_TIMESCALE as u64 / track.timescale.max(1) as u64;

    let moov = w.open(b"moov");

    let mvhd = w.open(b"mvhd");
    w.full(0, 0);
    w.u32(0);
    w.u32(0);
    w.u32(MOVIE_TIMESCALE);
    w.u32(movie_duration.min(u32::MAX as u64) as u32);
    w.u32(0x0001_0000);
    w.u16(0x0100);
    w.u16(0);
    w.zeros(8);
    w.unity_matrix();
    w.zeros(24);
    w.u32(if sound.is_some() { 3 } else { 2 }); // next_track_ID
    w.close(mvhd);

    let trak = w.open(b"trak");

    let tkhd = w.open(b"tkhd");
    w.full(0, 0x7);
    w.u32(0);
    w.u32(0);
    w.u32(1);
    w.u32(0);
    w.u32(movie_duration.min(u32::MAX as u64) as u32);
    w.zeros(8);
    w.u16(0);
    w.u16(0);
    w.u16(0);
    w.u16(0);
    w.unity_matrix();
    w.u32(track.width << 16);
    w.u32(track.height << 16);
    w.close(tkhd);

    let mdia = w.open(b"mdia");

    let mdhd = w.open(b"mdhd");
    w.full(0, 0);
    w.u32(0);
    w.u32(0);
    w.u32(track.timescale);
    w.u32(media_duration.min(u32::MAX as u64) as u32);
    w.u16(0x55c4); // language "und", packed 5-bit ISO-639-2
    w.u16(0);
    w.close(mdhd);

    let hdlr = w.open(b"hdlr");
    w.full(0, 0);
    w.u32(0);
    w.bytes(b"vide");
    w.zeros(12);
    w.bytes(b"pie video\0");
    w.close(hdlr);

    let minf = w.open(b"minf");

    let vmhd = w.open(b"vmhd");
    w.full(0, 1);
    w.u16(0);
    w.zeros(6);
    w.close(vmhd);

    let dinf = w.open(b"dinf");
    let dref = w.open(b"dref");
    w.full(0, 0);
    w.u32(1);
    let url = w.open(b"url ");
    w.full(0, 1); // "the media is in this same file"
    w.close(url);
    w.close(dref);
    w.close(dinf);

    let stbl = w.open(b"stbl");

    let stsd = w.open(b"stsd");
    w.full(0, 0);
    w.u32(1);
    let entry = w.open(entry_kind);
    w.zeros(6);
    w.u16(1);
    w.u16(0);
    w.u16(0);
    w.zeros(12);
    w.u16(track.width as u16);
    w.u16(track.height as u16);
    w.u32(0x0048_0000);
    w.u32(0x0048_0000);
    w.u32(0);
    w.u16(1);
    w.bytes(&[compressor.len() as u8]);
    w.bytes(compressor);
    w.zeros(31 - compressor.len());
    w.u16(0x0018);
    w.u16(0xffff);
    let config_box = w.open(config_kind);
    w.bytes(&config);
    w.close(config_box);
    w.close(entry);
    w.close(stsd);

    let stts = w.open(b"stts");
    w.full(0, 0);
    w.u32(1);
    w.u32(n);
    w.u32(track.sample_delta);
    w.close(stts);

    if !samples.iter().all(|s| s.is_sync) {
        let stss = w.open(b"stss");
        w.full(0, 0);
        let syncs: Vec<u32> = samples
            .iter()
            .enumerate()
            .filter(|(_, s)| s.is_sync)
            .map(|(i, _)| i as u32 + 1)
            .collect();
        w.u32(syncs.len() as u32);
        for s in syncs {
            w.u32(s);
        }
        w.close(stss);
    }

    let stsc = w.open(b"stsc");
    w.full(0, 0);
    w.u32(1);
    w.u32(1);
    w.u32(n);
    w.u32(1);
    w.close(stsc);

    let stsz = w.open(b"stsz");
    w.full(0, 0);
    w.u32(0);
    w.u32(n);
    for s in &sizes {
        w.u32(*s);
    }
    w.close(stsz);

    let stco = w.open(b"stco");
    w.full(0, 0);
    w.u32(1);
    w.u32(data_offset as u32);
    w.close(stco);

    w.close(stbl);
    w.close(minf);
    w.close(mdia);
    w.close(trak);
    if let Some(sound) = &sound {
        sound_trak(&mut w, sound, movie_duration, sound_offset);
    }
    w.close(moov);

    Ok(w.buf)
}

/// The sound's `trak`, track 2, its samples one chunk at `offset`.
fn sound_trak(w: &mut Writer, sound: &Coded, movie_duration: u64, offset: usize) {
    let media_duration = u64::from(sound.sample_count) * u64::from(sound.sample_delta);
    let trak = w.open(b"trak");

    let tkhd = w.open(b"tkhd");
    w.full(0, 0x7);
    w.u32(0);
    w.u32(0);
    w.u32(2);
    w.u32(0);
    w.u32(movie_duration.min(u32::MAX as u64) as u32);
    w.zeros(8);
    w.u16(0); // layer
    w.u16(1); // alternate_group
    w.u16(0x0100); // volume
    w.u16(0);
    w.unity_matrix();
    w.u32(0);
    w.u32(0);
    w.close(tkhd);

    let mdia = w.open(b"mdia");
    let mdhd = w.open(b"mdhd");
    w.full(0, 0);
    w.u32(0);
    w.u32(0);
    w.u32(sound.timescale);
    w.u32(media_duration.min(u32::MAX as u64) as u32);
    w.u16(0x55c4);
    w.u16(0);
    w.close(mdhd);

    let hdlr = w.open(b"hdlr");
    w.full(0, 0);
    w.u32(0);
    w.bytes(b"soun");
    w.zeros(12);
    w.bytes(b"pie sound\0");
    w.close(hdlr);

    let minf = w.open(b"minf");
    let smhd = w.open(b"smhd");
    w.full(0, 0);
    w.u16(0); // balance
    w.u16(0);
    w.close(smhd);

    let dinf = w.open(b"dinf");
    let dref = w.open(b"dref");
    w.full(0, 0);
    w.u32(1);
    let url = w.open(b"url ");
    w.full(0, 1);
    w.close(url);
    w.close(dref);
    w.close(dinf);

    let stbl = w.open(b"stbl");
    let stsd = w.open(b"stsd");
    w.full(0, 0);
    w.u32(1);
    w.bytes(&sound.entry);
    w.close(stsd);

    let stts = w.open(b"stts");
    w.full(0, 0);
    w.u32(1);
    w.u32(sound.sample_count);
    w.u32(sound.sample_delta);
    w.close(stts);

    let stsc = w.open(b"stsc");
    w.full(0, 0);
    w.u32(1);
    w.u32(1);
    w.u32(sound.sample_count);
    w.u32(1);
    w.close(stsc);

    let stsz = w.open(b"stsz");
    w.full(0, 0);
    w.u32(sound.sample_size);
    w.u32(sound.sample_count);
    w.close(stsz);

    let stco = w.open(b"stco");
    w.full(0, 0);
    w.u32(1);
    w.u32(offset as u32);
    w.close(stco);

    w.close(stbl);
    w.close(minf);
    w.close(mdia);
    w.close(trak);
}

pub fn nal_units(data: &[u8]) -> Vec<&[u8]> {
    let mut starts = Vec::new();
    let mut i = 0usize;
    while i + 3 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            starts.push(i + 3);
            i += 3;
        } else {
            i += 1;
        }
    }
    let mut out = Vec::with_capacity(starts.len());
    for (k, &s) in starts.iter().enumerate() {
        let mut e = starts.get(k + 1).map_or(data.len(), |&n| n - 3);
        while e > s && data[e - 1] == 0 {
            e -= 1;
        }
        if e > s {
            out.push(&data[s..e]);
        }
    }
    out
}

pub fn sample_from_annexb(
    annexb: &[u8],
    sps: &mut Option<Vec<u8>>,
    pps: &mut Option<Vec<u8>>,
) -> Sample {
    let mut avcc = Vec::with_capacity(annexb.len());
    let mut is_sync = false;
    for nal in nal_units(annexb) {
        match nal[0] & 0x1f {
            7 => {
                if sps.is_none() {
                    *sps = Some(nal.to_vec());
                }
            }
            8 => {
                if pps.is_none() {
                    *pps = Some(nal.to_vec());
                }
            }
            9 | 12 => {}
            kind => {
                if kind == 5 {
                    is_sync = true;
                }
                avcc.extend_from_slice(&(nal.len() as u32).to_be_bytes());
                avcc.extend_from_slice(nal);
            }
        }
    }
    Sample {
        data: avcc,
        is_sync,
    }
}

pub fn mux_annexb(
    width: u32,
    height: u32,
    fps: f32,
    pictures: &[Vec<u8>],
    sound: Option<&Sound<'_>>,
) -> Result<Vec<u8>, String> {
    let mut sps = None;
    let mut pps = None;
    let samples: Vec<Sample> = pictures
        .iter()
        .map(|p| sample_from_annexb(p, &mut sps, &mut pps))
        .collect();
    let (num, den) = frame_rate(fps);
    let track = Track {
        width,
        height,
        timescale: num,
        sample_delta: den,
        codec: Codec::H264 {
            sps: sps.ok_or("mp4: the stream carries no SPS")?,
            pps: pps.ok_or("mp4: the stream carries no PPS")?,
        },
    };
    mux_with(&track, &samples, sound)
}

/// AV1 temporal units (each with whether it starts at a key frame) and their
/// stream's `av1C` payload, muxed as `mux_annexb` muxes H.264.
pub fn mux_av1(
    width: u32,
    height: u32,
    fps: f32,
    config: &[u8],
    units: &[(Vec<u8>, bool)],
    sound: Option<&Sound<'_>>,
) -> Result<Vec<u8>, String> {
    let samples: Vec<Sample> = (units.iter())
        .map(|(data, key)| Sample {
            data: data.clone(),
            is_sync: *key,
        })
        .collect();
    let (num, den) = frame_rate(fps);
    let track = Track {
        width,
        height,
        timescale: num,
        sample_delta: den,
        codec: Codec::Av1 {
            config: config.to_vec(),
        },
    };
    mux_with(&track, &samples, sound)
}

#[derive(Debug, Clone)]
pub struct Node {
    pub kind: [u8; 4],
    pub offset: usize,
    pub size: usize,
    pub body: usize,
    pub children: Vec<Node>,
}

impl Node {
    pub fn name(&self) -> &str {
        std::str::from_utf8(&self.kind).unwrap_or("????")
    }
}

fn container_preamble(kind: &[u8; 4]) -> Option<usize> {
    match kind {
        b"moov" | b"trak" | b"edts" | b"mdia" | b"minf" | b"dinf" | b"stbl" | b"udta" | b"mvex"
        | b"moof" | b"traf" => Some(0),
        b"stsd" | b"dref" => Some(8),
        b"avc1" | b"avc3" | b"hvc1" | b"hev1" | b"av01" => Some(78),
        b"ipcm" | b"mp4a" => Some(28),
        _ => None,
    }
}

pub fn parse_boxes(data: &[u8]) -> Result<Vec<Node>, String> {
    parse_at(data, 0, data.len(), 0)
}

/// How deep boxes nest: a sample's configuration is seven down, and a file
/// that goes on is written to run the reader out of stack.
const DEEPEST: u32 = 12;

fn parse_at(data: &[u8], from: usize, to: usize, depth: u32) -> Result<Vec<Node>, String> {
    let mut out = Vec::new();
    let mut at = from;
    while at + 8 <= to {
        let size = u32::from_be_bytes(data[at..at + 4].try_into().unwrap()) as usize;
        let mut kind = [0u8; 4];
        kind.copy_from_slice(&data[at + 4..at + 8]);
        let size = match size {
            0 => to - at,
            1 => {
                if at + 16 > to {
                    return Err(format!(
                        "box '{}' claims a 64-bit size it cannot hold",
                        String::from_utf8_lossy(&kind)
                    ));
                }
                usize::try_from(u64::from_be_bytes(
                    data[at + 8..at + 16].try_into().unwrap(),
                ))
                .unwrap_or(usize::MAX)
            }
            n => n,
        };
        if size < 8 || size > to - at {
            return Err(format!(
                "box '{}' at {at} claims {size} bytes, {} remain",
                String::from_utf8_lossy(&kind),
                to - at
            ));
        }
        let body = at + 8;
        let children = match container_preamble(&kind) {
            Some(pre) if body + pre <= at + size && depth < DEEPEST => {
                parse_at(data, body + pre, at + size, depth + 1)?
            }
            _ => Vec::new(),
        };
        out.push(Node {
            kind,
            offset: at,
            size,
            body,
            children,
        });
        at += size;
    }
    Ok(out)
}

pub fn find<'a>(nodes: &'a [Node], path: &str) -> Option<&'a Node> {
    let mut here: &'a [Node] = nodes;
    let mut found: Option<&'a Node> = None;
    for step in path.split('/') {
        let node = here.iter().find(|n| n.name() == step)?;
        here = &node.children;
        found = Some(node);
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic(pictures: usize) -> Vec<Vec<u8>> {
        let sps = [0x67u8, 0x64, 0x00, 0x28, 0xac, 0xd9, 0x40, 0x78];
        let pps = [0x68u8, 0xeb, 0xe3, 0xcb, 0x22, 0xc0];
        (0..pictures)
            .map(|i| {
                let mut v = Vec::new();
                v.extend_from_slice(&[0, 0, 0, 1, 9, 0x10]);
                if i == 0 {
                    v.extend_from_slice(&[0, 0, 0, 1]);
                    v.extend_from_slice(&sps);
                    v.extend_from_slice(&[0, 0, 0, 1]);
                    v.extend_from_slice(&pps);
                }
                v.extend_from_slice(&[0, 0, 0, 1]);
                v.push(if i == 0 { 0x65 } else { 0x41 });
                v.extend_from_slice(&[0xde, 0xad, 0xbe, 0xef, i as u8 + 1]);
                v
            })
            .collect()
    }

    #[test]
    fn mp4_every_case() {
        nal_units_ignore_start_code_length();
        parameter_sets_leave_the_sample_and_land_in_avcc();
        a_stream_without_parameter_sets_is_refused_by_name();
        a_truncated_box_length_is_caught_rather_than_walked_past();
        a_sound_rides_beside_the_pictures_as_long_as_they_last();
        a_sound_that_is_no_sound_is_refused_by_name();
    }

    fn word(mp4: &[u8], at: usize) -> u32 {
        u32::from_be_bytes(mp4[at..at + 4].try_into().unwrap())
    }

    fn a_sound_rides_beside_the_pictures_as_long_as_they_last() {
        // 3 pictures at 25 fps are 0.12 s: 1920 sound frames at 16 kHz.
        // A sound of 1000 frames is padded with silence, one of 4000 cut.
        let tone = |frames: usize| -> Vec<f32> {
            (0..frames * 2)
                .map(|i| if i % 2 == 0 { 0.5 } else { -1.0 })
                .collect()
        };
        for frames in [1000usize, 4000] {
            let samples = tone(frames);
            let sound = Sound {
                samples: &samples,
                rate: 16000,
                channels: 2,
            };
            let mp4 = mux_annexb(64, 64, 25.0, &synthetic(3), Some(&sound)).expect("mux");
            let tree = parse_boxes(&mp4).expect("parse");
            let moov = find(&tree, "moov").expect("moov");
            let traks: Vec<&Node> = moov
                .children
                .iter()
                .filter(|n| n.name() == "trak")
                .collect();
            assert_eq!(traks.len(), 2, "a picture track and a sound track");
            let mvhd = find(&tree, "moov/mvhd").expect("mvhd");
            assert_eq!(word(&mp4, mvhd.body + 96), 3, "next_track_ID");

            let sound = traks[1];
            let at = |path: &str| find(&sound.children, path).expect(path);
            let hdlr = at("mdia/hdlr");
            assert_eq!(&mp4[hdlr.body + 8..hdlr.body + 12], b"soun");
            let mdhd = at("mdia/mdhd");
            assert_eq!(word(&mp4, mdhd.body + 12), 16000, "timescale");
            assert_eq!(word(&mp4, mdhd.body + 16), 1920, "duration");
            let tkhd = at("tkhd");
            let video_tkhd = find(&traks[0].children, "tkhd").expect("video tkhd");
            assert_eq!(
                word(&mp4, tkhd.body + 20),
                word(&mp4, video_tkhd.body + 20),
                "both tracks last the movie"
            );
            let entry = at("mdia/minf/stbl/stsd/ipcm");
            assert_eq!(
                u16::from_be_bytes([mp4[entry.body + 16], mp4[entry.body + 17]]),
                2
            );
            assert_eq!(
                u16::from_be_bytes([mp4[entry.body + 18], mp4[entry.body + 19]]),
                16
            );
            assert_eq!(word(&mp4, entry.body + 24), 16000 << 16);
            let pcmc = find(&entry.children, "pcmC").expect("pcmC");
            assert_eq!(&mp4[pcmc.body + 4..pcmc.body + 6], &[0x01, 16]);
            let stsz = at("mdia/minf/stbl/stsz");
            assert_eq!(word(&mp4, stsz.body + 4), 4, "a frame's bytes");
            assert_eq!(word(&mp4, stsz.body + 8), 1920, "frames");
            let stco = at("mdia/minf/stbl/stco");
            let data = word(&mp4, stco.body + 8) as usize;
            let mdat = find(&tree, "mdat").expect("mdat");
            assert_eq!(
                data + 1920 * 4,
                mdat.offset + mdat.size,
                "the sound ends the mdat"
            );
            let pcm: Vec<i16> = mp4[data..data + 1920 * 4]
                .chunks(2)
                .map(|b| i16::from_le_bytes([b[0], b[1]]))
                .collect();
            let kept = frames.min(1920) * 2;
            assert!(
                pcm[..kept].chunks(2).all(|f| f == [16384, -32767]),
                "{frames}"
            );
            assert!(pcm[kept..].iter().all(|&s| s == 0), "padded with silence");
        }
    }

    fn a_sound_that_is_no_sound_is_refused_by_name() {
        let samples = [0.0f32; 3];
        for (rate, channels, what) in [(0, 1, "no sound"), (96000, 1, "65535"), (8000, 2, "divide")]
        {
            let sound = Sound {
                samples: &samples,
                rate,
                channels,
            };
            let err = mux_annexb(16, 16, 25.0, &synthetic(1), Some(&sound)).unwrap_err();
            assert!(err.contains(what), "{err}");
        }
    }

    fn nal_units_ignore_start_code_length() {
        let s = [0u8, 0, 0, 1, 0xaa, 0xbb, 0, 0, 1, 0xcc];
        let n = nal_units(&s);
        assert_eq!(n.len(), 2);
        assert_eq!(n[0], &[0xaa, 0xbb]);
        assert_eq!(n[1], &[0xcc]);
    }

    fn parameter_sets_leave_the_sample_and_land_in_avcc() {
        let pics = synthetic(3);
        let mp4 = mux_annexb(64, 64, 25.0, &pics, None).expect("mux");
        let tree = parse_boxes(&mp4).expect("parse");
        let avcc = find(&tree, "moov/trak/mdia/minf/stbl/stsd/avc1/avcC").expect("avcC");
        let payload = &mp4[avcc.body..avcc.offset + avcc.size];
        assert_eq!(payload[0], 1, "configurationVersion");
        assert_eq!(payload[1], 0x64, "profile from SPS[1]");
        assert_eq!(payload[3], 0x28, "level from SPS[3]");
        assert_eq!(payload[4], 0xff, "lengthSizeMinusOne = 3");

        let stsz = find(&tree, "moov/trak/mdia/minf/stbl/stsz").expect("stsz");
        let body = &mp4[stsz.body..];
        assert_eq!(
            u32::from_be_bytes(body[4..8].try_into().unwrap()),
            0,
            "sample_size table"
        );
        assert_eq!(
            u32::from_be_bytes(body[8..12].try_into().unwrap()),
            3,
            "sample_count"
        );
        for i in 0..3 {
            let at = 12 + i * 4;
            assert_eq!(u32::from_be_bytes(body[at..at + 4].try_into().unwrap()), 10);
        }
    }

    fn a_stream_without_parameter_sets_is_refused_by_name() {
        let err = mux_annexb(16, 16, 25.0, &[vec![0, 0, 0, 1, 0x41, 0x00]], None).unwrap_err();
        assert!(err.contains("SPS"), "{err}");
    }

    fn a_truncated_box_length_is_caught_rather_than_walked_past() {
        let mut mp4 = mux_annexb(16, 16, 25.0, &synthetic(1), None).expect("mux");
        let n = mp4.len();
        mp4[0..4].copy_from_slice(&((n + 16) as u32).to_be_bytes());
        assert!(parse_boxes(&mp4).is_err());
    }
}
