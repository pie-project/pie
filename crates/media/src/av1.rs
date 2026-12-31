//! AV1 by rav1e, in software on any native host: RGB8 pictures to temporal
//! units, each a sample of an mp4 (`av01`), and the stream's `av1C`. The
//! server's software encoder where its card has none (Vulkan, WebGPU, a CUDA
//! card without NVENC).

use rav1e::color::{
    ColorDescription, ColorPrimaries, MatrixCoefficients, PixelRange, TransferCharacteristics,
};
use rav1e::config::SpeedSettings;
use rav1e::prelude::FrameType;
use rav1e::{Config, EncoderConfig, EncoderStatus};

use crate::{Encodes, FrameBounds};

/// The frames it encodes: any size an mp4's 16-bit sides state, past the
/// smallest an AV1 superblock row holds.
pub const BOUNDS: FrameBounds = FrameBounds {
    min: (16, 16),
    max: (u16::MAX as u32, u16::MAX as u32),
};

/// What this encoder answers for its frames.
#[must_use]
pub fn encodes() -> Encodes {
    Encodes::Within(BOUNDS)
}

/// A coded clip: its `av1C` payload and its temporal units in display
/// order, each with whether it starts at a key frame.
pub struct Coded {
    pub config: Vec<u8>,
    pub units: Vec<(Vec<u8>, bool)>,
}

/// The fewest and the most frames a run holds: each run is its own encoder,
/// opening at a key frame, so the runs encode at once, one a core, and join
/// in order under the one sequence header they all state. A clip is cut into
/// as many runs as there are cores where that keeps a run within these.
const RUN: (usize, usize) = (12, 24);

/// `count` RGB8 pictures of `width` x `height` at `fps`, as AV1 at the
/// fastest preset: 8-bit 4:2:0, BT.601 limited range (the matrix `color`
/// converts by), no frame reordering; the clip cut into runs ([`RUN`])
/// encoded at once on every core.
pub fn encode(rgb: &[u8], width: u32, height: u32, count: u32, fps: f32) -> Result<Coded, String> {
    let (w, h, n) = (width as usize, height as usize, count as usize);
    if n == 0 {
        return Err("mp4: nothing to encode".to_string());
    }
    if rgb.len() != w * h * 3 * n {
        return Err(format!(
            "mp4: {} bytes for {n} frames of {width}x{height} (expected {})",
            rgb.len(),
            w * h * 3 * n
        ));
    }
    if !BOUNDS.admits((width, height)) {
        return Err(format!(
            "mp4: the software encoder (AV1) encodes frames of {}x{} to {}x{}, not {width}x{height}",
            BOUNDS.min.0, BOUNDS.min.1, BOUNDS.max.0, BOUNDS.max.1
        ));
    }
    let (num, den) = crate::y4m::frame_rate(fps);
    let config = Config::new().with_encoder_config(EncoderConfig {
        width: w,
        height: h,
        time_base: rav1e::prelude::Rational::new(u64::from(den), u64::from(num)),
        bit_depth: 8,
        pixel_range: PixelRange::Limited,
        color_description: Some(ColorDescription {
            color_primaries: ColorPrimaries::BT601,
            transfer_characteristics: TransferCharacteristics::BT601,
            matrix_coefficients: MatrixCoefficients::BT601,
        }),
        low_latency: true,
        speed_settings: SpeedSettings::from_preset(10),
        ..EncoderConfig::default()
    });
    let cores = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    let run = run_length(n, cores);
    let runs: Vec<&[u8]> = rgb.chunks(w * h * 3 * run).collect();
    // (a core a run, and a run's own threads share what is left over)
    let threads = (cores / runs.len()).max(1);
    let header = (config.clone().with_threads(1))
        .new_context::<u8>()
        .map_err(refused)?
        .container_sequence_header();
    // The runs taken in order by as many workers as cores, each landing its
    // units at its own place.
    type Run = Result<Vec<(Vec<u8>, bool)>, String>;
    let next = std::sync::atomic::AtomicUsize::new(0);
    let coded: Vec<std::sync::Mutex<Option<Run>>> =
        runs.iter().map(|_| std::sync::Mutex::new(None)).collect();
    std::thread::scope(|scope| {
        for _ in 0..cores.min(runs.len()) {
            scope.spawn(|| {
                loop {
                    let at = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(frames) = runs.get(at) else { break };
                    let done = encode_run(&config, threads, frames, w, h);
                    *coded[at].lock().expect("an AV1 run's place poisoned") = Some(done);
                }
            });
        }
    });
    let mut units = Vec::with_capacity(n);
    for run in coded {
        let run = run.into_inner().expect("an AV1 run's place poisoned");
        units.extend(run.ok_or("mp4: an AV1 run never came back")??);
    }
    if units.len() != n {
        return Err(format!(
            "mp4: {n} frames sent and {} coded back",
            units.len()
        ));
    }
    Ok(Coded {
        config: header,
        units,
    })
}

/// The frames of each run of a clip of `n` frames on `cores` cores: as many
/// runs as cores, held to [`RUN`].
fn run_length(n: usize, cores: usize) -> usize {
    n.div_ceil(cores.max(1)).clamp(RUN.0, RUN.1)
}

fn refused(e: rav1e::InvalidConfig) -> String {
    format!("mp4: the AV1 encoder refuses its settings: {e}")
}

/// One run's pictures by an encoder of its own (`threads` of them), its
/// first a key frame.
fn encode_run(
    config: &Config,
    threads: usize,
    run: &[u8],
    w: usize,
    h: usize,
) -> Result<Vec<(Vec<u8>, bool)>, String> {
    let mut ctx = config
        .clone()
        .with_threads(threads)
        .new_context::<u8>()
        .map_err(refused)?;
    let cw = w.div_ceil(2);
    let mut planes = [Vec::new(), Vec::new(), Vec::new()];
    let mut units = Vec::new();
    let take =
        |ctx: &mut rav1e::Context<u8>, units: &mut Vec<(Vec<u8>, bool)>| -> Result<bool, String> {
            loop {
                match ctx.receive_packet() {
                    Ok(packet) => units.push((
                        without_delimiters(&packet.data)?,
                        packet.frame_type == FrameType::KEY,
                    )),
                    Err(EncoderStatus::Encoded) => {}
                    Err(EncoderStatus::NeedMoreData) => return Ok(false),
                    Err(EncoderStatus::LimitReached) => return Ok(true),
                    Err(e) => return Err(format!("mp4: the AV1 encoder failed: {e}")),
                }
            }
        };
    for picture in run.chunks_exact(w * h * 3) {
        i420(picture, w, h, &mut planes);
        let mut frame = ctx.new_frame();
        frame.planes[0].copy_from_raw_u8(&planes[0], w, 1);
        frame.planes[1].copy_from_raw_u8(&planes[1], cw, 1);
        frame.planes[2].copy_from_raw_u8(&planes[2], cw, 1);
        ctx.send_frame(frame)
            .map_err(|e| format!("mp4: the AV1 encoder took no frame: {e}"))?;
        take(&mut ctx, &mut units)?;
    }
    ctx.flush();
    while !take(&mut ctx, &mut units)? {}
    Ok(units)
}

/// A picture's planes, 4:2:0 at any size (an odd side's last chroma sample
/// covers its one row or column), by `color`'s BT.601 limited-range matrix.
fn i420(rgb: &[u8], w: usize, h: usize, planes: &mut [Vec<u8>; 3]) {
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    for p in planes.iter_mut() {
        p.clear();
    }
    let px = |x: usize, y: usize| {
        let p = (y * w + x) * 3;
        (
            i32::from(rgb[p]),
            i32::from(rgb[p + 1]),
            i32::from(rgb[p + 2]),
        )
    };
    for y in 0..h {
        for x in 0..w {
            let (r, g, b) = px(x, y);
            planes[0].push((((66 * r + 129 * g + 25 * b + 128) >> 8) + 16).clamp(0, 255) as u8);
        }
    }
    for y in 0..ch {
        for x in 0..cw {
            let mut acc = (0, 0, 0, 0);
            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let (sx, sy) = ((2 * x + dx).min(w - 1), (2 * y + dy).min(h - 1));
                let (r, g, b) = px(sx, sy);
                acc = (acc.0 + r, acc.1 + g, acc.2 + b, acc.3 + 1);
            }
            let (r, g, b) = ((acc.0 + 2) / 4, (acc.1 + 2) / 4, (acc.2 + 2) / 4);
            planes[1].push((((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128).clamp(0, 255) as u8);
            planes[2].push((((112 * r - 94 * g - 18 * b + 128) >> 8) + 128).clamp(0, 255) as u8);
        }
    }
}

/// A temporal unit without its temporal delimiter OBUs, which an mp4
/// sample leaves out (AV1-ISOBMFF 2.4).
fn without_delimiters(unit: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(unit.len());
    let mut at = 0;
    while at < unit.len() {
        let header = unit[at];
        let kind = (header >> 3) & 0xf;
        let extension = header & 0x4 != 0;
        let mut i = at + 1 + usize::from(extension);
        if header & 0x2 == 0 {
            return Err("mp4: an AV1 OBU without its size".to_string());
        }
        let (mut size, mut shift) = (0usize, 0);
        loop {
            let byte = *unit
                .get(i)
                .ok_or("mp4: an AV1 OBU's size runs past its unit")?;
            size |= usize::from(byte & 0x7f) << shift;
            i += 1;
            shift += 7;
            if byte & 0x80 == 0 {
                break;
            }
        }
        let end = i
            .checked_add(size)
            .filter(|&e| e <= unit.len())
            .ok_or("mp4: an AV1 OBU runs past its unit")?;
        if kind != 2 {
            out.extend_from_slice(&unit[at..end]);
        }
        at = end;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use crate::mp4::{Sound, find, mux_av1, parse_boxes};

    #[test]
    fn ten_coloured_frames_and_a_tone_ride_an_av1_mp4() {
        // Ten frames of 64x48 at 10 fps, each its own colour, over a second
        // of a 440 Hz tone at 16 kHz.
        let (w, h, n) = (64u32, 48u32, 10u32);
        let mut rgb = Vec::new();
        for i in 0..n {
            let colour = [(i * 25) as u8, 255 - (i * 25) as u8, (i * 60 % 256) as u8];
            for _ in 0..w * h {
                rgb.extend_from_slice(&colour);
            }
        }
        let coded = super::encode(&rgb, w, h, n, 10.0).expect("encoded");
        assert_eq!(coded.units.len(), n as usize);
        assert!(coded.units[0].1, "the first unit starts at a key frame");
        // (no temporal delimiter is left in a sample)
        assert!(coded.units.iter().all(|(u, _)| (u[0] >> 3) & 0xf != 2));
        let tone: Vec<f32> = (0..16_000)
            .map(|i| (i as f32 * 440.0 * std::f32::consts::TAU / 16_000.0).sin() * 0.5)
            .collect();
        let sound = Sound {
            samples: &tone,
            rate: 16_000,
            channels: 1,
        };
        let mp4 = mux_av1(w, h, 10.0, &coded.config, &coded.units, Some(&sound)).expect("muxed");
        let tree = parse_boxes(&mp4).expect("parsed");
        let config = find(&tree, "moov/trak/mdia/minf/stbl/stsd/av01/av1C").expect("av1C");
        assert_eq!(mp4[config.body], 0x81, "av1C's marker and version");
        let stsz = find(&tree, "moov/trak/mdia/minf/stbl/stsz").expect("stsz");
        let count = u32::from_be_bytes(mp4[stsz.body + 8..stsz.body + 12].try_into().unwrap());
        assert_eq!(count, n);
        let traks = tree
            .iter()
            .find(|b| b.name() == "moov")
            .unwrap()
            .children
            .iter()
            .filter(|b| b.name() == "trak")
            .count();
        assert_eq!(traks, 2, "the pictures and the sound");
        if let Ok(path) = std::env::var("PIE_AV1_MP4_OUT") {
            std::fs::write(path, &mp4).unwrap();
        }
    }

    #[test]
    fn a_clip_longer_than_a_run_opens_each_run_at_a_key_frame() {
        let (w, h, n) = (32u32, 32u32, 40u32);
        let rgb: Vec<u8> = (0..w * h * n)
            .flat_map(|p| [(p % 251) as u8, (p / 7 % 256) as u8, 90])
            .collect();
        let coded = super::encode(&rgb, w, h, n, 24.0).expect("encoded");
        assert_eq!(coded.units.len(), n as usize);
        let cores = std::thread::available_parallelism().map_or(1, |c| c.get());
        for at in (0..n as usize).step_by(super::run_length(n as usize, cores)) {
            assert!(
                coded.units[at].1,
                "the run at frame {at} opens at a key frame"
            );
        }
    }

    #[test]
    fn a_frame_past_its_bounds_is_refused_by_name() {
        let err = super::encode(&[0; 8 * 8 * 3], 8, 8, 1, 10.0)
            .err()
            .expect("refused");
        assert!(
            err.contains("software encoder (AV1)") && err.contains("8x8"),
            "{err}"
        );
    }
}
