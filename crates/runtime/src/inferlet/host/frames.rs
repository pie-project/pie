use super::blob::Blob;
use super::reading::{reading, reading_clip};
use crate::inferlet::ProcessCtx;
use crate::inferlet::host::pie;
use crate::inferlet::host::pie::inferlet::frames::{AudioFormat, Filter, ImageFormat, MirrorEdge};
use anyhow::Result;
use media::{gif, mp4, still, wav, y4m};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use wasmtime::component::Resource;
use wasmtime_wasi::WasiView;

/// Never written once made, so a fork of a handle shares it.
#[derive(Clone)]
pub enum FrameStore {
    Host(Arc<Vec<u8>>),
}

#[derive(Clone)]
pub struct Frames {
    pub store: FrameStore,
    /// Each pixel's alpha, a byte a pixel, where the frames have one.
    pub alpha: Option<Arc<Vec<u8>>>,
    pub width: u32,
    pub height: u32,
    pub count: u32,
    pub fps: f32,
}

#[derive(Clone)]
pub struct Pcm {
    pub samples: Arc<Vec<f32>>,
    pub rate: u32,
    pub channels: u32,
}

impl std::fmt::Debug for Frames {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let store = match &self.store {
            FrameStore::Host(v) => format!("host {} B", v.len()),
        };
        write!(
            f,
            "Frames({}x{} x{} @{} fps, {store})",
            self.width, self.height, self.count, self.fps
        )
    }
}

impl std::fmt::Debug for Pcm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Pcm({} samples, {} Hz x{})",
            self.samples.len(),
            self.rate,
            self.channels
        )
    }
}

/// A client's clip, and the bytes it is decoded from.
#[derive(Clone)]
pub struct Clip {
    bytes: bytes::Bytes,
    clip: Arc<media::video::Clip>,
}

/// The CUDA device a media encode runs on ([`crate::bootstrap::ModelConfig::media_device`]).
static MEDIA_DEVICE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// The next boot states its own media device.
pub(crate) fn reset() {
    MEDIA_DEVICE.store(0, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn set_media_device(device: u32) {
    MEDIA_DEVICE.store(device, std::sync::atomic::Ordering::Relaxed);
}

/// Host-registered H.264 encoder hook (NVENC by the CUDA host, VideoToolbox by the Metal one),
/// keeping `runtime` decoupled from hardware encoder libraries: `encode` encodes the pictures,
/// and `bounds` answers the frames it encodes on a device, as the encoder states them (any size
/// where it states no bounds, none where the server has no such encoder).
#[derive(Clone, Copy)]
pub struct H264Encoder {
    pub encode: H264Encode,
    pub bounds: H264Bounds,
}

/// `count` RGB8 pictures of `width` x `height` at `fps` on a device, as Annex B pictures.
pub type H264Encode = fn(&[u8], u32, u32, u32, f32, usize) -> Result<Vec<Vec<u8>>, String>;

/// The frames an H.264 encoder encodes on a device, as it answers them.
pub type H264Bounds = fn(usize) -> Result<media::Encodes, String>;

static H264_ENCODER: std::sync::OnceLock<H264Encoder> = std::sync::OnceLock::new();

/// The frames `format` is encoded at on this server, as its encoder answers them: an `mp4`'s
/// by the card's H.264 encoder where it has one, else by the software one (AV1); any size for
/// every other format.
pub(crate) fn encode_bounds(format: ImageFormat) -> Result<media::Encodes, String> {
    match format {
        ImageFormat::Mp4 => match mp4_encoder()? {
            Mp4Encoder::Card(bounds) => Ok(bounds),
            Mp4Encoder::Software => software_bounds(),
        },
        ImageFormat::Png
        | ImageFormat::Jpeg
        | ImageFormat::Webp
        | ImageFormat::RawRgb8
        | ImageFormat::Y4m => Ok(media::Encodes::Any),
    }
}

/// Which encoder writes an `mp4` here: the card's H.264 encoder where the server registered one
/// and the card has it (its bounds), else the software AV1 encoder.
enum Mp4Encoder {
    Card(media::Encodes),
    Software,
}

fn mp4_encoder() -> Result<Mp4Encoder, String> {
    Ok(match H264_ENCODER.get() {
        Some(encoder) => match (encoder.bounds)(nvenc_device())? {
            media::Encodes::Nothing(_) => Mp4Encoder::Software,
            bounds => Mp4Encoder::Card(bounds),
        },
        None => Mp4Encoder::Software,
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn software_bounds() -> Result<media::Encodes, String> {
    Ok(media::av1::encodes())
}

#[cfg(target_arch = "wasm32")]
fn software_bounds() -> Result<media::Encodes, String> {
    Ok(media::Encodes::Nothing(browser_encodes_no_mp4()))
}

#[cfg(target_arch = "wasm32")]
fn browser_encodes_no_mp4() -> String {
    "mp4 is encoded by the server's card or in software on a native server; \
     the browser's encodes none. Encode `y4m` for an uncompressed clip."
        .to_string()
}

pub fn register_h264_encoder(encoder: H264Encoder) {
    let _ = H264_ENCODER.set(encoder);
}

fn nvenc_device() -> usize {
    MEDIA_DEVICE.load(std::sync::atomic::Ordering::Relaxed) as usize
}

/// `bytes` as RGB and an alpha where they are the RGBA of `want` bytes of
/// RGB, else as they are.
fn split_alpha(bytes: Vec<u8>, want: u64) -> (Vec<u8>, Option<Vec<u8>>) {
    if bytes.len() as u64 != want / 3 * 4 {
        return (bytes, None);
    }
    let pixels = bytes.as_chunks::<4>().0;
    let rgb = pixels.iter().flat_map(|&[r, g, b, _]| [r, g, b]).collect();
    (rgb, Some(pixels.iter().map(|&[.., a]| a).collect()))
}

impl Frames {
    pub fn rgb8(&self) -> Result<&[u8], String> {
        match &self.store {
            FrameStore::Host(v) => Ok(v.as_slice()),
        }
    }

    /// What tells these pixels from another handle's.
    pub(crate) fn buffer(&self) -> Option<usize> {
        match &self.store {
            FrameStore::Host(v) => Some(Arc::as_ptr(v) as usize),
        }
    }

    /// [`decode`](Self::decode), a still's alpha kept.
    pub fn decode_rgba(bytes: &[u8], gone: &AtomicBool) -> Result<Self, String> {
        let frames = Self::decode(bytes, gone)?;
        if frames.count > 1 || bytes.starts_with(b"GIF8") || bytes.starts_with(b"YUV4MPEG2 ") {
            return Ok(frames);
        }
        Ok(frames.with_alpha(still::alpha(bytes)?))
    }

    /// The frames `bytes` hold; a clip's are read until `gone` is set.
    pub fn decode(bytes: &[u8], gone: &AtomicBool) -> Result<Self, String> {
        if bytes.get(4..8) == Some(b"ftyp") {
            return Err("an mp4 is a video, and a picture is asked for".to_string());
        }
        let (rgb, width, height, count, fps) = if bytes.starts_with(b"YUV4MPEG2 ") {
            y4m::decode(bytes)?
        } else if bytes.starts_with(b"GIF8") {
            Self::gif(bytes, gone)?
        } else {
            let (rgb, width, height) = still::decode(bytes)?;
            (rgb, width, height, 1, 0.0)
        };
        Ok(Frames {
            store: FrameStore::Host(Arc::new(rgb)),
            alpha: None,
            width,
            height,
            count,
            fps,
        })
    }

    /// An animated GIF's frames, at the rate its first delay states (0 for
    /// none); a still GIF is one frame.
    #[allow(clippy::type_complexity)]
    fn gif(bytes: &[u8], gone: &AtomicBool) -> Result<(Vec<u8>, u32, u32, u32, f32), String> {
        let frames = gif::frames(bytes, gone)?;
        let (width, height) = (frames[0].width, frames[0].height);
        if let Some(odd) = frames
            .iter()
            .find(|f| (f.width, f.height) != (width, height))
        {
            return Err(format!(
                "a GIF of {width}x{height} frames holds one of {}x{}",
                odd.width, odd.height
            ));
        }
        let fps = match frames.get(1) {
            Some(next) if next.timestamp > 0.0 => 1.0 / next.timestamp,
            _ => 0.0,
        };
        let count = u32::try_from(frames.len()).map_err(|_| "a GIF of too many frames")?;
        let rgb = frames.into_iter().flat_map(|f| f.rgb).collect();
        Ok((rgb, width, height, count, fps))
    }

    /// These frames with `alpha`, a byte a pixel.
    fn with_alpha(self, alpha: Option<Vec<u8>>) -> Self {
        Self {
            alpha: alpha.map(Arc::new),
            ..self
        }
    }

    /// The alpha as frames of its own, grey, or none.
    fn grey(&self) -> Result<Option<Self>, String> {
        let Some(alpha) = &self.alpha else {
            return Ok(None);
        };
        let grey = alpha.iter().flat_map(|&a| [a; 3]).collect();
        Self::from_rgb8(grey, self.width, self.height, self.count, self.fps).map(Some)
    }

    /// [`each`](Self::each) of the frames and of their alpha alike.
    fn alike(
        &self,
        to: (u32, u32),
        each: impl Fn(&media::front::Rgb8, bool) -> media::front::Rgb8,
    ) -> Result<Self, String> {
        let alpha = match self.grey()? {
            None => None,
            Some(grey) => {
                let grey = grey.each(to, |rgb| each(rgb, true))?;
                Some(grey.rgb8()?.iter().step_by(3).copied().collect())
            }
        };
        Ok(self.each(to, |rgb| each(rgb, false))?.with_alpha(alpha))
    }

    /// The frames set over the colour `fill`, opaque.
    pub fn over(&self, fill: [u8; 3]) -> Result<Self, String> {
        let Some(alpha) = &self.alpha else {
            return Ok(self.clone());
        };
        let rgb = still::over(self.rgb8()?, alpha, fill);
        Self::from_rgb8(rgb, self.width, self.height, self.count, self.fps)
    }

    /// The frames set over `ground`, opaque.
    pub fn over_checkers(&self, ground: still::Checkers) -> Result<Self, String> {
        let Some(alpha) = &self.alpha else {
            return Ok(self.clone());
        };
        let one = self.width as usize * self.height as usize;
        let rgb = (self.rgb8()?.chunks_exact(one * 3))
            .zip(alpha.chunks_exact(one))
            .flat_map(|(rgb, alpha)| still::over_checkers(rgb, alpha, self.width, ground))
            .collect();
        Self::from_rgb8(rgb, self.width, self.height, self.count, self.fps)
    }

    /// Each frame, as `each` makes it of a frame's `Rgb8`, into a handle of
    /// `width` x `height` frames.
    fn each(
        &self,
        (width, height): (u32, u32),
        each: impl Fn(&media::front::Rgb8) -> media::front::Rgb8,
    ) -> Result<Self, String> {
        let one = self.width as usize * self.height as usize * 3;
        let mut bytes =
            Vec::with_capacity(width as usize * height as usize * 3 * self.count as usize);
        for frame in self.rgb8()?.chunks_exact(one) {
            let rgb = media::front::Rgb8 {
                h: self.height,
                w: self.width,
                data: frame.to_vec(),
            };
            bytes.extend(each(&rgb).data);
        }
        Self::from_rgb8(bytes, width, height, self.count, self.fps)
    }

    /// Every frame resampled by `filter` to `width` x `height`.
    pub fn resize(&self, width: u32, height: u32, filter: still::Filter) -> Result<Self, String> {
        if width == 0 || height == 0 {
            return Err(format!(
                "frames.resize: to {width}x{height}, which is no picture"
            ));
        }
        if let Some(alpha) = &self.alpha
            && (width, height) != (self.width, self.height)
        {
            let one = self.width as usize * self.height as usize;
            let (mut rgb, mut out) = (Vec::new(), Vec::new());
            for (frame, alpha) in (self.rgb8()?.chunks_exact(one * 3)).zip(alpha.chunks_exact(one))
            {
                let from = (self.width, self.height);
                let (colours, a) = still::resize_rgba(frame, alpha, from, (width, height), filter)?;
                rgb.extend(colours);
                out.extend(a);
            }
            let sized = Self::from_rgb8(rgb, width, height, self.count, self.fps)?;
            return Ok(sized.with_alpha(Some(out)));
        }
        let sized = self.each((width, height), |rgb| {
            super::media::decode::resized(rgb, (height, width), filter)
        })?;
        Ok(Self {
            alpha: self.alpha.clone(),
            ..sized
        })
    }

    /// Every frame cut to the `width` x `height` window at `(left, top)`,
    /// `fill` past it.
    pub fn crop(
        &self,
        (left, top): (i32, i32),
        (width, height): (u32, u32),
        fill: [u8; 3],
    ) -> Result<Self, String> {
        if width == 0 || height == 0 {
            return Err(format!(
                "frames.crop: to {width}x{height}, which is no picture"
            ));
        }
        // (past the picture `fill` is opaque)
        self.alike((width, height), |rgb, alpha| {
            super::media::decode::cropped(
                rgb,
                (i64::from(top), i64::from(left)),
                (height, width),
                if alpha { [255; 3] } else { fill },
            )
        })
    }

    /// Every frame set at `(left, top)` of a `width` x `height` canvas,
    /// mirrored past its edges by `edge`.
    pub fn mirror(
        &self,
        (left, top): (u32, u32),
        (width, height): (u32, u32),
        edge: still::Mirror,
    ) -> Result<Self, String> {
        if width == 0 || height == 0 {
            return Err(format!(
                "frames.mirror: to {width}x{height}, which is no picture"
            ));
        }
        self.alike((width, height), |rgb, _| {
            let data = still::mirror(&rgb.data, rgb.w, rgb.h, left, top, width, height, edge)
                .expect("an Rgb8 always holds h · w · 3 bytes");
            media::front::Rgb8 {
                h: height,
                w: width,
                data,
            }
        })
    }

    /// The `index`-th frame alone.
    pub fn frame(&self, index: u32) -> Result<Self, String> {
        if index >= self.count {
            return Err(format!(
                "frames.frame: frame {index} of {} frames",
                self.count
            ));
        }
        let one = self.width as usize * self.height as usize * 3;
        let at = index as usize * one;
        let bytes = self.rgb8()?[at..at + one].to_vec();
        let alpha = (self.alpha.as_ref()).map(|a| a[at / 3..(at + one) / 3].to_vec());
        Ok(Self::from_rgb8(bytes, self.width, self.height, 1, 0.0)?.with_alpha(alpha))
    }

    pub fn concat(parts: &[&Frames]) -> Result<Self, String> {
        let Some(first) = parts.first() else {
            return Err("frames.concat: no parts to join".to_string());
        };
        let mut bytes = Vec::new();
        let mut count = 0u32;
        // (a part with no alpha beside one that has it is opaque)
        let mut alpha = parts.iter().any(|p| p.alpha.is_some()).then(Vec::new);
        for (i, part) in parts.iter().enumerate() {
            if (part.width, part.height) != (first.width, first.height) {
                return Err(format!(
                    "frames.concat: part {i} is {}x{} and part 0 is {}x{}",
                    part.width, part.height, first.width, first.height
                ));
            }
            if part.fps != first.fps {
                return Err(format!(
                    "frames.concat: part {i} runs at {} fps and part 0 at {} fps",
                    part.fps, first.fps
                ));
            }
            bytes.extend_from_slice(part.rgb8()?);
            if let Some(alpha) = &mut alpha {
                match &part.alpha {
                    Some(own) => alpha.extend_from_slice(own),
                    None => alpha.resize(bytes.len() / 3, 255),
                }
            }
            count += part.count;
        }
        Ok(Self {
            store: FrameStore::Host(Arc::new(bytes)),
            alpha: alpha.map(Arc::new),
            width: first.width,
            height: first.height,
            count,
            fps: first.fps,
        })
    }

    /// The pixels in [-1, 1], RGB, or with `alpha` RGBA, an opaque frame's
    /// alpha 1.
    pub fn to_pixels(&self, alpha: bool) -> Result<Vec<f32>, String> {
        let level = |b: &u8| f32::from(*b) / 255.0 * 2.0 - 1.0;
        let rgb = self.rgb8()?;
        if !alpha {
            return Ok(rgb.iter().map(level).collect());
        }
        let rgba = match &self.alpha {
            Some(alpha) => still::rgba(rgb, alpha),
            None => still::rgba(rgb, &vec![255; rgb.len() / 3]),
        };
        Ok(rgba.iter().map(level).collect())
    }

    pub fn from_rgb8(
        bytes: Vec<u8>,
        width: u32,
        height: u32,
        count: u32,
        fps: f32,
    ) -> Result<Self, String> {
        if width == 0 || height == 0 || count == 0 {
            return Err(format!(
                "frames.from-rgb8: a handle needs a non-zero extent, got \
                 {width}x{height} x{count}"
            ));
        }
        let want = (width as u64) * (height as u64) * (count as u64) * 3;
        let (bytes, alpha) = split_alpha(bytes, want);
        if bytes.len() as u64 != want {
            return Err(format!(
                "frames.from-rgb8: {} bytes for {count} frames of {width}x{height} RGB8 \
                 (expected {want}, or a fourth more with an alpha)",
                bytes.len()
            ));
        }
        Ok(Self {
            store: FrameStore::Host(Arc::new(bytes)),
            alpha: alpha.map(Arc::new),
            width,
            height,
            count,
            fps,
        })
    }

    pub fn from_pixels(
        values: &[f32],
        width: u32,
        height: u32,
        count: u32,
        fps: f32,
    ) -> Result<Self, String> {
        if width == 0 || height == 0 || count == 0 {
            return Err(format!(
                "frames.from-channel: a handle needs a non-zero extent, got \
                 {width}x{height} x{count}"
            ));
        }
        let want = (width as u64) * (height as u64) * (count as u64) * 3;
        if values.len() as u64 != want && values.len() as u64 != want / 3 * 4 {
            return Err(format!(
                "frames.from-channel: the cell holds {} f32 and {count} frame(s) of \
                 {width}x{height} RGB is {want}; a `pixels` seam lands one row per \
                 output voxel, three wide, or four with an alpha",
                values.len()
            ));
        }
        let bytes = values
            .iter()
            .map(|v| (((v + 1.0) * 0.5).clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect();
        let (bytes, alpha) = split_alpha(bytes, want);
        Ok(Self {
            store: FrameStore::Host(Arc::new(bytes)),
            alpha: alpha.map(Arc::new),
            width,
            height,
            count,
            fps,
        })
    }

    /// The pictures encoded into `format`, `sound` the clip's sound track:
    /// only an mp4 carries one, and any other format beside a sound is
    /// refused by name rather than encoded silent.
    pub fn encode(&self, format: ImageFormat, sound: Option<&Pcm>) -> Result<Vec<u8>, String> {
        if sound.is_some() && format != ImageFormat::Mp4 {
            return Err(format!(
                "{} carries no sound track; a sound rides only in mp4",
                image_extension(format)
            ));
        }
        // (a format that carries no alpha shows the picture over white)
        let flat;
        let rgb = match format {
            ImageFormat::Png | ImageFormat::Webp | ImageFormat::RawRgb8 => self.rgb8()?,
            _ => {
                flat = self.over([255; 3])?;
                flat.rgb8()?
            }
        };
        let alpha = self.alpha.as_ref().map(|a| a.as_slice());
        let still_only = |what: &str| {
            format!(
                "{what} is a still format and this handle has {} frames; \
                 use y4m or mp4",
                self.count
            )
        };
        match format {
            ImageFormat::Png => {
                if self.count != 1 {
                    return Err(still_only("png"));
                }
                still::png(rgb, alpha, self.width, self.height)
            }
            ImageFormat::Jpeg => {
                if self.count != 1 {
                    return Err(still_only("jpeg"));
                }
                still::jpeg(rgb, self.width, self.height)
            }
            ImageFormat::Webp => {
                if self.count != 1 {
                    return Err(still_only("webp"));
                }
                still::webp(rgb, alpha, self.width, self.height)
            }
            ImageFormat::RawRgb8 => Ok(rgb.to_vec()),
            ImageFormat::Y4m => y4m::encode(rgb, self.width, self.height, self.count, self.fps),
            ImageFormat::Mp4 => self.mp4(rgb, sound),
        }
    }

    /// The pictures as an mp4: H.264 by the card's encoder where it has one, else AV1 in
    /// software.
    fn mp4(&self, rgb: &[u8], sound: Option<&Pcm>) -> Result<Vec<u8>, String> {
        let sound = sound.map(|pcm| mp4::Sound {
            samples: &pcm.samples,
            rate: pcm.rate,
            channels: pcm.channels,
        });
        if let (Some(encoder), Mp4Encoder::Card(_)) = (H264_ENCODER.get(), mp4_encoder()?) {
            let pictures = (encoder.encode)(
                rgb,
                self.width,
                self.height,
                self.count,
                self.fps,
                nvenc_device(),
            )?;
            return mp4::mux_annexb(self.width, self.height, self.fps, &pictures, sound.as_ref());
        }
        self.software_mp4(rgb, sound.as_ref())
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn software_mp4(&self, rgb: &[u8], sound: Option<&mp4::Sound<'_>>) -> Result<Vec<u8>, String> {
        let coded = media::av1::encode(rgb, self.width, self.height, self.count, self.fps)?;
        mp4::mux_av1(
            self.width,
            self.height,
            self.fps,
            &coded.config,
            &coded.units,
            sound,
        )
    }

    #[cfg(target_arch = "wasm32")]
    fn software_mp4(&self, _: &[u8], _: Option<&mp4::Sound<'_>>) -> Result<Vec<u8>, String> {
        Err(browser_encodes_no_mp4())
    }
}

impl Pcm {
    pub fn from_f32(samples: Vec<f32>, rate: u32, channels: u32) -> Result<Self, String> {
        if rate == 0 || channels == 0 {
            return Err(format!(
                "pcm.from-f32: a buffer needs a rate and a channel count, got \
                 {rate} Hz x{channels}"
            ));
        }
        if !samples.len().is_multiple_of(channels as usize) {
            return Err(format!(
                "pcm.from-f32: {} samples do not divide into {channels} channels",
                samples.len()
            ));
        }
        Ok(Self {
            samples: Arc::new(samples),
            rate,
            channels,
        })
    }

    pub fn encode(&self, format: AudioFormat) -> Vec<u8> {
        match format {
            AudioFormat::Wav => wav::encode(&self.samples, self.rate, self.channels),
            AudioFormat::RawF32 => wav::raw_f32(&self.samples),
        }
    }
}

fn sampled(filter: Filter) -> still::Filter {
    match filter {
        Filter::Box => still::Filter::Box,
        Filter::Bilinear => still::Filter::Bilinear,
        Filter::Hamming => still::Filter::Hamming,
        Filter::Bicubic => still::Filter::Bicubic,
        Filter::Lanczos => still::Filter::Lanczos,
        Filter::BilinearNoAntialias => still::Filter::BilinearNoAntialias,
        Filter::BicubicNoAntialias => still::Filter::BicubicNoAntialias,
    }
}

/// A format by the name a client writes it.
pub(crate) fn image_format(name: &str) -> Option<ImageFormat> {
    Some(match name {
        "png" => ImageFormat::Png,
        "jpeg" | "jpg" => ImageFormat::Jpeg,
        "webp" => ImageFormat::Webp,
        "raw-rgb8" => ImageFormat::RawRgb8,
        "y4m" => ImageFormat::Y4m,
        "mp4" => ImageFormat::Mp4,
        _ => return None,
    })
}

pub(crate) fn audio_format(name: &str) -> Option<AudioFormat> {
    Some(match name {
        "wav" => AudioFormat::Wav,
        "raw-f32" => AudioFormat::RawF32,
        _ => return None,
    })
}

pub fn image_extension(format: ImageFormat) -> &'static str {
    match format {
        ImageFormat::Png => "png",
        ImageFormat::Jpeg => "jpg",
        ImageFormat::Webp => "webp",
        ImageFormat::RawRgb8 => "rgb",
        ImageFormat::Y4m => "y4m",
        ImageFormat::Mp4 => "mp4",
    }
}

/// The content type of a file in `format`.
pub fn image_content_type(format: ImageFormat) -> &'static str {
    match format {
        ImageFormat::Png => "image/png",
        ImageFormat::Jpeg => "image/jpeg",
        ImageFormat::Webp => "image/webp",
        ImageFormat::RawRgb8 => "application/octet-stream",
        ImageFormat::Y4m => "video/x-yuv4mpeg",
        ImageFormat::Mp4 => "video/mp4",
    }
}

/// The content type of a file in `format`.
pub fn audio_content_type(format: AudioFormat) -> &'static str {
    match format {
        AudioFormat::Wav => "audio/wav",
        AudioFormat::RawF32 => "application/octet-stream",
    }
}

pub fn audio_extension(format: AudioFormat) -> &'static str {
    match format {
        AudioFormat::Wav => "wav",
        AudioFormat::RawF32 => "f32",
    }
}

impl pie::inferlet::frames::Host for ProcessCtx {
    async fn encode_bounds(
        &mut self,
        format: ImageFormat,
    ) -> Result<Result<pie::inferlet::frames::Encodes, String>> {
        use pie::inferlet::frames::{Encodes, FrameBounds};
        Ok(encode_bounds(format).map(|encodes| match encodes {
            media::Encodes::Any => Encodes::Any,
            media::Encodes::Within(b) => Encodes::Within(FrameBounds {
                min_width: b.min.0,
                min_height: b.min.1,
                max_width: b.max.0,
                max_height: b.max.1,
            }),
            media::Encodes::Nothing(why) => Encodes::Nothing(why),
        }))
    }
}

impl pie::inferlet::frames::HostFrames for ProcessCtx {
    async fn from_rgb8(
        &mut self,
        bytes: Vec<u8>,
        width: u32,
        height: u32,
        count: u32,
        fps: f32,
    ) -> Result<Result<Resource<Frames>, String>> {
        match Frames::from_rgb8(bytes, width, height, count, fps) {
            Ok(f) => Ok(Ok(self.ctx().table.push(f)?)),
            Err(e) => Ok(Err(e)),
        }
    }

    async fn from_channel(
        &mut self,
        ch: Resource<super::forward::Channel>,
        width: u32,
        height: u32,
        count: u32,
        fps: f32,
    ) -> Result<Result<Resource<Frames>, String>> {
        let cell = match super::forward::materialize_channel_blocking(
            self,
            ch,
            super::forward::ChannelReadMode::Take,
        )
        .await?
        {
            Ok(bytes) => bytes,
            Err(why) => return Ok(Err(why)),
        };
        if !cell.len().is_multiple_of(4) {
            return Ok(Err(format!(
                "frames.from-channel: the cell is {} bytes, which is not whole f32 rows; \
                 a `pixels` seam's channel is f32",
                cell.len()
            )));
        }
        let values: Vec<f32> = cell
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| f32::from_le_bytes(*w))
            .collect();
        match Frames::from_pixels(&values, width, height, count, fps) {
            Ok(f) => Ok(Ok(self.ctx().table.push(f)?)),
            Err(e) => Ok(Err(e)),
        }
    }

    async fn decode(&mut self, b: Resource<Blob>) -> Result<Result<Resource<Frames>, String>> {
        let bytes = self.ctx().table.get(&b)?.data.clone();
        match reading(self.reads_as(), move |gone| Frames::decode(&bytes, gone)).await {
            Ok(f) => Ok(Ok(self.ctx().table.push(f)?)),
            Err(why) => Ok(Err(why)),
        }
    }

    async fn decode_rgba(&mut self, b: Resource<Blob>) -> Result<Result<Resource<Frames>, String>> {
        let bytes = self.ctx().table.get(&b)?.data.clone();
        match reading(self.reads_as(), move |gone| {
            Frames::decode_rgba(&bytes, gone)
        })
        .await
        {
            Ok(f) => Ok(Ok(self.ctx().table.push(f)?)),
            Err(why) => Ok(Err(why)),
        }
    }

    async fn concat(
        &mut self,
        parts: Vec<Resource<Frames>>,
    ) -> Result<Result<Resource<Frames>, String>> {
        let table = &self.ctx().table;
        let parts = parts
            .iter()
            .map(|part| table.get(part))
            .collect::<Result<Vec<_>, _>>()?;
        match Frames::concat(&parts) {
            Ok(f) => Ok(Ok(self.ctx().table.push(f)?)),
            Err(why) => Ok(Err(why)),
        }
    }

    async fn to_channel(
        &mut self,
        this: Resource<Frames>,
        ch: Resource<super::forward::Channel>,
    ) -> Result<Result<(), String>> {
        let cell = self.ctx().table.get(&ch)?.cell.clone();
        let frames = self.ctx().table.get(&this)?;
        // (a cell four wide reads the alpha too)
        let pixels = frames.width as usize * frames.height as usize * frames.count as usize;
        let alpha = cell
            .lock()
            .unwrap()
            .shape
            .iter()
            .map(|&n| n as usize)
            .product::<usize>()
            == pixels * 4;
        let values = match frames.to_pixels(alpha) {
            Ok(values) => values,
            Err(why) => return Ok(Err(why)),
        };
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for v in &values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let result = cell
            .lock()
            .unwrap()
            .put_ref(&bytes)
            .map_err(|error| format!("frames.to-channel: {error}"));
        Ok(result)
    }

    async fn resize(
        &mut self,
        this: Resource<Frames>,
        width: u32,
        height: u32,
        filter: Filter,
    ) -> Result<Result<Resource<Frames>, String>> {
        let sized = (self.ctx().table.get(&this)?).resize(width, height, sampled(filter));
        match sized {
            Ok(f) => Ok(Ok(self.ctx().table.push(f)?)),
            Err(why) => Ok(Err(why)),
        }
    }

    async fn crop(
        &mut self,
        this: Resource<Frames>,
        left: i32,
        top: i32,
        width: u32,
        height: u32,
        fill: (u8, u8, u8),
    ) -> Result<Result<Resource<Frames>, String>> {
        let fill = [fill.0, fill.1, fill.2];
        match self
            .ctx()
            .table
            .get(&this)?
            .crop((left, top), (width, height), fill)
        {
            Ok(f) => Ok(Ok(self.ctx().table.push(f)?)),
            Err(why) => Ok(Err(why)),
        }
    }

    async fn mirror(
        &mut self,
        this: Resource<Frames>,
        left: u32,
        top: u32,
        width: u32,
        height: u32,
        edge: MirrorEdge,
    ) -> Result<Result<Resource<Frames>, String>> {
        let edge = match edge {
            MirrorEdge::Reflect => still::Mirror::Reflect,
            MirrorEdge::Symmetric => still::Mirror::Symmetric,
        };
        match self
            .ctx()
            .table
            .get(&this)?
            .mirror((left, top), (width, height), edge)
        {
            Ok(f) => Ok(Ok(self.ctx().table.push(f)?)),
            Err(why) => Ok(Err(why)),
        }
    }

    async fn over(
        &mut self,
        this: Resource<Frames>,
        fill: (u8, u8, u8),
    ) -> Result<Resource<Frames>> {
        let over = self.ctx().table.get(&this)?.over(fill.into());
        Ok(self.ctx().table.push(over.map_err(anyhow::Error::msg)?)?)
    }

    async fn over_checkers(
        &mut self,
        this: Resource<Frames>,
        greys: (u8, u8),
        side: u32,
        nearest: bool,
    ) -> Result<Resource<Frames>> {
        let ground = still::Checkers {
            greys: greys.into(),
            side,
            nearest,
        };
        let over = self.ctx().table.get(&this)?.over_checkers(ground);
        Ok(self.ctx().table.push(over.map_err(anyhow::Error::msg)?)?)
    }

    async fn frame(
        &mut self,
        this: Resource<Frames>,
        index: u32,
    ) -> Result<Result<Resource<Frames>, String>> {
        match self.ctx().table.get(&this)?.frame(index) {
            Ok(f) => Ok(Ok(self.ctx().table.push(f)?)),
            Err(why) => Ok(Err(why)),
        }
    }

    async fn width(&mut self, this: Resource<Frames>) -> Result<u32> {
        Ok(self.ctx().table.get(&this)?.width)
    }

    async fn height(&mut self, this: Resource<Frames>) -> Result<u32> {
        Ok(self.ctx().table.get(&this)?.height)
    }

    async fn count(&mut self, this: Resource<Frames>) -> Result<u32> {
        Ok(self.ctx().table.get(&this)?.count)
    }

    async fn fps(&mut self, this: Resource<Frames>) -> Result<f32> {
        Ok(self.ctx().table.get(&this)?.fps)
    }

    async fn encode(
        &mut self,
        this: Resource<Frames>,
        format: ImageFormat,
        sound: Option<Resource<Pcm>>,
    ) -> Result<Result<Resource<Blob>, String>> {
        let table = &self.ctx().table;
        let sound = match &sound {
            Some(pcm) => Some(table.get(pcm)?),
            None => None,
        };
        match table.get(&this)?.encode(format, sound) {
            Ok(bytes) => {
                let blob = Blob::new(bytes, image_content_type(format));
                Ok(Ok(self.ctx().table.push(blob)?))
            }
            Err(why) => Ok(Err(why)),
        }
    }

    async fn drop(&mut self, this: Resource<Frames>) -> Result<()> {
        self.ctx().table.delete(this)?;
        Ok(())
    }
}

impl pie::inferlet::frames::HostClip for ProcessCtx {
    async fn open(&mut self, b: Resource<Blob>) -> Result<Result<Resource<Clip>, String>> {
        let bytes = self.ctx().table.get(&b)?.data.clone();
        let read = bytes.clone();
        match reading_clip(self.reads_as(), move |gone| {
            media::video::Clip::open(&read, gone)
        })
        .await
        {
            Ok(clip) => Ok(Ok(self.ctx().table.push(Clip {
                bytes,
                clip: Arc::new(clip),
            })?)),
            Err(why) => Ok(Err(why)),
        }
    }

    async fn width(&mut self, this: Resource<Clip>) -> Result<u32> {
        Ok(self.ctx().table.get(&this)?.clip.width)
    }

    async fn height(&mut self, this: Resource<Clip>) -> Result<u32> {
        Ok(self.ctx().table.get(&this)?.clip.height)
    }

    async fn count(&mut self, this: Resource<Clip>) -> Result<u32> {
        Ok(self.ctx().table.get(&this)?.clip.count)
    }

    async fn fps(&mut self, this: Resource<Clip>) -> Result<f64> {
        Ok(self.ctx().table.get(&this)?.clip.fps)
    }

    async fn has_sound(&mut self, this: Resource<Clip>) -> Result<bool> {
        Ok(self.ctx().table.get(&this)?.clip.sound)
    }

    async fn frames(
        &mut self,
        this: Resource<Clip>,
        at: Vec<u32>,
        width: u32,
        height: u32,
        filter: Filter,
    ) -> Result<Result<Resource<Frames>, String>> {
        let Clip { bytes, clip } = self.ctx().table.get(&this)?.clone();
        let read = move |gone: &AtomicBool| {
            let rgb = clip.pictures(&bytes, &at, (width, height), sampled(filter), gone)?;
            Frames::from_rgb8(rgb, width, height, at.len() as u32, 0.0)
        };
        match reading_clip(self.reads_as(), read).await {
            Ok(frames) => Ok(Ok(self.ctx().table.push(frames)?)),
            Err(why) => Ok(Err(why)),
        }
    }

    async fn drop(&mut self, this: Resource<Clip>) -> Result<()> {
        self.ctx().table.delete(this)?;
        Ok(())
    }
}

impl pie::inferlet::frames::HostPcm for ProcessCtx {
    async fn from_f32(
        &mut self,
        samples: Vec<f32>,
        rate: u32,
        channels: u32,
    ) -> Result<Result<Resource<Pcm>, String>> {
        match Pcm::from_f32(samples, rate, channels) {
            Ok(p) => Ok(Ok(self.ctx().table.push(p)?)),
            Err(e) => Ok(Err(e)),
        }
    }

    async fn rate(&mut self, this: Resource<Pcm>) -> Result<u32> {
        Ok(self.ctx().table.get(&this)?.rate)
    }

    async fn channels(&mut self, this: Resource<Pcm>) -> Result<u32> {
        Ok(self.ctx().table.get(&this)?.channels)
    }

    async fn encode(&mut self, this: Resource<Pcm>, format: AudioFormat) -> Result<Resource<Blob>> {
        let bytes = self.ctx().table.get(&this)?.encode(format);
        let blob = Blob::new(bytes, audio_content_type(format));
        Ok(self.ctx().table.push(blob)?)
    }

    async fn drop(&mut self, this: Resource<Pcm>) -> Result<()> {
        self.ctx().table.delete(this)?;
        Ok(())
    }
}
