#[cfg(not(target_arch = "wasm32"))]
pub mod av1;
#[cfg(not(target_arch = "wasm32"))]
pub mod av1_in;
pub mod clip;
pub mod color;
pub mod demux;
#[cfg(not(target_arch = "wasm32"))]
pub mod ffmpeg;
pub mod front;
pub mod g711;
pub mod gif;
pub mod h264;
pub mod mel;
pub mod mp4;
#[cfg(feature = "nvenc")]
pub mod nvenc;
mod sound;
pub mod still;
pub mod video;
#[cfg(target_os = "macos")]
pub mod videotoolbox;
pub mod wav;
pub mod y4m;

/// The frame sizes a video encoder takes, as the encoder itself answers
/// them: its smallest and largest `(width, height)`, each side inclusive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameBounds {
    pub min: (u32, u32),
    pub max: (u32, u32),
}

/// The frames a video encoder encodes on a device, as it answers: frames of
/// any size (it states no bounds), frames within its bounds, or none, the
/// server having no such encoder (its reason).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Encodes {
    Any,
    Within(FrameBounds),
    Nothing(String),
}

impl FrameBounds {
    /// Whether a `width` x `height` frame is inside both.
    #[must_use]
    pub fn admits(&self, (width, height): (u32, u32)) -> bool {
        (self.min.0..=self.max.0).contains(&width) && (self.min.1..=self.max.1).contains(&height)
    }
}
