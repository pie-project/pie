//! Instance-local codec work and guest resources.
use super::{Error, Guest, Services};
use spec_macros::{sketch, spec};

#[spec(
    "The embedding application supplies the allowed providers and bounds. Never consult a default model, engine ordinal, ambient directory or process-wide registry.",
    "Bound general reads and video reads separately. Serve active tenants in turn and each tenant in arrival order. Cancellation removes queued work immediately. Hold running permits through actual termination."
)]
pub struct Service {
    pub codecs: media::Codecs,
    pub limits: media::Limits,
    pub readers: usize,
    pub video_readers: usize,
}

pub struct Handle {
    store: u64,
    generation: u64,
    slot: u64,
}

#[spec(
    "Count each immutable backing once per accounting scope, including original blobs, separate alpha, PCM, index, staging and in-flight loans. Enforce peak storage during conversion as well as retained bytes. Release only after the final use."
)]
pub struct Account {
    pub retained: u64,
    pub peak_limit: u64,
}

impl<S: Services> Guest<S> {
    #[spec(
        "Resolve the exact store-local resource and destination. Check rights, bound output bytes, use the same provider selection as capability queries and return the actual format. Keep one complete blob or stream directly with backpressure."
    )]
    pub async fn encode(
        &self,
        source: &Handle,
        format: &str,
        audio: Option<&Handle>,
        destination: Option<u64>,
    ) -> Result<Option<Handle>, Error> {
        sketch!(
            "Decode only known guest format tags and reject incompatible audio, count or geometry. Do not change an explicitly requested codec."
        )
    }

    #[spec(
        "Implement the guest media operations on store-local typed resources. Check capability, generation, owner, peak and cumulative work even on hits. Do not select preprocessing or alter model bindings.",
        "Report unsupported format, invalid input, denied access, limit, cancellation and provider failure distinctly. Do not publish a partial value. Preserve timing and the requested selection order."
    )]
    pub async fn decode(&self, blob: &Handle, request: Decode) -> Result<Handle, Error> {
        sketch!(
            "Pin the blob, admit the work under this guest's limits and run it on the instance service. Install only a complete result."
        )
    }

    #[spec(
        "Link frames or PCM to an ordinary tensor using the guest's explicit conversion. Check geometry, channels, range, precision and rounding. Preserve the reverse path. No guest copy is required. Device staging may still be needed.",
        "A channel put or take uses the ordinary ordered grant once. Await readiness and propagate failure. Pin source, destination and temporary storage through completion even after cancellation."
    )]
    pub async fn to_tensor(
        &self,
        source: &Handle,
        conversion: Conversion,
    ) -> Result<Handle, Error> {
        sketch!(
            "Validate the view. Install the checked tensor handle for invocation, retaining its backing."
        )
    }

    #[spec(
        "Use a bounded sink. Honor backpressure and cancellation. Signal completion once after finalization. For a nonstreaming encoder enforce the maximum full output before sending. A partial stream cannot be retried as a new response."
    )]
    pub async fn send_blob(&self, blob: &Handle, destination: u64) -> Result<(), Error> {
        sketch!(
            "Check the attachment or HTTP response grant. Wait for readiness, write bounded chunks and finish or abort."
        )
    }
}

pub enum Decode {
    #[cfg(feature = "media-image")]
    Image { alpha: bool },
    #[cfg(feature = "media-video")]
    Clip,
    #[cfg(feature = "media-audio")]
    Audio { mono: bool },
}
pub enum Conversion {
    Pixels { alpha: bool, signed_f32: bool },
    InterleavedF32,
}
