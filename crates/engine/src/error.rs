use std::fmt;

/// The code a refusal leads with (`[invalid_request] ...`) whose cause is
/// what the request states (a clip of a size the model cannot read, rows
/// past an input's most): no retry lands it; the client reads it, however
/// the text is wrapped on the way, as its own to change.
pub const REQUEST_REFUSED: &str = "invalid_request";

/// The code a refusal leads with (`[unserved] ...`) of what no retry and no
/// change of the request lands, because this load serves none of it (a pass
/// its kernels refuse): the client reads why, as the server's own lack.
pub const UNSERVED: &str = "unserved";

/// The code what is told of work the device lost leads its client's sentence
/// with: the device's failure, which the same request may outlive.
pub const DEVICE_LOST: &str = "device_lost";

/// `why`, a failure of the device, with what its client is told of it, unless
/// it says that itself: a page's device never comes back, so no retry lands.
#[must_use]
pub fn device_lost(why: &str) -> String {
    if [DEVICE_LOST, UNSERVED]
        .iter()
        .any(|code| why.contains(&format!("[{code}] ")))
    {
        return why.to_string();
    }
    format!("{why} [{DEVICE_LOST}] the device failed under this request; it may be sent again")
}

/// The resource an [`Error::Exhausted`] names where a fire's rows need a
/// wider activation rung than stands and the pool cannot make the room
/// for it: the fires it carries fit the rung standing apart, where
/// together they do not.
pub const FIRE_RUNG: &str = "fire_rung";

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    #[error("the {engine} engine does not serve `{verb}`")]
    Unsupported {
        verb: &'static str,
        engine: &'static str,
    },

    #[error("invalid submission: {0}")]
    Invalid(String),

    /// A logical VM page or record is no longer resident on the shard (evicted or
    /// unallocated). Distinct from [`Self::Exhausted`], which indicates physical
    /// capacity pressure while the shard may still hold the logical entry.
    #[error("{kind} {id} is not resident (evicted or unallocated)")]
    NotResident { kind: &'static str, id: u32 },

    #[error("{what} {id} is closed")]
    Closed { what: &'static str, id: u64 },

    #[error("{resource} exhausted: wanted {wanted}, {available} available")]
    Exhausted {
        resource: &'static str,
        wanted: u64,
        available: u64,
    },

    /// A bind's guest state (its tables, rings, adapter and scratch, laid
    /// by the shard's pool at the bind) found no room. What its takes open
    /// at most, in the shape they lay it: `runs`, each `(run, pieces)`,
    /// `pieces` runs of `run` adjacent chunks, and `singles` chunks of
    /// their own; `free` chunks stood free, and the best arrangement of the
    /// pool lacks `lacks` more: more than the count says where the free ones
    /// lie in pieces no move joins. Nothing of it was taken: the runtime
    /// waits for that room and binds again.
    #[error("{}", guest_short(runs, *singles, *free, *lacks))]
    GuestShort {
        runs: Vec<(u32, u32)>,
        singles: u32,
        free: u32,
        lacks: u32,
    },

    #[error("impossible submission: {0}")]
    Impossible(String),

    /// An impossible submission for where state lies: `chunks` (logical
    /// chunk ids) hold state where the engine will not read or write it
    /// (inside the activation's carve). Refused before anything was read
    /// or written: the runtime moves that state and submits again.
    #[error("impossible submission: {reason}")]
    Placement { chunks: Vec<u32>, reason: String },

    /// The device budget does not hold the load: what it needs beside the
    /// weights that stay on the device (`needed` bytes) against what the
    /// budget leaves it (`room`). A sizing refusal at start-up, never a
    /// fault of serving, and never retryable: the same load under the same
    /// budget meets it again.
    #[error("does not fit in device memory: {detail}")]
    DoesNotFit {
        needed: u64,
        room: u64,
        detail: String,
    },

    #[error("load failed: {0}")]
    Load(String),

    #[error("program: {0}")]
    Program(String),

    #[error("device: {0}")]
    Device(String),

    #[error("engine disconnected: {0}")]
    Disconnected(String),

    /// The tier below the device (the disk tier's slot file) is full: a
    /// copy down to it failed writing there (`io::ErrorKind::StorageFull`).
    /// Nothing on the device changed: what the copy would have moved lies
    /// where it lay, and the runtime takes the move back.
    #[error("the tier below is full: {0}")]
    TierFull(String),

    /// The lanes a step refused for their own sake: a lane's word, mask,
    /// positions, adapter or payload this load does not serve as stated.
    /// Nothing of the frame ran; every other lane would have, and the
    /// runtime fails these lanes' fires alone ([`crate::Engine::submit`]).
    #[error("{}", refused_lanes(.0))]
    Lanes(Vec<crate::LaneFault>),

    /// A bind or a rebind would lay a guest instance's state over bytes
    /// another live instance's or pair's state holds (two holders handed
    /// overlapping slots), or would move its pair's state alone while other
    /// instances are bound on it: a placement slip of the runtime's.
    /// Refused before any table or descriptor was written there: every
    /// holder stands as it stood ([`crate::guest_claims`]).
    #[error("`guest::claims` refused: {0}")]
    Claimed(crate::guest_claims::Refusal),
}

impl Error {
    /// The refusal of a guest program one step of which takes `bytes` of the
    /// device in one piece, past the `limit` it gives one: the request's to
    /// shrink, whatever else is served.
    #[must_use]
    pub fn step_past(bytes: u64, limit: u64) -> Error {
        Error::Impossible(format!(
            "a step of this program takes {bytes} bytes of the device in one piece, past the \
             {limit} it gives one; send fewer rows at once, or fewer scores of each"
        ))
    }
}

fn guest_short(runs: &[(u32, u32)], singles: u32, free: u32, lacks: u32) -> String {
    let mut need: Vec<String> = runs
        .iter()
        .filter(|&&(_, pieces)| pieces > 0)
        .map(|&(run, pieces)| format!("{pieces} runs of {run} adjacent chunks"))
        .collect();
    if singles > 0 || need.is_empty() {
        need.push(format!("{singles} single chunks"));
    }
    let chunks = runs.iter().fold(singles, |sum, &(run, pieces)| {
        sum.saturating_add(run.saturating_mul(pieces))
    });
    let pieces = if free >= chunks {
        format!(", in pieces: {lacks} more would hold it")
    } else {
        String::new()
    };
    format!(
        "a bind's guest state needs {} and {free} chunks stand free{pieces}",
        need.join(" and ")
    )
}

fn refused_lanes(lanes: &[crate::LaneFault]) -> String {
    let named: Vec<String> = lanes
        .iter()
        .map(|fault| format!("lane {} refused: {}", fault.lane, fault.reason))
        .collect();
    named.join("; ")
}

impl Error {
    #[must_use]
    pub const fn unsupported(engine: &'static str, verb: &'static str) -> Error {
        Error::Unsupported { verb, engine }
    }

    pub fn invalid(why: impl fmt::Display) -> Error {
        Error::Invalid(why.to_string())
    }

    pub fn device(why: impl fmt::Display) -> Error {
        Error::Device(why.to_string())
    }

    pub fn program(why: impl fmt::Display) -> Error {
        Error::Program(why.to_string())
    }

    pub fn load(why: impl fmt::Display) -> Error {
        Error::Load(why.to_string())
    }

    /// Lane `lane` of its step refused, for `why`, with no other lane named.
    pub fn lane(lane: u32, why: impl fmt::Display) -> Error {
        Error::Lanes(vec![crate::LaneFault {
            lane,
            instance: None,
            reason: why.to_string(),
        }])
    }

    /// [`Error::lane`] where the cause is a number the request states that
    /// the model cannot take (a clip its grid does not divide): its reason
    /// leads with [`REQUEST_REFUSED`], the request's own to change.
    pub fn request_lane(lane: u32, why: impl fmt::Display) -> Error {
        Error::lane(lane, format!("[{REQUEST_REFUSED}] {why}"))
    }

    /// A refusal of the step's lanes `self` is, read at step `step` of a
    /// frame whose steps before it fired: the frame stops there, answering
    /// those steps ([`crate::FrameTicket::refused`]), and any other
    /// refusal, or one at the first step, refuses the frame.
    #[must_use]
    pub fn stops_frame_at(&self, step: usize) -> bool {
        step > 0 && matches!(self, Error::Lanes(_))
    }

    #[must_use]
    pub const fn is_retryable(&self) -> bool {
        matches!(self, Error::Exhausted { .. } | Error::GuestShort { .. })
    }
}

pub type Result<T> = std::result::Result<T, Error>;
