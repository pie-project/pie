use serde::{Deserialize, Serialize};

pub use crate::props::Props;

/// Files a launch attaches, by name; the guest reads them with `session.file`.
pub type Files = std::collections::BTreeMap<String, serde_bytes::ByteBuf>;

/// A session's own name for a handle: the client picks it, as 9P picks a fid,
/// so a name can be used before the server has answered for it.
pub type HandleName = u64;

/// Handles a launch deals in, by the name the guest knows each under.
pub type Handles = std::collections::BTreeMap<String, HandleName>;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HandleKind {
    WorkingSet,
    Matcher(GrammarSource),
    /// Pictures a client uploads, encoded; they decode where a process binds
    /// them. What a process makes needs no `New`: name it in `returns`.
    Frames(serde_bytes::ByteBuf),
}

/// Why a handle op or launch was refused, for a client to branch on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HandleErrorCode {
    /// No such name in this session.
    Unknown,
    /// It existed and is gone; the message says why.
    Dead,
    /// A session or worker limit: closing a handle makes room.
    Quota,
    /// The snapshot store has no budget left for this save.
    SnapshotBudget,
    /// The name is taken, or the handle is in a process.
    InUse,
    /// The request could never work, whatever the session held.
    Invalid,
}

impl HandleErrorCode {
    /// What a refusal's text starts with.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            HandleErrorCode::Unknown => "unknown",
            HandleErrorCode::Dead => "dead",
            HandleErrorCode::Quota => "quota",
            HandleErrorCode::SnapshotBudget => "snapshot_budget",
            HandleErrorCode::InUse => "in_use",
            HandleErrorCode::Invalid => "invalid",
        }
    }
}

/// Frames that wait behind a launch or a lent handle, at each layer that holds
/// them. They are what a client has sent and nothing has answered.
pub const MAX_WAITING_HANDLE_FRAMES: usize = 256;

/// A grammar as a client writes it. It compiles where a process binds it, the
/// tokenizer being the worker's.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GrammarSource {
    JsonSchema(String),
    Regex(String),
    Ebnf(String),
    Json,
}

/// What a client can do to a handle without running anything: its lifetime,
/// never its contents. Computing on one is a process's.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum HandleOp {
    /// Names an empty handle. Nothing exists until a process binds it.
    New {
        name: HandleName,
        kind: HandleKind,
    },
    /// `name` starts as `from` stands. Neither sees the other's writes.
    Fork {
        name: HandleName,
        from: HandleName,
    },
    Close {
        name: HandleName,
    },
    Stat {
        name: HandleName,
    },
    /// Merges `props`, as a process's are merged, for the worker policy to
    /// read while the handle rests. A fork starts with none.
    SetProps {
        name: HandleName,
        props: Props,
    },
    /// Keeps a resting working set as it stands under `snapshot`, past this
    /// session and this server. The handle stays as it was.
    Save {
        name: HandleName,
        snapshot: String,
    },
    /// `name` starts as a snapshot stands.
    Load {
        name: HandleName,
        snapshot: String,
    },
    /// Handles loaded from it stay.
    DeleteSnapshot {
        snapshot: String,
    },
    ListSnapshots {
        prefix: String,
    },
}

impl HandleOp {
    /// The names this op needs settled before it runs.
    pub fn touches(&self) -> impl Iterator<Item = HandleName> {
        let (first, second) = match self {
            HandleOp::DeleteSnapshot { .. } | HandleOp::ListSnapshots { .. } => (None, None),
            HandleOp::New { name, .. }
            | HandleOp::Close { name }
            | HandleOp::Stat { name }
            | HandleOp::SetProps { name, .. }
            | HandleOp::Save { name, .. }
            | HandleOp::Load { name, .. } => (Some(*name), None),
            HandleOp::Fork { name, from } => (Some(*name), Some(*from)),
        };
        first.into_iter().chain(second)
    }
}

pub const CHUNK_SIZE_BYTES: usize = 256 * 1024;
pub const QUERY_MODEL_STATUS: &str = "model_status";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum ClientMessage {
    #[serde(rename = "auth_identify")]
    AuthIdentify { corr_id: u32, username: String },

    #[serde(rename = "auth_prove")]
    AuthProve { corr_id: u32, signature: String },

    /// Whether `inferlet` (`name`, or `name@<hash prefix>`) names a program
    /// this session can launch: answers `true` or `false`.
    #[serde(rename = "check_program")]
    CheckProgram { corr_id: u32, inferlet: String },

    #[serde(rename = "query")]
    Query {
        corr_id: u32,
        subject: String,
        record: String,
    },

    /// Installs the bytes, which came as `file`, under their name in the
    /// session's tenant; answers `name@<hash>`, which launches this build
    /// for good. The same bytes again only make it the name's latest.
    #[serde(rename = "add_program")]
    AddProgram {
        corr_id: u32,
        program_hash: String,
        file: String,
        chunk_index: usize,
        total_chunks: usize,
        #[serde(with = "serde_bytes")]
        chunk_data: Vec<u8>,
    },

    #[serde(rename = "launch_process")]
    LaunchProcess {
        corr_id: u32,
        inferlet: String,
        input: String,
        capture_outputs: bool,
        // Always written: msgpack reads fields by place, so none may be
        // skipped.
        #[serde(default)]
        props: Props,
        #[serde(default)]
        session: Option<String>,
        #[serde(default)]
        files: Files,
        /// Handles moved into the process, by the name it takes each under.
        #[serde(default)]
        handles: Handles,
        /// What the process gives back: the name each lands on in the session.
        #[serde(default)]
        returns: Handles,
        /// Set by the worker, never on the wire.
        #[serde(skip)]
        cluster_props: Props,
        /// The workers the cluster names to run its passes, best first, by
        /// id; set by the worker, never on the wire.
        #[serde(skip)]
        executors: Vec<String>,
    },

    /// Run in order; each op answers in the response's JSON array, and one
    /// that fails does not stop the rest.
    #[serde(rename = "handles")]
    Handles { corr_id: u32, ops: Vec<HandleOp> },

    /// Downloads a `Frames` or `Pcm` handle, encoded as `format`: its file
    /// comes as a process's would, under `reader`, a UUID the client picked so
    /// it is listening before the first chunk, with a `return` when it has
    /// all gone. The handle stays.
    #[serde(rename = "read_handle")]
    ReadHandle {
        corr_id: u32,
        name: HandleName,
        format: String,
        reader: String,
    },

    #[serde(rename = "attach_process")]
    AttachProcess { corr_id: u32, process_id: String },

    #[serde(rename = "terminate_process")]
    TerminateProcess { corr_id: u32, process_id: String },

    #[serde(rename = "signal_process")]
    SignalProcess { process_id: String, message: String },

    #[serde(rename = "transfer_file")]
    TransferFile {
        process_id: String,
        file_hash: String,
        chunk_index: usize,
        total_chunks: usize,
        #[serde(with = "serde_bytes")]
        chunk_data: Vec<u8>,
    },

    #[serde(rename = "list_processes")]
    ListProcesses { corr_id: u32 },

    #[serde(rename = "ping")]
    Ping { corr_id: u32 },

    #[serde(rename = "reload_weights")]
    ReloadWeights {
        corr_id: u32,
        path: String,
        #[serde(default)]
        version: Option<u64>,
    },

    /// An HTTP request for the driver its worker mounts on the longest
    /// prefix of `path` (`[routes]`), relayed as it came. Answered by
    /// [`ServerMessage::ServeHead`], its body's [`ServerMessage::ServeChunk`]s
    /// and [`ServerMessage::ServeEnd`], or [`ServerMessage::ServeAbort`]; a
    /// request no route takes is refused with a [`ServerMessage::Response`].
    #[serde(rename = "serve")]
    Serve {
        corr_id: u32,
        method: String,
        path: String,
        query: String,
        headers: Vec<(String, String)>,
        body: ServeBody,
        // Always written: msgpack reads fields by place, so none may be
        // skipped.
        #[serde(default)]
        props: Props,
        #[serde(default)]
        session: Option<String>,
        /// As [`ClientMessage::LaunchProcess`]'s: set by the worker, never
        /// on the wire.
        #[serde(skip)]
        cluster_props: Props,
        /// As [`ClientMessage::LaunchProcess`]'s: set by the worker, never
        /// on the wire.
        #[serde(skip)]
        executors: Vec<String>,
    },
}

/// A served request's body: its bytes where they are small, else the hash
/// of the blob the request's gateway holds for it (`fabric`'s `BlobRef`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ServeBody {
    Inline(serde_bytes::ByteBuf),
    Blob {
        hash: String,
        size: u64,
    },
    /// Comes a [`BodyPart`] at a time beside the request, as its client
    /// sends it: a body of no stated length, or a WebSocket's messages.
    Open {
        websocket: bool,
        /// Where the runtime reads it: set by the worker, never on the wire.
        #[serde(skip)]
        id: u64,
    },
}

/// The next of an open body.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BodyPart {
    /// A WebSocket's text message.
    Text(String),
    /// A WebSocket's binary message, or bytes of a body that has no messages.
    Binary(serde_bytes::ByteBuf),
    End,
}

impl BodyPart {
    /// The bytes it carries.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            BodyPart::Text(text) => text.len(),
            BodyPart::Binary(bytes) => bytes.len(),
            BodyPart::End => 0,
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl ServeBody {
    /// The largest body that goes inline.
    pub const INLINE_MAX: usize = 64 * 1024;

    /// `bytes`, inline.
    #[must_use]
    pub fn inline(bytes: impl Into<Vec<u8>>) -> Self {
        ServeBody::Inline(serde_bytes::ByteBuf::from(bytes.into()))
    }
}

impl ClientMessage {
    /// Whether this frame deals in handles: such frames stay in order with
    /// each other, on the worker that holds the session's handles.
    #[must_use]
    pub fn uses_handles(&self) -> bool {
        match self {
            ClientMessage::Handles { .. } | ClientMessage::ReadHandle { .. } => true,
            ClientMessage::LaunchProcess {
                handles, returns, ..
            } => !handles.is_empty() || !returns.is_empty(),
            _ => false,
        }
    }

    /// Whether this frame starts work that takes a seat on a worker: a
    /// launch, or a served request (whose driver is launched). Such frames
    /// are admitted and placed by the cluster's policies.
    #[must_use]
    pub fn starts_work(&self) -> bool {
        matches!(
            self,
            ClientMessage::LaunchProcess { .. } | ClientMessage::Serve { .. }
        )
    }

    /// The handles this frame needs settled before it runs.
    pub fn handle_names(&self) -> Vec<HandleName> {
        match self {
            ClientMessage::Handles { ops, .. } => ops.iter().flat_map(HandleOp::touches).collect(),
            ClientMessage::ReadHandle { name, .. } => vec![*name],
            ClientMessage::LaunchProcess {
                handles, returns, ..
            } => handles.values().chain(returns.values()).copied().collect(),
            _ => Vec::new(),
        }
    }

    pub fn corr_id(&self) -> Option<u32> {
        match self {
            ClientMessage::AuthIdentify { corr_id, .. }
            | ClientMessage::AuthProve { corr_id, .. }
            | ClientMessage::CheckProgram { corr_id, .. }
            | ClientMessage::Query { corr_id, .. }
            | ClientMessage::AddProgram { corr_id, .. }
            | ClientMessage::LaunchProcess { corr_id, .. }
            | ClientMessage::Handles { corr_id, .. }
            | ClientMessage::ReadHandle { corr_id, .. }
            | ClientMessage::AttachProcess { corr_id, .. }
            | ClientMessage::TerminateProcess { corr_id, .. }
            | ClientMessage::ListProcesses { corr_id }
            | ClientMessage::Ping { corr_id }
            | ClientMessage::ReloadWeights { corr_id, .. }
            | ClientMessage::Serve { corr_id, .. } => Some(*corr_id),
            ClientMessage::SignalProcess { .. } | ClientMessage::TransferFile { .. } => None,
        }
    }

    /// The request's correlation id to stamp, for the messages that carry one.
    pub fn corr_id_mut(&mut self) -> Option<&mut u32> {
        match self {
            ClientMessage::AuthIdentify { corr_id, .. }
            | ClientMessage::AuthProve { corr_id, .. }
            | ClientMessage::CheckProgram { corr_id, .. }
            | ClientMessage::Query { corr_id, .. }
            | ClientMessage::AddProgram { corr_id, .. }
            | ClientMessage::LaunchProcess { corr_id, .. }
            | ClientMessage::Handles { corr_id, .. }
            | ClientMessage::ReadHandle { corr_id, .. }
            | ClientMessage::AttachProcess { corr_id, .. }
            | ClientMessage::TerminateProcess { corr_id, .. }
            | ClientMessage::ListProcesses { corr_id }
            | ClientMessage::Ping { corr_id }
            | ClientMessage::ReloadWeights { corr_id, .. }
            | ClientMessage::Serve { corr_id, .. } => Some(corr_id),
            ClientMessage::SignalProcess { .. } | ClientMessage::TransferFile { .. } => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum ServerMessage {
    #[serde(rename = "response")]
    Response {
        corr_id: u32,
        ok: bool,
        result: String,
    },

    #[serde(rename = "process_event")]
    ProcessEvent {
        process_id: String,
        event: String,
        value: String,
    },

    #[serde(rename = "file")]
    File {
        process_id: String,
        file_hash: String,
        chunk_index: usize,
        total_chunks: usize,
        #[serde(with = "serde_bytes")]
        chunk_data: Vec<u8>,
        #[serde(default)]
        name: Option<String>,
    },

    /// A served response's status and headers: sent first, once.
    #[serde(rename = "serve_head")]
    ServeHead {
        corr_id: u32,
        status: u16,
        headers: Vec<(String, String)>,
    },

    /// The next bytes of a served response's body; over a WebSocket one
    /// message, unless `more` of it follows.
    #[serde(rename = "serve_chunk")]
    ServeChunk {
        corr_id: u32,
        #[serde(with = "serde_bytes")]
        data: Vec<u8>,
        /// Text, where the response is a WebSocket's.
        #[serde(default)]
        text: bool,
        #[serde(default)]
        more: bool,
    },

    /// A served response is whole.
    #[serde(rename = "serve_end")]
    ServeEnd { corr_id: u32 },

    /// A served response is cut short: what its client has is not whole.
    #[serde(rename = "serve_abort")]
    ServeAbort { corr_id: u32, reason: String },
}

impl ServerMessage {
    /// The served request this message answers, where it answers one.
    #[must_use]
    pub fn served(&self) -> Option<u32> {
        match self {
            ServerMessage::ServeHead { corr_id, .. }
            | ServerMessage::ServeChunk { corr_id, .. }
            | ServerMessage::ServeEnd { corr_id }
            | ServerMessage::ServeAbort { corr_id, .. } => Some(*corr_id),
            _ => None,
        }
    }

    /// Whether this message ends a served response.
    #[must_use]
    pub fn ends_serving(&self) -> bool {
        matches!(
            self,
            ServerMessage::ServeEnd { .. } | ServerMessage::ServeAbort { .. }
        )
    }
}

/// Summary of a running inferlet process returned by [`ClientMessage::ListProcesses`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProcessInfo {
    pub id: String,
    #[serde(default)]
    pub tenant: String,
    #[serde(default)]
    pub username: String,
    #[serde(default)]
    pub program: String,
    #[serde(default)]
    pub input: String,
    #[serde(default)]
    pub elapsed_secs: u64,
}
