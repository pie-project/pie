use crate::crypto::ParsedPrivateKey;
use crate::error::{Error, Result};
use crate::message::{
    CHUNK_SIZE_BYTES, ClientMessage, Files, GrammarSource, HandleKind, HandleName, HandleOp,
    Handles, Props, ServeBody, ServerMessage,
};
use crate::utils::{IdGuard, IdPool};
use base64::Engine;
use bytes::Bytes;
use dashmap::DashMap;
use futures::{SinkExt, StreamExt};
use rmp_serde::{decode, encode};
use std::collections::{HashMap, VecDeque};
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant};
use tokio::sync::mpsc::{UnboundedSender, unbounded_channel};
use tokio::sync::{Mutex, mpsc, oneshot};
use tokio::task;
use tokio_tungstenite::{
    connect_async,
    tungstenite::{client::IntoClientRequest, http::HeaderValue, protocol::Message},
};
use uuid::Uuid;

type CorrId = u32;

#[derive(Debug)]
pub enum ProcessEvent {
    Stdout(String),
    Stderr(String),
    Message(String),
    File(ReceivedFile),
    Return(String),
    Error(String),
}

#[derive(Debug, Clone)]
pub struct ReceivedFile {
    pub name: Option<String>,
    pub data: Vec<u8>,
}

impl ReceivedFile {
    pub fn file_name(&self, fallback: &str) -> String {
        let raw = self.name.as_deref().unwrap_or("");
        let tail = raw.rsplit(['/', '\\']).next().unwrap_or("");
        let stripped = tail.replace('\0', "");
        let base = stripped.trim();
        if base.is_empty() || base == "." || base == ".." {
            fallback.to_string()
        } else {
            base.to_string()
        }
    }
}

#[derive(Debug)]
enum ProcessEventRoute {
    Buffered(BufferedProcessEvents),
    Attached(mpsc::Sender<ProcessEvent>),
}

#[derive(Debug)]
struct BufferedProcessEvents {
    events: VecDeque<ProcessEvent>,
    updated_at: Instant,
    terminal: bool,
}

const MAX_BUFFERED_PROCESSES: usize = 1024;
const MAX_BUFFERED_EVENTS_PER_PROCESS: usize = 1024;
const BUFFERED_PROCESS_TTL: Duration = Duration::from_secs(60);

#[derive(Debug)]
struct DownloadState {
    process_id: String,
    buffer: Vec<u8>,
    name: Option<String>,
}

/// How a process is launched, past its program and input.
#[derive(Debug, Clone, Default)]
pub struct Launch {
    /// Stream the process's output here. Without, it is detached: no event
    /// reaches this client and closing it does not end the process;
    /// [`Client::attach_process`] with the returned id receives what it
    /// sends from then on.
    pub capture_outputs: bool,
    pub session: Option<String>,
    pub props: Props,
    pub files: Files,
    /// Moved into the process, each under its slot.
    pub handles: Handles,
    /// The names what the process gives lands on.
    pub returns: Handles,
}

pub struct Client {
    inner: Arc<ClientInner>,
    reader_handle: task::JoinHandle<()>,
    writer_handle: task::JoinHandle<()>,
    next_handle: AtomicU64,
}

#[derive(Debug)]
struct ClientInner {
    ws_writer_tx: UnboundedSender<Vec<u8>>,
    corr_id_pool: IdPool<CorrId>,
    pending_requests: DashMap<CorrId, oneshot::Sender<(bool, String)>>,
    process_events: StdMutex<HashMap<String, ProcessEventRoute>>,
    pending_downloads: DashMap<String, Mutex<DownloadState>>,
    /// Each served request's answer, by its correlation id, until it ends.
    pending_serves: DashMap<CorrId, UnboundedSender<Served>>,
}

/// A part of a served request's answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Served {
    /// The status and headers: first, once.
    Head {
        status: u16,
        headers: Vec<(String, String)>,
    },
    /// A piece of the body.
    Chunk(Bytes),
    /// The body is whole.
    End,
    /// The body was cut short, with why.
    Abort(String),
    /// No launch took the request, with why.
    Refused(String),
}

impl Served {
    /// Whether nothing follows this part.
    #[must_use]
    pub fn ends(&self) -> bool {
        matches!(self, Served::End | Served::Abort(_) | Served::Refused(_))
    }
}

/// A request served by the driver of its path's route: its answer, as it
/// comes.
#[derive(Debug)]
pub struct ServeStream {
    corr_id: IdGuard<CorrId>,
    inner: Arc<ClientInner>,
    rx: mpsc::UnboundedReceiver<Served>,
}

impl ServeStream {
    /// The next part of the answer; `None` once it ended or the connection
    /// closed.
    pub async fn recv(&mut self) -> Option<Served> {
        self.rx.recv().await
    }
}

impl Drop for ServeStream {
    fn drop(&mut self) {
        self.inner.pending_serves.remove(&*self.corr_id);
    }
}

#[derive(Debug)]
pub struct Process {
    id: String,
    inner: Arc<ClientInner>,
    event_rx: mpsc::Receiver<ProcessEvent>,
}

pub fn hash_blob(blob: &[u8]) -> String {
    blake3::hash(blob).to_hex().to_string()
}

impl Process {
    pub fn id(&self) -> &str {
        &self.id
    }

    pub async fn signal<T: ToString>(&self, message: T) -> Result<()> {
        let msg = ClientMessage::SignalProcess {
            process_id: self.id.clone(),
            message: message.to_string(),
        };
        self.inner.send(&msg)
    }

    pub async fn transfer_file(&self, blob: &[u8]) -> Result<()> {
        let file_hash = hash_blob(blob);
        let total_size = blob.len();
        let total_chunks = if total_size == 0 {
            1
        } else {
            total_size.div_ceil(CHUNK_SIZE_BYTES)
        };

        for chunk_index in 0..total_chunks {
            let start = chunk_index * CHUNK_SIZE_BYTES;
            let end = (start + CHUNK_SIZE_BYTES).min(total_size);
            let msg = ClientMessage::TransferFile {
                process_id: self.id.clone(),
                file_hash: file_hash.clone(),
                chunk_index,
                total_chunks,
                chunk_data: blob[start..end].to_vec(),
            };
            self.inner.send(&msg)?;
        }
        Ok(())
    }

    pub async fn recv(&mut self) -> Result<ProcessEvent> {
        self.event_rx.recv().await.ok_or(Error::EventsClosed)
    }

    pub fn try_recv(&mut self) -> Result<Option<ProcessEvent>> {
        match self.event_rx.try_recv() {
            Ok(event) => Ok(Some(event)),
            Err(mpsc::error::TryRecvError::Empty) => Ok(None),
            Err(mpsc::error::TryRecvError::Disconnected) => Err(Error::EventsClosed),
        }
    }

    pub async fn wait_for_return(&mut self) -> Result<String> {
        loop {
            match self.recv().await? {
                ProcessEvent::Return(value) => return Ok(value),
                ProcessEvent::Error(e) => return Err(Error::Inferlet(e)),
                ProcessEvent::Stdout(s) | ProcessEvent::Stderr(s) => eprint!("{s}"),
                ProcessEvent::Message(_) | ProcessEvent::File(_) => {}
            }
        }
    }
}

impl Client {
    pub async fn connect(ws_host: &str) -> Result<Client> {
        let (ws_stream, _) = connect_async(ws_host).await.map_err(Error::Connect)?;
        Ok(Self::connect_inner(ws_stream))
    }

    pub async fn connect_with_identity(ws_host: &str, identity: &str) -> Result<Client> {
        let mut request = ws_host.into_client_request().map_err(Error::Connect)?;
        let identity = HeaderValue::from_str(identity)
            .map_err(|e| Error::InvalidInput(format!("invalid identity {identity:?}: {e}")))?;
        request.headers_mut().insert("x-pie-identity", identity);
        let (ws_stream, _) = connect_async(request).await.map_err(Error::Connect)?;
        Ok(Self::connect_inner(ws_stream))
    }

    fn connect_inner(
        ws_stream: tokio_tungstenite::WebSocketStream<
            tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
        >,
    ) -> Client {
        let (mut ws_write, mut ws_read) = ws_stream.split();
        let (ws_writer_tx, mut ws_writer_rx) = unbounded_channel::<Vec<u8>>();

        let inner = Arc::new(ClientInner {
            ws_writer_tx: ws_writer_tx.clone(),
            corr_id_pool: IdPool::new(CorrId::MAX),
            pending_requests: DashMap::new(),
            process_events: StdMutex::new(HashMap::new()),
            pending_downloads: DashMap::new(),
            pending_serves: DashMap::new(),
        });

        let writer_handle = task::spawn(async move {
            while let Some(bin) = ws_writer_rx.recv().await {
                if ws_write
                    .send(Message::Binary(Bytes::from(bin)))
                    .await
                    .is_err()
                {
                    break;
                }
            }
            let _ = ws_write.close().await;
        });

        let reader_inner = Arc::clone(&inner);
        let reader_handle = task::spawn(async move {
            while let Some(Ok(msg)) = ws_read.next().await {
                match msg {
                    Message::Binary(bin) => {
                        if let Ok(server_msg) = decode::from_slice::<ServerMessage>(&bin) {
                            handle_server_message(server_msg, &reader_inner).await;
                        }
                    }
                    Message::Close(_) => break,
                    _ => {}
                }
            }
            handle_server_termination(&reader_inner).await;
        });

        Client {
            inner,
            reader_handle,
            writer_handle,
            next_handle: AtomicU64::new(1),
        }
    }

    /// Connects directly over raw MessagePack frame channels (used by in-process
    /// callers such as `pie run` without opening any network socket).
    pub fn from_channels(
        outbound_tx: UnboundedSender<Vec<u8>>,
        mut inbound_rx: tokio::sync::mpsc::UnboundedReceiver<Vec<u8>>,
    ) -> Client {
        let (ws_writer_tx, mut ws_writer_rx) = unbounded_channel::<Vec<u8>>();
        let inner = Arc::new(ClientInner {
            ws_writer_tx,
            corr_id_pool: IdPool::new(CorrId::MAX),
            pending_requests: DashMap::new(),
            process_events: StdMutex::new(HashMap::new()),
            pending_downloads: DashMap::new(),
            pending_serves: DashMap::new(),
        });
        let writer_handle = task::spawn(async move {
            while let Some(bin) = ws_writer_rx.recv().await {
                if outbound_tx.send(bin).is_err() {
                    break;
                }
            }
        });
        let reader_inner = Arc::clone(&inner);
        let reader_handle = task::spawn(async move {
            while let Some(bin) = inbound_rx.recv().await {
                if let Ok(server_msg) = decode::from_slice::<ServerMessage>(&bin) {
                    handle_server_message(server_msg, &reader_inner).await;
                }
            }
            handle_server_termination(&reader_inner).await;
        });
        Client {
            inner,
            reader_handle,
            writer_handle,
            next_handle: AtomicU64::new(1),
        }
    }

    pub async fn close(self) -> Result<()> {
        let Client {
            inner,
            reader_handle,
            writer_handle,
            ..
        } = self;
        reader_handle.abort();
        let _ = reader_handle.await;
        drop(inner);
        writer_handle
            .await
            .map_err(|e| Error::Internal(format!("writer task failed: {e}")))
    }

    async fn send_msg_and_wait(&self, mut msg: ClientMessage) -> Result<(bool, String)> {
        let corr_id_guard = self.inner.corr_id_pool.acquire().await?;
        let Some(corr_id_ref) = msg.corr_id_mut() else {
            return Err(Error::Internal(
                "a message with no correlation id has no reply to wait for".to_string(),
            ));
        };
        *corr_id_ref = *corr_id_guard;

        let (tx, rx) = oneshot::channel();
        self.inner.pending_requests.insert(*corr_id_guard, tx);
        self.inner.send(&msg)?;
        rx.await.map_err(|_| Error::Disconnected)
    }

    /// Sends an HTTP request to the driver its path's route mounts, as the
    /// gateway relays one: `body` goes inline, so it is at most
    /// [`ServeBody::INLINE_MAX`] bytes.
    pub async fn serve(
        &self,
        method: &str,
        path: &str,
        headers: Vec<(String, String)>,
        body: Vec<u8>,
        props: Props,
    ) -> Result<ServeStream> {
        if body.len() > ServeBody::INLINE_MAX {
            return Err(Error::Internal(format!(
                "a served request's body goes inline, at most {} bytes; this is {}",
                ServeBody::INLINE_MAX,
                body.len()
            )));
        }
        let corr_id = self.inner.corr_id_pool.acquire().await?;
        let (tx, rx) = unbounded_channel();
        self.inner.pending_serves.insert(*corr_id, tx);
        let (path, query) = path.split_once('?').unwrap_or((path, ""));
        let stream = ServeStream {
            corr_id,
            inner: self.inner.clone(),
            rx,
        };
        self.inner.send(&ClientMessage::Serve {
            corr_id: *stream.corr_id,
            method: method.to_string(),
            path: path.to_string(),
            query: query.to_string(),
            headers,
            body: ServeBody::inline(body),
            props,
            session: None,
            cluster_props: Props::default(),
            executors: Vec::new(),
        })?;
        Ok(stream)
    }

    pub async fn authenticate(
        &self,
        username: &str,
        private_key: Option<&ParsedPrivateKey>,
    ) -> Result<()> {
        let msg = ClientMessage::AuthIdentify {
            corr_id: 0,
            username: username.to_string(),
        };
        let (ok, result) = self.send_msg_and_wait(msg).await?;

        if !ok {
            return Err(Error::Auth(format!(
                "Username '{username}' rejected by engine: {result}"
            )));
        }

        if result == "Authenticated (Engine disabled authentication)"
            || result == "Already authenticated"
        {
            return Ok(());
        }

        let private_key = private_key.ok_or_else(|| {
            Error::Auth(
                "Client private key is required when engine uses public key authentication"
                    .to_string(),
            )
        })?;

        let challenge = base64::engine::general_purpose::STANDARD
            .decode(result.as_bytes())
            .map_err(|e| Error::Protocol(format!("Failed to decode challenge from base64: {e}")))?;

        let signature_bytes = private_key.sign(&challenge)?;
        let signature = base64::engine::general_purpose::STANDARD.encode(&signature_bytes);

        let msg = ClientMessage::AuthProve {
            corr_id: 0,
            signature,
        };

        let (ok, result) = self.send_msg_and_wait(msg).await?;
        if ok {
            Ok(())
        } else {
            Err(Error::Auth(format!(
                "Signature verification failed for username '{username}': {result}"
            )))
        }
    }

    pub async fn query<T: ToString>(&self, subject: T, record: String) -> Result<String> {
        let msg = ClientMessage::Query {
            corr_id: 0,
            subject: subject.to_string(),
            record,
        };
        let (ok, result) = self.send_msg_and_wait(msg).await?;
        if ok {
            Ok(result)
        } else {
            Err(Error::request("Query", result))
        }
    }

    /// Whether `inferlet` (`name`, or `name@<hash prefix>`) names a program
    /// this session can launch.
    pub async fn check_program(&self, inferlet: &str) -> Result<bool> {
        let msg = ClientMessage::CheckProgram {
            corr_id: 0,
            inferlet: inferlet.to_string(),
        };
        let (ok, result) = self.send_msg_and_wait(msg).await?;
        if ok {
            Ok(result == "true")
        } else {
            Err(Error::request("CheckProgram", result))
        }
    }

    /// Installs the program at `path` under its name, for this session's
    /// tenant; returns the `name@<hash>` that launches this build for good.
    pub async fn add_program(&self, path: &Path) -> Result<String> {
        let blob = fs::read(path).map_err(|source| Error::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let file = program_file(path)?;
        self.add_program_bytes(&blob, &file).await
    }

    /// [`Client::add_program`] for bytes, which came as `file`.
    pub async fn add_program_bytes(&self, blob: &[u8], file: &str) -> Result<String> {
        let program_hash = hash_blob(blob);
        let corr_id_guard = self.inner.corr_id_pool.acquire().await?;
        let (tx, rx) = oneshot::channel();
        self.inner.pending_requests.insert(*corr_id_guard, tx);

        let total_size = blob.len();
        let total_chunks = if total_size == 0 {
            1
        } else {
            total_size.div_ceil(CHUNK_SIZE_BYTES)
        };

        for chunk_index in 0..total_chunks {
            let start = chunk_index * CHUNK_SIZE_BYTES;
            let end = (start + CHUNK_SIZE_BYTES).min(total_size);
            let msg = ClientMessage::AddProgram {
                corr_id: *corr_id_guard,
                program_hash: program_hash.clone(),
                file: file.to_string(),
                chunk_index,
                total_chunks,
                chunk_data: blob[start..end].to_vec(),
            };
            self.inner.send(&msg)?;
        }

        let (ok, result) = rx.await.map_err(|_| Error::Disconnected)?;
        if ok {
            Ok(result)
        } else {
            Err(Error::request("Program install", result))
        }
    }

    pub async fn launch_process(
        &self,
        inferlet: String,
        input: String,
        capture_outputs: bool,
    ) -> Result<Process> {
        self.launch_process_with(
            inferlet,
            input,
            capture_outputs,
            None,
            Props::new(),
            Files::new(),
        )
        .await
    }

    pub async fn launch_process_with(
        &self,
        inferlet: String,
        input: String,
        capture_outputs: bool,
        session: Option<String>,
        props: Props,
        files: Files,
    ) -> Result<Process> {
        self.launch(
            inferlet,
            input,
            Launch {
                capture_outputs,
                session,
                props,
                files,
                ..Default::default()
            },
        )
        .await
    }

    pub async fn launch(&self, inferlet: String, input: String, launch: Launch) -> Result<Process> {
        let Launch {
            capture_outputs,
            session,
            props,
            files,
            handles,
            returns,
        } = launch;
        let msg = ClientMessage::LaunchProcess {
            corr_id: 0,
            inferlet,
            input,
            capture_outputs,
            props,
            session,
            files,
            handles,
            returns,
            cluster_props: Props::new(),
            executors: Vec::new(),
        };
        let (ok, result) = self.send_msg_and_wait(msg).await?;

        if !ok {
            return Err(Error::request("Launch process", result));
        }

        let process_id = result;
        let rx = attach_process_events(&self.inner, &process_id);

        Ok(Process {
            id: process_id,
            inner: Arc::clone(&self.inner),
            event_rx: rx,
        })
    }

    /// A new, empty working set. Nothing exists on the server until a process
    /// binds it.
    pub async fn new_working_set(&self) -> Result<HandleName> {
        let name = self.next_handle.fetch_add(1, Ordering::Relaxed);
        self.handle_op(HandleOp::New {
            name,
            kind: HandleKind::WorkingSet,
        })
        .await?;
        Ok(name)
    }

    /// A new matcher at the start of `grammar`, which compiles where a process
    /// binds it. It ends at the stop tokens the model's template states; a
    /// model served by a program states none, so its guest must check that
    /// the matcher is terminated before asking for a mask, which traps once
    /// nothing more may come.
    pub async fn new_matcher(&self, grammar: GrammarSource) -> Result<HandleName> {
        let name = self.next_handle.fetch_add(1, Ordering::Relaxed);
        self.handle_op(HandleOp::New {
            name,
            kind: HandleKind::Matcher(grammar),
        })
        .await?;
        Ok(name)
    }

    /// Uploads encoded pictures, which decode where a process binds them.
    pub async fn new_frames(&self, encoded: Vec<u8>) -> Result<HandleName> {
        let name = self.next_handle.fetch_add(1, Ordering::Relaxed);
        self.handle_op(HandleOp::New {
            name,
            kind: HandleKind::Frames(encoded.into()),
        })
        .await?;
        Ok(name)
    }

    /// Downloads a `Frames` or `Pcm` handle as `format`: its file arrives as
    /// a process's would, and the handle stays.
    pub async fn read_handle(&self, name: HandleName, format: String) -> Result<Process> {
        // Picked here so events are routed before the first chunk can arrive.
        let reader = Uuid::new_v4().to_string();
        let rx = attach_process_events(&self.inner, &reader);
        let msg = ClientMessage::ReadHandle {
            corr_id: 0,
            name,
            format,
            reader: reader.clone(),
        };
        let (ok, result) = self.send_msg_and_wait(msg).await?;
        if !ok {
            return Err(Error::request("Read handle", result));
        }
        Ok(Process {
            id: reader,
            inner: Arc::clone(&self.inner),
            event_rx: rx,
        })
    }

    /// An independent copy of `from` as it stands.
    pub async fn fork_handle(&self, from: HandleName) -> Result<HandleName> {
        let name = self.next_handle.fetch_add(1, Ordering::Relaxed);
        self.handle_op(HandleOp::Fork { name, from }).await?;
        Ok(name)
    }

    /// Merges `props` for the worker policy to read while the handle rests;
    /// a null removes one. One sent while a process has the handle lands
    /// with it.
    pub async fn set_handle_props(&self, name: HandleName, props: Props) -> Result<()> {
        self.handle_op(HandleOp::SetProps { name, props })
            .await
            .map(drop)
    }

    /// Keeps a resting working set under `snapshot`, past this session and
    /// this server. The handle stays as it was.
    pub async fn save_handle(&self, name: HandleName, snapshot: &str) -> Result<String> {
        let snapshot = snapshot.to_string();
        self.handle_op(HandleOp::Save { name, snapshot }).await
    }

    /// A new handle as `snapshot` stands.
    pub async fn load_snapshot(&self, snapshot: &str) -> Result<HandleName> {
        let name = self.next_handle.fetch_add(1, Ordering::Relaxed);
        let snapshot = snapshot.to_string();
        self.handle_op(HandleOp::Load { name, snapshot }).await?;
        Ok(name)
    }

    /// Handles loaded from it stay.
    pub async fn delete_snapshot(&self, snapshot: &str) -> Result<()> {
        let snapshot = snapshot.to_string();
        self.handle_op(HandleOp::DeleteSnapshot { snapshot })
            .await
            .map(drop)
    }

    /// The snapshots whose names start with `prefix`: each one's name,
    /// tokens, bytes and last_used (Unix milliseconds), as JSON.
    pub async fn list_snapshots(&self, prefix: &str) -> Result<String> {
        let prefix = prefix.to_string();
        self.handle_op(HandleOp::ListSnapshots { prefix }).await
    }

    pub async fn close_handle(&self, name: HandleName) -> Result<()> {
        self.handle_op(HandleOp::Close { name }).await.map(drop)
    }

    /// The handle's state, tokens and residency, as JSON.
    pub async fn stat_handle(&self, name: HandleName) -> Result<String> {
        self.handle_op(HandleOp::Stat { name }).await
    }

    /// Runs one op, and answers what it answered: a refusal is an error.
    async fn handle_op(&self, op: HandleOp) -> Result<String> {
        let msg = ClientMessage::Handles {
            corr_id: 0,
            ops: vec![op],
        };
        let (ok, result) = self.send_msg_and_wait(msg).await?;
        if !ok {
            return Err(Error::request("Handle op", result));
        }
        let answers: Vec<serde_json::Value> = serde_json::from_str(&result)
            .map_err(|e| Error::request("Handle op", e.to_string()))?;
        let answer = answers.into_iter().next().unwrap_or_default();
        match answer.get("error").and_then(serde_json::Value::as_str) {
            Some(error) if answer["code"] == "snapshot_budget" => {
                Err(Error::SnapshotBudget(error.to_string()))
            }
            Some(error) => Err(Error::request("Handle op", error.to_string())),
            None => Ok(answer.to_string()),
        }
    }

    pub async fn attach_process(&self, process_id: &str) -> Result<Process> {
        Uuid::parse_str(process_id)
            .map_err(|e| Error::InvalidInput(format!("invalid process id '{process_id}': {e}")))?;
        let msg = ClientMessage::AttachProcess {
            corr_id: 0,
            process_id: process_id.to_string(),
        };
        let (ok, result) = self.send_msg_and_wait(msg).await?;

        if !ok {
            return Err(Error::request("Attach process", result));
        }

        let rx = attach_process_events(&self.inner, process_id);

        Ok(Process {
            id: process_id.to_string(),
            inner: Arc::clone(&self.inner),
            event_rx: rx,
        })
    }

    pub async fn reload_weights(&self, path: &str, version: Option<u64>) -> Result<String> {
        let msg = ClientMessage::ReloadWeights {
            corr_id: 0,
            path: path.to_string(),
            version,
        };
        let (ok, result) = self.send_msg_and_wait(msg).await?;
        if ok {
            Ok(result)
        } else {
            Err(Error::request("ReloadWeights", result))
        }
    }

    pub async fn ping(&self) -> Result<()> {
        let msg = ClientMessage::Ping { corr_id: 0 };
        let (ok, result) = self.send_msg_and_wait(msg).await?;
        if ok {
            Ok(())
        } else {
            Err(Error::request("Ping", result))
        }
    }

    pub async fn list_process_infos(&self) -> Result<Vec<crate::message::ProcessInfo>> {
        let msg = ClientMessage::ListProcesses { corr_id: 0 };
        let (ok, result) = self.send_msg_and_wait(msg).await?;
        if !ok {
            return Err(Error::request("List processes", result));
        }
        if let Ok(infos) = serde_json::from_str::<Vec<crate::message::ProcessInfo>>(&result) {
            return Ok(infos);
        }
        if let Ok(ids) = serde_json::from_str::<Vec<String>>(&result) {
            return Ok(ids
                .into_iter()
                .map(|id| crate::message::ProcessInfo {
                    id,
                    tenant: String::new(),
                    username: String::new(),
                    program: String::new(),
                    input: String::new(),
                    elapsed_secs: 0,
                })
                .collect());
        }
        let ids: Vec<crate::message::ProcessInfo> = result
            .split(',')
            .map(|s| {
                s.trim()
                    .trim_matches('"')
                    .trim_matches('[')
                    .trim_matches(']')
                    .to_string()
            })
            .filter(|s| !s.is_empty())
            .map(|id| crate::message::ProcessInfo {
                id,
                tenant: String::new(),
                username: String::new(),
                program: String::new(),
                input: String::new(),
                elapsed_secs: 0,
            })
            .collect();
        Ok(ids)
    }

    pub async fn list_processes(&self) -> Result<Vec<String>> {
        Ok(self
            .list_process_infos()
            .await?
            .into_iter()
            .map(|info| info.id)
            .collect())
    }

    pub async fn terminate_process(&self, process_id: &str) -> Result<()> {
        let msg = ClientMessage::TerminateProcess {
            corr_id: 0,
            process_id: process_id.to_string(),
        };
        let (ok, result) = self.send_msg_and_wait(msg).await?;
        if ok {
            Ok(())
        } else {
            Err(Error::request("Terminate process", result))
        }
    }
}

/// Canonical upload filename for an inferlet source/component at `path`:
/// entry scripts (`main.py`, `index.js`, `index.mjs`) inherit their parent
/// directory's name, `_` normalizes to `-`, and `.mjs` normalizes to `.js`.
pub fn program_file(path: &Path) -> Result<String> {
    let raw_ext = path.extension().and_then(|e| e.to_str()).ok_or_else(|| {
        Error::InvalidInput(format!(
            "{} has no extension; a program is a `.wasm`, `.py` or `.js` file",
            path.display()
        ))
    })?;
    let extension = if raw_ext == "mjs" { "js" } else { raw_ext };
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| Error::InvalidInput(format!("{} has no file name", path.display())))?;
    let name = if matches!(stem, "main" | "index") && extension != "wasm" {
        std::fs::canonicalize(path)
            .ok()
            .and_then(|p| p.parent()?.file_name()?.to_str().map(str::to_string))
            .filter(|dir| !dir.is_empty())
            .unwrap_or_else(|| stem.to_string())
    } else {
        stem.to_string()
    };
    Ok(format!("{}.{extension}", name.replace('_', "-")))
}

impl ClientInner {
    fn send(&self, msg: &ClientMessage) -> Result<()> {
        let bin = encode::to_vec_named(msg).map_err(Error::Encode)?;
        self.ws_writer_tx.send(bin).map_err(|_| Error::Disconnected)
    }
}

async fn handle_server_message(msg: ServerMessage, inner: &Arc<ClientInner>) {
    match msg {
        ServerMessage::ServeHead {
            corr_id,
            status,
            headers,
        } => serve_part(inner, corr_id, Served::Head { status, headers }),
        ServerMessage::ServeChunk { corr_id, data, .. } => {
            serve_part(inner, corr_id, Served::Chunk(Bytes::from(data)));
        }
        ServerMessage::ServeEnd { corr_id } => serve_part(inner, corr_id, Served::End),
        ServerMessage::ServeAbort { corr_id, reason } => {
            serve_part(inner, corr_id, Served::Abort(reason));
        }
        ServerMessage::Response {
            corr_id,
            ok,
            result,
        } => {
            if let Some((_, sender)) = inner.pending_requests.remove(&corr_id) {
                sender.send((ok, result)).ok();
            } else if !ok {
                serve_part(inner, corr_id, Served::Refused(result));
            }
        }
        ServerMessage::ProcessEvent {
            process_id,
            event,
            value,
        } => {
            let process_event = match event.as_str() {
                "stdout" => ProcessEvent::Stdout(value),
                "stderr" => ProcessEvent::Stderr(value),
                "message" => ProcessEvent::Message(value),
                "return" => ProcessEvent::Return(value),
                "error" => ProcessEvent::Error(value),
                _ => {
                    eprintln!("Unknown event type: {}", event);
                    return;
                }
            };
            route_process_event(inner, process_id, process_event).await;
        }
        ServerMessage::File {
            process_id,
            file_hash,
            chunk_index,
            total_chunks,
            chunk_data,
            name,
        } => {
            if !inner.pending_downloads.contains_key(&file_hash) {
                let state = DownloadState {
                    process_id: process_id.clone(),
                    // grown as chunks land: `total_chunks` is the server's
                    // word, not a size to reserve up front
                    buffer: Vec::new(),
                    name: name.clone(),
                };
                inner
                    .pending_downloads
                    .insert(file_hash.clone(), Mutex::new(state));
            }

            let is_last = chunk_index.checked_add(1) == Some(total_chunks);
            if let Some(state_mutex) = inner.pending_downloads.get(&file_hash) {
                let mut state = state_mutex.lock().await;
                state.buffer.extend_from_slice(&chunk_data);
                drop(state);
            }

            if is_last && let Some((_, state_mutex)) = inner.pending_downloads.remove(&file_hash) {
                let final_state = state_mutex.into_inner();
                if hash_blob(&final_state.buffer) == file_hash {
                    route_process_event(
                        inner,
                        final_state.process_id,
                        ProcessEvent::File(ReceivedFile {
                            name: final_state.name,
                            data: final_state.buffer,
                        }),
                    )
                    .await;
                }
            }
        }
    }
}

/// `part` of the answer to the served request `corr_id`, where one waits.
fn serve_part(inner: &ClientInner, corr_id: CorrId, part: Served) {
    let ends = part.ends();
    if let Some(sender) = inner.pending_serves.get(&corr_id) {
        sender.send(part).ok();
    }
    if ends {
        inner.pending_serves.remove(&corr_id);
    }
}

async fn handle_server_termination(inner: &Arc<ClientInner>) {
    inner.pending_requests.clear();
    inner.pending_serves.clear();
    inner
        .process_events
        .lock()
        .expect("process event routes mutex poisoned")
        .clear();
    inner.pending_downloads.clear();
}

fn is_terminal_process_event(event: &ProcessEvent) -> bool {
    matches!(event, ProcessEvent::Return(_) | ProcessEvent::Error(_))
}

fn purge_expired_process_events(routes: &mut HashMap<String, ProcessEventRoute>) {
    let now = Instant::now();
    routes.retain(|process_id, route| {
        let keep = match route {
            ProcessEventRoute::Buffered(buffered) => {
                now.duration_since(buffered.updated_at) <= BUFFERED_PROCESS_TTL
            }
            ProcessEventRoute::Attached(_) => true,
        };
        if !keep {
            eprintln!("Discarding expired events for unattached process {process_id}");
        }
        keep
    });
}

fn attach_process_events(inner: &ClientInner, process_id: &str) -> mpsc::Receiver<ProcessEvent> {
    let mut routes = inner
        .process_events
        .lock()
        .expect("process event routes mutex poisoned");
    purge_expired_process_events(&mut routes);
    let buffered = match routes.remove(process_id) {
        Some(ProcessEventRoute::Buffered(buffered)) => buffered.events,
        Some(ProcessEventRoute::Attached(_)) | None => VecDeque::new(),
    };
    let terminal = buffered.iter().any(is_terminal_process_event);
    let (tx, rx) = mpsc::channel(buffered.len().max(64));
    for event in buffered {
        tx.try_send(event)
            .expect("new process event channel has capacity for buffered events");
    }
    if !terminal {
        routes.insert(process_id.to_string(), ProcessEventRoute::Attached(tx));
    }
    rx
}

async fn route_process_event(inner: &ClientInner, process_id: String, event: ProcessEvent) {
    let terminal = is_terminal_process_event(&event);
    let mut event = Some(event);
    let sender = {
        let mut routes = inner
            .process_events
            .lock()
            .expect("process event routes mutex poisoned");
        purge_expired_process_events(&mut routes);
        match routes.get_mut(&process_id) {
            Some(ProcessEventRoute::Attached(sender)) => {
                let sender = sender.clone();
                if terminal {
                    routes.remove(&process_id);
                }
                Some(sender)
            }
            Some(ProcessEventRoute::Buffered(buffered)) => {
                if buffered.terminal {
                    eprintln!("Discarding event received after terminal event for {process_id}");
                } else if buffered.events.len() >= MAX_BUFFERED_EVENTS_PER_PROCESS {
                    buffered.events.clear();
                    buffered.events.push_back(ProcessEvent::Error(
                        "process event buffer overflowed before attachment".to_string(),
                    ));
                    buffered.terminal = true;
                } else {
                    buffered
                        .events
                        .push_back(event.take().expect("process event present"));
                    buffered.terminal = terminal;
                }
                buffered.updated_at = Instant::now();
                None
            }
            None => {
                let buffered_count = routes
                    .values()
                    .filter(|route| matches!(route, ProcessEventRoute::Buffered(_)))
                    .count();
                if buffered_count >= MAX_BUFFERED_PROCESSES
                    && let Some(oldest) = routes
                        .iter()
                        .filter_map(|(id, route)| match route {
                            ProcessEventRoute::Buffered(buffered) => {
                                Some((id.clone(), buffered.updated_at))
                            }
                            ProcessEventRoute::Attached(_) => None,
                        })
                        .min_by_key(|(_, updated_at)| *updated_at)
                        .map(|(id, _)| id)
                {
                    routes.remove(&oldest);
                    eprintln!("Discarding oldest unattached process events for {oldest}");
                }
                routes.insert(
                    process_id,
                    ProcessEventRoute::Buffered(BufferedProcessEvents {
                        events: VecDeque::from([event.take().expect("process event present")]),
                        updated_at: Instant::now(),
                        terminal,
                    }),
                );
                None
            }
        }
    };
    if let Some(sender) = sender {
        sender
            .send(event.expect("attached process event present"))
            .await
            .ok();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_inner() -> Arc<ClientInner> {
        let (ws_writer_tx, _) = unbounded_channel();
        Arc::new(ClientInner {
            ws_writer_tx,
            corr_id_pool: IdPool::new(CorrId::MAX),
            pending_requests: DashMap::new(),
            process_events: StdMutex::new(HashMap::new()),
            pending_downloads: DashMap::new(),
            pending_serves: DashMap::new(),
        })
    }

    #[tokio::test]
    async fn buffers_terminal_event_until_process_receiver_attaches() {
        let inner = test_inner();
        route_process_event(
            &inner,
            "fast-process".to_string(),
            ProcessEvent::Return("done".to_string()),
        )
        .await;

        let mut rx = attach_process_events(&inner, "fast-process");
        assert!(matches!(
            rx.recv().await,
            Some(ProcessEvent::Return(value)) if value == "done"
        ));
        assert!(rx.recv().await.is_none());
    }

    #[tokio::test]
    async fn preserves_events_buffered_before_process_receiver_attaches() {
        let inner = test_inner();
        route_process_event(
            &inner,
            "process".to_string(),
            ProcessEvent::Stdout("first".to_string()),
        )
        .await;
        let mut rx = attach_process_events(&inner, "process");
        route_process_event(
            &inner,
            "process".to_string(),
            ProcessEvent::Return("second".to_string()),
        )
        .await;

        assert!(matches!(
            rx.recv().await,
            Some(ProcessEvent::Stdout(value)) if value == "first"
        ));
        assert!(matches!(
            rx.recv().await,
            Some(ProcessEvent::Return(value)) if value == "second"
        ));
        assert!(rx.recv().await.is_none());
    }
}
