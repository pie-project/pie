//! macOS Thunderbolt 5 RDMA (`CommTransportKind::TbRdma`) over UC libibverbs.
//!
//! Grounded in 3× M5 Max hardware measurements (`TB5_RDMA_FACTS.md`):
//! - UC QP only (`IBV_QPT_UC`), `max_sge = 1`, `active_mtu = 4096`, LID-only.
//! - Per-device limits: `max_qp = 3`, `max_cq = 6`, `max_pd = 6`, `page_size_cap = 16 KiB`.
//! - Posted receives must stay `<= 2 MiB / QP`; we post zero-SGE recvs (`0 B`)
//!   and transfer every payload + credit ACK via `IBV_WR_RDMA_WRITE_WITH_IMM`
//!   into 16 KiB-aligned double-buffered registered staging MRs.
//! - Out-of-band authenticated TCP control stream exchanges `TbRdmaPeerEntry`
//!   during bootstrap and handles UC packet-loss recovery/abort + peer-death
//!   liveness detection into Pie's fatal-fault path.
//!
//! This module is 100% safe Rust; macOS FFI lives exclusively in
//! `#[cfg(target_os = "macos")] mod macos_verbs`.

#[cfg(target_os = "macos")]
mod macos_verbs;

use std::collections::{BTreeMap, VecDeque};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::p2p::{LinkTransport, MULTI_TRUNK_THRESHOLD, partition_weighted_ranges};
use crate::{CommError, CommResult, TbRdmaPeerEntry};

/// Hardware limits measured on macOS TB5 RDMA (`rdma_en1`/`en6`/`en2`).
pub const MAX_QP_PER_DEVICE: usize = 3;
pub const MAX_CQ_PER_DEVICE: usize = 6;
pub const MAX_PD_PER_DEVICE: usize = 6;
pub const MAX_SGE: usize = 1;
pub const PAGE_ALIGN_BYTES: usize = 16 * 1024;
pub const MAX_POSTED_RECV_BYTES_PER_QP: usize = 2 * 1024 * 1024;
pub const DEFAULT_STAGING_SLOTS: u8 = 2;
pub const DEFAULT_SLOT_BYTES: usize = 4 * 1024 * 1024;
pub const MIN_SLOT_BYTES: usize = 64 * 1024;
pub const RX_DEPTH: u32 = 64;
pub const CQ_DEPTH: u32 = 256;
pub const MAX_SEND_WR: u32 = 64;
pub const DEFAULT_PORT_NUM: u32 = 1;

const SLOT_MAGIC: u32 = 0x5049_5244; // "PIRD"
const SLOT_HEADER_BYTES: usize = 32;
const MAX_TB_RDMA_FRAME_BYTES: usize = 256 * 1024 * 1024;
const DEFAULT_SOFT_LOSS_TIMEOUT: Duration = Duration::from_millis(50);
const CTRL_IO_TIMEOUT: Duration = Duration::from_millis(200);

/// Optional external 16 KiB-aligned shared staging buffer (e.g. `engine-metal`'s
/// shared `[MTLBuffer contents]`) registered directly with `ibv_reg_mr` for zero-copy.
#[derive(Debug, Clone, Copy)]
pub struct ExternalStaging {
    pub send_ptr: usize,
    pub send_len: usize,
    pub recv_ptr: usize,
    pub recv_len: usize,
}

impl ExternalStaging {
    /// Validates 16 KiB `page_size_cap` alignment and non-zero capacity.
    pub fn validate(&self) -> CommResult<()> {
        if self.send_ptr == 0 || self.recv_ptr == 0 {
            return Err(CommError::InvalidConfig(
                "tb_rdma external staging pointers must be non-null".into(),
            ));
        }
        if !self.send_ptr.is_multiple_of(PAGE_ALIGN_BYTES)
            || !self.recv_ptr.is_multiple_of(PAGE_ALIGN_BYTES)
            || !self.send_len.is_multiple_of(PAGE_ALIGN_BYTES)
            || !self.recv_len.is_multiple_of(PAGE_ALIGN_BYTES)
        {
            return Err(CommError::InvalidConfig(format!(
                "tb_rdma external staging pointers and lengths must be {PAGE_ALIGN_BYTES}-byte aligned"
            )));
        }
        if self.send_len < MIN_SLOT_BYTES || self.recv_len < MIN_SLOT_BYTES {
            return Err(CommError::InvalidConfig(format!(
                "tb_rdma external staging size must be >= {MIN_SLOT_BYTES} bytes"
            )));
        }
        Ok(())
    }
}

/// Tuning knobs for a [`TbRdmaChannel`] (exposed for tests and hardware probing).
///
/// No waiter ever gives up on a wall-clock timeout: `soft_loss_timeout` is a
/// sender-only retransmit trigger for an already-posted UC chunk whose
/// `CREDIT_ACK` has not returned, never a liveness timeout. Peer death is
/// detected exclusively via CQ error completions, TCP control EOF/reset
/// (`SO_KEEPALIVE`), or explicit `Abort`.
#[derive(Debug, Clone)]
pub struct TbRdmaOptions {
    /// Target size per double-buffered landing slot (16 KiB-aligned; probed down if MR caps it).
    pub slot_bytes: usize,
    /// Number of ping-pong landing slots (`1..=2`).
    pub num_slots: u8,
    /// Sender-only delay before retransmitting an unacknowledged UC chunk via TCP control.
    pub soft_loss_timeout: Duration,
    /// If `true`, UC packet loss aborts the channel immediately instead of TCP fallback retransmit.
    pub abort_on_loss: bool,
    /// Optional zero-copy external shared staging buffer (e.g., Metal `MTLBuffer`).
    pub external_staging: Option<ExternalStaging>,
}

impl Default for TbRdmaOptions {
    fn default() -> Self {
        Self {
            slot_bytes: DEFAULT_SLOT_BYTES,
            num_slots: DEFAULT_STAGING_SLOTS,
            soft_loss_timeout: DEFAULT_SOFT_LOSS_TIMEOUT,
            abort_on_loss: false,
            external_staging: None,
        }
    }
}

/// Local RDMA endpoint parameters returned by `VerbsDriver::open_endpoint`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalEndpointInfo {
    pub rdma_device: String,
    pub lid: u16,
    pub qpn: u32,
    pub psn: u32,
    pub recv_rkey: u32,
    pub recv_addr: u64,
    pub recv_len: u64,
    pub send_len: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WcOpcode {
    RdmaWrite,
    RecvRdmaWithImm,
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WcEntry {
    pub wr_id: u64,
    pub status: i32,
    pub opcode: WcOpcode,
    pub byte_len: u32,
    pub imm_data: u32,
}

/// Internal verbs abstraction allowing macOS `librdma.dylib` and Linux `MockUcVerbs`
/// to share the exact same UC protocol, budget enforcement, and fault-handling code.
pub trait VerbsDriver: Send + Sync {
    #[allow(clippy::too_many_arguments)]
    fn open_endpoint(
        &self,
        rdma_device: &str,
        port_num: u32,
        cq_depth: u32,
        max_send_wr: u32,
        max_recv_wr: u32,
        send_bytes: usize,
        recv_bytes: usize,
        external: Option<ExternalStaging>,
        local_psn: u32,
    ) -> CommResult<Box<dyn VerbsEndpoint>>;
}

pub trait VerbsEndpoint: Send + Sync {
    fn info(&self) -> &LocalEndpointInfo;
    fn connect_uc(
        &self,
        remote_lid: u16,
        remote_qpn: u32,
        remote_psn: u32,
        port_num: u32,
    ) -> CommResult<()>;
    fn post_recv_zero_sge(&self, wr_id: u64) -> CommResult<()>;
    fn post_write_with_imm(
        &self,
        wr_id: u64,
        local_offset: usize,
        len: usize,
        remote_addr: u64,
        remote_rkey: u32,
        imm_data: u32,
    ) -> CommResult<()>;
    fn poll_cq(&self, out: &mut Vec<WcEntry>) -> CommResult<usize>;
    fn write_send_buf(&self, offset: usize, src: &[u8]) -> CommResult<()>;
    fn read_recv_buf(&self, offset: usize, dst: &mut [u8]) -> CommResult<()>;
}

/// Returns whether real macOS TB5 RDMA (`/usr/lib/librdma.dylib`) is available on this host.
#[must_use]
pub fn is_available() -> bool {
    #[cfg(target_os = "macos")]
    {
        macos_verbs::MacosVerbsDriver::is_available()
    }
    #[cfg(not(target_os = "macos"))]
    {
        false
    }
}

#[cfg(not(target_os = "macos"))]
struct UnsupportedDriver;

#[cfg(not(target_os = "macos"))]
impl VerbsDriver for UnsupportedDriver {
    fn open_endpoint(
        &self,
        rdma_device: &str,
        _port_num: u32,
        _cq_depth: u32,
        _max_send_wr: u32,
        _max_recv_wr: u32,
        _send_bytes: usize,
        _recv_bytes: usize,
        _external: Option<ExternalStaging>,
        _local_psn: u32,
    ) -> CommResult<Box<dyn VerbsEndpoint>> {
        Err(CommError::Unsupported(format!(
            "CommTransportKind::TbRdma (device `{rdma_device}`) is only supported on macOS with \
             Thunderbolt 5 RDMA (/usr/lib/librdma.dylib)"
        )))
    }
}

/// Returns the platform's default [`VerbsDriver`] (`MacosVerbsDriver` on macOS,
/// explicit `Unsupported` error driver elsewhere).
#[must_use]
pub fn platform_driver() -> Arc<dyn VerbsDriver> {
    #[cfg(target_os = "macos")]
    {
        Arc::new(macos_verbs::MacosVerbsDriver)
    }
    #[cfg(not(target_os = "macos"))]
    {
        Arc::new(UnsupportedDriver)
    }
}

/// Per-device QP/CQ/PD budget tracker enforcing macOS TB5 limits
/// (`max_qp = 3`, `max_cq = 6`, `max_pd = 6` per `rdma_enX` device).
#[derive(Default)]
pub struct DeviceBudgetRegistry {
    counts: Mutex<BTreeMap<String, (usize, usize, usize)>>,
}

impl DeviceBudgetRegistry {
    pub fn global() -> &'static Arc<Self> {
        static GLOBAL: OnceLock<Arc<DeviceBudgetRegistry>> = OnceLock::new();
        GLOBAL.get_or_init(|| Arc::new(Self::default()))
    }

    pub fn acquire(
        self: &Arc<Self>,
        device: &str,
        qps: usize,
        cqs: usize,
        pds: usize,
    ) -> CommResult<DeviceLease> {
        let mut map = self.counts.lock().unwrap();
        let entry = map.entry(device.to_string()).or_insert((0, 0, 0));
        if entry.0 + qps > MAX_QP_PER_DEVICE {
            return Err(CommError::Transport(format!(
                "tb_rdma device `{device}` exceeds max_qp={MAX_QP_PER_DEVICE} \
                 (in_use={}, requested={qps})",
                entry.0
            )));
        }
        if entry.1 + cqs > MAX_CQ_PER_DEVICE {
            return Err(CommError::Transport(format!(
                "tb_rdma device `{device}` exceeds max_cq={MAX_CQ_PER_DEVICE} \
                 (in_use={}, requested={cqs})",
                entry.1
            )));
        }
        if entry.2 + pds > MAX_PD_PER_DEVICE {
            return Err(CommError::Transport(format!(
                "tb_rdma device `{device}` exceeds max_pd={MAX_PD_PER_DEVICE} \
                 (in_use={}, requested={pds})",
                entry.2
            )));
        }
        entry.0 += qps;
        entry.1 += cqs;
        entry.2 += pds;
        Ok(DeviceLease {
            registry: Arc::clone(self),
            device: device.to_string(),
            qps,
            cqs,
            pds,
        })
    }

    #[must_use]
    pub fn qp_in_use(&self, device: &str) -> usize {
        self.counts.lock().unwrap().get(device).map_or(0, |e| e.0)
    }
}

/// RAII lease releasing QP/CQ/PD budget on drop.
pub struct DeviceLease {
    registry: Arc<DeviceBudgetRegistry>,
    device: String,
    qps: usize,
    cqs: usize,
    pds: usize,
}

impl Drop for DeviceLease {
    fn drop(&mut self) {
        if let Ok(mut map) = self.registry.counts.lock()
            && let Some(e) = map.get_mut(&self.device)
        {
            e.0 = e.0.saturating_sub(self.qps);
            e.1 = e.1.saturating_sub(self.cqs);
            e.2 = e.2.saturating_sub(self.pds);
        }
    }
}

/// Validates that a posted-receive configuration stays strictly within macOS TB5's
/// `<= 2 MiB / QP` RTR limit (`rx_depth * recv_msg_bytes <= 2 MiB`).
pub fn validate_posted_recv_budget(rx_depth: u32, recv_msg_bytes: usize) -> CommResult<()> {
    let total = (rx_depth as usize).saturating_mul(recv_msg_bytes);
    if total > MAX_POSTED_RECV_BYTES_PER_QP {
        return Err(CommError::InvalidConfig(format!(
            "tb_rdma posted recv footprint {total} bytes (rx_depth={rx_depth} * {recv_msg_bytes} B) \
             exceeds macOS TB5 limit of {MAX_POSTED_RECV_BYTES_PER_QP} bytes/QP; use zero-SGE recvs \
             with RDMA_WRITE_WITH_IMM"
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Wire codecs: 32-bit imm_data, 32-byte landing header, IEEE CRC32, TCP ctrl
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ImmKind {
    DataChunk = 0,
    CreditAck = 1,
    Abort = 2,
}

const IMM_SEQ_MASK: u32 = 0x0FFF_FFFF;

fn encode_imm(kind: ImmKind, slot: u8, seq: u64) -> u32 {
    let k = (kind as u32) << 30;
    let s = (u32::from(slot) & 0x3) << 28;
    let q = (seq as u32) & IMM_SEQ_MASK;
    k | s | q
}

fn decode_imm(imm: u32) -> (ImmKind, u8, u32) {
    let kind = match imm >> 30 {
        0 => ImmKind::DataChunk,
        1 => ImmKind::CreditAck,
        _ => ImmKind::Abort,
    };
    let slot = ((imm >> 28) & 0x3) as u8;
    let seq_low = imm & IMM_SEQ_MASK;
    (kind, slot, seq_low)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SlotHeader {
    tag: u32,
    seq: u64,
    total_len: u32,
    chunk_len: u32,
    crc32: u32,
    flags: u32,
}

impl SlotHeader {
    fn encode(&self) -> [u8; SLOT_HEADER_BYTES] {
        let mut out = [0u8; SLOT_HEADER_BYTES];
        out[0..4].copy_from_slice(&SLOT_MAGIC.to_le_bytes());
        out[4..8].copy_from_slice(&self.tag.to_le_bytes());
        out[8..16].copy_from_slice(&self.seq.to_le_bytes());
        out[16..20].copy_from_slice(&self.total_len.to_le_bytes());
        out[20..24].copy_from_slice(&self.chunk_len.to_le_bytes());
        out[24..28].copy_from_slice(&self.crc32.to_le_bytes());
        out[28..32].copy_from_slice(&self.flags.to_le_bytes());
        out
    }

    fn decode(raw: &[u8; SLOT_HEADER_BYTES]) -> CommResult<Self> {
        let magic = u32::from_le_bytes(raw[0..4].try_into().unwrap());
        if magic != SLOT_MAGIC {
            return Err(CommError::Transport(format!(
                "tb_rdma corrupt landing header magic {magic:#x} (expected {SLOT_MAGIC:#x})"
            )));
        }
        Ok(Self {
            tag: u32::from_le_bytes(raw[4..8].try_into().unwrap()),
            seq: u64::from_le_bytes(raw[8..16].try_into().unwrap()),
            total_len: u32::from_le_bytes(raw[16..20].try_into().unwrap()),
            chunk_len: u32::from_le_bytes(raw[20..24].try_into().unwrap()),
            crc32: u32::from_le_bytes(raw[24..28].try_into().unwrap()),
            flags: u32::from_le_bytes(raw[28..32].try_into().unwrap()),
        })
    }
}

const CRC32_TABLE: [u32; 256] = {
    let mut t = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            k += 1;
        }
        t[i] = c;
        i += 1;
    }
    t
};

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    for &b in data {
        c = CRC32_TABLE[((c ^ u32::from(b)) & 0xFF) as usize] ^ (c >> 8);
    }
    !c
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TbRdmaBootstrap {
    peer: TbRdmaPeerEntry,
    slot_bytes: u32,
    num_slots: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
enum CtrlFrame {
    LossNack {
        seq: u64,
    },
    FallbackChunk {
        tag: u32,
        seq: u64,
        total_len: u32,
        data: Vec<u8>,
    },
    CreditAck {
        slot: u8,
        seq: u64,
    },
    Abort {
        reason: String,
    },
}

fn write_ctrl_frame(stream: &mut TcpStream, frame: &CtrlFrame) -> CommResult<()> {
    let bytes = rmp_serde::to_vec(frame)
        .map_err(|e| CommError::Transport(format!("encode tb_rdma ctrl frame: {e}")))?;
    let len = u32::try_from(bytes.len())
        .map_err(|_| CommError::Transport("tb_rdma ctrl frame exceeds u32".into()))?;
    stream
        .write_all(&len.to_le_bytes())
        .and_then(|()| stream.write_all(&bytes))
        .map_err(|e| CommError::Disconnected(format!("tb_rdma ctrl write: {e}")))
}

fn read_ctrl_frame(stream: &mut TcpStream) -> std::io::Result<CtrlFrame> {
    let mut len_buf = [0u8; 4];
    stream.read_exact(&mut len_buf)?;
    let len = u32::from_le_bytes(len_buf) as usize;
    if len > MAX_TB_RDMA_FRAME_BYTES + 4096 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("tb_rdma ctrl frame too large: {len}"),
        ));
    }
    let mut payload = vec![0u8; len];
    stream.read_exact(&mut payload)?;
    rmp_serde::from_slice(&payload)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))
}

fn write_bootstrap(stream: &mut TcpStream, msg: &TbRdmaBootstrap) -> CommResult<()> {
    let bytes = rmp_serde::to_vec(msg)
        .map_err(|e| CommError::Transport(format!("encode tb_rdma bootstrap: {e}")))?;
    let len = bytes.len() as u32;
    stream
        .write_all(&len.to_le_bytes())
        .and_then(|()| stream.write_all(&bytes))
        .map_err(|e| CommError::Transport(format!("write tb_rdma bootstrap: {e}")))
}

fn read_bootstrap(stream: &mut TcpStream) -> CommResult<TbRdmaBootstrap> {
    let mut len_buf = [0u8; 4];
    stream
        .read_exact(&mut len_buf)
        .map_err(|e| CommError::Transport(format!("read tb_rdma bootstrap len: {e}")))?;
    let len = u32::from_le_bytes(len_buf) as usize;
    if len > 64 * 1024 {
        return Err(CommError::Transport(format!(
            "tb_rdma bootstrap message too large: {len}"
        )));
    }
    let mut buf = vec![0u8; len];
    stream
        .read_exact(&mut buf)
        .map_err(|e| CommError::Transport(format!("read tb_rdma bootstrap body: {e}")))?;
    rmp_serde::from_slice(&buf)
        .map_err(|e| CommError::Transport(format!("decode tb_rdma bootstrap: {e}")))
}

// ---------------------------------------------------------------------------
// Full-duplex CQ mailbox + TbRdmaChannel
// ---------------------------------------------------------------------------

#[derive(Default)]
struct CqState {
    send_done: VecDeque<u64>,
    rx_data: VecDeque<(u8, u32)>,
    rx_acks: VecDeque<(u8, u32)>,
    rx_fallback: BTreeMap<u64, (u32, u32, Vec<u8>)>,
    nack_requests: VecDeque<u64>,
    fatal: Option<String>,
}

#[derive(Clone)]
struct InFlightChunk {
    seq: u64,
    tag: u32,
    total_len: u32,
    data: Vec<u8>,
}

struct SendState {
    next_seq: u64,
    next_wr_id: u64,
    /// Cached payload chunks currently unacknowledged per slot (for TCP fallback on UC loss).
    in_flight: Vec<Option<InFlightChunk>>,
}

struct RecvState {
    next_seq: u64,
}

/// One full-duplex Thunderbolt 5 UC RDMA link (1 PD / 1 CQ / 1 UC QP + 1 TCP control channel).
pub struct TbRdmaChannel {
    peer_rank: u32,
    endpoint: Box<dyn VerbsEndpoint>,
    remote: TbRdmaPeerEntry,
    slot_bytes: usize,
    num_slots: u8,
    weight: u16,
    opts: TbRdmaOptions,
    cq: Mutex<CqState>,
    cq_cv: Condvar,
    send: Mutex<SendState>,
    recv: Mutex<RecvState>,
    ctrl_writer: Mutex<TcpStream>,
    next_recv_wr_id: AtomicU64,
    shutdown: AtomicBool,
    ctrl_thread: Mutex<Option<JoinHandle<()>>>,
    _lease: DeviceLease,
}

static PSN_COUNTER: AtomicU32 = AtomicU32::new(0x10_2345);

fn probe_open_endpoint(
    driver: &dyn VerbsDriver,
    rdma_device: &str,
    opts: &TbRdmaOptions,
) -> CommResult<(Box<dyn VerbsEndpoint>, usize, u8)> {
    let num_slots = opts.num_slots.clamp(1, 2);
    if let Some(ext) = opts.external_staging {
        ext.validate()?;
        let usable = ext.send_len.min(ext.recv_len);
        let slot_bytes = (usable / usize::from(num_slots)) & !(PAGE_ALIGN_BYTES - 1);
        if slot_bytes < MIN_SLOT_BYTES {
            return Err(CommError::InvalidConfig(
                "tb_rdma external staging too small for requested slot count".into(),
            ));
        }
        let psn = PSN_COUNTER.fetch_add(137, Ordering::Relaxed) & 0x00FF_FFFF;
        let ep = driver.open_endpoint(
            rdma_device,
            DEFAULT_PORT_NUM,
            CQ_DEPTH,
            MAX_SEND_WR,
            RX_DEPTH,
            ext.send_len,
            ext.recv_len,
            Some(ext),
            psn,
        )?;
        return Ok((ep, slot_bytes, num_slots));
    }

    // Dynamically probe staging slot sizes (requested -> 2 MiB -> 1 MiB -> 256 KiB -> 64 KiB)
    // aligned to 16 KiB `page_size_cap`.
    let aligned_req = opts
        .slot_bytes
        .max(MIN_SLOT_BYTES)
        .div_ceil(PAGE_ALIGN_BYTES)
        * PAGE_ALIGN_BYTES;
    let mut candidates = vec![aligned_req];
    for fallback in [2 * 1024 * 1024, 1024 * 1024, 256 * 1024, MIN_SLOT_BYTES] {
        if fallback < aligned_req {
            candidates.push(fallback);
        }
    }
    let mut last_err = None;
    for slot_bytes in candidates {
        let total = slot_bytes * usize::from(num_slots);
        let psn = PSN_COUNTER.fetch_add(137, Ordering::Relaxed) & 0x00FF_FFFF;
        match driver.open_endpoint(
            rdma_device,
            DEFAULT_PORT_NUM,
            CQ_DEPTH,
            MAX_SEND_WR,
            RX_DEPTH,
            total,
            total,
            None,
            psn,
        ) {
            Ok(ep) => return Ok((ep, slot_bytes, num_slots)),
            Err(e) => last_err = Some(e),
        }
    }
    Err(last_err.unwrap_or_else(|| CommError::Transport("tb_rdma staging MR probe failed".into())))
}

impl TbRdmaChannel {
    /// Bootstraps a UC RDMA link over an already-authenticated P2P TCP stream.
    #[allow(clippy::too_many_arguments)]
    pub fn connect_over_tcp(
        driver: &Arc<dyn VerbsDriver>,
        budget: &Arc<DeviceBudgetRegistry>,
        peer_rank: u32,
        rdma_device: &str,
        weight: u16,
        ctrl_stream: TcpStream,
        opts: TbRdmaOptions,
    ) -> CommResult<Arc<Self>> {
        // Zero-SGE posted recvs carry 0 B footprint, always <= 2 MiB/QP.
        validate_posted_recv_budget(RX_DEPTH, 0)?;

        let lease = budget.acquire(rdma_device, 1, 1, 1)?;
        let (endpoint, local_slot_bytes, local_slots) =
            probe_open_endpoint(driver.as_ref(), rdma_device, &opts)?;
        let info = endpoint.info().clone();

        let local_boot = TbRdmaBootstrap {
            peer: TbRdmaPeerEntry {
                peer_rank,
                local_rdma_dev: info.rdma_device.clone(),
                remote_lid: info.lid,
                remote_qpn: info.qpn,
                remote_psn: info.psn,
                remote_rkey: info.recv_rkey,
                remote_landing_addr: info.recv_addr,
                remote_landing_len: info.recv_len,
            },
            slot_bytes: local_slot_bytes as u32,
            num_slots: local_slots,
        };

        let _ = ctrl_stream.set_nodelay(true);
        #[cfg(unix)]
        crate::fd_ipc::enable_tcp_keepalive(&ctrl_stream);
        let _ = ctrl_stream.set_read_timeout(Some(Duration::from_secs(10)));
        let _ = ctrl_stream.set_write_timeout(Some(Duration::from_secs(10)));
        let mut boot_writer = ctrl_stream
            .try_clone()
            .map_err(|e| CommError::Transport(format!("clone tb_rdma ctrl stream: {e}")))?;
        let mut boot_reader = ctrl_stream;

        let remote_boot = std::thread::scope(|scope| -> CommResult<TbRdmaBootstrap> {
            let w = scope.spawn(move || write_bootstrap(&mut boot_writer, &local_boot));
            let r = read_bootstrap(&mut boot_reader)?;
            w.join()
                .map_err(|_| CommError::Transport("tb_rdma bootstrap writer panicked".into()))??;
            Ok(r)
        })?;

        let slot_bytes =
            (local_slot_bytes.min(remote_boot.slot_bytes as usize)) & !(PAGE_ALIGN_BYTES - 1);
        let num_slots = local_slots.min(remote_boot.num_slots).max(1);
        if slot_bytes < MIN_SLOT_BYTES {
            return Err(CommError::InvalidConfig(format!(
                "negotiated tb_rdma slot_bytes={slot_bytes} < {MIN_SLOT_BYTES}"
            )));
        }

        // Transition INIT -> RTR -> RTS (UC QP, MTU 4096, LID-only).
        endpoint.connect_uc(
            remote_boot.peer.remote_lid,
            remote_boot.peer.remote_qpn,
            remote_boot.peer.remote_psn,
            DEFAULT_PORT_NUM,
        )?;

        // Pre-post zero-SGE recv WRs before signalling READY to peer.
        for wr_id in 1..=u64::from(RX_DEPTH) {
            endpoint.post_recv_zero_sge(wr_id)?;
        }

        // Exchange 1-byte READY barrier over TCP so neither side writes before peer is in RTS + RX posted.
        let mut barrier_w = boot_reader
            .try_clone()
            .map_err(|e| CommError::Transport(format!("clone tb_rdma barrier stream: {e}")))?;
        std::thread::scope(|scope| -> CommResult<()> {
            let w = scope.spawn(move || {
                barrier_w
                    .write_all(&[0xA5])
                    .map_err(|e| CommError::Transport(format!("tb_rdma ready write: {e}")))
            });
            let mut ack = [0u8; 1];
            boot_reader
                .read_exact(&mut ack)
                .map_err(|e| CommError::Transport(format!("tb_rdma ready read: {e}")))?;
            w.join()
                .map_err(|_| CommError::Transport("tb_rdma barrier writer panicked".into()))??;
            if ack[0] != 0xA5 {
                return Err(CommError::Transport("tb_rdma invalid ready barrier".into()));
            }
            Ok(())
        })?;

        let ctrl_writer = boot_reader
            .try_clone()
            .map_err(|e| CommError::Transport(format!("clone tb_rdma ctrl writer: {e}")))?;
        let _ = boot_reader.set_read_timeout(Some(CTRL_IO_TIMEOUT));
        let _ = ctrl_writer.set_write_timeout(Some(Duration::from_secs(5)));

        let chan = Arc::new(Self {
            peer_rank,
            endpoint,
            remote: remote_boot.peer,
            slot_bytes,
            num_slots,
            weight: weight.max(1),
            opts,
            cq: Mutex::new(CqState::default()),
            cq_cv: Condvar::new(),
            send: Mutex::new(SendState {
                next_seq: 1,
                next_wr_id: 1,
                in_flight: vec![None; usize::from(num_slots)],
            }),
            recv: Mutex::new(RecvState { next_seq: 1 }),
            ctrl_writer: Mutex::new(ctrl_writer),
            next_recv_wr_id: AtomicU64::new(u64::from(RX_DEPTH) + 1),
            shutdown: AtomicBool::new(false),
            ctrl_thread: Mutex::new(None),
            _lease: lease,
        });

        // Spawn background TCP control watcher for UC LossNack, TCP fallback chunks, and peer-death EOF.
        let chan_weak = Arc::downgrade(&chan);
        let handle = std::thread::Builder::new()
            .name(format!("pie-tb-rdma-ctrl-p{peer_rank}"))
            .spawn(move || {
                let mut reader = boot_reader;
                loop {
                    let Some(c) = chan_weak.upgrade() else {
                        break;
                    };
                    if c.shutdown.load(Ordering::Relaxed) {
                        break;
                    }
                    match read_ctrl_frame(&mut reader) {
                        Ok(frame) => c.handle_ctrl_frame(frame),
                        Err(e)
                            if matches!(
                                e.kind(),
                                std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                            ) => {}
                        Err(e) => {
                            if !c.shutdown.load(Ordering::Relaxed) {
                                c.mark_fatal(format!(
                                    "tb_rdma peer {} TCP control disconnected: {e}",
                                    c.peer_rank
                                ));
                            }
                            break;
                        }
                    }
                }
            })
            .map_err(|e| CommError::Transport(format!("spawn tb_rdma ctrl thread: {e}")))?;
        *chan.ctrl_thread.lock().unwrap() = Some(handle);
        Ok(chan)
    }

    #[must_use]
    pub fn local_info(&self) -> &LocalEndpointInfo {
        self.endpoint.info()
    }

    #[must_use]
    pub fn remote_entry(&self) -> &TbRdmaPeerEntry {
        &self.remote
    }

    #[must_use]
    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    fn max_chunk_payload(&self) -> usize {
        self.slot_bytes.saturating_sub(SLOT_HEADER_BYTES)
    }

    fn mark_fatal(&self, reason: String) {
        let mut st = self.cq.lock().unwrap();
        if st.fatal.is_none() {
            st.fatal = Some(reason);
        }
        self.cq_cv.notify_all();
    }

    fn handle_ctrl_frame(&self, frame: CtrlFrame) {
        match frame {
            CtrlFrame::LossNack { seq } => {
                let mut st = self.cq.lock().unwrap();
                st.nack_requests.push_back(seq);
                self.cq_cv.notify_all();
            }
            CtrlFrame::FallbackChunk {
                tag,
                seq,
                total_len,
                data,
            } => {
                let mut st = self.cq.lock().unwrap();
                st.rx_fallback.insert(seq, (tag, total_len, data));
                self.cq_cv.notify_all();
            }
            CtrlFrame::CreditAck { slot, seq } => {
                let mut st = self.cq.lock().unwrap();
                st.rx_acks.push_back((slot, (seq as u32) & IMM_SEQ_MASK));
                self.cq_cv.notify_all();
            }
            CtrlFrame::Abort { reason } => {
                self.mark_fatal(format!(
                    "tb_rdma peer {} aborted link: {reason}",
                    self.peer_rank
                ));
            }
        }
    }

    fn send_ctrl(&self, frame: &CtrlFrame) -> CommResult<()> {
        let mut w = self.ctrl_writer.lock().unwrap();
        write_ctrl_frame(&mut w, frame)
    }

    /// Drains ready CQ entries into the shared mailbox and reposts zero-SGE recvs.
    fn poll_cq_into_mailbox(&self, st: &mut CqState) -> CommResult<usize> {
        let mut batch = Vec::with_capacity(16);
        let n = self.endpoint.poll_cq(&mut batch)?;
        for wc in batch {
            if wc.status != 0 {
                let msg = format!(
                    "tb_rdma peer {} CQ completion error status={} opcode={:?} wr_id={}",
                    self.peer_rank, wc.status, wc.opcode, wc.wr_id
                );
                if st.fatal.is_none() {
                    st.fatal = Some(msg);
                }
                self.cq_cv.notify_all();
                continue;
            }
            match wc.opcode {
                WcOpcode::RdmaWrite => {
                    st.send_done.push_back(wc.wr_id);
                    self.cq_cv.notify_all();
                }
                WcOpcode::RecvRdmaWithImm => {
                    let wr_id = self.next_recv_wr_id.fetch_add(1, Ordering::Relaxed);
                    let _ = self.endpoint.post_recv_zero_sge(wr_id);
                    let (kind, slot, seq_low) = decode_imm(wc.imm_data);
                    match kind {
                        ImmKind::DataChunk => st.rx_data.push_back((slot, seq_low)),
                        ImmKind::CreditAck => st.rx_acks.push_back((slot, seq_low)),
                        ImmKind::Abort => {
                            if st.fatal.is_none() {
                                st.fatal = Some(format!(
                                    "tb_rdma peer {} signalled immediate ABORT",
                                    self.peer_rank
                                ));
                            }
                        }
                    }
                    self.cq_cv.notify_all();
                }
                WcOpcode::Other => {}
            }
        }
        Ok(n)
    }

    fn check_fatal(st: &CqState) -> CommResult<()> {
        if let Some(reason) = &st.fatal {
            return Err(CommError::Disconnected(reason.clone()));
        }
        Ok(())
    }

    /// Waits for local SQ completion of `wr_id` without a wall-clock timeout:
    /// only a CQ error, TCP control EOF/reset, or explicit Abort terminates the wait.
    fn wait_for_send_wr(&self, wr_id: u64) -> CommResult<()> {
        loop {
            let mut st = self.cq.lock().unwrap();
            let _ = self.poll_cq_into_mailbox(&mut st)?;
            Self::check_fatal(&st)?;
            if let Some(pos) = st.send_done.iter().position(|&id| id == wr_id) {
                st.send_done.remove(pos);
                return Ok(());
            }
            let (guard, _) = self
                .cq_cv
                .wait_timeout(st, Duration::from_micros(50))
                .unwrap();
            drop(guard);
        }
    }

    fn retransmit_slot_via_tcp(
        &self,
        send_state: &SendState,
        st: &mut CqState,
        seq: u64,
    ) -> CommResult<()> {
        let slot_idx = (seq as usize) % usize::from(self.num_slots);
        if self.opts.abort_on_loss {
            let reason = format!("UC packet loss on seq={seq} (abort_on_loss=true)");
            let _ = self.send_ctrl(&CtrlFrame::Abort {
                reason: reason.clone(),
            });
            st.fatal = Some(reason.clone());
            self.cq_cv.notify_all();
            return Err(CommError::Transport(reason));
        }
        if let Some(chunk) = &send_state.in_flight[slot_idx]
            && chunk.seq == seq
        {
            let frame = CtrlFrame::FallbackChunk {
                tag: chunk.tag,
                seq,
                total_len: chunk.total_len,
                data: chunk.data.clone(),
            };
            self.send_ctrl(&frame)?;
        }
        Ok(())
    }

    fn service_nacks(&self, send_state: &SendState, st: &mut CqState) -> CommResult<()> {
        while let Some(seq) = st.nack_requests.pop_front() {
            self.retransmit_slot_via_tcp(send_state, st, seq)?;
        }
        Ok(())
    }

    /// Waits for `CREDIT_ACK(expected_slot, expected_seq)` without ever giving up
    /// on a wall-clock timer (a slow live peer, e.g. 32B prefill, is never killed).
    ///
    /// `soft_loss_timeout` is strictly a **sender-side retransmit trigger**: if
    /// the posted UC chunk's ACK has not returned after `soft_loss_timeout`, the
    /// sender retransmits the chunk once over the reliable TCP control channel
    /// (receiver deduplicates by `seq`) and continues waiting until ACK or fatal fault.
    fn wait_for_credit_ack(
        &self,
        send_state: &mut SendState,
        expected_slot: u8,
        expected_seq: u64,
    ) -> CommResult<()> {
        let retransmit_at = Instant::now() + self.opts.soft_loss_timeout;
        let expected_low = (expected_seq as u32) & IMM_SEQ_MASK;
        let mut retransmitted = false;
        loop {
            let mut st = self.cq.lock().unwrap();
            let _ = self.poll_cq_into_mailbox(&mut st)?;
            Self::check_fatal(&st)?;
            self.service_nacks(send_state, &mut st)?;
            if let Some(pos) = st
                .rx_acks
                .iter()
                .position(|&(slot, seq_low)| slot == expected_slot && seq_low == expected_low)
            {
                st.rx_acks.remove(pos);
                send_state.in_flight[usize::from(expected_slot)] = None;
                return Ok(());
            }
            if !retransmitted && Instant::now() >= retransmit_at {
                retransmitted = true;
                self.retransmit_slot_via_tcp(send_state, &mut st, expected_seq)?;
            }
            let (guard, _) = self
                .cq_cv
                .wait_timeout(st, Duration::from_micros(50))
                .unwrap();
            drop(guard);
        }
    }

    /// Sends an arbitrary byte payload (`0..=MAX_TB_RDMA_FRAME_BYTES`) in slot-sized
    /// `IBV_WR_RDMA_WRITE_WITH_IMM` chunks with ping-pong double-buffered credits.
    pub fn send_payload(&self, tag: u32, data: &[u8]) -> CommResult<()> {
        let total_len = u32::try_from(data.len())
            .map_err(|_| CommError::Transport("tb_rdma payload exceeds u32".into()))?;
        let max_chunk = self.max_chunk_payload();
        let mut send_state = self.send.lock().unwrap();

        let mut offset = 0usize;
        let mut sent_any = false;
        while offset < data.len() || !sent_any {
            sent_any = true;
            let end = (offset + max_chunk).min(data.len());
            let chunk = &data[offset..end];
            let seq = send_state.next_seq;
            send_state.next_seq += 1;
            let slot = (seq % u64::from(self.num_slots)) as u8;

            // If this slot still holds a prior unacknowledged chunk (double-buffering full),
            // wait for its credit ACK before reusing the remote landing slot.
            if let Some(prev_seq) = send_state.in_flight[usize::from(slot)]
                .as_ref()
                .map(|c| c.seq)
            {
                self.wait_for_credit_ack(&mut send_state, slot, prev_seq)?;
            }

            let hdr = SlotHeader {
                tag,
                seq,
                total_len,
                chunk_len: chunk.len() as u32,
                crc32: crc32_ieee(chunk),
                flags: 0,
            };
            let slot_offset = usize::from(slot) * self.slot_bytes;
            let wire_len = SLOT_HEADER_BYTES + chunk.len();
            self.endpoint.write_send_buf(slot_offset, &hdr.encode())?;
            if !chunk.is_empty() {
                self.endpoint
                    .write_send_buf(slot_offset + SLOT_HEADER_BYTES, chunk)?;
            }

            // Cache chunk for TCP fallback retransmission if UC drops a packet.
            send_state.in_flight[usize::from(slot)] = Some(InFlightChunk {
                seq,
                tag,
                total_len,
                data: chunk.to_vec(),
            });

            let wr_id = send_state.next_wr_id;
            send_state.next_wr_id += 1;
            let remote_addr = self.remote.remote_landing_addr + slot_offset as u64;
            let imm = encode_imm(ImmKind::DataChunk, slot, seq);
            self.endpoint.post_write_with_imm(
                wr_id,
                slot_offset,
                wire_len,
                remote_addr,
                self.remote.remote_rkey,
                imm,
            )?;
            self.wait_for_send_wr(wr_id)?;

            offset = end;
        }

        // Wait for all remaining in-flight slots of this message in ascending `seq`
        // order so head-of-line UC packet loss (e.g. seq=1 in slot 1 while seq=2
        // sits in slot 0) is always retransmitted and acknowledged first.
        let mut pending: Vec<(u64, u8)> = send_state
            .in_flight
            .iter()
            .enumerate()
            .filter_map(|(idx, slot)| slot.as_ref().map(|c| (c.seq, idx as u8)))
            .collect();
        pending.sort_unstable_by_key(|&(seq, _)| seq);
        for (pending_seq, slot_idx) in pending {
            self.wait_for_credit_ack(&mut send_state, slot_idx, pending_seq)?;
        }
        Ok(())
    }

    fn send_credit_ack(&self, slot: u8, seq: u64, send_via_tcp: bool) -> CommResult<()> {
        if send_via_tcp {
            return self.send_ctrl(&CtrlFrame::CreditAck { slot, seq });
        }
        let remote_addr =
            self.remote.remote_landing_addr + (usize::from(slot) * self.slot_bytes) as u64;
        let imm = encode_imm(ImmKind::CreditAck, slot, seq);
        // Zero-byte RDMA_WRITE_WITH_IMM (~7.5 µs RTT) carries credit ACK without touching send buf.
        let wr_id = (1u64 << 62) | (seq & 0x3FFF_FFFF_FFFF_FFFF);
        self.endpoint.post_write_with_imm(
            wr_id,
            0,
            0,
            remote_addr,
            self.remote.remote_rkey,
            imm,
        )?;
        self.wait_for_send_wr(wr_id)
    }

    /// Waits for chunk `expected_seq` with **ZERO wall-clock timer**: upstream
    /// may legitimately take tens of seconds (e.g. 32B prefill) before sending.
    ///
    /// Deduplicates stale `seq < expected_seq` completions/fallbacks cleanly
    /// (silently re-ACKing them so sender-side retransmits are 100% idempotent)
    /// and emits `LossNack` ONLY upon actively observing a CRC/header-corrupt slot.
    fn recv_one_chunk(&self, expected_tag: u32, expected_seq: u64) -> CommResult<(usize, Vec<u8>)> {
        let expected_slot = (expected_seq % u64::from(self.num_slots)) as u8;
        let expected_low = (expected_seq as u32) & IMM_SEQ_MASK;
        let mut nack_sent = false;

        loop {
            let mut st = self.cq.lock().unwrap();
            let _ = self.poll_cq_into_mailbox(&mut st)?;
            Self::check_fatal(&st)?;

            // Discard & re-ACK any stale duplicate fallback chunks with `seq < expected_seq`.
            let stale_fallbacks: Vec<u64> = st
                .rx_fallback
                .keys()
                .copied()
                .filter(|&s| s < expected_seq)
                .collect();
            for stale_seq in stale_fallbacks {
                st.rx_fallback.remove(&stale_seq);
                let stale_slot = (stale_seq % u64::from(self.num_slots)) as u8;
                let _ = self.send_ctrl(&CtrlFrame::CreditAck {
                    slot: stale_slot,
                    seq: stale_seq,
                });
            }

            // Discard any stale duplicate RDMA `rx_data` notifications from an already-consumed seq.
            let mut stale_rdma = Vec::new();
            st.rx_data.retain(|&(slot, seq_low)| {
                let diff = expected_low.wrapping_sub(seq_low) & IMM_SEQ_MASK;
                let is_stale = diff > 0 && diff < (IMM_SEQ_MASK / 2);
                if is_stale {
                    stale_rdma.push((slot, expected_seq.saturating_sub(u64::from(diff))));
                    false
                } else {
                    true
                }
            });
            if !stale_rdma.is_empty() {
                drop(st);
                for (slot, seq) in stale_rdma {
                    let _ = self.send_credit_ack(slot, seq, true);
                }
                continue;
            }

            // 1. Check out-of-band TCP fallback delivery (from sender retransmit or CRC NACK).
            if let Some((tag, total_len, data)) = st.rx_fallback.remove(&expected_seq) {
                // Also drop any matching RDMA completion already queued for this same seq.
                st.rx_data
                    .retain(|&(slot, seq_low)| !(slot == expected_slot && seq_low == expected_low));
                drop(st);
                if tag != expected_tag {
                    return Err(CommError::Transport(format!(
                        "tb_rdma fallback tag mismatch: expected {expected_tag:#x}, got {tag:#x}"
                    )));
                }
                self.send_credit_ack(expected_slot, expected_seq, true)?;
                return Ok((total_len as usize, data));
            }

            // 2. Check fast-path UC RDMA_WRITE_WITH_IMM landing completion.
            if let Some(pos) = st
                .rx_data
                .iter()
                .position(|&(slot, seq_low)| slot == expected_slot && seq_low == expected_low)
            {
                st.rx_data.remove(pos);
                drop(st);
                let slot_offset = usize::from(expected_slot) * self.slot_bytes;
                let mut hdr_raw = [0u8; SLOT_HEADER_BYTES];
                self.endpoint.read_recv_buf(slot_offset, &mut hdr_raw)?;
                let mut parsed = None;
                if let Ok(h) = SlotHeader::decode(&hdr_raw)
                    && h.seq == expected_seq
                    && h.tag == expected_tag
                    && (h.chunk_len as usize) <= self.max_chunk_payload()
                {
                    let mut data = vec![0u8; h.chunk_len as usize];
                    if !data.is_empty() {
                        self.endpoint
                            .read_recv_buf(slot_offset + SLOT_HEADER_BYTES, &mut data)?;
                    }
                    if crc32_ieee(&data) == h.crc32 {
                        parsed = Some((h.total_len as usize, data));
                    }
                }
                if let Some((total_len, data)) = parsed {
                    self.send_credit_ack(expected_slot, expected_seq, false)?;
                    return Ok((total_len, data));
                }
                if self.opts.abort_on_loss {
                    let reason = format!(
                        "tb_rdma CRC/header corruption on seq={expected_seq} (abort_on_loss=true)"
                    );
                    let _ = self.send_ctrl(&CtrlFrame::Abort {
                        reason: reason.clone(),
                    });
                    self.mark_fatal(reason.clone());
                    return Err(CommError::Transport(reason));
                }
                if !nack_sent {
                    nack_sent = true;
                    self.send_ctrl(&CtrlFrame::LossNack { seq: expected_seq })?;
                }
                continue;
            }

            let (guard, _) = self
                .cq_cv
                .wait_timeout(st, Duration::from_micros(50))
                .unwrap();
            drop(guard);
        }
    }

    /// Receives a framed message (`0..=MAX_TB_RDMA_FRAME_BYTES`) across 1..N chunks.
    pub fn recv_payload(&self, expected_tag: u32) -> CommResult<Vec<u8>> {
        let mut recv_state = self.recv.lock().unwrap();
        let first_seq = recv_state.next_seq;
        recv_state.next_seq += 1;
        let (total_len, first) = self.recv_one_chunk(expected_tag, first_seq)?;
        if total_len > MAX_TB_RDMA_FRAME_BYTES {
            return Err(CommError::Transport(format!(
                "tb_rdma total_len {total_len} exceeds limit"
            )));
        }
        if first.len() == total_len {
            return Ok(first);
        }
        if first.len() > total_len {
            return Err(CommError::SizeMismatch {
                expected: total_len as u64,
                actual: first.len() as u64,
            });
        }
        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(&first);
        while out.len() < total_len {
            let seq = recv_state.next_seq;
            recv_state.next_seq += 1;
            let (chunk_total, chunk) = self.recv_one_chunk(expected_tag, seq)?;
            if chunk_total != total_len || out.len() + chunk.len() > total_len {
                return Err(CommError::SizeMismatch {
                    expected: total_len as u64,
                    actual: (out.len() + chunk.len()) as u64,
                });
            }
            out.extend_from_slice(&chunk);
        }
        Ok(out)
    }

    pub fn recv_payload_into(&self, expected_tag: u32, dst: &mut [u8]) -> CommResult<()> {
        let got = self.recv_payload(expected_tag)?;
        if got.len() != dst.len() {
            return Err(CommError::SizeMismatch {
                expected: dst.len() as u64,
                actual: got.len() as u64,
            });
        }
        dst.copy_from_slice(&got);
        Ok(())
    }
}

impl Drop for TbRdmaChannel {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        self.cq_cv.notify_all();
        if let Ok(mut guard) = self.ctrl_thread.lock()
            && let Some(handle) = guard.take()
        {
            let _ = handle.join();
        }
    }
}

/// Multi-trunk TB5 RDMA [`LinkTransport`] striping payloads `>= 64 KiB` across
/// 1..N per-peer [`TbRdmaChannel`]s proportionally to link weights (~142 Gb/s on 2 links).
pub struct TbRdmaTrunkLink {
    trunks: Vec<Arc<TbRdmaChannel>>,
}

impl TbRdmaTrunkLink {
    pub fn new(trunks: Vec<Arc<TbRdmaChannel>>) -> CommResult<Self> {
        if trunks.is_empty() {
            return Err(CommError::InvalidConfig(
                "TbRdmaTrunkLink requires at least one trunk".into(),
            ));
        }
        Ok(Self { trunks })
    }

    fn weights(&self) -> Vec<u16> {
        self.trunks.iter().map(|t| t.weight).collect()
    }
}

impl LinkTransport for TbRdmaTrunkLink {
    fn trunk_count(&self) -> usize {
        self.trunks.len()
    }

    fn send_fixed(&self, tag: u32, buf: &[u8]) -> CommResult<()> {
        if self.trunks.len() <= 1 || buf.len() < MULTI_TRUNK_THRESHOLD {
            return self.trunks[0].send_payload(tag, buf);
        }
        let weights = self.weights();
        let ranges = partition_weighted_ranges(buf.len(), &weights);
        std::thread::scope(|scope| {
            let handles: Vec<_> = self
                .trunks
                .iter()
                .zip(ranges)
                .map(|(trunk, (lo, hi))| {
                    let slice = &buf[lo..hi];
                    scope.spawn(move || trunk.send_payload(tag, slice))
                })
                .collect();
            for h in handles {
                h.join().map_err(|_| {
                    CommError::Transport("tb_rdma multi-trunk send thread panicked".into())
                })??;
            }
            Ok(())
        })
    }

    fn recv_fixed(&self, tag: u32, buf: &mut [u8]) -> CommResult<()> {
        if self.trunks.len() <= 1 || buf.len() < MULTI_TRUNK_THRESHOLD {
            return self.trunks[0].recv_payload_into(tag, buf);
        }
        let weights = self.weights();
        let ranges = partition_weighted_ranges(buf.len(), &weights);
        let mut rem: &mut [u8] = buf;
        let mut slices: Vec<&mut [u8]> = Vec::with_capacity(ranges.len());
        for (lo, hi) in ranges {
            let (head, tail) = rem.split_at_mut(hi - lo);
            slices.push(head);
            rem = tail;
        }
        std::thread::scope(|scope| {
            let handles: Vec<_> = self
                .trunks
                .iter()
                .zip(slices)
                .map(|(trunk, dst)| scope.spawn(move || trunk.recv_payload_into(tag, dst)))
                .collect();
            for h in handles {
                h.join().map_err(|_| {
                    CommError::Transport("tb_rdma multi-trunk recv thread panicked".into())
                })??;
            }
            Ok(())
        })
    }

    fn exchange_fixed(&self, tag: u32, send: &[u8], recv: &mut [u8]) -> CommResult<()> {
        std::thread::scope(|scope| {
            let s_handle = scope.spawn(|| self.send_fixed(tag, send));
            let r_res = self.recv_fixed(tag, recv);
            let s_res = s_handle
                .join()
                .map_err(|_| CommError::Transport("tb_rdma exchange send panicked".into()))?;
            s_res?;
            r_res
        })
    }

    fn send_framed(&self, tag: u32, buf: &[u8]) -> CommResult<()> {
        if self.trunks.len() <= 1 || buf.len() < MULTI_TRUNK_THRESHOLD {
            // Prefix 8-byte total_len on trunk 0 so receiver knows whether striping is active.
            let mut framed = Vec::with_capacity(8 + buf.len());
            framed.extend_from_slice(&(buf.len() as u64).to_le_bytes());
            framed.extend_from_slice(buf);
            return self.trunks[0].send_payload(tag, &framed);
        }
        let weights = self.weights();
        let ranges = partition_weighted_ranges(buf.len(), &weights);
        let mut first = Vec::with_capacity(8 + (ranges[0].1 - ranges[0].0));
        first.extend_from_slice(&(buf.len() as u64).to_le_bytes());
        first.extend_from_slice(&buf[ranges[0].0..ranges[0].1]);
        std::thread::scope(|scope| {
            let h0 = scope.spawn(|| self.trunks[0].send_payload(tag, &first));
            let tail_hs: Vec<_> = self.trunks[1..]
                .iter()
                .zip(&ranges[1..])
                .map(|(trunk, &(lo, hi))| {
                    let slice = &buf[lo..hi];
                    scope.spawn(move || trunk.send_payload(tag, slice))
                })
                .collect();
            h0.join().map_err(|_| {
                CommError::Transport("tb_rdma framed trunk 0 send panicked".into())
            })??;
            for h in tail_hs {
                h.join().map_err(|_| {
                    CommError::Transport("tb_rdma framed tail send panicked".into())
                })??;
            }
            Ok(())
        })
    }

    fn recv_framed(&self, tag: u32) -> CommResult<Vec<u8>> {
        let first_raw = self.trunks[0].recv_payload(tag)?;
        if first_raw.len() < 8 {
            return Err(CommError::Transport(
                "tb_rdma framed header shorter than 8 bytes".into(),
            ));
        }
        let total_len = u64::from_le_bytes(first_raw[0..8].try_into().unwrap()) as usize;
        if total_len > MAX_TB_RDMA_FRAME_BYTES {
            return Err(CommError::Transport(format!(
                "tb_rdma framed total_len {total_len} exceeds limit"
            )));
        }
        let first = &first_raw[8..];
        if first.len() == total_len {
            return Ok(first.to_vec());
        }
        let weights = self.weights();
        let ranges = partition_weighted_ranges(total_len, &weights);
        if ranges.len() != self.trunks.len() || ranges[0].1 != first.len() {
            return Err(CommError::Transport(format!(
                "tb_rdma framed multi-trunk layout mismatch: first={}, expected={}",
                first.len(),
                ranges.first().map_or(0, |r| r.1)
            )));
        }
        let mut out = vec![0u8; total_len];
        out[..first.len()].copy_from_slice(first);
        let mut rem: &mut [u8] = &mut out[first.len()..];
        let mut tail_slices: Vec<&mut [u8]> = Vec::with_capacity(ranges.len() - 1);
        for &(lo, hi) in &ranges[1..] {
            let (head, tail) = rem.split_at_mut(hi - lo);
            tail_slices.push(head);
            rem = tail;
        }
        std::thread::scope(|scope| {
            let hs: Vec<_> = self.trunks[1..]
                .iter()
                .zip(tail_slices)
                .map(|(trunk, dst)| scope.spawn(move || trunk.recv_payload_into(tag, dst)))
                .collect();
            for h in hs {
                h.join().map_err(|_| {
                    CommError::Transport("tb_rdma framed tail recv panicked".into())
                })??;
            }
            Ok(())
        })?;
        Ok(out)
    }
}

/// Upgrades a peer's authenticated P2P TCP trunk streams into a [`TbRdmaTrunkLink`].
pub fn connect_trunks_over_tcp(
    driver: &Arc<dyn VerbsDriver>,
    budget: &Arc<DeviceBudgetRegistry>,
    peer_rank: u32,
    streams: Vec<(TcpStream, String, u16)>,
    opts: &TbRdmaOptions,
) -> CommResult<Arc<TbRdmaTrunkLink>> {
    let channels: Vec<Arc<TbRdmaChannel>> = std::thread::scope(|scope| -> CommResult<Vec<_>> {
        let hs: Vec<_> = streams
            .into_iter()
            .map(|(stream, dev, weight)| {
                let drv = Arc::clone(driver);
                let bdg = Arc::clone(budget);
                let o = opts.clone();
                scope.spawn(move || {
                    TbRdmaChannel::connect_over_tcp(&drv, &bdg, peer_rank, &dev, weight, stream, o)
                })
            })
            .collect();
        let mut out = Vec::with_capacity(hs.len());
        for h in hs {
            out.push(
                h.join()
                    .map_err(|_| CommError::Transport("tb_rdma trunk connect panicked".into()))??,
            );
        }
        Ok(out)
    })?;
    Ok(Arc::new(TbRdmaTrunkLink::new(channels)?))
}

// ---------------------------------------------------------------------------
// In-memory UC RDMA simulator (`mock`) for Linux / CI verification
// ---------------------------------------------------------------------------

/// Safe in-memory UC RDMA simulator enforcing macOS TB5 hardware constraints
/// (`max_qp=3`, 16 KiB MR alignment, `<= 2 MiB` posted recv, `rkey`/`addr`
/// bounds) with deterministic packet-loss, corruption, and CQ-error injection.
pub mod mock {
    use super::*;

    struct MockQp {
        send_buf: Vec<u8>,
        recv_buf: Vec<u8>,
        recv_base_addr: u64,
        recv_rkey: u32,
        posted_recvs: VecDeque<u64>,
        cq: VecDeque<WcEntry>,
        connected_remote_qpn: Option<u32>,
        drop_next_writes: usize,
        corrupt_next_write: bool,
    }

    #[derive(Default)]
    struct FabricInner {
        next_qpn: u32,
        next_addr: u64,
        qps: BTreeMap<u32, Arc<Mutex<MockQp>>>,
    }

    /// Shared in-memory mock RDMA fabric connecting simulated macOS TB5 endpoints.
    #[derive(Default)]
    pub struct MockUcFabric {
        inner: Mutex<FabricInner>,
    }

    impl MockUcFabric {
        #[must_use]
        pub fn new() -> Arc<Self> {
            Arc::new(Self {
                inner: Mutex::new(FabricInner {
                    next_qpn: 100,
                    next_addr: 0x1000_0000,
                    qps: BTreeMap::new(),
                }),
            })
        }

        /// Drops the next `count` outgoing `RDMA_WRITE_WITH_IMM` packets from `src_qpn`
        /// (simulating silent UC packet loss; local SQ completion still succeeds!).
        pub fn drop_next_writes(&self, src_qpn: u32, count: usize) {
            if let Some(qp) = self.inner.lock().unwrap().qps.get(&src_qpn).cloned() {
                qp.lock().unwrap().drop_next_writes += count;
            }
        }

        /// Flips a payload byte on the next outgoing `RDMA_WRITE_WITH_IMM` from `src_qpn`.
        pub fn corrupt_next_write(&self, src_qpn: u32) {
            if let Some(qp) = self.inner.lock().unwrap().qps.get(&src_qpn).cloned() {
                qp.lock().unwrap().corrupt_next_write = true;
            }
        }

        /// Injects a fatal non-zero `ibv_wc_status` into `qpn`'s CQ (simulating peer death).
        pub fn inject_cq_error(&self, qpn: u32, status: i32) {
            if let Some(qp) = self.inner.lock().unwrap().qps.get(&qpn).cloned() {
                qp.lock().unwrap().cq.push_back(WcEntry {
                    wr_id: 0xDEAD,
                    status,
                    opcode: WcOpcode::RdmaWrite,
                    byte_len: 0,
                    imm_data: 0,
                });
            }
        }
    }

    pub struct MockUcVerbsDriver {
        fabric: Arc<MockUcFabric>,
    }

    impl MockUcVerbsDriver {
        #[must_use]
        pub fn new(fabric: Arc<MockUcFabric>) -> Arc<Self> {
            Arc::new(Self { fabric })
        }
    }

    struct MockUcEndpoint {
        fabric: Arc<MockUcFabric>,
        qp: Arc<Mutex<MockQp>>,
        info: LocalEndpointInfo,
    }

    impl Drop for MockUcEndpoint {
        fn drop(&mut self) {
            self.fabric.inner.lock().unwrap().qps.remove(&self.info.qpn);
        }
    }

    impl VerbsDriver for MockUcVerbsDriver {
        fn open_endpoint(
            &self,
            rdma_device: &str,
            _port_num: u32,
            _cq_depth: u32,
            _max_send_wr: u32,
            _max_recv_wr: u32,
            send_bytes: usize,
            recv_bytes: usize,
            _external: Option<ExternalStaging>,
            local_psn: u32,
        ) -> CommResult<Box<dyn VerbsEndpoint>> {
            if !send_bytes.is_multiple_of(PAGE_ALIGN_BYTES)
                || !recv_bytes.is_multiple_of(PAGE_ALIGN_BYTES)
            {
                return Err(CommError::InvalidConfig(format!(
                    "mock tb_rdma MR sizes must be {PAGE_ALIGN_BYTES}-byte aligned"
                )));
            }
            let mut inner = self.fabric.inner.lock().unwrap();
            let qpn = inner.next_qpn;
            inner.next_qpn += 1;
            let recv_base_addr = inner.next_addr;
            inner.next_addr += (recv_bytes as u64).next_multiple_of(PAGE_ALIGN_BYTES as u64);
            let recv_rkey = 0xBEEF_0000 ^ qpn;
            let qp = Arc::new(Mutex::new(MockQp {
                send_buf: vec![0u8; send_bytes],
                recv_buf: vec![0u8; recv_bytes],
                recv_base_addr,
                recv_rkey,
                posted_recvs: VecDeque::new(),
                cq: VecDeque::new(),
                connected_remote_qpn: None,
                drop_next_writes: 0,
                corrupt_next_write: false,
            }));
            inner.qps.insert(qpn, Arc::clone(&qp));
            let info = LocalEndpointInfo {
                rdma_device: rdma_device.to_string(),
                lid: (qpn & 0xFFFF) as u16,
                qpn,
                psn: local_psn & 0x00FF_FFFF,
                recv_rkey,
                recv_addr: recv_base_addr,
                recv_len: recv_bytes as u64,
                send_len: send_bytes as u64,
            };
            Ok(Box::new(MockUcEndpoint {
                fabric: Arc::clone(&self.fabric),
                qp,
                info,
            }))
        }
    }

    impl VerbsEndpoint for MockUcEndpoint {
        fn info(&self) -> &LocalEndpointInfo {
            &self.info
        }

        fn connect_uc(
            &self,
            _remote_lid: u16,
            remote_qpn: u32,
            _remote_psn: u32,
            _port_num: u32,
        ) -> CommResult<()> {
            self.qp.lock().unwrap().connected_remote_qpn = Some(remote_qpn);
            Ok(())
        }

        fn post_recv_zero_sge(&self, wr_id: u64) -> CommResult<()> {
            self.qp.lock().unwrap().posted_recvs.push_back(wr_id);
            Ok(())
        }

        fn post_write_with_imm(
            &self,
            wr_id: u64,
            local_offset: usize,
            len: usize,
            remote_addr: u64,
            remote_rkey: u32,
            imm_data: u32,
        ) -> CommResult<()> {
            let (remote_qpn, payload, dropped, corrupt) = {
                let mut local = self.qp.lock().unwrap();
                let Some(rqpn) = local.connected_remote_qpn else {
                    return Err(CommError::Transport("mock UC QP not connected".into()));
                };
                if local_offset.saturating_add(len) > local.send_buf.len() {
                    return Err(CommError::Transport(
                        "mock UC send offset out of bounds".into(),
                    ));
                }
                let mut bytes = local.send_buf[local_offset..local_offset + len].to_vec();
                let dropped = if local.drop_next_writes > 0 {
                    local.drop_next_writes -= 1;
                    true
                } else {
                    false
                };
                let corrupt =
                    if !dropped && local.corrupt_next_write && bytes.len() > SLOT_HEADER_BYTES {
                        local.corrupt_next_write = false;
                        bytes[SLOT_HEADER_BYTES] ^= 0xFF;
                        true
                    } else {
                        false
                    };
                // UC local send completion succeeds even if the wire packet is dropped!
                local.cq.push_back(WcEntry {
                    wr_id,
                    status: 0,
                    opcode: WcOpcode::RdmaWrite,
                    byte_len: len as u32,
                    imm_data: 0,
                });
                (rqpn, bytes, dropped, corrupt)
            };
            let _ = corrupt;
            if dropped {
                return Ok(());
            }
            let Some(remote_qp) = self
                .fabric
                .inner
                .lock()
                .unwrap()
                .qps
                .get(&remote_qpn)
                .cloned()
            else {
                return Ok(());
            };
            let mut rem = remote_qp.lock().unwrap();
            if rem.recv_rkey != remote_rkey {
                rem.cq.push_back(WcEntry {
                    wr_id: 0,
                    status: 4, // IBV_WC_REM_ACCESS_ERR
                    opcode: WcOpcode::RecvRdmaWithImm,
                    byte_len: 0,
                    imm_data: 0,
                });
                return Ok(());
            }
            if len > 0 {
                let Some(off) = remote_addr.checked_sub(rem.recv_base_addr) else {
                    return Err(CommError::Transport("mock UC remote_addr underflow".into()));
                };
                let off = off as usize;
                if off + len > rem.recv_buf.len() {
                    return Err(CommError::Transport("mock UC remote_addr overflow".into()));
                }
                rem.recv_buf[off..off + len].copy_from_slice(&payload);
            }
            if let Some(recv_wr_id) = rem.posted_recvs.pop_front() {
                rem.cq.push_back(WcEntry {
                    wr_id: recv_wr_id,
                    status: 0,
                    opcode: WcOpcode::RecvRdmaWithImm,
                    byte_len: len as u32,
                    imm_data,
                });
            }
            Ok(())
        }

        fn poll_cq(&self, out: &mut Vec<WcEntry>) -> CommResult<usize> {
            let mut qp = self.qp.lock().unwrap();
            let mut count = 0usize;
            while count < 16
                && let Some(wc) = qp.cq.pop_front()
            {
                out.push(wc);
                count += 1;
            }
            Ok(count)
        }

        fn write_send_buf(&self, offset: usize, src: &[u8]) -> CommResult<()> {
            let mut qp = self.qp.lock().unwrap();
            if offset + src.len() > qp.send_buf.len() {
                return Err(CommError::Transport("mock write_send_buf OOB".into()));
            }
            qp.send_buf[offset..offset + src.len()].copy_from_slice(src);
            Ok(())
        }

        fn read_recv_buf(&self, offset: usize, dst: &mut [u8]) -> CommResult<()> {
            let qp = self.qp.lock().unwrap();
            if offset + dst.len() > qp.recv_buf.len() {
                return Err(CommError::Transport("mock read_recv_buf OOB".into()));
            }
            dst.copy_from_slice(&qp.recv_buf[offset..offset + dst.len()]);
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use std::net::TcpListener;

    use super::mock::{MockUcFabric, MockUcVerbsDriver};
    use super::*;
    use crate::p2p::P2pMesh;
    use crate::{CollectiveBackend, CommTopology, ReduceOp};
    use poem_ir::CommId;

    fn tcp_pair() -> (TcpStream, TcpStream) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let (a, b) = std::thread::scope(|s| {
            let h = s.spawn(move || TcpStream::connect(addr).unwrap());
            let (srv, _) = listener.accept().unwrap();
            (h.join().unwrap(), srv)
        });
        (a, b)
    }

    fn connect_mock_pair(
        fabric: &Arc<MockUcFabric>,
        budget: &Arc<DeviceBudgetRegistry>,
        dev_a: &str,
        dev_b: &str,
        opts: TbRdmaOptions,
    ) -> (Arc<TbRdmaChannel>, Arc<TbRdmaChannel>) {
        let driver: Arc<dyn VerbsDriver> = MockUcVerbsDriver::new(Arc::clone(fabric));
        let (sa, sb) = tcp_pair();
        std::thread::scope(|s| {
            let drv_a = Arc::clone(&driver);
            let bdg_a = Arc::clone(budget);
            let opts_a = opts.clone();
            let ha = s.spawn(move || {
                TbRdmaChannel::connect_over_tcp(&drv_a, &bdg_a, 1, dev_a, 1, sa, opts_a).unwrap()
            });
            let cb =
                TbRdmaChannel::connect_over_tcp(&driver, budget, 0, dev_b, 1, sb, opts).unwrap();
            (ha.join().unwrap(), cb)
        })
    }

    #[test]
    fn uc_verbs_enforces_max_qp_3_and_16kib_align_and_2mib_recv_cap() {
        // 1. Posted-recv budget enforces <= 2 MiB / QP.
        assert!(validate_posted_recv_budget(RX_DEPTH, 0).is_ok());
        assert!(validate_posted_recv_budget(64, 32 * 1024).is_ok()); // 2 MiB exact
        assert!(validate_posted_recv_budget(64, 64 * 1024).is_err()); // 4 MiB rejected

        // 2. External staging enforces 16 KiB alignment.
        let bad_ext = ExternalStaging {
            send_ptr: 0x1000,
            send_len: 64 * 1024,
            recv_ptr: 0x4000,
            recv_len: 64 * 1024,
        };
        assert!(bad_ext.validate().is_err());
        let good_ext = ExternalStaging {
            send_ptr: 0x4000,
            send_len: 128 * 1024,
            recv_ptr: 0x8000,
            recv_len: 128 * 1024,
        };
        assert!(good_ext.validate().is_ok());

        // 3. DeviceBudgetRegistry enforces max_qp = 3 per device and releases on Drop.
        let reg = Arc::new(DeviceBudgetRegistry::default());
        let l1 = reg.acquire("rdma_en1", 1, 1, 1).unwrap();
        let l2 = reg.acquire("rdma_en1", 1, 1, 1).unwrap();
        let l3 = reg.acquire("rdma_en1", 1, 1, 1).unwrap();
        assert_eq!(reg.qp_in_use("rdma_en1"), 3);
        let err = reg.acquire("rdma_en1", 1, 1, 1).err().unwrap().to_string();
        assert!(err.contains("max_qp=3"), "{err}");
        // Another TB5 port on the same host has its own 3-QP budget.
        let _other = reg.acquire("rdma_en6", 1, 1, 1).unwrap();
        drop(l2);
        assert_eq!(reg.qp_in_use("rdma_en1"), 2);
        let _l4 = reg.acquire("rdma_en1", 1, 1, 1).unwrap();
        drop((l1, l3));
    }

    #[test]
    fn uc_write_with_imm_small_large_and_multi_chunk_roundtrip() {
        let fabric = MockUcFabric::new();
        let budget = Arc::new(DeviceBudgetRegistry::default());
        // Use small 64 KiB slots to force multi-chunk pipelining with double buffering.
        let opts = TbRdmaOptions {
            slot_bytes: 64 * 1024,
            num_slots: 2,
            ..Default::default()
        };
        let (a, b) = connect_mock_pair(&fabric, &budget, "rdma_en1", "rdma_en2", opts);

        for len in [0usize, 17, 4096, 65_536, 300_000] {
            let payload: Vec<u8> = (0..len).map(|i| ((i * 23 + 5) % 251) as u8).collect();
            let got = std::thread::scope(|s| {
                let h = s.spawn(|| a.send_payload(42, &payload).unwrap());
                let rx = b.recv_payload(42).unwrap();
                h.join().unwrap();
                rx
            });
            assert_eq!(got, payload, "mismatch for len={len}");
        }
    }

    #[test]
    fn uc_packet_loss_and_crc_corruption_recover_or_abort_over_tcp_control() {
        let fabric = MockUcFabric::new();
        let budget = Arc::new(DeviceBudgetRegistry::default());
        let opts = TbRdmaOptions {
            slot_bytes: 64 * 1024,
            num_slots: 2,
            soft_loss_timeout: Duration::from_millis(20),
            abort_on_loss: false,
            external_staging: None,
        };
        let (a, b) = connect_mock_pair(&fabric, &budget, "rdma_en1", "rdma_en2", opts);

        // 1. Silent UC packet drop -> sender soft_loss_timeout -> TCP fallback retransmit succeeds!
        fabric.drop_next_writes(a.local_info().qpn, 1);
        let payload: Vec<u8> = (0..100_000).map(|i| ((i * 31) % 251) as u8).collect();
        let got = std::thread::scope(|s| {
            let h = s.spawn(|| a.send_payload(7, &payload).unwrap());
            let rx = b.recv_payload(7).unwrap();
            h.join().unwrap();
            rx
        });
        assert_eq!(got, payload);

        // 2. Payload corruption -> receiver CRC32 mismatch -> LossNack -> TCP fallback succeeds!
        fabric.corrupt_next_write(a.local_info().qpn);
        let got2 = std::thread::scope(|s| {
            let h = s.spawn(|| a.send_payload(8, &payload).unwrap());
            let rx = b.recv_payload(8).unwrap();
            h.join().unwrap();
            rx
        });
        assert_eq!(got2, payload);

        // 3. abort_on_loss = true -> cleanly aborts both ends on UC loss without hanging!
        let abort_opts = TbRdmaOptions {
            slot_bytes: 64 * 1024,
            num_slots: 2,
            soft_loss_timeout: Duration::from_millis(20),
            abort_on_loss: true,
            external_staging: None,
        };
        let (c, d) = connect_mock_pair(&fabric, &budget, "rdma_en6", "rdma_en6_b", abort_opts);
        fabric.drop_next_writes(c.local_info().qpn, 1);
        let (s_res, r_res) = std::thread::scope(|s| {
            let h = s.spawn(|| c.send_payload(9, b"drop-me"));
            let r = d.recv_payload(9);
            (h.join().unwrap(), r)
        });
        assert!(s_res.is_err(), "sender must abort cleanly on UC loss");
        assert!(r_res.is_err(), "receiver must abort cleanly on UC loss");
    }

    #[test]
    fn uc_peer_death_cq_error_and_tcp_eof_map_to_fatal_disconnected() {
        let fabric = MockUcFabric::new();
        let budget = Arc::new(DeviceBudgetRegistry::default());
        let opts = TbRdmaOptions {
            slot_bytes: 64 * 1024,
            soft_loss_timeout: Duration::from_millis(20),
            ..Default::default()
        };
        // 1. Non-zero CQ error completion immediately wakes waiter with Disconnected.
        let (a, b) = connect_mock_pair(&fabric, &budget, "rdma_en1", "rdma_en2", opts.clone());
        fabric.inject_cq_error(b.local_info().qpn, 12); // IBV_WC_RETRY_EXC_ERR
        let err = b.recv_payload(55).unwrap_err();
        assert!(
            matches!(err, CommError::Disconnected(_)),
            "expected Disconnected on CQ error, got {err:?}"
        );
        drop(a);

        // 2. Peer drop closing TCP control socket immediately wakes waiter with Disconnected.
        let (c, d) = connect_mock_pair(&fabric, &budget, "rdma_en6", "rdma_en6_b", opts);
        let err2 = std::thread::scope(|s| {
            let r = s.spawn(|| d.recv_payload(56));
            std::thread::sleep(Duration::from_millis(25));
            drop(c);
            r.join().unwrap().unwrap_err()
        });
        assert!(
            matches!(err2, CommError::Disconnected(_)),
            "expected Disconnected on peer TCP EOF, got {err2:?}"
        );
    }

    #[test]
    fn slow_peer_long_delay_completes_without_timeout_or_duplication() {
        // Models a live slow peer (e.g. 32B prefill taking many multiples of
        // `soft_loss_timeout`): neither waiter ever times out, and sender
        // retransmits deduplicate cleanly by `seq`.
        let fabric = MockUcFabric::new();
        let budget = Arc::new(DeviceBudgetRegistry::default());
        let opts = TbRdmaOptions {
            slot_bytes: 64 * 1024,
            num_slots: 2,
            soft_loss_timeout: Duration::from_millis(15),
            abort_on_loss: false,
            external_staging: None,
        };
        let (a, b) = connect_mock_pair(&fabric, &budget, "slow_a", "slow_b", opts);
        let p1: Vec<u8> = (0..150_000).map(|i| ((i * 11 + 3) % 251) as u8).collect();
        let p2: Vec<u8> = (0..150_000).map(|i| ((i * 37 + 9) % 251) as u8).collect();

        // A. Slow sender (>10x soft_loss_timeout delay before sending): receiver waits
        //    silently with zero timer errors or spurious NACKs.
        let got1 = std::thread::scope(|s| {
            let r = s.spawn(|| b.recv_payload(101).unwrap());
            std::thread::sleep(Duration::from_millis(180));
            a.send_payload(101, &p1).unwrap();
            r.join().unwrap()
        });
        assert_eq!(got1, p1);

        // B. Slow receiver (>10x soft_loss_timeout delay before calling recv_payload):
        //    sender triggers soft_loss_timeout TCP fallback retransmit, receiver
        //    deduplicates by `seq`, and a subsequent transfer succeeds cleanly too.
        let got2 = std::thread::scope(|s| {
            let sh = s.spawn(|| a.send_payload(102, &p2).unwrap());
            std::thread::sleep(Duration::from_millis(180));
            let rx = b.recv_payload(102).unwrap();
            sh.join().unwrap();
            rx
        });
        assert_eq!(got2, p2);

        // Follow-up transfer proves zero stale duplicate seq remnants.
        let p3 = b"after-slow-peer-dedup-ok".to_vec();
        let got3 = std::thread::scope(|s| {
            let sh = s.spawn(|| a.send_payload(103, &p3).unwrap());
            let rx = b.recv_payload(103).unwrap();
            sh.join().unwrap();
            rx
        });
        assert_eq!(got3, p3);
    }

    #[test]
    fn p2p_mesh_ring_multi_trunk_and_bridge_broadcast_over_tb_rdma() {
        let fabric = MockUcFabric::new();
        let budget = Arc::new(DeviceBudgetRegistry::default());
        let driver: Arc<dyn VerbsDriver> = MockUcVerbsDriver::new(Arc::clone(&fabric));
        let opts = TbRdmaOptions {
            slot_bytes: 128 * 1024,
            num_slots: 2,
            ..Default::default()
        };

        // Build a 3-node M5 Max TB5 Ring where every adjacent pair uses 2 striped RDMA trunks!
        let comm = CommId::DEFAULT_TP;
        let mut node_links: Vec<BTreeMap<u32, Arc<dyn LinkTransport>>> =
            (0..3).map(|_| BTreeMap::new()).collect();
        for &(u, v) in &[(0u32, 1u32), (1, 2), (2, 0)] {
            let mut u_chans = Vec::new();
            let mut v_chans = Vec::new();
            for t in 0..2u16 {
                let (su, sv) = tcp_pair();
                let dev_u = format!("n{u}_rdma_en{t}");
                let dev_v = format!("n{v}_rdma_en{t}");
                let (cu, cv) = std::thread::scope(|s| {
                    let drv = Arc::clone(&driver);
                    let bdg = Arc::clone(&budget);
                    let o = opts.clone();
                    let h = s.spawn(move || {
                        TbRdmaChannel::connect_over_tcp(&drv, &bdg, v, &dev_u, t + 1, su, o)
                            .unwrap()
                    });
                    let cv = TbRdmaChannel::connect_over_tcp(
                        &driver,
                        &budget,
                        u,
                        &dev_v,
                        t + 1,
                        sv,
                        opts.clone(),
                    )
                    .unwrap();
                    (h.join().unwrap(), cv)
                });
                u_chans.push(cu);
                v_chans.push(cv);
            }
            node_links[u as usize].insert(v, Arc::new(TbRdmaTrunkLink::new(u_chans).unwrap()));
            node_links[v as usize].insert(u, Arc::new(TbRdmaTrunkLink::new(v_chans).unwrap()));
        }

        let meshes: Vec<P2pMesh> = node_links
            .into_iter()
            .enumerate()
            .map(|(r, links)| {
                P2pMesh::from_links(
                    comm,
                    r as u32,
                    3,
                    CommTopology::Ring { order: Vec::new() },
                    links,
                )
                .unwrap()
            })
            .collect();

        // 1. Multi-trunk Ring AllReduce (> 64 KiB -> triggers 2-link striping!)
        let len = 40_003usize;
        let outs: Vec<Vec<f32>> = std::thread::scope(|s| {
            let hs: Vec<_> = meshes
                .iter()
                .enumerate()
                .map(|(r, m)| {
                    s.spawn(move || {
                        let mut buf: Vec<f32> = (0..len)
                            .map(|i| (r as f32 + 1.0) * ((i % 13) as f32 * 0.25))
                            .collect();
                        m.all_reduce_f32(comm, ReduceOp::Sum, &mut buf).unwrap();
                        buf
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for r in 1..3 {
            assert_eq!(outs[r], outs[0], "Ring AllReduce over TbRdma must match");
        }
        for (i, &val) in outs[0].iter().enumerate() {
            let expected = 6.0 * ((i % 13) as f32 * 0.25);
            assert!((val - expected).abs() < 1e-3, "i={i}: {val} vs {expected}");
        }

        // 2. Multi-trunk Ring Broadcast (> 64 KiB -> stripes across 2 RDMA links!)
        let payload: Vec<u8> = (0..(180 * 1024 + 9))
            .map(|i| ((i * 19 + 3) % 251) as u8)
            .collect();
        let bcasts: Vec<Vec<u8>> = std::thread::scope(|s| {
            let hs: Vec<_> = meshes
                .iter()
                .enumerate()
                .map(|(r, m)| {
                    let p = &payload;
                    s.spawn(move || {
                        let mut buf = if r == 0 {
                            p.clone()
                        } else {
                            vec![0u8; p.len()]
                        };
                        m.broadcast_bytes(comm, 0, &mut buf).unwrap();
                        buf
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for b in &bcasts {
            assert_eq!(b, &payload);
        }
    }

    #[test]
    fn concurrent_bidirectional_4mib_over_tb_rdma_never_deadlocks() {
        const PAYLOAD_BYTES: usize = 4 * 1024 * 1024 + 17;
        let fabric = MockUcFabric::new();
        let budget = Arc::new(DeviceBudgetRegistry::default());
        let opts = TbRdmaOptions {
            slot_bytes: 256 * 1024,
            num_slots: 2,
            ..Default::default()
        };
        let (a0, b0) = connect_mock_pair(&fabric, &budget, "bi_a0", "bi_b0", opts.clone());
        let (a1, b1) = connect_mock_pair(&fabric, &budget, "bi_a1", "bi_b1", opts);
        let link_a = TbRdmaTrunkLink::new(vec![a0, a1]).unwrap();
        let link_b = TbRdmaTrunkLink::new(vec![b0, b1]).unwrap();

        let p0: Vec<u8> = (0..PAYLOAD_BYTES)
            .map(|i| ((i * 17 + 1) % 251) as u8)
            .collect();
        let p1: Vec<u8> = (0..PAYLOAD_BYTES)
            .map(|i| ((i * 29 + 7) % 251) as u8)
            .collect();

        let (got_a, got_b) = std::thread::scope(|s| {
            let ra = s.spawn(|| link_a.recv_framed(802).unwrap());
            let rb = s.spawn(|| link_b.recv_framed(801).unwrap());
            std::thread::sleep(Duration::from_millis(15));
            let sa = s.spawn(|| link_a.send_framed(801, &p0).unwrap());
            let sb = s.spawn(|| link_b.send_framed(802, &p1).unwrap());
            sa.join().unwrap();
            sb.join().unwrap();
            (ra.join().unwrap(), rb.join().unwrap())
        });
        assert_eq!(got_a, p1);
        assert_eq!(got_b, p0);
    }

    #[test]
    fn p2p_mesh_connect_upgrades_authenticated_tcp_trunks_to_tb_rdma() {
        use crate::{
            CommAuth, CommChannelConfig, CommGroupKind, CommTransportKind, LinkEndpoint,
            PeerEndpoint,
        };

        let fabric = MockUcFabric::new();
        let budget = Arc::new(DeviceBudgetRegistry::default());
        let driver: Arc<dyn VerbsDriver> = MockUcVerbsDriver::new(Arc::clone(&fabric));
        let opts = TbRdmaOptions {
            slot_bytes: 128 * 1024,
            num_slots: 2,
            ..Default::default()
        };

        let mut listeners = Vec::new();
        let mut ports = Vec::new();
        for _ in 0..3 {
            let l = TcpListener::bind("127.0.0.1:0").unwrap();
            ports.push(l.local_addr().unwrap().port());
            listeners.push(l);
        }
        drop(listeners);

        let comm = CommId::DEFAULT_TP;
        let secret = "tb5-rdma-auth-secret";
        let cfgs: Vec<CommChannelConfig> = (0..3u32)
            .map(|r| {
                let peers = (0..3u32)
                    .filter(|&p| p != r)
                    .map(|p| PeerEndpoint {
                        rank: p,
                        node_id: format!("mac{p}"),
                        address: format!("127.0.0.1:{}", ports[p as usize]),
                        device_ordinal: None,
                        trunks: vec![LinkEndpoint {
                            address: format!("127.0.0.1:{}", ports[p as usize]),
                            local_bind: None,
                            rdma_device: Some(format!("mac{r}_en{p}")),
                            weight: 1,
                        }],
                    })
                    .collect();
                CommChannelConfig {
                    id: comm,
                    kind: CommGroupKind::Tp,
                    transport: CommTransportKind::TbRdma,
                    world_size: 3,
                    local_rank: r,
                    peers,
                    auth: CommAuth::SharedSecret {
                        token_id: "shard-auth".into(),
                    },
                    topology: CommTopology::Ring { order: Vec::new() },
                    listen_addr: Some(format!("127.0.0.1:{}", ports[r as usize])),
                }
            })
            .collect();

        let meshes: Vec<P2pMesh> = std::thread::scope(|s| {
            let hs: Vec<_> = cfgs
                .iter()
                .map(|c| {
                    let drv = Arc::clone(&driver);
                    let bdg = Arc::clone(&budget);
                    let o = opts.clone();
                    s.spawn(move || {
                        P2pMesh::connect_with_rdma_driver(c, Some(secret), drv, bdg, o).unwrap()
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });

        // Every rank opens only its 2 ring neighbors and runs AllReduce over TbRdma.
        let outs: Vec<Vec<f32>> = std::thread::scope(|s| {
            let hs: Vec<_> = meshes
                .iter()
                .enumerate()
                .map(|(r, m)| {
                    s.spawn(move || {
                        assert_eq!(m.connected_peers().len(), 2);
                        let mut buf = vec![(r + 1) as f32; 20_000];
                        m.all_reduce_f32(comm, ReduceOp::Sum, &mut buf).unwrap();
                        buf
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert_eq!(outs[0], outs[1]);
        assert_eq!(outs[1], outs[2]);
        assert!(outs[0].iter().all(|&v| (v - 6.0).abs() < 1e-5));
    }
}
