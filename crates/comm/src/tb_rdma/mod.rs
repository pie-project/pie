//! macOS Thunderbolt 5 RDMA (`CommTransportKind::TbRdma`) over UC libibverbs.
//!
//! Grounded in 3× M5 Max hardware measurements (`TB5_RDMA_FACTS.md`):
//! - UC QP only (`IBV_QPT_UC`), `max_sge = 1`, `active_mtu = 4096`, LID-only.
//! - Per-device limits: `max_qp = 3`, `max_cq = 6`, `max_pd = 6`, `page_size_cap = 16 KiB`.
//! - Only two-sided `SEND`/`RECV` works: a one-sided `RDMA_WRITE` completes
//!   locally but never lands, `RDMA_WRITE_WITH_IMM` never completes, and MRs
//!   report `rkey = 0`. Every payload chunk and credit update is therefore a
//!   UC `IBV_WR_SEND` into receiver-posted 1-SGE slots of a 16 KiB-aligned
//!   registered staging MR.
//! - Posted receives must stay `<= 2 MiB / QP` (default 64 slots x 32 KiB).
//! - A `SEND` must span exactly as many 4 KiB MTU packets as the receive SGE
//!   it lands in, else the receiver completes with `IBV_WC_LOC_LEN_ERR`; and a
//!   `SEND` always lands in the receive at the head of the FIFO queue. So all
//!   receive slots share one size and every message is padded to it.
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
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::p2p::{LinkTransport, MULTI_TRUNK_THRESHOLD, partition_weighted_ranges};
use crate::{CommError, CommResult, TbRdmaPeerEntry};

/// Hardware limits measured on macOS TB5 RDMA (`rdma_en1`/`en6`/`en2`).
pub const MAX_QP_PER_DEVICE: usize = 3;

/// Enumerates all macOS Thunderbolt 5 RDMA verbs devices (`rdma_enX`) whose
/// port 1 is currently `IBV_PORT_ACTIVE`. Returns an empty list on non-macOS
/// hosts or when `librdma.dylib` is unavailable.
#[must_use]
pub fn active_rdma_devices() -> Vec<String> {
    #[cfg(target_os = "macos")]
    {
        macos_verbs::MacosVerbsDriver::active_devices()
    }
    #[cfg(not(target_os = "macos"))]
    {
        Vec::new()
    }
}
pub const MAX_CQ_PER_DEVICE: usize = 6;
pub const MAX_PD_PER_DEVICE: usize = 6;
pub const MAX_SGE: usize = 1;
pub const PAGE_ALIGN_BYTES: usize = 16 * 1024;
/// Path MTU (`IBV_MTU_4096`). A UC `SEND` only completes into a receive whose
/// SGE spans the same number of MTU packets (`len > sge_len - UC_MTU_BYTES`);
/// otherwise the receiver gets `IBV_WC_LOC_LEN_ERR` and its QP errors out.
pub const UC_MTU_BYTES: usize = 4096;
pub const MAX_POSTED_RECV_BYTES_PER_QP: usize = 2 * 1024 * 1024;
pub const MIN_STAGING_SLOTS: u8 = 2;
pub const MAX_STAGING_SLOTS: u8 = 64;
pub const DEFAULT_STAGING_SLOTS: u8 = 64;
pub const DEFAULT_SLOT_BYTES: usize = 32 * 1024;
pub const MIN_SLOT_BYTES: usize = 16 * 1024;
pub const CQ_DEPTH: u32 = 256;
pub const MAX_SEND_WR: u32 = 64;
pub const DEFAULT_PORT_NUM: u32 = 1;

const MSG_MAGIC: u32 = 0x5049_5253; // "PIRS"
const MSG_HEADER_BYTES: usize = 48;
const RECV_WR_TAG: u64 = 1 << 63;
const MAX_TB_RDMA_FRAME_BYTES: usize = 256 * 1024 * 1024;
const DEFAULT_SOFT_LOSS_TIMEOUT: Duration = Duration::from_millis(5);
const CTRL_IO_TIMEOUT: Duration = Duration::from_millis(200);
const STARVE_REQUEST_AFTER: Duration = Duration::from_millis(2);
const SPIN_FOR: Duration = Duration::from_micros(200);

/// Optional external 16 KiB-aligned shared staging buffer (e.g. `backend-metal`'s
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
/// No waiter ever gives up on a wall-clock timeout: `soft_loss_timeout` only
/// paces receiver `LossNack`s (and starved-sender credit requests) over TCP,
/// never a liveness timeout. Peer death is detected exclusively via CQ error
/// completions, TCP control EOF/reset (`SO_KEEPALIVE`), or explicit `Abort`.
#[derive(Debug, Clone)]
pub struct TbRdmaOptions {
    /// Bytes per receive slot, and the wire size of every message (padded; see
    /// [`UC_MTU_BYTES`]). 16 KiB-aligned, capped so `num_slots * slot_bytes <= 2 MiB`,
    /// halved if MR registration fails.
    pub slot_bytes: usize,
    /// Posted receive slots per QP (`2..=64`); also the UC credit window.
    pub num_slots: u8,
    /// Minimum spacing of repeated `LossNack`s / credit requests over TCP control.
    pub soft_loss_timeout: Duration,
    /// If `true`, UC packet loss aborts the channel immediately instead of TCP fallback retransmit.
    pub abort_on_loss: bool,
    /// Optional zero-copy external shared staging buffer (e.g., Metal `MTLBuffer`).
    pub external_staging: Option<ExternalStaging>,
    /// Fault injection: skip posting every Nth outgoing UC `SEND` (0 = off), exactly
    /// as if the wire dropped it. Defaults from `PIE_TB_RDMA_INJECT_DROP`.
    pub inject_drop_every: u64,
}

impl Default for TbRdmaOptions {
    fn default() -> Self {
        Self {
            slot_bytes: DEFAULT_SLOT_BYTES,
            num_slots: DEFAULT_STAGING_SLOTS,
            soft_loss_timeout: DEFAULT_SOFT_LOSS_TIMEOUT,
            abort_on_loss: false,
            external_staging: None,
            inject_drop_every: std::env::var("PIE_TB_RDMA_INJECT_DROP")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0),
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
    Send,
    Recv,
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
    /// Posts one receive WR whose single SGE covers `len` bytes of the recv MR at `offset`.
    fn post_recv(&self, wr_id: u64, offset: usize, len: usize) -> CommResult<()>;
    /// Posts a signaled UC `IBV_WR_SEND` of `len` bytes from the send MR at `offset`.
    fn post_send(&self, wr_id: u64, offset: usize, len: usize) -> CommResult<()>;
    /// One-sided `RDMA_WRITE(_WITH_IMM)`: macOS TB5 RDMA completes a write
    /// locally but never lands it (and never completes `WITH_IMM`), so no
    /// driver implements it; kept so tests pin that hardware behaviour.
    fn post_rdma_write_with_imm(
        &self,
        _wr_id: u64,
        _local_offset: usize,
        _len: usize,
        _remote_addr: u64,
        _remote_rkey: u32,
        _imm_data: u32,
    ) -> CommResult<()> {
        Err(CommError::Unsupported(
            "macOS TB5 RDMA delivers only two-sided SEND/RECV; one-sided RDMA_WRITE / \
             RDMA_WRITE_WITH_IMM never land"
                .into(),
        ))
    }
    fn poll_cq(&self, out: &mut Vec<WcEntry>) -> CommResult<usize>;
    fn write_send_buf(&self, offset: usize, src: &[u8]) -> CommResult<()>;
    fn read_recv_buf(&self, offset: usize, dst: &mut [u8]) -> CommResult<()>;
    fn read_send_buf(&self, offset: usize, dst: &mut [u8]) -> CommResult<()>;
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
             exceeds macOS TB5 limit of {MAX_POSTED_RECV_BYTES_PER_QP} bytes/QP; use fewer or smaller \
             receive slots"
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Wire codecs: 48-byte message header, IEEE CRC32, TCP ctrl frames
// ---------------------------------------------------------------------------

const KIND_DATA: u32 = 0;
const KIND_CREDIT: u32 = 1;

/// Every UC `SEND` (data chunk or pure credit update) starts with this header.
///
/// `credits` is the sender's cumulative count of receive slots it has freed
/// for the peer (wrapping-free `u64`), so every message piggy-backs flow
/// control and a lost or reordered update is superseded by the next one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MsgHeader {
    kind: u32,
    tag: u32,
    total_len: u32,
    seq: u64,
    chunk_len: u32,
    crc32: u32,
    credits: u64,
}

impl MsgHeader {
    fn encode(&self) -> [u8; MSG_HEADER_BYTES] {
        let mut out = [0u8; MSG_HEADER_BYTES];
        out[0..4].copy_from_slice(&MSG_MAGIC.to_le_bytes());
        out[4..8].copy_from_slice(&self.kind.to_le_bytes());
        out[8..12].copy_from_slice(&self.tag.to_le_bytes());
        out[12..16].copy_from_slice(&self.total_len.to_le_bytes());
        out[16..24].copy_from_slice(&self.seq.to_le_bytes());
        out[24..28].copy_from_slice(&self.chunk_len.to_le_bytes());
        out[28..32].copy_from_slice(&self.crc32.to_le_bytes());
        out[32..40].copy_from_slice(&self.credits.to_le_bytes());
        out
    }

    fn decode(raw: &[u8]) -> Option<Self> {
        if raw.len() < MSG_HEADER_BYTES {
            return None;
        }
        let u32_at = |o: usize| u32::from_le_bytes(raw[o..o + 4].try_into().unwrap());
        let u64_at = |o: usize| u64::from_le_bytes(raw[o..o + 8].try_into().unwrap());
        if u32_at(0) != MSG_MAGIC {
            return None;
        }
        let kind = u32_at(4);
        if kind != KIND_DATA && kind != KIND_CREDIT {
            return None;
        }
        Some(Self {
            kind,
            tag: u32_at(8),
            total_len: u32_at(12),
            seq: u64_at(16),
            chunk_len: u32_at(24),
            crc32: u32_at(28),
            credits: u64_at(32),
        })
    }
}

fn crc32_ieee(data: &[u8]) -> u32 {
    crc32fast::hash(data)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TbRdmaBootstrap {
    peer: TbRdmaPeerEntry,
    slot_bytes: u32,
    num_slots: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
enum CtrlFrame {
    /// Receiver is missing `seq` (gap observed, CRC mismatch, or stalled wait).
    LossNack {
        seq: u64,
    },
    /// Sender retransmit of one whole wire message (header + chunk) over TCP.
    Fallback {
        wire: Vec<u8>,
    },
    /// Cumulative credit update when no UC credit is left to carry it.
    Credit {
        credits: u64,
    },
    /// Starved sender asks the peer to poll and report its credits over TCP.
    CreditRequest,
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

/// Fills `buf`; a read timeout before the first byte is returned to the
/// caller (idle poll), but once a frame has started it is read to the end so
/// a timeout can never desynchronise the framing.
fn read_full(stream: &mut TcpStream, buf: &mut [u8], mut started: bool) -> std::io::Result<()> {
    let mut got = 0;
    while got < buf.len() {
        match stream.read(&mut buf[got..]) {
            Ok(0) => return Err(std::io::ErrorKind::UnexpectedEof.into()),
            Ok(n) => {
                got += n;
                started = true;
            }
            Err(e)
                if started
                    && matches!(
                        e.kind(),
                        std::io::ErrorKind::WouldBlock
                            | std::io::ErrorKind::TimedOut
                            | std::io::ErrorKind::Interrupted
                    ) => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn read_ctrl_frame(stream: &mut TcpStream) -> std::io::Result<CtrlFrame> {
    let mut len_buf = [0u8; 4];
    read_full(stream, &mut len_buf, false)?;
    let len = u32::from_le_bytes(len_buf) as usize;
    if len > MAX_TB_RDMA_FRAME_BYTES + 4096 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("tb_rdma ctrl frame too large: {len}"),
        ));
    }
    let mut payload = vec![0u8; len];
    read_full(stream, &mut payload, true)?;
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
// Credit-based UC SEND/RECV channel
// ---------------------------------------------------------------------------

enum RxBody {
    /// Landed by UC `SEND` in receive slot `idx` (reposted once consumed).
    Slot(u32),
    /// Chunk bytes delivered by a TCP `Fallback` retransmit.
    Bytes(Vec<u8>),
}

struct RxItem {
    hdr: MsgHeader,
    body: RxBody,
}

struct LinkState {
    /// Next sequence number to assign to an outgoing message (data or credit).
    tx_next_seq: u64,
    /// Peer's cumulative freed receive slots (from piggy-backed headers / TCP).
    tx_peer_credits: u64,
    tx_inflight_wr: usize,
    tx_next_wr: u64,
    /// Next sequence number to deliver in order.
    rx_next_seq: u64,
    rx_arrived: BTreeMap<u64, RxItem>,
    rx_ready: VecDeque<RxItem>,
    /// Cumulative receive slots freed for the peer, and how many it was told about.
    rx_freed: u64,
    rx_advertised: u64,
    /// Data slots freed since the last advertisement (only these trigger a
    /// credit message, so credit messages never answer each other).
    rx_unadv_data: u64,
    rx_progress_at: Instant,
    rx_nack: Option<(u64, Instant)>,
    fatal: Option<String>,
}

/// Where a received chunk is copied.
enum Dst<'a> {
    Vec(&'a mut Vec<u8>),
    Slice(&'a mut [u8], usize),
}

impl Dst<'_> {
    fn region(&mut self, total_len: usize, n: usize) -> CommResult<&mut [u8]> {
        match self {
            Dst::Vec(v) => {
                if v.is_empty() {
                    v.reserve_exact(total_len);
                }
                let start = v.len();
                v.resize(start + n, 0);
                Ok(&mut v[start..])
            }
            Dst::Slice(buf, off) => {
                if total_len != buf.len() || *off + n > buf.len() {
                    return Err(CommError::SizeMismatch {
                        expected: buf.len() as u64,
                        actual: total_len.max(*off + n) as u64,
                    });
                }
                let start = *off;
                *off += n;
                Ok(&mut buf[start..start + n])
            }
        }
    }

    fn filled(&self) -> usize {
        match self {
            Dst::Vec(v) => v.len(),
            Dst::Slice(_, off) => *off,
        }
    }
}

/// One full-duplex Thunderbolt 5 UC link (1 PD / 1 CQ / 1 UC QP + 1 TCP control channel).
///
/// macOS TB5 RDMA delivers only two-sided `SEND`/`RECV` (one-sided
/// `RDMA_WRITE` completes locally but never lands; `RDMA_WRITE_WITH_IMM`
/// never completes), so every byte travels as a UC `SEND` into one of
/// `num_slots` receiver-posted 1-SGE slots of `slot_bytes` each, with the
/// total posted-receive footprint held at `<= 2 MiB` per QP.
///
/// Flow control is credit based: a sender may have at most `num_slots`
/// messages the peer has not yet freed, and every header carries the
/// sender's cumulative freed-slot count. A pure credit message goes out once
/// `num_slots / 2` freed slots are unadvertised, over TCP if no UC credit is
/// left. UC drops are recovered by receiver `LossNack`s (sequence gap, CRC
/// mismatch, or a stalled wait) answered by a TCP retransmit straight from
/// the sender's still-held send slot. Peer death surfaces only via a CQ error
/// or TCP control EOF / `Abort`; no waiter gives up on a timer.
pub struct TbRdmaChannel {
    peer_rank: u32,
    endpoint: Box<dyn VerbsEndpoint>,
    remote: TbRdmaPeerEntry,
    slot_bytes: usize,
    num_slots: u8,
    weight: u16,
    opts: TbRdmaOptions,
    st: Mutex<LinkState>,
    cv: Condvar,
    send_lock: Mutex<()>,
    recv_lock: Mutex<()>,
    ctrl_writer: Mutex<TcpStream>,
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
    // Fit the window into the 2 MiB posted-receive budget at the requested slot size.
    let fit = (MAX_POSTED_RECV_BYTES_PER_QP / opts.slot_bytes.max(MIN_SLOT_BYTES)).clamp(
        usize::from(MIN_STAGING_SLOTS),
        usize::from(MAX_STAGING_SLOTS),
    );
    let num_slots = opts
        .num_slots
        .clamp(MIN_STAGING_SLOTS, MAX_STAGING_SLOTS)
        .min(fit as u8);
    let slots = usize::from(num_slots);
    let open = |send_bytes: usize, recv_bytes: usize, ext: Option<ExternalStaging>| {
        let psn = PSN_COUNTER.fetch_add(137, Ordering::Relaxed) & 0x00FF_FFFF;
        driver.open_endpoint(
            rdma_device,
            DEFAULT_PORT_NUM,
            CQ_DEPTH,
            MAX_SEND_WR,
            u32::from(num_slots),
            send_bytes,
            recv_bytes,
            ext,
            psn,
        )
    };
    if let Some(ext) = opts.external_staging {
        ext.validate()?;
        let usable = ext
            .send_len
            .min(ext.recv_len)
            .min(MAX_POSTED_RECV_BYTES_PER_QP);
        let slot_bytes = (usable / slots) & !(PAGE_ALIGN_BYTES - 1);
        if slot_bytes < MIN_SLOT_BYTES {
            return Err(CommError::InvalidConfig(
                "tb_rdma external staging too small for requested slot count".into(),
            ));
        }
        let ep = open(ext.send_len, ext.recv_len, Some(ext))?;
        return Ok((ep, slot_bytes, num_slots));
    }

    // Largest 16 KiB-aligned slot keeping `num_slots * slot_bytes <= 2 MiB`,
    // halving on MR registration failure down to 64 KiB.
    let cap = (MAX_POSTED_RECV_BYTES_PER_QP / slots) & !(PAGE_ALIGN_BYTES - 1);
    let mut slot_bytes = opts
        .slot_bytes
        .clamp(MIN_SLOT_BYTES, cap.max(MIN_SLOT_BYTES))
        .div_ceil(PAGE_ALIGN_BYTES)
        * PAGE_ALIGN_BYTES;
    let mut last_err = None;
    while slot_bytes >= MIN_SLOT_BYTES {
        let total = slot_bytes * slots;
        validate_posted_recv_budget(u32::from(num_slots), slot_bytes)?;
        match open(total, total, None) {
            Ok(ep) => return Ok((ep, slot_bytes, num_slots)),
            Err(e) => last_err = Some(e),
        }
        slot_bytes = (slot_bytes / 2) & !(PAGE_ALIGN_BYTES - 1);
    }
    Err(last_err.unwrap_or_else(|| CommError::Transport("tb_rdma staging MR probe failed".into())))
}

impl TbRdmaChannel {
    /// Bootstraps a UC link over an already-authenticated P2P TCP stream.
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

        // Both ends must agree on slot geometry: a SEND larger than the
        // peer's posted slot is silently dropped by UC.
        let slot_bytes =
            (local_slot_bytes.min(remote_boot.slot_bytes as usize)) & !(PAGE_ALIGN_BYTES - 1);
        let num_slots = local_slots
            .min(remote_boot.num_slots)
            .max(MIN_STAGING_SLOTS);
        if slot_bytes < MIN_SLOT_BYTES {
            return Err(CommError::InvalidConfig(format!(
                "negotiated tb_rdma slot_bytes={slot_bytes} < {MIN_SLOT_BYTES}"
            )));
        }
        validate_posted_recv_budget(u32::from(num_slots), slot_bytes)?;

        // Transition INIT -> RTR -> RTS (UC QP, MTU 4096, LID-only).
        endpoint.connect_uc(
            remote_boot.peer.remote_lid,
            remote_boot.peer.remote_qpn,
            remote_boot.peer.remote_psn,
            DEFAULT_PORT_NUM,
        )?;

        // Post every receive slot before signalling READY to the peer.
        for idx in 0..u32::from(num_slots) {
            endpoint.post_recv(
                RECV_WR_TAG | u64::from(idx),
                idx as usize * slot_bytes,
                slot_bytes,
            )?;
        }

        // 1-byte READY barrier so neither side SENDs before the peer is in RTS with RX posted.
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
            st: Mutex::new(LinkState {
                tx_next_seq: 1,
                tx_peer_credits: 0,
                tx_inflight_wr: 0,
                tx_next_wr: 1,
                rx_next_seq: 1,
                rx_arrived: BTreeMap::new(),
                rx_ready: VecDeque::new(),
                rx_freed: 0,
                rx_advertised: 0,
                rx_unadv_data: 0,
                rx_progress_at: Instant::now(),
                rx_nack: None,
                fatal: None,
            }),
            cv: Condvar::new(),
            send_lock: Mutex::new(()),
            recv_lock: Mutex::new(()),
            ctrl_writer: Mutex::new(ctrl_writer),
            shutdown: AtomicBool::new(false),
            ctrl_thread: Mutex::new(None),
            _lease: lease,
        });

        // Background TCP control watcher: NACK retransmits, fallback chunks,
        // credit updates, and peer-death EOF.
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

    #[must_use]
    pub fn num_slots(&self) -> u8 {
        self.num_slots
    }

    fn slots(&self) -> u64 {
        u64::from(self.num_slots)
    }

    fn max_chunk_payload(&self) -> usize {
        self.slot_bytes - MSG_HEADER_BYTES
    }

    /// UC credits left: peer receive slots not holding an unfreed message of ours.
    fn credits_left(&self, st: &LinkState) -> u64 {
        let outstanding = (st.tx_next_seq - 1).saturating_sub(st.tx_peer_credits);
        self.slots().saturating_sub(outstanding)
    }

    /// Whether a `len`-byte payload posts without waiting on the peer to read:
    /// its chunks and those of one earlier message the peer may not have
    /// read yet fit the peer's receive slots, past the credit reserve.
    fn posts_unread(&self, len: usize) -> bool {
        let chunks = len.div_ceil(self.max_chunk_payload()).max(1) as u64;
        2 * chunks + self.data_credit_floor() <= self.slots()
    }

    /// Data keeps one credit in reserve for a credit update when there are enough slots.
    fn data_credit_floor(&self) -> u64 {
        if self.num_slots >= 4 { 2 } else { 1 }
    }

    fn mark_fatal(&self, reason: String) {
        let mut st = self.st.lock().unwrap();
        if st.fatal.is_none() {
            st.fatal = Some(reason);
        }
        self.cv.notify_all();
    }

    fn abort(&self, st: &mut LinkState, reason: String) -> CommError {
        if st.fatal.is_none() {
            st.fatal = Some(reason.clone());
        }
        let _ = self.send_ctrl(&CtrlFrame::Abort {
            reason: reason.clone(),
        });
        self.cv.notify_all();
        CommError::Transport(reason)
    }

    /// Fails the link on both ends (`CtrlFrame::Abort` to the peer, which marks
    /// it fatal). Idempotent: a link that is already fatal sends nothing.
    pub fn abort_link(&self, reason: &str) {
        let mut st = self.st.lock().unwrap();
        if st.fatal.is_some() {
            return;
        }
        st.fatal = Some(format!(
            "tb_rdma link to peer {} aborted: {reason}",
            self.peer_rank
        ));
        let _ = self.send_ctrl(&CtrlFrame::Abort {
            reason: reason.to_string(),
        });
        self.cv.notify_all();
    }

    fn check_fatal(st: &LinkState) -> CommResult<()> {
        if let Some(reason) = &st.fatal {
            return Err(CommError::Disconnected(reason.clone()));
        }
        Ok(())
    }

    fn send_ctrl(&self, frame: &CtrlFrame) -> CommResult<()> {
        let mut w = self.ctrl_writer.lock().unwrap();
        write_ctrl_frame(&mut w, frame)
    }

    fn repost(&self, idx: u32) -> CommResult<()> {
        self.endpoint.post_recv(
            RECV_WR_TAG | u64::from(idx),
            idx as usize * self.slot_bytes,
            self.slot_bytes,
        )
    }

    fn note_peer_credits(st: &mut LinkState, credits: u64) {
        if credits > st.tx_peer_credits {
            st.tx_peer_credits = credits;
        }
    }

    fn handle_ctrl_frame(&self, frame: CtrlFrame) {
        let mut st = self.st.lock().unwrap();
        let res = match frame {
            CtrlFrame::LossNack { seq } => self.retransmit(&mut st, seq),
            CtrlFrame::Fallback { wire } => self.on_fallback(&mut st, wire),
            CtrlFrame::Credit { credits } => {
                Self::note_peer_credits(&mut st, credits);
                Ok(())
            }
            CtrlFrame::CreditRequest => self.progress(&mut st).and_then(|()| {
                st.rx_advertised = st.rx_freed;
                st.rx_unadv_data = 0;
                self.send_ctrl(&CtrlFrame::Credit {
                    credits: st.rx_freed,
                })
            }),
            CtrlFrame::Abort { reason } => {
                if st.fatal.is_none() {
                    st.fatal = Some(format!(
                        "tb_rdma peer {} aborted link: {reason}",
                        self.peer_rank
                    ));
                }
                Ok(())
            }
        };
        if let Err(e) = res
            && st.fatal.is_none()
        {
            st.fatal = Some(format!("tb_rdma peer {} control: {e}", self.peer_rank));
        }
        self.cv.notify_all();
    }

    /// Answers a `LossNack` by resending `seq` over TCP from its send slot,
    /// which cannot have been reused: reuse needs the peer to free `seq` first.
    fn retransmit(&self, st: &mut LinkState, seq: u64) -> CommResult<()> {
        if seq >= st.tx_next_seq || seq <= st.tx_peer_credits {
            return Ok(()); // not sent yet (slow sender) or already consumed
        }
        if self.opts.abort_on_loss {
            return Err(self.abort(
                st,
                format!("UC packet loss on seq={seq} (abort_on_loss=true)"),
            ));
        }
        let off = (seq % self.slots()) as usize * self.slot_bytes;
        let mut raw = [0u8; MSG_HEADER_BYTES];
        self.endpoint.read_send_buf(off, &mut raw)?;
        let Some(hdr) = MsgHeader::decode(&raw).filter(|h| h.seq == seq) else {
            return Err(CommError::Transport(format!(
                "tb_rdma send slot for seq={seq} no longer holds it"
            )));
        };
        let mut wire = vec![0u8; MSG_HEADER_BYTES + hdr.chunk_len as usize];
        self.endpoint.read_send_buf(off, &mut wire)?;
        self.send_ctrl(&CtrlFrame::Fallback { wire })
    }

    fn on_fallback(&self, st: &mut LinkState, wire: Vec<u8>) -> CommResult<()> {
        let Some(hdr) = MsgHeader::decode(&wire)
            .filter(|h| wire.len() == MSG_HEADER_BYTES + h.chunk_len as usize)
        else {
            return Err(CommError::Transport(
                "tb_rdma malformed fallback frame".into(),
            ));
        };
        Self::note_peer_credits(st, hdr.credits);
        let item = RxItem {
            hdr,
            body: RxBody::Bytes(wire[MSG_HEADER_BYTES..].to_vec()),
        };
        if hdr.seq >= st.rx_next_seq && !st.rx_arrived.contains_key(&hdr.seq) {
            st.rx_arrived.insert(hdr.seq, item);
            st.rx_progress_at = Instant::now();
        }
        self.deliver(st)
    }

    /// Reaps CQ entries: send completions, and landed receive slots by seq.
    fn poll_once(&self, st: &mut LinkState) -> CommResult<usize> {
        let mut batch = Vec::with_capacity(32);
        let n = self.endpoint.poll_cq(&mut batch)?;
        for wc in batch {
            if wc.status != 0 {
                if st.fatal.is_none() {
                    st.fatal = Some(format!(
                        "tb_rdma peer {} CQ completion error status={} opcode={:?} wr_id={:#x}",
                        self.peer_rank, wc.status, wc.opcode, wc.wr_id
                    ));
                }
                continue;
            }
            if wc.wr_id & RECV_WR_TAG == 0 {
                st.tx_inflight_wr = st.tx_inflight_wr.saturating_sub(1);
                continue;
            }
            let idx = (wc.wr_id & 0xFFFF) as u32;
            let byte_len = wc.byte_len as usize;
            let mut raw = [0u8; MSG_HEADER_BYTES];
            if byte_len >= MSG_HEADER_BYTES {
                self.endpoint
                    .read_recv_buf(idx as usize * self.slot_bytes, &mut raw)?;
            }
            let hdr = MsgHeader::decode(&raw)
                .filter(|h| MSG_HEADER_BYTES + h.chunk_len as usize <= byte_len);
            let Some(hdr) = hdr else {
                // Runt or corrupt header: drop it; a gap or stall NACK recovers.
                self.repost(idx)?;
                if self.opts.abort_on_loss {
                    return Err(self.abort(st, "tb_rdma corrupt UC header".into()));
                }
                continue;
            };
            Self::note_peer_credits(st, hdr.credits);
            if hdr.seq < st.rx_next_seq || st.rx_arrived.contains_key(&hdr.seq) {
                self.repost(idx)?; // duplicate of something already delivered
                continue;
            }
            // Verify the payload as it lands: a corrupt chunk is handled as a
            // drop, so a seq is either undelivered (and resendable from the
            // sender's slot) or delivered intact, never in between.
            if hdr.chunk_len > 0 {
                let mut body = vec![0u8; hdr.chunk_len as usize];
                self.endpoint
                    .read_recv_buf(idx as usize * self.slot_bytes + MSG_HEADER_BYTES, &mut body)?;
                if crc32_ieee(&body) != hdr.crc32 {
                    self.repost(idx)?;
                    if self.opts.abort_on_loss {
                        return Err(self.abort(
                            st,
                            format!(
                                "tb_rdma CRC mismatch on seq={} (abort_on_loss=true)",
                                hdr.seq
                            ),
                        ));
                    }
                    let seq = st.rx_next_seq;
                    self.nack(st, seq)?;
                    continue;
                }
            }
            {
                st.rx_arrived.insert(
                    hdr.seq,
                    RxItem {
                        hdr,
                        body: RxBody::Slot(idx),
                    },
                );
                st.rx_progress_at = Instant::now();
            }
        }
        Ok(n)
    }

    /// Delivers arrivals in seq order; credit messages free their slot at once.
    fn deliver(&self, st: &mut LinkState) -> CommResult<()> {
        while let Some(item) = st.rx_arrived.remove(&st.rx_next_seq) {
            st.rx_next_seq += 1;
            if item.hdr.kind == KIND_CREDIT {
                if let RxBody::Slot(idx) = item.body {
                    self.repost(idx)?;
                }
                st.rx_freed += 1;
            } else {
                st.rx_ready.push_back(item);
            }
        }
        if !st.rx_arrived.is_empty() {
            // Later seq landed while `rx_next_seq` did not: UC dropped it.
            if self.opts.abort_on_loss {
                let seq = st.rx_next_seq;
                return Err(self.abort(
                    st,
                    format!("UC packet loss on seq={seq} (abort_on_loss=true)"),
                ));
            }
            self.nack(st, st.rx_next_seq)?;
        }
        self.maybe_send_credit(st)
    }

    fn progress(&self, st: &mut LinkState) -> CommResult<()> {
        self.poll_once(st)?;
        self.deliver(st)?;
        self.cv.notify_all();
        Ok(())
    }

    /// Sends `LossNack(seq)` at most once per `soft_loss_timeout`.
    fn nack(&self, st: &mut LinkState, seq: u64) -> CommResult<()> {
        let now = Instant::now();
        if let Some((last, at)) = st.rx_nack
            && last == seq
            && now.duration_since(at) < self.opts.soft_loss_timeout
        {
            return Ok(());
        }
        st.rx_nack = Some((seq, now));
        self.send_ctrl(&CtrlFrame::LossNack { seq })
    }

    fn maybe_send_credit(&self, st: &mut LinkState) -> CommResult<()> {
        let unadvertised = st.rx_freed - st.rx_advertised;
        if st.rx_unadv_data == 0 || unadvertised < (self.slots() / 2).max(1) {
            return Ok(());
        }
        if self.credits_left(st) >= 1 {
            self.post_msg(st, KIND_CREDIT, 0, 0, &[], 0)?;
        } else {
            st.rx_advertised = st.rx_freed;
            st.rx_unadv_data = 0;
            self.send_ctrl(&CtrlFrame::Credit {
                credits: st.rx_freed,
            })?;
        }
        Ok(())
    }

    /// Writes one message into send slot `seq % num_slots` and posts it as a UC `SEND`.
    /// Caller guarantees a credit, which also guarantees that slot is free.
    fn post_msg(
        &self,
        st: &mut LinkState,
        kind: u32,
        tag: u32,
        total_len: u32,
        chunk: &[u8],
        crc32: u32,
    ) -> CommResult<()> {
        while st.tx_inflight_wr + 1 >= MAX_SEND_WR as usize {
            self.poll_once(st)?;
            Self::check_fatal(st)?;
        }
        let seq = st.tx_next_seq;
        st.tx_next_seq += 1;
        let off = (seq % self.slots()) as usize * self.slot_bytes;
        let hdr = MsgHeader {
            kind,
            tag,
            total_len,
            seq,
            chunk_len: chunk.len() as u32,
            crc32,
            credits: st.rx_freed,
        };
        st.rx_advertised = st.rx_freed;
        st.rx_unadv_data = 0;
        self.endpoint.write_send_buf(off, &hdr.encode())?;
        if !chunk.is_empty() {
            self.endpoint
                .write_send_buf(off + MSG_HEADER_BYTES, chunk)?;
        }
        let wr_id = st.tx_next_wr;
        st.tx_next_wr += 1;
        if self.opts.inject_drop_every > 0 && seq.is_multiple_of(self.opts.inject_drop_every) {
            return Ok(()); // injected UC drop: seq and credit consumed, nothing on the wire
        }
        // Pad to the full slot: the peer's receive SGE is `slot_bytes` and a
        // shorter multi-packet SEND would complete there with LOC_LEN_ERR.
        self.endpoint.post_send(wr_id, off, self.slot_bytes)?;
        st.tx_inflight_wr += 1;
        Ok(())
    }

    /// Releases the state lock briefly: spins for the first `SPIN_FOR`, then sleeps on the condvar.
    fn pause<'a>(
        &'a self,
        st: std::sync::MutexGuard<'a, LinkState>,
        since: Instant,
    ) -> std::sync::MutexGuard<'a, LinkState> {
        if since.elapsed() < SPIN_FOR {
            drop(st);
            for _ in 0..64 {
                std::hint::spin_loop();
            }
            self.st.lock().unwrap()
        } else {
            self.cv
                .wait_timeout(st, Duration::from_micros(50))
                .unwrap()
                .0
        }
    }

    /// Sends a byte payload (`0..=MAX_TB_RDMA_FRAME_BYTES`) as slot-sized UC `SEND` chunks.
    ///
    /// Returns once every chunk is posted; the send slots keep each chunk
    /// until the peer frees it, which is what a loss retransmit reads from.
    pub fn send_payload(&self, tag: u32, data: &[u8]) -> CommResult<()> {
        if data.len() > MAX_TB_RDMA_FRAME_BYTES {
            return Err(CommError::Transport(format!(
                "tb_rdma payload {} exceeds limit",
                data.len()
            )));
        }
        let total_len = data.len() as u32;
        let _serial = self.send_lock.lock().unwrap();
        let max_chunk = self.max_chunk_payload();
        let empty: [&[u8]; 1] = [&[]];
        let chunks: Box<dyn Iterator<Item = &[u8]>> = if data.is_empty() {
            Box::new(empty.into_iter())
        } else {
            Box::new(data.chunks(max_chunk))
        };
        for chunk in chunks {
            let crc = crc32_ieee(chunk);
            let mut st = self.st.lock().unwrap();
            let since = Instant::now();
            let mut asked: Option<Instant> = None;
            loop {
                self.progress(&mut st)?;
                Self::check_fatal(&st)?;
                if self.credits_left(&st) >= self.data_credit_floor() {
                    break;
                }
                // Starved: the peer may hold credits it has no reason to send.
                if since.elapsed() >= STARVE_REQUEST_AFTER
                    && asked.is_none_or(|t| t.elapsed() >= self.opts.soft_loss_timeout)
                {
                    asked = Some(Instant::now());
                    self.send_ctrl(&CtrlFrame::CreditRequest)?;
                }
                st = self.pause(st, since);
            }
            self.post_msg(&mut st, KIND_DATA, tag, total_len, chunk, crc)?;
        }
        Ok(())
    }

    /// Receives the next data chunk (with **no** wall-clock give-up: an
    /// upstream 32B prefill may legitimately take tens of seconds) into
    /// `dst`, returning the message's `total_len`.
    fn recv_chunk(&self, expected_tag: u32, dst: &mut Dst<'_>) -> CommResult<usize> {
        let mut st = self.st.lock().unwrap();
        let since = Instant::now();
        let item = loop {
            self.progress(&mut st)?;
            Self::check_fatal(&st)?;
            if let Some(item) = st.rx_ready.pop_front() {
                break item;
            }
            // Nothing deliverable: a tail drop is indistinguishable from a
            // slow peer, so keep asking (cheap, never fatal).
            if st.rx_progress_at.elapsed() >= self.opts.soft_loss_timeout {
                let seq = st.rx_next_seq;
                self.nack(&mut st, seq)?;
            }
            st = self.pause(st, since);
        };
        drop(st);

        let hdr = item.hdr;
        if hdr.tag != expected_tag {
            return Err(CommError::Transport(format!(
                "tb_rdma tag mismatch on seq={}: expected {expected_tag:#x}, got {:#x}",
                hdr.seq, hdr.tag
            )));
        }
        let total_len = hdr.total_len as usize;
        let n = hdr.chunk_len as usize;
        let region = dst.region(total_len, n)?;
        let slot = match item.body {
            RxBody::Bytes(bytes) => {
                region.copy_from_slice(&bytes);
                None
            }
            RxBody::Slot(idx) => {
                if n > 0 {
                    self.endpoint
                        .read_recv_buf(idx as usize * self.slot_bytes + MSG_HEADER_BYTES, region)?;
                }
                Some(idx)
            }
        };
        let mut st = self.st.lock().unwrap();
        if let Some(idx) = slot {
            self.repost(idx)?;
        }
        st.rx_freed += 1;
        st.rx_unadv_data += 1;
        self.maybe_send_credit(&mut st)?;
        self.cv.notify_all();
        Ok(total_len)
    }

    fn recv_message(&self, expected_tag: u32, dst: &mut Dst<'_>) -> CommResult<()> {
        let _serial = self.recv_lock.lock().unwrap();
        let total_len = self.recv_chunk(expected_tag, dst)?;
        if total_len > MAX_TB_RDMA_FRAME_BYTES {
            return Err(CommError::Transport(format!(
                "tb_rdma total_len {total_len} exceeds limit"
            )));
        }
        while dst.filled() < total_len {
            let t = self.recv_chunk(expected_tag, dst)?;
            if t != total_len {
                return Err(CommError::SizeMismatch {
                    expected: total_len as u64,
                    actual: t as u64,
                });
            }
        }
        if dst.filled() != total_len {
            return Err(CommError::SizeMismatch {
                expected: total_len as u64,
                actual: dst.filled() as u64,
            });
        }
        Ok(())
    }

    /// Receives a framed message (`0..=MAX_TB_RDMA_FRAME_BYTES`) across 1..N chunks.
    pub fn recv_payload(&self, expected_tag: u32) -> CommResult<Vec<u8>> {
        let mut out = Vec::new();
        self.recv_message(expected_tag, &mut Dst::Vec(&mut out))?;
        Ok(out)
    }

    /// Receives a message whose length must equal `dst.len()`, copying each
    /// chunk straight from its landing slot into `dst`.
    pub fn recv_payload_into(&self, expected_tag: u32, dst: &mut [u8]) -> CommResult<()> {
        self.recv_message(expected_tag, &mut Dst::Slice(dst, 0))
    }
}

impl Drop for TbRdmaChannel {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        self.cv.notify_all();
        // The control thread holds a temporary strong ref while it handles a
        // frame, so the last drop can run on that thread: never join oneself.
        if let Ok(mut guard) = self.ctrl_thread.lock()
            && let Some(handle) = guard.take()
            && handle.thread().id() != std::thread::current().id()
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

    fn abort(&self, reason: &str) {
        for t in &self.trunks {
            t.abort_link(reason);
        }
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
        // A send that posts without the peer reading needs no thread of its
        // own: post it, then read, as the peer does. Starting a thread for
        // it put the thread's start-up on the exchange's path.
        if (self.trunks.len() <= 1 || send.len() < MULTI_TRUNK_THRESHOLD)
            && self.trunks[0].posts_unread(send.len())
        {
            self.trunks[0].send_payload(tag, send)?;
            return self.recv_fixed(tag, recv);
        }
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
    for c in &channels {
        // comm has no logger; one stderr line per link makes the transport visible in pie logs.
        eprintln!(
            "comm::tb_rdma: link to peer {peer_rank} up on {} (qpn {} -> {}): {} x {} KiB UC SEND slots, weight {}",
            c.local_info().rdma_device,
            c.local_info().qpn,
            c.remote_entry().remote_qpn,
            c.num_slots(),
            c.slot_bytes() / 1024,
            c.weight,
        );
    }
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

    struct PostedRecv {
        wr_id: u64,
        offset: usize,
        len: usize,
    }

    struct MockQp {
        send_buf: Vec<u8>,
        recv_buf: Vec<u8>,
        posted_recvs: VecDeque<PostedRecv>,
        cq: VecDeque<WcEntry>,
        connected_remote_qpn: Option<u32>,
        drop_next_sends: usize,
        corrupt_next_send: bool,
    }

    #[derive(Default)]
    struct FabricInner {
        next_qpn: u32,
        qps: BTreeMap<u32, Arc<Mutex<MockQp>>>,
    }

    /// Shared in-memory UC fabric with macOS TB5 semantics: two-sided
    /// `SEND`/`RECV` only, `<= 2 MiB` posted receives per QP, and a `SEND`
    /// with no posted receive (or one too small) silently dropped.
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
                    qps: BTreeMap::new(),
                }),
            })
        }

        fn qp(&self, qpn: u32) -> Option<Arc<Mutex<MockQp>>> {
            self.inner.lock().unwrap().qps.get(&qpn).cloned()
        }

        /// Drops the next `count` outgoing `SEND`s from `src_qpn` on the wire
        /// (silent UC loss: the local send completion still succeeds).
        pub fn drop_next_sends(&self, src_qpn: u32, count: usize) {
            if let Some(qp) = self.qp(src_qpn) {
                qp.lock().unwrap().drop_next_sends += count;
            }
        }

        /// Flips the first payload byte of the next outgoing `SEND` from `src_qpn` that carries data.
        pub fn corrupt_next_send(&self, src_qpn: u32) {
            if let Some(qp) = self.qp(src_qpn) {
                qp.lock().unwrap().corrupt_next_send = true;
            }
        }

        /// Injects a fatal non-zero `ibv_wc_status` into `qpn`'s CQ (simulating peer death).
        pub fn inject_cq_error(&self, qpn: u32, status: i32) {
            if let Some(qp) = self.qp(qpn) {
                qp.lock().unwrap().cq.push_back(WcEntry {
                    wr_id: 0xDEAD,
                    status,
                    opcode: WcOpcode::Send,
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
            let qp = Arc::new(Mutex::new(MockQp {
                send_buf: vec![0u8; send_bytes],
                recv_buf: vec![0u8; recv_bytes],
                posted_recvs: VecDeque::new(),
                cq: VecDeque::new(),
                connected_remote_qpn: None,
                drop_next_sends: 0,
                corrupt_next_send: false,
            }));
            inner.qps.insert(qpn, Arc::clone(&qp));
            let info = LocalEndpointInfo {
                rdma_device: rdma_device.to_string(),
                lid: (qpn & 0xFFFF) as u16,
                qpn,
                psn: local_psn & 0x00FF_FFFF,
                recv_rkey: 0, // macOS TB5 MRs report rkey = 0
                recv_addr: 0,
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

        fn post_recv(&self, wr_id: u64, offset: usize, len: usize) -> CommResult<()> {
            let mut qp = self.qp.lock().unwrap();
            if offset.saturating_add(len) > qp.recv_buf.len() {
                return Err(CommError::Transport(
                    "mock post_recv SGE out of bounds".into(),
                ));
            }
            let posted: usize = qp.posted_recvs.iter().map(|r| r.len).sum();
            if posted + len > MAX_POSTED_RECV_BYTES_PER_QP {
                return Err(CommError::InvalidConfig(format!(
                    "mock UC QP posted receives {} B exceed the macOS TB5 limit of \
                     {MAX_POSTED_RECV_BYTES_PER_QP} B",
                    posted + len
                )));
            }
            qp.posted_recvs.push_back(PostedRecv { wr_id, offset, len });
            Ok(())
        }

        fn post_send(&self, wr_id: u64, offset: usize, len: usize) -> CommResult<()> {
            let (remote_qpn, mut payload, dropped, corrupt) = {
                let mut local = self.qp.lock().unwrap();
                let Some(rqpn) = local.connected_remote_qpn else {
                    return Err(CommError::Transport("mock UC QP not connected".into()));
                };
                if offset.saturating_add(len) > local.send_buf.len() {
                    return Err(CommError::Transport(
                        "mock UC send offset out of bounds".into(),
                    ));
                }
                let bytes = local.send_buf[offset..offset + len].to_vec();
                let dropped = local.drop_next_sends > 0;
                if dropped {
                    local.drop_next_sends -= 1;
                }
                let corrupt = !dropped && local.corrupt_next_send && len > MSG_HEADER_BYTES;
                if corrupt {
                    local.corrupt_next_send = false;
                }
                // UC local send completion succeeds even if the wire packet is dropped.
                local.cq.push_back(WcEntry {
                    wr_id,
                    status: 0,
                    opcode: WcOpcode::Send,
                    byte_len: len as u32,
                    imm_data: 0,
                });
                (rqpn, bytes, dropped, corrupt)
            };
            if corrupt {
                payload[MSG_HEADER_BYTES] ^= 0xFF;
            }
            if dropped {
                return Ok(());
            }
            let Some(remote_qp) = self.fabric.qp(remote_qpn) else {
                return Ok(());
            };
            let mut rem = remote_qp.lock().unwrap();
            // UC has no RNR retry: a SEND with no posted receive, or one larger
            // than the receive's SGE, is dropped and leaves the receive posted.
            let Some(front) = rem.posted_recvs.front() else {
                return Ok(());
            };
            if len > front.len {
                return Ok(());
            }
            let recv = rem.posted_recvs.pop_front().unwrap();
            // macOS TB5: a multi-packet SEND must span as many MTU packets as
            // the receive SGE, else the receive completes with LOC_LEN_ERR.
            if len.div_ceil(UC_MTU_BYTES).max(1) != recv.len.div_ceil(UC_MTU_BYTES).max(1) {
                rem.cq.push_back(WcEntry {
                    wr_id: recv.wr_id,
                    status: 1, // IBV_WC_LOC_LEN_ERR
                    opcode: WcOpcode::Recv,
                    byte_len: len as u32,
                    imm_data: 0,
                });
                return Ok(());
            }
            rem.recv_buf[recv.offset..recv.offset + len].copy_from_slice(&payload);
            rem.cq.push_back(WcEntry {
                wr_id: recv.wr_id,
                status: 0,
                opcode: WcOpcode::Recv,
                byte_len: len as u32,
                imm_data: 0,
            });
            Ok(())
        }

        fn poll_cq(&self, out: &mut Vec<WcEntry>) -> CommResult<usize> {
            let mut qp = self.qp.lock().unwrap();
            let mut count = 0usize;
            while count < 32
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

        fn read_send_buf(&self, offset: usize, dst: &mut [u8]) -> CommResult<()> {
            let qp = self.qp.lock().unwrap();
            if offset + dst.len() > qp.send_buf.len() {
                return Err(CommError::Transport("mock read_send_buf OOB".into()));
            }
            dst.copy_from_slice(&qp.send_buf[offset..offset + dst.len()]);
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
        assert!(validate_posted_recv_budget(8, 256 * 1024).is_ok()); // 2 MiB exact
        assert!(validate_posted_recv_budget(8, 512 * 1024).is_err()); // 4 MiB rejected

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
    fn mock_refuses_one_sided_writes_like_macos_tb5() {
        let fabric = MockUcFabric::new();
        let driver: Arc<dyn VerbsDriver> = MockUcVerbsDriver::new(Arc::clone(&fabric));
        let ep = driver
            .open_endpoint("rdma_en1", 1, 64, 16, 16, 4 << 20, 4 << 20, None, 1)
            .unwrap();
        let err = ep.post_rdma_write_with_imm(1, 0, 64, 0, 0, 7).unwrap_err();
        assert!(matches!(err, CommError::Unsupported(_)), "{err:?}");
        // A short multi-packet SEND into a larger receive fails like the hardware.
        let (a, b) = {
            let a = driver
                .open_endpoint("rdma_en1", 1, 64, 16, 16, 1 << 20, 1 << 20, None, 2)
                .unwrap();
            let b = driver
                .open_endpoint("rdma_en2", 1, 64, 16, 16, 1 << 20, 1 << 20, None, 3)
                .unwrap();
            a.connect_uc(0, b.info().qpn, 0, 1).unwrap();
            b.connect_uc(0, a.info().qpn, 0, 1).unwrap();
            (a, b)
        };
        b.post_recv(RECV_WR_TAG, 0, 64 * 1024).unwrap();
        a.post_send(1, 0, 32 * 1024).unwrap();
        let mut wcs = Vec::new();
        b.poll_cq(&mut wcs).unwrap();
        assert_eq!(
            wcs[0].status, 1,
            "short multi-packet SEND must hit LOC_LEN_ERR"
        );
        b.post_recv(RECV_WR_TAG | 1, 0, 64 * 1024).unwrap();
        a.post_send(2, 0, 64 * 1024 - 100).unwrap();
        wcs.clear();
        b.poll_cq(&mut wcs).unwrap();
        assert_eq!(wcs[0].status, 0, "same packet count completes");
        // Posted receives are capped at 2 MiB per QP.
        ep.post_recv(1, 0, 1 << 20).unwrap();
        ep.post_recv(2, 1 << 20, 1 << 20).unwrap();
        assert!(ep.post_recv(3, 2 << 20, 16 * 1024).is_err());
    }

    #[test]
    fn uc_send_recv_small_large_and_multi_chunk_roundtrip() {
        let fabric = MockUcFabric::new();
        let budget = Arc::new(DeviceBudgetRegistry::default());
        // Use small 64 KiB slots to force multi-chunk pipelining through the 2-slot credit window.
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
            inject_drop_every: 0,
        };
        let (a, b) = connect_mock_pair(&fabric, &budget, "rdma_en1", "rdma_en2", opts);

        // 1. Silent UC drop of the first chunk -> receiver sees a seq gap -> LossNack ->
        //    sender resends it over TCP from its still-held send slot.
        fabric.drop_next_sends(a.local_info().qpn, 1);
        let payload: Vec<u8> = (0..100_000).map(|i| ((i * 31) % 251) as u8).collect();
        let got = std::thread::scope(|s| {
            let h = s.spawn(|| a.send_payload(7, &payload).unwrap());
            let rx = b.recv_payload(7).unwrap();
            h.join().unwrap();
            rx
        });
        assert_eq!(got, payload);

        // 2. Payload corruption -> receiver CRC32 mismatch -> LossNack -> TCP fallback succeeds.
        fabric.corrupt_next_send(a.local_info().qpn);
        let got2 = std::thread::scope(|s| {
            let h = s.spawn(|| a.send_payload(8, &payload).unwrap());
            let rx = b.recv_payload(8).unwrap();
            h.join().unwrap();
            rx
        });
        assert_eq!(got2, payload);

        // 1b. Tail drop (last chunk, nothing behind it): the waiting receiver's
        //     stall NACK recovers it.
        let small = b"tail-drop".to_vec();
        fabric.drop_next_sends(a.local_info().qpn, 1);
        let got_tail = std::thread::scope(|s| {
            let h = s.spawn(|| a.send_payload(10, &small).unwrap());
            let rx = b.recv_payload(10).unwrap();
            h.join().unwrap();
            rx
        });
        assert_eq!(got_tail, small);

        // 3. abort_on_loss = true -> cleanly aborts both ends on UC loss without hanging.
        let abort_opts = TbRdmaOptions {
            slot_bytes: 64 * 1024,
            num_slots: 2,
            soft_loss_timeout: Duration::from_millis(20),
            abort_on_loss: true,
            external_staging: None,
            inject_drop_every: 0,
        };
        let (c, d) = connect_mock_pair(&fabric, &budget, "rdma_en6", "rdma_en6_b", abort_opts);
        fabric.drop_next_sends(c.local_info().qpn, 1);
        // The send itself only posts; the loss is confirmed when the receiver's
        // stall NACK names a seq the sender did post, and both ends then abort.
        c.send_payload(9, b"drop-me").unwrap();
        let r_res = d.recv_payload(9);
        assert!(r_res.is_err(), "receiver must abort cleanly on UC loss");
        assert!(
            c.send_payload(9, b"after").is_err(),
            "sender must be aborted after UC loss"
        );
    }

    #[test]
    fn injected_drops_every_third_send_recover_byte_exact_both_ways() {
        let fabric = MockUcFabric::new();
        let budget = Arc::new(DeviceBudgetRegistry::default());
        let opts = TbRdmaOptions {
            slot_bytes: 64 * 1024,
            num_slots: 4,
            soft_loss_timeout: Duration::from_millis(5),
            inject_drop_every: 3,
            ..Default::default()
        };
        let (a, b) = connect_mock_pair(&fabric, &budget, "inj_a", "inj_b", opts);
        for round in 0..12usize {
            let len = [0usize, 5, 70_000, 300_001][round % 4];
            let p: Vec<u8> = (0..len).map(|i| ((i * 7 + round) % 251) as u8).collect();
            let q: Vec<u8> = p.iter().rev().copied().collect();
            let (got_b, got_a) = std::thread::scope(|s| {
                let ha = s.spawn(|| {
                    a.send_payload(round as u32, &p).unwrap();
                    a.recv_payload(round as u32).unwrap()
                });
                let got_b = b.recv_payload(round as u32).unwrap();
                b.send_payload(round as u32, &q).unwrap();
                (got_b, ha.join().unwrap())
            });
            assert_eq!(got_b, p, "a->b round {round}");
            assert_eq!(got_a, q, "b->a round {round}");
        }
    }

    #[test]
    fn stray_loss_nacks_never_fail_the_link() {
        let fabric = MockUcFabric::new();
        let budget = Arc::new(DeviceBudgetRegistry::default());
        let roundtrip = |a: &TbRdmaChannel, b: &TbRdmaChannel, tag: u32, p: &[u8]| {
            a.send_payload(tag, p).unwrap();
            assert_eq!(b.recv_payload(tag).unwrap(), p);
        };
        fn wait_for_control_frames(sender: &TbRdmaChannel, receiver: &TbRdmaChannel) {
            // A fresh credit on the same TCP stream is handled after earlier frames.
            let credits = receiver.st.lock().unwrap().rx_freed;
            assert!(sender.st.lock().unwrap().tx_peer_credits < credits);
            receiver.send_ctrl(&CtrlFrame::Credit { credits }).unwrap();
            let (st, _) = sender
                .cv
                .wait_timeout_while(sender.st.lock().unwrap(), Duration::from_secs(5), |st| {
                    st.tx_peer_credits < credits && st.fatal.is_none()
                })
                .unwrap();
            TbRdmaChannel::check_fatal(&st).unwrap();
            assert_eq!(st.tx_peer_credits, credits, "credit update timed out");
        }
        // 1. A NACK naming a seq the sender never posted (0, the next seq, or far
        //    beyond) is a no-op even with abort_on_loss: nothing resent or aborted.
        let strict = TbRdmaOptions {
            abort_on_loss: true,
            ..Default::default()
        };
        let (a, b) = connect_mock_pair(&fabric, &budget, "nack_a", "nack_b", strict);
        roundtrip(&a, &b, 1, b"first");
        for seq in [0u64, 2, 3, 1 << 40, u64::MAX] {
            b.send_ctrl(&CtrlFrame::LossNack { seq }).unwrap();
        }
        wait_for_control_frames(&a, &b);
        roundtrip(&a, &b, 2, b"still-up");

        // 2. A stale NACK for a seq already consumed whose credit has not reached
        //    the sender yet: the sender resends it over TCP and the receiver drops
        //    the duplicate; the link stays healthy and in order.
        let (c, d) = connect_mock_pair(
            &fabric,
            &budget,
            "nack_c",
            "nack_d",
            TbRdmaOptions::default(),
        );
        roundtrip(&c, &d, 1, b"first");
        for seq in [0u64, 1, 2, 1 << 40, u64::MAX] {
            d.send_ctrl(&CtrlFrame::LossNack { seq }).unwrap();
        }
        wait_for_control_frames(&c, &d);
        assert!(d.st.lock().unwrap().fatal.is_none());
        roundtrip(&c, &d, 2, b"after-stale-nack");
        roundtrip(&d, &c, 3, b"reverse-too");
        wait_for_control_frames(&d, &c);
    }

    /// Same as the TCP case: rank 2 of a 3-rank TbRdma full mesh aborts its
    /// mesh instead of joining the collective; ranks 0 and 1 (which have no
    /// give-up timer at all) must fail fast via `CtrlFrame::Abort`.
    #[test]
    fn a_rank_aborting_mid_collective_fails_its_peers_fast_over_tb_rdma() {
        let fabric = MockUcFabric::new();
        let budget = Arc::new(DeviceBudgetRegistry::default());
        let comm = CommId::DEFAULT_TP;
        let mut links: Vec<BTreeMap<u32, Arc<dyn LinkTransport>>> =
            (0..3).map(|_| BTreeMap::new()).collect();
        for &(u, v) in &[(0u32, 1u32), (1, 2), (0, 2)] {
            let (cu, cv) = connect_mock_pair(
                &fabric,
                &budget,
                &format!("ab{u}{v}_u"),
                &format!("ab{u}{v}_v"),
                TbRdmaOptions::default(),
            );
            links[u as usize].insert(v, Arc::new(TbRdmaTrunkLink::new(vec![cu]).unwrap()));
            links[v as usize].insert(u, Arc::new(TbRdmaTrunkLink::new(vec![cv]).unwrap()));
        }
        let meshes: Vec<P2pMesh> = links
            .into_iter()
            .enumerate()
            .map(|(r, l)| {
                P2pMesh::from_links(comm, r as u32, 3, CommTopology::FullMesh, l).unwrap()
            })
            .collect();
        let (aborted_at, waits) = std::thread::scope(|s| {
            let hs: Vec<_> = meshes[..2]
                .iter()
                .enumerate()
                .map(|(r, m)| {
                    s.spawn(move || {
                        let mut buf = vec![r as f32; 4096];
                        let res = m.all_reduce_f32(comm, ReduceOp::Sum, &mut buf);
                        (res, Instant::now())
                    })
                })
                .collect();
            std::thread::sleep(Duration::from_millis(200));
            let at = Instant::now();
            meshes[2].abort("rank 2 fire failed");
            meshes[2].abort("again");
            let out: Vec<_> = hs.into_iter().map(|h| h.join().unwrap()).collect();
            (at, out)
        });
        for (r, (res, done)) in waits.into_iter().enumerate() {
            let err = res.expect_err("peer of an aborted rank must fail");
            assert!(
                matches!(err, CommError::Disconnected(_)),
                "rank {r}: {err:?}"
            );
            let after = done.saturating_duration_since(aborted_at);
            assert!(after < Duration::from_secs(1), "rank {r} took {after:?}");
        }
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
            inject_drop_every: 0,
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
        //    the sender starves on credits, asks for them over TCP, and resumes
        //    once the receiver frees slots; a subsequent transfer succeeds too.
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
    fn back_to_back_small_exchanges_post_inline_and_land_in_order() {
        let fabric = MockUcFabric::new();
        let budget = Arc::new(DeviceBudgetRegistry::default());
        let opts = TbRdmaOptions {
            slot_bytes: 32 * 1024,
            num_slots: 6,
            ..Default::default()
        };
        let (a, b) = connect_mock_pair(&fabric, &budget, "ex_a", "ex_b", opts);
        let link_a = TbRdmaTrunkLink::new(vec![a]).unwrap();
        let link_b = TbRdmaTrunkLink::new(vec![b]).unwrap();
        assert!(link_a.trunks[0].posts_unread(16 * 1024));
        let payload = |side: u8, round: usize| -> Vec<u8> {
            (0..16 * 1024)
                .map(|i| (i * 7 + round * 13 + usize::from(side)) as u8)
                .collect()
        };
        const ROUNDS: usize = 200;
        std::thread::scope(|s| {
            let ra = s.spawn(|| {
                for round in 0..ROUNDS {
                    let mut got = vec![0u8; 16 * 1024];
                    link_a
                        .exchange_fixed(900, &payload(0, round), &mut got)
                        .unwrap();
                    assert_eq!(got, payload(1, round), "a, round {round}");
                }
            });
            // One side runs a round ahead of the other's reads now and then.
            for round in 0..ROUNDS {
                if round % 17 == 0 {
                    std::thread::sleep(Duration::from_millis(2));
                }
                let mut got = vec![0u8; 16 * 1024];
                link_b
                    .exchange_fixed(900, &payload(1, round), &mut got)
                    .unwrap();
                assert_eq!(got, payload(0, round), "b, round {round}");
            }
            ra.join().unwrap();
        });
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
