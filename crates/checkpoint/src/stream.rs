//! Remote `.zt` `TensorRecipe` slice streaming from Head to cold remote shards
//! into `$PIE_HOME/cache/blobs/<xxh3>.zt` (Rev 7 §2.3).
//!
//! - When a shard already has the canonical `.zt` locally, it reads via zero-copy
//!   local `mmap` (`0` extra disk bytes, `0` network bytes).
//! - When a remote shard does not have the canonical `.zt` locally, Head opens a
//!   [`SliceStreamServer`] over its canonical `.zt` and streams only that rank's
//!   projected `TensorRecipe` slices (with per-tensor `xxh3` integrity checks) into
//!   the remote shard's LRU-bounded [`BlobCache`] (`$PIE_HOME/cache/blobs/`).

#![cfg(not(target_arch = "wasm32"))]

use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread::JoinHandle;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use xxhash_rust::xxh3::{Xxh3, xxh3_64};

use crate::error::Error;
use crate::recipe::{BlobCache, TensorRecipe};

const MAGIC: &[u8; 4] = b"PIEZ";
const MAX_REQ_BYTES: usize = 16 << 20;
const MAX_KEY_BYTES: usize = 1024;
const MAX_HDR_BYTES: usize = 64 * 1024;
const MAX_TENSOR_PAYLOAD_BYTES: u64 = 16 << 30;
const MAX_ACTIVE_CLIENTS: usize = 32;
const STATUS_ERR: u8 = 0;
const STATUS_CACHE_HIT: u8 = 1;
const STATUS_STREAM: u8 = 2;

/// Default LRU cap for remote streamed weight blobs (`$PIE_HOME/cache/blobs/`).
pub const DEFAULT_BLOB_CACHE_BYTES: u64 = 32 << 30;

/// Serialized TP cut specification for one checkpoint parameter.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParamCut {
    pub axis: u32,
    pub segments: Vec<u64>,
    pub heads: Vec<u64>,
}

/// Request for one projected checkpoint tensor slice.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParamSliceRequest {
    pub name: String,
    #[serde(default = "default_block_group")]
    pub block_group: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cut: Option<ParamCut>,
}

fn default_block_group() -> u64 {
    1
}

/// Rank-scoped slice streaming request sent from a remote shard to Head.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RankSliceRequest {
    pub model_tag: String,
    pub tp_rank: u32,
    pub tp_world: u32,
    pub params: Vec<ParamSliceRequest>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub have_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auth_token: Option<String>,
}

/// Result of materializing a remote rank's `.zt` into [`BlobCache`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MaterializedShardZt {
    pub path: PathBuf,
    pub manifest_key: String,
    pub bytes_transferred: u64,
    pub cache_hit: bool,
}

fn io_err(ctx: &str, e: impl std::fmt::Display) -> Error {
    Error::Checkpoint(format!("{ctx}: {e}"))
}

fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b) {
        diff |= x ^ y;
    }
    diff == 0
}

fn leaf_name(leaf: ztensor::Leaf) -> String {
    leaf.to_string()
}

fn compute_local_shape(
    whole_shape: &[u64],
    cut: Option<&ParamCut>,
    tp_rank: u32,
    tp_world: u32,
) -> Result<Vec<u64>, Error> {
    let mut local = whole_shape.to_vec();
    let Some(cut) = cut else {
        return Ok(local);
    };
    if tp_world <= 1 {
        return Ok(local);
    }
    let axis = cut.axis as usize;
    if axis >= local.len() {
        return Err(Error::Checkpoint(format!(
            "cut axis {axis} out of range for shape {whole_shape:?}"
        )));
    }
    let segs: &[u64] = if cut.segments.is_empty() {
        std::slice::from_ref(&whole_shape[axis])
    } else {
        &cut.segments
    };
    let mut local_dim = 0u64;
    for (idx, &seg) in segs.iter().enumerate() {
        let heads = cut.heads.get(idx).copied().unwrap_or(0);
        if heads > 0 {
            if heads % u64::from(tp_world) != 0 || seg % heads != 0 {
                return Err(Error::Checkpoint(format!(
                    "segment {seg} / heads {heads} not divisible by tp_world {tp_world}"
                )));
            }
            let head_dim = seg / heads;
            local_dim += (heads / u64::from(tp_world)) * head_dim;
        } else {
            if seg % u64::from(tp_world) != 0 {
                return Err(Error::Checkpoint(format!(
                    "segment {seg} not divisible by tp_world {tp_world}"
                )));
            }
            local_dim += seg / u64::from(tp_world);
        }
    }
    let _ = tp_rank;
    local[axis] = local_dim;
    Ok(local)
}

fn write_u32(w: &mut impl Write, v: u32) -> Result<(), Error> {
    w.write_all(&v.to_le_bytes()).map_err(|e| io_err("write u32", e))
}

fn write_u64(w: &mut impl Write, v: u64) -> Result<(), Error> {
    w.write_all(&v.to_le_bytes()).map_err(|e| io_err("write u64", e))
}

fn read_u32(r: &mut impl Read) -> Result<u32, Error> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| io_err("read u32", e))?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64(r: &mut impl Read) -> Result<u64, Error> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| io_err("read u64", e))?;
    Ok(u64::from_le_bytes(b))
}

fn send_err(stream: &mut TcpStream, msg: &str) {
    let bytes = msg.as_bytes();
    let _ = stream.write_all(&[STATUS_ERR]);
    let _ = write_u32(stream, bytes.len() as u32);
    let _ = stream.write_all(bytes);
    let _ = stream.flush();
}

struct PreparedTensor {
    name: String,
    local_shape: Vec<u64>,
    leaf_str: String,
    bytes: Vec<u8>,
    digest: u64,
}

fn handle_client(mut stream: TcpStream, zt_path: &Path, auth_token: Option<&str>) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(60)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(120)));

    let mut magic = [0u8; 4];
    if stream.read_exact(&mut magic).is_err() || &magic != MAGIC {
        send_err(&mut stream, "invalid stream magic");
        return;
    }
    let Ok(req_len) = read_u32(&mut stream) else {
        return;
    };
    if req_len as usize > MAX_REQ_BYTES {
        send_err(&mut stream, "request exceeds maximum size");
        return;
    }
    let mut req_buf = vec![0u8; req_len as usize];
    if stream.read_exact(&mut req_buf).is_err() {
        return;
    }
    let req: RankSliceRequest = match serde_json::from_slice(&req_buf) {
        Ok(r) => r,
        Err(e) => {
            send_err(&mut stream, &format!("decode request: {e}"));
            return;
        }
    };
    if let Some(expected) = auth_token {
        let got = req.auth_token.as_deref().unwrap_or("");
        if !ct_eq(expected.as_bytes(), got.as_bytes()) {
            send_err(&mut stream, "unauthorized weight stream token");
            return;
        }
    }

    let src = match ztensor::Source::open(zt_path) {
        Ok(s) => s,
        Err(e) => {
            send_err(&mut stream, &format!("open canonical .zt: {e}"));
            return;
        }
    };

    let mut prepared = Vec::with_capacity(req.params.len());
    let mut manifest_hasher = Xxh3::new();
    manifest_hasher.update(req.model_tag.as_bytes());
    manifest_hasher.update(&req.tp_rank.to_le_bytes());
    manifest_hasher.update(&req.tp_world.to_le_bytes());

    // The receiver writes the tensors into a `.zt` as they arrive, which takes
    // names in sorted order only: stream them so, whatever order the request
    // lists them in (a trace's order: `layers.0.qkv` before `layers.0.q_norm`).
    let mut params: Vec<&ParamSliceRequest> = req.params.iter().collect();
    params.sort_by(|a, b| a.name.cmp(&b.name));
    params.dedup_by(|a, b| a.name == b.name);
    for param in params {
        let tensor = match src.tensor(&param.name) {
            Ok(t) => t,
            Err(e) => {
                send_err(&mut stream, &format!("missing tensor `{}`: {e}", param.name));
                return;
            }
        };
        let Some(leaf) = tensor.term().and_then(|t| t.leaf()) else {
            send_err(&mut stream, &format!("tensor `{}` has non-leaf encoding", param.name));
            return;
        };
        let Some(elem_bytes) = leaf.width() else {
            send_err(&mut stream, &format!("tensor `{}` has sub-byte leaf unsupported for streaming", param.name));
            return;
        };
        let raw = match tensor.bytes() {
            Ok(b) => b,
            Err(e) => {
                send_err(&mut stream, &format!("read tensor `{}`: {e}", param.name));
                return;
            }
        };
        let cut_tuple = param
            .cut
            .as_ref()
            .map(|c| (c.axis, c.segments.as_slice(), c.heads.as_slice()));
        let recipe = match TensorRecipe::for_tp_cut(
            &param.name,
            0,
            tensor.shape(),
            elem_bytes,
            param.block_group.max(1),
            cut_tuple,
            req.tp_rank,
            req.tp_world,
        ) {
            Ok(r) => r,
            Err(e) => {
                send_err(&mut stream, &format!("slice recipe `{}`: {e}", param.name));
                return;
            }
        };
        let local_shape = match compute_local_shape(
            tensor.shape(),
            param.cut.as_ref(),
            req.tp_rank,
            req.tp_world,
        ) {
            Ok(s) => s,
            Err(e) => {
                send_err(&mut stream, &format!("local shape `{}`: {e}", param.name));
                return;
            }
        };
        let mut sliced = vec![0u8; recipe.slice.total_bytes() as usize];
        if let Err(e) = recipe.read_into(&raw, &mut sliced) {
            send_err(&mut stream, &format!("materialize `{}`: {e}", param.name));
            return;
        }
        let digest = xxh3_64(&sliced);
        let lstr = leaf_name(leaf);
        manifest_hasher.update(param.name.as_bytes());
        manifest_hasher.update(lstr.as_bytes());
        for &d in &local_shape {
            manifest_hasher.update(&d.to_le_bytes());
        }
        manifest_hasher.update(&digest.to_le_bytes());
        prepared.push(PreparedTensor {
            name: param.name.clone(),
            local_shape,
            leaf_str: lstr,
            bytes: sliced,
            digest,
        });
    }

    let manifest_key = format!("{:016x}.zt", manifest_hasher.digest());
    if req.have_key.as_deref() == Some(manifest_key.as_str()) {
        let _ = stream.write_all(&[STATUS_CACHE_HIT]);
        let _ = stream.flush();
        return;
    }

    if stream.write_all(&[STATUS_STREAM]).is_err()
        || write_u32(&mut stream, manifest_key.len() as u32).is_err()
        || stream.write_all(manifest_key.as_bytes()).is_err()
        || write_u32(&mut stream, prepared.len() as u32).is_err()
    {
        return;
    }
    for t in &prepared {
        let header = match serde_json::to_vec(&(&t.name, &t.local_shape, &t.leaf_str)) {
            Ok(h) => h,
            Err(_) => return,
        };
        if write_u32(&mut stream, header.len() as u32).is_err()
            || stream.write_all(&header).is_err()
            || write_u64(&mut stream, t.bytes.len() as u64).is_err()
            || stream.write_all(&t.bytes).is_err()
            || write_u64(&mut stream, t.digest).is_err()
        {
            return;
        }
    }
    let _ = stream.flush();
}

/// Head-side TCP server streaming rank-specific `TensorRecipe` slices directly
/// from a canonical `.zt` file with zero extra disk writes on Head.
pub struct SliceStreamServer {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl SliceStreamServer {
    pub fn bind(
        listen_addr: SocketAddr,
        zt_path: PathBuf,
        auth_token: Option<String>,
    ) -> Result<Self, Error> {
        let listener = TcpListener::bind(listen_addr).map_err(|e| io_err("bind slice stream", e))?;
        let addr = listener.local_addr().map_err(|e| io_err("slice stream local_addr", e))?;
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let active = Arc::new(AtomicUsize::new(0));
        let handle = std::thread::Builder::new()
            .name("pie-weight-stream".into())
            .spawn(move || {
                while !stop_bg.load(Ordering::Acquire) {
                    let Ok((mut stream, _)) = listener.accept() else {
                        break;
                    };
                    if stop_bg.load(Ordering::Acquire) {
                        break;
                    }
                    let prev = active.fetch_add(1, Ordering::AcqRel);
                    if prev >= MAX_ACTIVE_CLIENTS {
                        active.fetch_sub(1, Ordering::AcqRel);
                        send_err(&mut stream, "too many concurrent weight stream clients");
                        continue;
                    }
                    let path = zt_path.clone();
                    let tok = auth_token.clone();
                    let active_c = Arc::clone(&active);
                    if std::thread::Builder::new()
                        .name("pie-weight-client".into())
                        .spawn(move || {
                            struct Guard(Arc<AtomicUsize>);
                            impl Drop for Guard {
                                fn drop(&mut self) {
                                    self.0.fetch_sub(1, Ordering::AcqRel);
                                }
                            }
                            let _g = Guard(active_c);
                            handle_client(stream, &path, tok.as_deref());
                        })
                        .is_err()
                    {
                        active.fetch_sub(1, Ordering::AcqRel);
                    }
                }
            })
            .map_err(|e| io_err("spawn slice stream thread", e))?;
        Ok(Self { addr, stop, handle: Some(handle) })
    }

    #[must_use]
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }
}

impl Drop for SliceStreamServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        let wake_addr = if self.addr.ip().is_unspecified() {
            SocketAddr::from(([127, 0, 0, 1], self.addr.port()))
        } else {
            self.addr
        };
        let _ = TcpStream::connect_timeout(&wake_addr, Duration::from_millis(50));
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn request_index_key(req: &RankSliceRequest) -> String {
    let mut h = Xxh3::new();
    h.update(req.model_tag.as_bytes());
    h.update(&req.tp_rank.to_le_bytes());
    h.update(&req.tp_world.to_le_bytes());
    for p in &req.params {
        h.update(p.name.as_bytes());
        h.update(&p.block_group.to_le_bytes());
        if let Some(c) = &p.cut {
            h.update(&c.axis.to_le_bytes());
            for &s in &c.segments {
                h.update(&s.to_le_bytes());
            }
            for &hd in &c.heads {
                h.update(&hd.to_le_bytes());
            }
        }
    }
    format!("idx-{:016x}.key", h.digest())
}

/// Fetches a remote rank's projected `TensorRecipe` slices from `head_addr`,
/// verifies every tensor's `xxh3` checksum, and materializes the minimal rank `.zt`
/// into `cache_dir` (`$PIE_HOME/cache/blobs/<xxh3>.zt`) under LRU cap `max_cache_bytes`.
pub fn fetch_rank_slices_to_cache(
    head_addr: &str,
    req: &RankSliceRequest,
    cache_dir: &Path,
    max_cache_bytes: u64,
) -> Result<MaterializedShardZt, Error> {
    fs::create_dir_all(cache_dir).map_err(|e| io_err("create blob cache dir", e))?;
    let idx_path = cache_dir.join(request_index_key(req));
    let mut wire_req = req.clone();
    if wire_req.have_key.is_none()
        && let Ok(cached_key) = fs::read_to_string(&idx_path)
    {
        let trimmed = cached_key.trim().to_string();
        if !trimmed.is_empty() && cache_dir.join(&trimmed).is_file() {
            wire_req.have_key = Some(trimmed);
        }
    }

    let mut stream = TcpStream::connect(head_addr)
        .map_err(|e| io_err(&format!("connect weight stream {head_addr}"), e))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(120)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(60)));

    let req_bytes = serde_json::to_vec(&wire_req).map_err(|e| io_err("encode request", e))?;
    stream.write_all(MAGIC).map_err(|e| io_err("write magic", e))?;
    write_u32(&mut stream, req_bytes.len() as u32)?;
    stream.write_all(&req_bytes).map_err(|e| io_err("write request", e))?;
    stream.flush().map_err(|e| io_err("flush request", e))?;

    let mut status = [0u8; 1];
    stream.read_exact(&mut status).map_err(|e| io_err("read status", e))?;
    match status[0] {
        STATUS_ERR => {
            let len = read_u32(&mut stream)? as usize;
            let mut msg = vec![0u8; len.min(4096)];
            stream.read_exact(&mut msg).map_err(|e| io_err("read err", e))?;
            Err(Error::Checkpoint(format!(
                "remote weight stream error: {}",
                String::from_utf8_lossy(&msg)
            )))
        }
        STATUS_CACHE_HIT => {
            let key = wire_req
                .have_key
                .ok_or_else(|| Error::Checkpoint("unexpected CacheHit without have_key".into()))?;
            let path = cache_dir.join(&key);
            if !path.is_file() {
                return Err(Error::Checkpoint(format!(
                    "cached blob `{}` missing after CacheHit",
                    path.display()
                )));
            }
            Ok(MaterializedShardZt {
                path,
                manifest_key: key,
                bytes_transferred: 0,
                cache_hit: true,
            })
        }
        STATUS_STREAM => {
            let key_len = read_u32(&mut stream)? as usize;
            if key_len == 0 || key_len > MAX_KEY_BYTES {
                return Err(Error::Checkpoint(format!("invalid streamed manifest key length {key_len}")));
            }
            let mut key_buf = vec![0u8; key_len];
            stream.read_exact(&mut key_buf).map_err(|e| io_err("read manifest_key", e))?;
            let manifest_key = String::from_utf8(key_buf)
                .map_err(|e| io_err("utf8 manifest_key", e))?;
            let count = read_u32(&mut stream)? as usize;

            let tmp_zt = cache_dir.join(format!("stream-{}-{}.tmp", std::process::id(), xxh3_64(manifest_key.as_bytes())));
            let mut writer = ztensor::Writer::create(&tmp_zt)
                .map_err(|e| io_err("create temp rank .zt", e))?;
            let mut bytes_transferred = 0u64;

            for _ in 0..count {
                let hdr_len = read_u32(&mut stream)? as usize;
                if hdr_len == 0 || hdr_len > MAX_HDR_BYTES {
                    let _ = fs::remove_file(&tmp_zt);
                    return Err(Error::Checkpoint(format!("invalid streamed tensor header length {hdr_len}")));
                }
                let mut hdr_buf = vec![0u8; hdr_len];
                stream.read_exact(&mut hdr_buf).map_err(|e| io_err("read tensor header", e))?;
                let (name, local_shape, leaf_str): (String, Vec<u64>, String) =
                    serde_json::from_slice(&hdr_buf).map_err(|e| io_err("decode tensor header", e))?;
                let leaf = ztensor::Leaf::parse(&leaf_str).ok_or_else(|| {
                    Error::Checkpoint(format!("unknown leaf `{leaf_str}` for `{name}`"))
                })?;
                let payload_len = read_u64(&mut stream)?;
                if payload_len > MAX_TENSOR_PAYLOAD_BYTES {
                    let _ = fs::remove_file(&tmp_zt);
                    return Err(Error::Checkpoint(format!("streamed tensor `{name}` payload too large ({payload_len} bytes)")));
                }
                let mut payload = vec![0u8; payload_len as usize];
                stream.read_exact(&mut payload).map_err(|e| io_err("read tensor payload", e))?;
                let want_digest = read_u64(&mut stream)?;
                let got_digest = xxh3_64(&payload);
                if got_digest != want_digest {
                    let _ = fs::remove_file(&tmp_zt);
                    return Err(Error::Checkpoint(format!(
                        "checksum mismatch for streamed tensor `{name}`: got {got_digest:016x}, want {want_digest:016x}"
                    )));
                }
                bytes_transferred = bytes_transferred.saturating_add(payload_len);
                writer
                    .add(&name, local_shape, leaf, &payload)
                    .map_err(|e| io_err(&format!("write tensor `{name}`"), e))?;
            }
            writer.finish().map_err(|e| io_err("finish rank .zt", e))?;

            let zt_bytes = fs::read(&tmp_zt).map_err(|e| io_err("read materialized .zt", e))?;
            let _ = fs::remove_file(&tmp_zt);
            let mut cache = BlobCache::open(cache_dir, max_cache_bytes)?;
            let cached_path = cache.put(&manifest_key, &zt_bytes)?;
            let _ = fs::write(&idx_path, &manifest_key);

            Ok(MaterializedShardZt {
                path: cached_path,
                manifest_key,
                bytes_transferred,
                cache_hit: false,
            })
        }
        other => Err(Error::Checkpoint(format!("unknown weight stream status {other}"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remote_slice_streaming_tp2_materializes_and_hits_blob_cache() {
        let tmp = tempfile::tempdir().unwrap();
        let head_dir = tmp.path().join("head");
        let cache_r0 = tmp.path().join("remote-r0-blobs");
        let cache_r1 = tmp.path().join("remote-r1-blobs");
        fs::create_dir_all(&head_dir).unwrap();
        let zt_path = head_dir.join("canonical.zt");

        let w_col: Vec<f32> = (0..32).map(|i| i as f32).collect();
        let w_row: Vec<f32> = (100..132).map(|i| i as f32).collect();
        let to_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };

        let mut writer = ztensor::Writer::create(&zt_path).unwrap();
        writer.add("col_proj", vec![4, 8], ztensor::Leaf::F32, &to_bytes(&w_col)).unwrap();
        writer.add("row_proj", vec![4, 8], ztensor::Leaf::F32, &to_bytes(&w_row)).unwrap();
        writer.finish().unwrap();

        let head_bytes_before: u64 = fs::read_dir(&head_dir)
            .unwrap()
            .map(|e| e.unwrap().metadata().unwrap().len())
            .sum();

        let srv = SliceStreamServer::bind(
            SocketAddr::from(([127, 0, 0, 1], 0)),
            zt_path.clone(),
            Some("secret-token".into()),
        )
        .unwrap();
        let addr = srv.addr().to_string();

        let params = vec![
            ParamSliceRequest {
                name: "col_proj".into(),
                block_group: 1,
                cut: Some(ParamCut { axis: 0, segments: vec![4], heads: vec![] }),
            },
            ParamSliceRequest {
                name: "row_proj".into(),
                block_group: 4,
                cut: Some(ParamCut { axis: 1, segments: vec![8], heads: vec![] }),
            },
        ];

        // 1. Wrong auth token is rejected.
        let bad_req = RankSliceRequest {
            model_tag: "test-model".into(),
            tp_rank: 0,
            tp_world: 2,
            params: params.clone(),
            have_key: None,
            auth_token: Some("wrong-token".into()),
        };
        assert!(fetch_rank_slices_to_cache(&addr, &bad_req, &cache_r0, 1 << 20).is_err());

        // 2. Cold remote rank 0 and rank 1 stream ONLY their half of each weight!
        let req_r0 = RankSliceRequest {
            model_tag: "test-model".into(),
            tp_rank: 0,
            tp_world: 2,
            params: params.clone(),
            have_key: None,
            auth_token: Some("secret-token".into()),
        };
        let req_r1 = RankSliceRequest { tp_rank: 1, ..req_r0.clone() };

        let mat0 = fetch_rank_slices_to_cache(&addr, &req_r0, &cache_r0, 1 << 20).unwrap();
        let mat1 = fetch_rank_slices_to_cache(&addr, &req_r1, &cache_r1, 1 << 20).unwrap();
        assert!(!mat0.cache_hit);
        assert!(!mat1.cache_hit);
        assert_eq!(mat0.bytes_transferred, 16 * 4 * 2);
        assert_eq!(mat1.bytes_transferred, 16 * 4 * 2);
        assert_ne!(mat0.manifest_key, mat1.manifest_key);

        // Verify materialized rank 0 and rank 1 .zt contents bitwise.
        let s0 = ztensor::Source::open(&mat0.path).unwrap();
        let s1 = ztensor::Source::open(&mat1.path).unwrap();
        assert_eq!(s0.tensor("col_proj").unwrap().shape(), &[2, 8]);
        assert_eq!(s0.tensor("row_proj").unwrap().shape(), &[4, 4]);
        assert_eq!(s0.tensor("col_proj").unwrap().bytes().unwrap().as_ref(), &to_bytes(&w_col[0..16]));
        assert_eq!(s1.tensor("col_proj").unwrap().bytes().unwrap().as_ref(), &to_bytes(&w_col[16..32]));
        let mut want_row0 = Vec::new();
        for r in 0..4 {
            want_row0.extend_from_slice(&w_row[r * 8..r * 8 + 4]);
        }
        assert_eq!(s0.tensor("row_proj").unwrap().bytes().unwrap().as_ref(), &to_bytes(&want_row0));

        // 3. Warm restart hits BlobCache with 0 tensor bytes transferred!
        let warm0 = fetch_rank_slices_to_cache(&addr, &req_r0, &cache_r0, 1 << 20).unwrap();
        assert!(warm0.cache_hit);
        assert_eq!(warm0.bytes_transferred, 0);
        assert_eq!(warm0.path, mat0.path);

        // 4. Head wrote 0 extra disk bytes.
        let head_bytes_after: u64 = fs::read_dir(&head_dir)
            .unwrap()
            .map(|e| e.unwrap().metadata().unwrap().len())
            .sum();
        assert_eq!(head_bytes_after - head_bytes_before, 0);
    }

    /// A request lists its tensors in a trace's order (`layers.0.qkv` before
    /// `layers.0.q_norm`), and the rank's `.zt` takes names sorted: the
    /// stream sends them sorted, so a cross-host PP stage without the weights
    /// materializes them. It failed "canonical form requires sorted insertion".
    #[test]
    fn a_request_out_of_name_order_materializes() {
        let tmp = tempfile::tempdir().unwrap();
        let zt_path = tmp.path().join("canonical.zt");
        let bytes = |n: usize, at: f32| -> Vec<u8> {
            (0..n).flat_map(|i| (at + i as f32).to_le_bytes()).collect()
        };
        let mut writer = ztensor::Writer::create(&zt_path).unwrap();
        writer.add("layers.0.q_norm", vec![4], ztensor::Leaf::F32, &bytes(4, 0.0)).unwrap();
        writer.add("layers.0.qkv", vec![2, 4], ztensor::Leaf::F32, &bytes(8, 10.0)).unwrap();
        writer.finish().unwrap();
        let srv = SliceStreamServer::bind(SocketAddr::from(([127, 0, 0, 1], 0)), zt_path, None).unwrap();
        let whole = |name: &str| ParamSliceRequest { name: name.into(), block_group: 1, cut: None };
        let req = RankSliceRequest {
            model_tag: "order".into(),
            tp_rank: 0,
            tp_world: 1,
            params: vec![whole("layers.0.qkv"), whole("layers.0.q_norm"), whole("layers.0.qkv")],
            have_key: None,
            auth_token: None,
        };
        let mat = fetch_rank_slices_to_cache(&srv.addr().to_string(), &req, &tmp.path().join("blobs"), 1 << 20)
            .unwrap_or_else(|why| panic!("an out-of-order request materializes: {why}"));
        let src = ztensor::Source::open(&mat.path).unwrap();
        assert_eq!(src.tensor("layers.0.q_norm").unwrap().bytes().unwrap().as_ref(), &bytes(4, 0.0));
        assert_eq!(src.tensor("layers.0.qkv").unwrap().bytes().unwrap().as_ref(), &bytes(8, 10.0));
    }
}
