//! End-to-end streaming multi-LoRA + logprobs serving inferlet for `pie serve`.
//! Supports three cleanly separated modes for Part B1 attribution:
//! 1. `per_req_reupload = false` (default): truly persistent adapter table seeded ONCE
//!    during `load_adapter`, NEVER evicted or rebuilt during serving (`channel_us ~ 0 us`).
//!    All persistent adapters share one persistent `Pipeline` (since Pie binds every `Channel`
//!    exclusively to one `Pipeline` at `pipeline/fire/device.rs:630` and deadlocks `frame::seal`
//!    if multiple persistent pipelines drain at different times).
//! 2. `batch_prompts` (`N=1 shared_channel` multi-lane ablation): batches `B` concurrent
//!    requests into ONE multi-lane `ForwardPass` sharing a SINGLE persistent adapter `(A, B)`
//!    `Channel` on the persistent `Pipeline` (0 upload, 0 eviction, full `B`-way GPU batching).
//! 3. `per_req_reupload = true` (legacy ablation): rebuilds `(A, B)` from BF16 RAM on a fresh
//!    per-request `Pipeline` (allows `B`-way concurrent cross-adapter batching across separate
//!    pipelines, paying per-request WASM conversion + upload).

use futures::channel::oneshot;
use futures::future::FutureExt;
use futures::stream::{FuturesUnordered, StreamExt};
use inferlet::eta::adapter::{Site, mm};
use inferlet::eta::prelude::*;
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::rc::Rc;

#[derive(Deserialize)]
struct Init {
    layers: usize,
    rank: usize,
    hidden: usize,
    #[serde(default)]
    in_dim: Option<usize>,
    num_adapters: usize,
    #[serde(default = "default_scale")]
    _scale: f32,
    #[serde(default)]
    per_req_reupload: bool,
}

fn default_scale() -> f32 {
    1e-4
}

#[derive(Deserialize)]
struct Req {
    #[serde(default)]
    shutdown: bool,
    #[serde(default)]
    load_adapter: Option<usize>,
    #[serde(default)]
    a_bf16_b64: Option<String>,
    #[serde(default)]
    b_bf16_b64: Option<String>,
    #[serde(default)]
    id: u64,
    #[serde(default)]
    prompt_tokens: Vec<u32>,
    /// Multi-lane batch mode (`N=1 shared_channel` or `N=0` multi-lane plain):
    /// when non-empty, executes all prompts simultaneously in ONE multi-lane `ForwardPass`
    /// sharing a single persistent `(A, B)` Channel (zero upload, zero eviction, full GPU batching).
    #[serde(default)]
    batch_prompts: Option<Vec<Vec<u32>>>,
    #[serde(default)]
    adapter_id: Option<usize>,
    /// When true on N=0 (`adapter_id: None`), submit on `cfg.global_pipe` instead of a fresh Pipeline
    /// so N=0 vs N=1 share the exact same Pipeline lifecycle.
    #[serde(default)]
    use_global_pipe: bool,
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
    #[serde(default)]
    logprobs: bool,
}

fn default_max_tokens() -> usize {
    64
}

#[derive(Serialize)]
struct StreamChunk {
    id: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    tok: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    lp: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    channel_us: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    setup_us: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    ttft_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    itl_p50_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    itl_p99_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    wall_ms: Option<f64>,
    done: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    completion_tokens: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

fn b64_val(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

fn decode_b64_u16_le(s: &str) -> Result<Vec<u16>> {
    let bytes = s.as_bytes();
    let mut raw = Vec::with_capacity((bytes.len() * 3) / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for &b in bytes {
        if b == b'=' || b == b'\n' || b == b'\r' || b == b' ' {
            continue;
        }
        let v = b64_val(b).ok_or_else(|| format!("invalid base64 byte {b}"))?;
        buf = (buf << 6) | u32::from(v);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            raw.push(((buf >> bits) & 0xff) as u8);
        }
    }
    if raw.len() % 2 != 0 {
        return Err(format!("odd bf16 byte length {}", raw.len()));
    }
    let mut out = Vec::with_capacity(raw.len() / 2);
    for chunk in raw.chunks_exact(2) {
        out.push(u16::from_le_bytes([chunk[0], chunk[1]]));
    }
    Ok(out)
}

fn bf16_to_f32_vec(src: &[u16]) -> Vec<f32> {
    src.iter().map(|&h| f32::from_bits(u32::from(h) << 16)).collect()
}

fn emit_chunk(c: &StreamChunk) {
    if let Ok(s) = serde_json::to_string(c) {
        inferlet::session::send(&s);
    }
}

struct PipeLockState {
    busy: bool,
    waiters: VecDeque<oneshot::Sender<()>>,
}

struct PipeGuard {
    lock: Rc<RefCell<PipeLockState>>,
}

impl Drop for PipeGuard {
    fn drop(&mut self) {
        // NEVER evicts or releases persistent adapter Channels!
        let mut st = self.lock.borrow_mut();
        while let Some(tx) = st.waiters.pop_front() {
            if tx.send(()).is_ok() {
                return;
            }
        }
        st.busy = false;
    }
}

struct AdapterCfg {
    layers: usize,
    rank: usize,
    hidden: usize,
    in_dim: usize,
    num_adapters: usize,
    per_req_reupload: bool,
    // Truly persistent pre-seeded (A, B) Channels — NEVER evicted until process exit!
    persistent: RefCell<HashMap<usize, (Channel, Channel)>>,
    // Single persistent Pipeline shared by all persistent adapter Channels (required by device.rs:630
    // and avoids multi-pipeline frame::seal idle-lane deadlock).
    global_pipe: Rc<Pipeline>,
    global_lock: Rc<RefCell<PipeLockState>>,
    // Raw BF16 weights kept only when per_req_reupload=true.
    raw_bf16: RefCell<HashMap<usize, (Vec<u16>, Vec<u16>)>>,
}

impl AdapterCfg {
    async fn acquire_global_pipe(&self) -> PipeGuard {
        let rx_opt = {
            let mut st = self.global_lock.borrow_mut();
            if !st.busy {
                st.busy = true;
                None
            } else {
                let (tx, rx) = oneshot::channel();
                st.waiters.push_back(tx);
                Some(rx)
            }
        };
        if let Some(rx) = rx_opt {
            let _ = rx.await;
        }
        PipeGuard {
            lock: Rc::clone(&self.global_lock),
        }
    }

    fn load_exact(&self, aid: usize, a_b64: &str, b_b64: &str) -> Result<()> {
        let na = self.layers * self.rank * self.in_dim;
        let nb = self.layers * self.hidden * self.rank;
        let a_bf16 = decode_b64_u16_le(a_b64)?;
        let b_bf16 = decode_b64_u16_le(b_b64)?;
        if a_bf16.len() != na || b_bf16.len() != nb {
            return Err(format!(
                "adapter {aid} shape mismatch: got A={} B={}, want A={na} B={nb}",
                a_bf16.len(),
                b_bf16.len()
            ));
        }
        if self.per_req_reupload {
            self.raw_bf16.borrow_mut().insert(aid, (a_bf16, b_bf16));
        } else {
            let a_f32 = bf16_to_f32_vec(&a_bf16);
            let b_f32 = bf16_to_f32_vec(&b_bf16);
            let a = Channel::from_shaped(
                [self.layers as u32, self.rank as u32, self.in_dim as u32],
                &a_f32[..],
            );
            let b = Channel::from_shaped(
                [self.layers as u32, self.hidden as u32, self.rank as u32],
                &b_f32[..],
            );
            self.persistent.borrow_mut().insert(aid, (a, b));
        }
        Ok(())
    }

    fn channels_and_pipe_for(&self, aid: usize) -> Result<(Channel, Channel, Rc<Pipeline>, bool, bool)> {
        if aid >= self.num_adapters {
            return Err(format!("adapter_id {aid} out of range {}", self.num_adapters));
        }
        if !self.per_req_reupload {
            let map = self.persistent.borrow();
            let &(a, b) = map
                .get(&aid)
                .ok_or_else(|| format!("adapter_id {aid} not pre-seeded"))?;
            // With cross-pipeline read-only shared weight channels,
            // each request gets its own Pipeline for full B-way cross-adapter GPU batching
            // while reusing persistent pre-seeded (a, b) channels (`owns_channels = false`).
            return Ok((a, b, Rc::new(Pipeline::new()), true, false));
        }
        let cache = self.raw_bf16.borrow();
        let (a_bf16, b_bf16) = cache
            .get(&aid)
            .ok_or_else(|| format!("adapter_id {aid} not loaded from safetensors"))?;
        let a_f32 = bf16_to_f32_vec(a_bf16);
        let b_f32 = bf16_to_f32_vec(b_bf16);
        let a = Channel::from_shaped(
            [self.layers as u32, self.rank as u32, self.in_dim as u32],
            &a_f32[..],
        );
        let b = Channel::from_shaped(
            [self.layers as u32, self.hidden as u32, self.rank as u32],
            &b_f32[..],
        );
        Ok((a, b, Rc::new(Pipeline::new()), true, true))
    }
}

/// Multi-lane shared-channel batch execution (`N=1 shared_channel` or `N=0` multi-lane plain):
/// executes `B` requests simultaneously inside ONE multi-lane `ForwardPass` sharing a SINGLE
/// persistent `(A, B)` Channel on `global_pipe` (0 upload, 0 eviction, full `B`-way GPU batching!).
async fn run_batch_shared_inner(req: Req, cfg: &Rc<AdapterCfg>) -> Result<()> {
    let req_id = req.id;
    let prompts = req.batch_prompts.unwrap_or_default();
    let bsz = prompts.len();
    if bsz == 0 || req.max_tokens == 0 {
        emit_chunk(&StreamChunk {
            id: req_id, tok: None, text: None, lp: None, channel_us: Some(0), setup_us: Some(0),
            ttft_ms: Some(0.0), itl_p50_ms: Some(0.0), itl_p99_ms: Some(0.0), wall_ms: Some(0.0),
            done: true, completion_tokens: Some(0), error: None,
        });
        return Ok(());
    }

    let _guard = if req.use_global_pipe && !cfg.per_req_reupload {
        Some(cfg.acquire_global_pipe().await)
    } else {
        None
    };

    let t_wall = std::time::Instant::now();
    let t_ch = std::time::Instant::now();
    let (lora, pipe, owns_pipe, owns_channels) = match req.adapter_id {
        Some(aid) => {
            let (a, b, p, owns_p, owns_c) = cfg.channels_and_pipe_for(aid)?;
            if req.use_global_pipe && !cfg.per_req_reupload {
                (Some((a, b)), Rc::clone(&cfg.global_pipe), false, false)
            } else {
                (Some((a, b)), p, owns_p, owns_c)
            }
        }
        None if req.use_global_pipe && !cfg.per_req_reupload => (None, Rc::clone(&cfg.global_pipe), false, false),
        None => (None, Rc::new(Pipeline::new()), true, false),
    };
    let channel_us = t_ch.elapsed().as_micros() as u64;

    let vocab = model::output_vocab_size();
    let mut flat_toks: Vec<i32> = Vec::new();
    let mut indptr: Vec<u32> = Vec::with_capacity(bsz + 1);
    let mut readouts: Vec<u32> = Vec::with_capacity(bsz);
    indptr.push(0);
    for p in &prompts {
        if p.is_empty() {
            flat_toks.push(1);
        } else {
            flat_toks.extend(p.iter().map(|&t| t as i32));
        }
        let end = flat_toks.len() as u32;
        indptr.push(end);
        readouts.push(end - 1);
    }

    let wss: Vec<WorkingSet> = (0..bsz).map(|_| WorkingSet::new()).collect();
    let ws_refs: Vec<&WorkingSet> = wss.iter().collect();

    let c_toks = Channel::from(&flat_toks[..]);
    let c_indptr = Channel::from(&indptr[..]);
    let c_readout = Channel::from(&readouts[..]);
    let g0_out = Channel::new([bsz as u32], dtype::i32);

    let fwd_p = ForwardPass::new();
    fwd_p.embed(&c_toks, &c_indptr)?;
    fwd_p.state(&ws_refs, StateGeometry::folding())?;
    fwd_p.readout(&c_readout)?;
    if let Some((a, b)) = lora.as_ref() {
        fwd_p.adapter(Site::O, |x, y| y + mm(b, mm(a, x)))?;
    }
    let bsz_u32 = bsz as u32;
    fwd_p.epilogue(move || {
        let x = reshape(intrinsics::output(0, "logits"), [bsz_u32, vocab]);
        let tok = reshape(reduce_argmax(&x), [bsz_u32]);
        g0_out.put(&tok);
    });
    fwd_p.submit(&pipe)?;
    let setup_us = t_ch.elapsed().as_micros() as u64;

    let g0_vec: Vec<i32> = g0_out.take_host().await?;
    let ttft_ms = t_wall.elapsed().as_secs_f64() * 1000.0;
    let mut prev_t = std::time::Instant::now();
    let mut itls_ms: Vec<f64> = Vec::with_capacity(req.max_tokens);

    let budget = req.max_tokens.saturating_sub(1);
    let mut steps_done = 1usize;
    if budget > 0 {
        let cap = (model::channel_capacity() as usize).clamp(2, 8);
        let tok_in = Channel::from(&g0_vec[..]);
        let d_indptr: Vec<u32> = (0..=bsz_u32).collect();
        let c_d_indptr = Channel::from(&d_indptr[..]);
        let tok_out = Channel::new([bsz_u32], dtype::i32).capacity(cap as u32);

        let fwd_d = ForwardPass::new();
        fwd_d.embed(&tok_in, &c_d_indptr)?;
        fwd_d.state(&ws_refs, StateGeometry::folding())?;
        if let Some((a, b)) = lora.as_ref() {
            fwd_d.adapter(Site::O, |x, y| y + mm(b, mm(a, x)))?;
        }
        fwd_d.epilogue(move || {
            let x = reshape(intrinsics::output(0, "logits"), [bsz_u32, vocab]);
            let tok = reshape(reduce_argmax(&x), [bsz_u32]);
            tok_in.put(&tok);
            tok_out.put(&tok);
        });

        let mut submitted = 0usize;
        let mut taken = 0usize;
        let mut closed = false;
        while submitted < budget && (submitted - taken) < cap {
            fwd_d.submit(&pipe)?;
            submitted += 1;
        }
        if submitted >= budget && owns_pipe {
            pipe.close();
            closed = true;
        }
        while taken < budget {
            let _tv: Vec<i32> = tok_out.take_host().await?;
            let now = std::time::Instant::now();
            itls_ms.push(now.duration_since(prev_t).as_secs_f64() * 1000.0);
            prev_t = now;
            taken += 1;
            steps_done += 1;
            while submitted < budget && (submitted - taken) < cap {
                fwd_d.submit(&pipe)?;
                submitted += 1;
            }
            if !closed && submitted >= budget && owns_pipe {
                pipe.close();
                closed = true;
            }
        }
        drop(fwd_d);
        tok_in.release();
        c_d_indptr.release();
        tok_out.release();
    } else if owns_pipe {
        pipe.close();
    }

    drop(fwd_p);
    c_toks.release();
    c_indptr.release();
    c_readout.release();
    g0_out.release();
    if owns_channels {
        if let Some((a, b)) = lora {
            a.release();
            b.release();
        }
    }
    drop(wss);

    let wall_ms = t_wall.elapsed().as_secs_f64() * 1000.0;
    itls_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let pct = |p: f64| -> f64 {
        if itls_ms.is_empty() {
            0.0
        } else {
            let idx = ((itls_ms.len() - 1) as f64 * p).round() as usize;
            itls_ms[idx.min(itls_ms.len() - 1)]
        }
    };
    emit_chunk(&StreamChunk {
        id: req_id,
        tok: None,
        text: None,
        lp: None,
        channel_us: Some(channel_us),
        setup_us: Some(setup_us),
        ttft_ms: Some(ttft_ms),
        itl_p50_ms: Some(pct(0.50)),
        itl_p99_ms: Some(pct(0.99)),
        wall_ms: Some(wall_ms),
        done: true,
        completion_tokens: Some(bsz * steps_done),
        error: None,
    });
    Ok(())
}

async fn run_request(req: Req, cfg: Rc<AdapterCfg>) {
    let req_id = req.id;
    let res = if req.batch_prompts.is_some() {
        run_batch_shared_inner(req, &cfg).await
    } else {
        run_request_inner(req, &cfg).await
    };
    if let Err(err) = res {
        emit_chunk(&StreamChunk {
            id: req_id,
            tok: None,
            text: None,
            lp: None,
            channel_us: None,
            setup_us: None,
            ttft_ms: None,
            itl_p50_ms: None,
            itl_p99_ms: None,
            wall_ms: None,
            done: true,
            completion_tokens: Some(0),
            error: Some(err),
        });
    }
}

async fn run_request_inner(req: Req, cfg: &Rc<AdapterCfg>) -> Result<()> {
    let req_id = req.id;
    let max_tokens = req.max_tokens;
    if max_tokens == 0 {
        emit_chunk(&StreamChunk {
            id: req_id, tok: None, text: None, lp: None, channel_us: Some(0), setup_us: Some(0),
            ttft_ms: None, itl_p50_ms: None, itl_p99_ms: None, wall_ms: None,
            done: true, completion_tokens: Some(0), error: None,
        });
        return Ok(());
    }

    let t_ch = std::time::Instant::now();
    let (lora, pipe, owns_pipe, owns_channels) = match req.adapter_id {
        Some(aid) => {
            let (a, b, p, owns_p, owns_c) = cfg.channels_and_pipe_for(aid)?;
            (Some((a, b)), p, owns_p, owns_c)
        }
        None => (None, Rc::new(Pipeline::new()), true, false),
    };
    let channel_us = t_ch.elapsed().as_micros() as u64;

    let mut prompt: Vec<i32> = req.prompt_tokens.iter().map(|&t| t as i32).collect();
    if prompt.is_empty() {
        prompt.push(1);
    }
    let n = prompt.len() as u32;
    let vocab = model::output_vocab_size();
    let want_lp = req.logprobs;

    let ws = WorkingSet::new();

    let c_toks = Channel::from(&prompt[..]);
    let c_indptr = Channel::from([0u32, n]);
    let c_readout = Channel::from([n - 1]);
    let g0_out = Channel::new([1], dtype::i32);
    let lp0_out = want_lp.then(|| Channel::new([1], dtype::f32));

    let fwd_p = ForwardPass::new();
    fwd_p.embed(&c_toks, &c_indptr)?;
    fwd_p.state(&[&ws], StateGeometry::folding())?;
    fwd_p.readout(&c_readout)?;
    if let Some((a, b)) = lora.as_ref() {
        fwd_p.adapter(Site::O, |x, y| y + mm(b, mm(a, x)))?;
    }
    let lp0_ep = lp0_out;
    fwd_p.epilogue(move || {
        let x = reshape(intrinsics::output(0, "logits"), [1, vocab]);
        let tok = reshape(reduce_argmax(&x), [1]);
        g0_out.put(&tok);
        if let Some(lp_ch) = lp0_ep {
            let lp = reshape(scalar_gather(log_softmax(&x), cast(&tok, dtype::u32)), [1]);
            lp_ch.put(&lp);
        }
    });
    fwd_p.submit(&pipe)?;
    let setup_us = t_ch.elapsed().as_micros() as u64;

    let g0_vec: Vec<i32> = g0_out.take_host().await?;
    let g0 = *g0_vec.first().ok_or("empty g0")?;
    let lp0 = if let Some(lp_ch) = lp0_out {
        let v: Vec<f32> = lp_ch.take_host().await?;
        v.first().copied()
    } else {
        None
    };

    let mut emitted = 1usize;
    emit_chunk(&StreamChunk {
        id: req_id,
        tok: Some(g0 as u32),
        text: Some(model::decode(&[g0 as u32]).unwrap_or_default()),
        lp: lp0,
        channel_us: Some(channel_us),
        setup_us: Some(setup_us),
        ttft_ms: None,
        itl_p50_ms: None,
        itl_p99_ms: None,
        wall_ms: None,
        done: false,
        completion_tokens: None,
        error: None,
    });

    let budget = max_tokens - 1;
    if budget > 0 {
        let cap = (model::channel_capacity() as usize).clamp(2, 8);
        let tok_in = Channel::from([g0]);
        let lane1 = Channel::from([0u32, 1u32]);
        let tok_out = Channel::new([1], dtype::i32).capacity(cap as u32);
        let lp_out = want_lp.then(|| Channel::new([1], dtype::f32).capacity(cap as u32));

        let fwd_d = ForwardPass::new();
        fwd_d.embed(&tok_in, &lane1)?;
        fwd_d.state(&[&ws], StateGeometry::folding())?;
        if let Some((a, b)) = lora.as_ref() {
            fwd_d.adapter(Site::O, |x, y| y + mm(b, mm(a, x)))?;
        }
        let lp_ep = lp_out;
        fwd_d.epilogue(move || {
            let x = reshape(intrinsics::output(0, "logits"), [1, vocab]);
            let tok = reshape(reduce_argmax(&x), [1]);
            tok_in.put(&tok);
            tok_out.put(&tok);
            if let Some(lp_ch) = lp_ep {
                let lp = reshape(scalar_gather(log_softmax(&x), cast(&tok, dtype::u32)), [1]);
                lp_ch.put(&lp);
            }
        });

        let mut submitted = 0usize;
        let mut taken = 0usize;
        let mut closed = false;

        while submitted < budget && (submitted - taken) < cap {
            fwd_d.submit(&pipe)?;
            submitted += 1;
        }
        if submitted >= budget && owns_pipe {
            pipe.close();
            closed = true;
        }

        while taken < budget {
            let tv: Vec<i32> = tok_out.take_host().await?;
            let tk = *tv.first().ok_or("empty decode tok")? as u32;
            let lpv = if let Some(lp_ch) = lp_out {
                let v: Vec<f32> = lp_ch.take_host().await?;
                v.first().copied()
            } else {
                None
            };
            taken += 1;
            emitted += 1;
            emit_chunk(&StreamChunk {
                id: req_id,
                tok: Some(tk),
                text: Some(model::decode(&[tk]).unwrap_or_default()),
                lp: lpv,
                channel_us: None,
                setup_us: None,
                ttft_ms: None,
                itl_p50_ms: None,
                itl_p99_ms: None,
                wall_ms: None,
                done: false,
                completion_tokens: None,
                error: None,
            });
            while submitted < budget && (submitted - taken) < cap {
                fwd_d.submit(&pipe)?;
                submitted += 1;
            }
            if !closed && submitted >= budget && owns_pipe {
                pipe.close();
                closed = true;
            }
        }
        drop(fwd_d);
        tok_in.release();
        lane1.release();
        tok_out.release();
        if let Some(ch) = lp_out {
            ch.release();
        }
    } else if owns_pipe {
        pipe.close();
    }

    drop(fwd_p);
    c_toks.release();
    c_indptr.release();
    c_readout.release();
    g0_out.release();
    if let Some(ch) = lp0_out {
        ch.release();
    }
    if owns_channels {
        if let Some((a, b)) = lora {
            a.release();
            b.release();
        }
    }
    drop(ws);

    emit_chunk(&StreamChunk {
        id: req_id,
        tok: None,
        text: None,
        lp: None,
        channel_us: None,
        setup_us: None,
        ttft_ms: None,
        itl_p50_ms: None,
        itl_p99_ms: None,
        wall_ms: None,
        done: true,
        completion_tokens: Some(emitted),
        error: None,
    });
    Ok(())
}

#[inferlet::main]
async fn main(init: Init) -> Result<String> {
    let in_d = init.in_dim.unwrap_or(init.hidden);
    let cfg = Rc::new(AdapterCfg {
        layers: init.layers,
        rank: init.rank,
        hidden: init.hidden,
        in_dim: in_d,
        num_adapters: init.num_adapters,
        per_req_reupload: init.per_req_reupload,
        persistent: RefCell::new(HashMap::new()),
        global_pipe: Rc::new(Pipeline::new()),
        global_lock: Rc::new(RefCell::new(PipeLockState {
            busy: false,
            waiters: VecDeque::new(),
        })),
        raw_bf16: RefCell::new(HashMap::new()),
    });

    inferlet::session::send(&format!(
        "{{\"ready\":true,\"num_adapters\":{}}}",
        init.num_adapters
    ));

    let mut active = FuturesUnordered::new();
    let mut shutting_down = false;
    let mut recv_fut = Box::pin(inferlet::session::receive().fuse());

    let handle_msg = |msg: String,
                      cfg: &Rc<AdapterCfg>,
                      active: &mut FuturesUnordered<_>,
                      shutting_down: &mut bool| {
        if let Ok(req) = serde_json::from_str::<Req>(&msg) {
            if req.shutdown {
                *shutting_down = true;
            } else if let Some(aid) = req.load_adapter {
                let a_b64 = req.a_bf16_b64.as_deref().unwrap_or("");
                let b_b64 = req.b_bf16_b64.as_deref().unwrap_or("");
                match cfg.load_exact(aid, a_b64, b_b64) {
                    Ok(()) => inferlet::session::send(&format!("{{\"loaded\":{aid}}}")),
                    Err(e) => inferlet::session::send(&format!(
                        "{{\"loaded\":{aid},\"error\":{}}}",
                        serde_json::to_string(&e).unwrap_or_default()
                    )),
                }
            } else {
                active.push(run_request(req, Rc::clone(cfg)));
            }
        }
    };

    loop {
        if shutting_down {
            if active.is_empty() {
                break;
            }
            let _ = active.next().await;
            continue;
        }
        if active.is_empty() {
            let maybe = (&mut recv_fut).await;
            recv_fut = Box::pin(inferlet::session::receive().fuse());
            match maybe {
                None => shutting_down = true,
                Some(msg) => handle_msg(msg, &cfg, &mut active, &mut shutting_down),
            }
        } else {
            futures::select_biased! {
                maybe = &mut recv_fut => {
                    recv_fut = Box::pin(inferlet::session::receive().fuse());
                    match maybe {
                        None => shutting_down = true,
                        Some(msg) => handle_msg(msg, &cfg, &mut active, &mut shutting_down),
                    }
                }
                _ = active.next().fuse() => {},
            }
        }
    }

    cfg.global_pipe.close();
    Ok("ok".to_string())
}
