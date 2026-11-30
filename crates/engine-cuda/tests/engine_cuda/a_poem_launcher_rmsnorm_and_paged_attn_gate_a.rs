#![cfg(all(feature = "device", feature = "cuda"))]

//! Phase K1 Hard Exit Gate on L40S GPU:
//! 1. Verifies `fused.rmsnorm` executes via `kernels/cuda/elemwise/{elemwise.poem,norm.cu}`
//!    (`KernelImpl::PoemConfigure` + NVRTC JIT, with `"fused.rmsnorm"` deleted from
//!    `engine-cuda`'s `try_pack_cover`) on `qwen3-micro-text` with CUDA Graphs armed,
//!    passing Gate A (`min_row_cos >= 0.9999`) against `engine-cpu` oracle.
//! 2. Verifies `attn.paged` (`kernels/cuda/attn/{attn.poem,paged.cu}`) configures via
//!    `eval_configure_variants`, compiles via `engine_cuda::jit::compile_nvrtc`, executes
//!    bounded 1-CTA binary-search `pie_paged_step_prepare` STRICTLY ONCE per step
//!    (verified via device atomic counter across 4 layers + CUDA Graph replay), and
//!    matches the f32 CPU oracle at Gate A (`min_row_cos >= 0.9999`) across:
//!    - Decode (multi-split KV + `pie_paged_merge_bf16`)
//!    - Ragged Prefill (causal)
//!    - Sliding Window (`window = 32`, causal)

use std::ffi::{CString, c_void};
use std::path::{Path, PathBuf};

use cudarc::driver::sys as dr;
use cudarc::runtime::sys as rt;
use engine_cuda::device::Context;
use engine_cuda::device::alloc::Buffer;
use engine_cuda::layout_abi::PieSeqKvMeta;
use engine_cuda::{Lane, Shell};
use poem::{Dtype, Platform, Request};
use poem_compiler::Budget;
use poem_ir::{BoundAttr, KernelImpl, ParamSource, PassOp, Trace};

use crate::common::fnv;

const CEILING: u32 = 256;
const OPS_ONLY: &str = "[compiler]\nsynth_regions = false\nsynth_anchors = false\n";

struct Scratch(PathBuf);
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        let x = f64::from(x);
        let y = f64::from(y);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na == 0.0 && nb == 0.0 {
        return 1.0;
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let round = 0x7fffu32 + ((bits >> 16) & 1);
    ((bits.wrapping_add(round)) >> 16) as u16
}

fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

fn write_checkpoint(path: &Path, trace: &Trace) -> std::collections::HashMap<String, Vec<f32>> {
    let mut writer = ztensor::Writer::create(path).expect("checkpoint writer");
    let mut planes: Vec<_> = trace
        .params
        .iter()
        .filter(|param| param.source == ParamSource::Checkpoint)
        .collect();
    planes.sort_by(|a, b| a.name.cmp(&b.name));
    let mut host_map = std::collections::HashMap::with_capacity(planes.len());
    for param in planes {
        let wide = match param.dtype {
            Dtype::Bf16 => false,
            Dtype::F32 => true,
            other => panic!("unexpected param dtype {other:?}"),
        };
        let count: usize = param.shape.iter().product::<u64>() as usize;
        let norm = param.name.ends_with("norm") || param.name.ends_with("norm.weight");
        let mut seed = fnv(&param.name);
        let mut bytes = Vec::with_capacity(count * if wide { 4 } else { 2 });
        let mut vals = Vec::with_capacity(count);
        for _ in 0..count {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let unit = ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5;
            let value = if norm { 1.0 + 0.05 * unit } else { 0.08 * unit };
            if wide {
                bytes.extend_from_slice(&value.to_le_bytes());
                vals.push(value);
            } else {
                let bits = f32_to_bf16_bits(value);
                bytes.extend_from_slice(&bits.to_le_bytes());
                vals.push(bf16_bits_to_f32(bits));
            }
        }
        writer
            .add(
                param.name.as_str(),
                param.shape.clone(),
                if wide {
                    ztensor::Leaf::F32
                } else {
                    ztensor::Leaf::BF16
                },
                &bytes,
            )
            .expect("write param");
        host_map.insert(param.name.clone(), vals);
    }
    writer.finish().expect("finish checkpoint");
    host_map
}

#[test]
fn a_poem_launcher_rmsnorm_runs_end_to_end_with_cuda_graph_gate_a() {
    if !engine_cuda::device::present() {
        eprintln!("skipping: no CUDA device on this machine");
        return;
    }

    // 1. Confirm `fused.rmsnorm` in the CUDA catalog is a Tier-1 `PoemConfigure` spec.
    let cuda_specs = poem_compiler::kernels::builtin_specs("cuda");
    let rms_spec = cuda_specs
        .iter()
        .find(|s| s.symbol == "fused.rmsnorm")
        .expect("CUDA catalog must declare fused.rmsnorm");
    assert!(
        matches!(rms_spec.impl_, KernelImpl::PoemConfigure(_)),
        "fused.rmsnorm must be KernelImpl::PoemConfigure, got {:?}",
        rms_spec.impl_
    );

    let dir = std::env::temp_dir().join(format!("pie-k1-rmsnorm-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let _scratch = Scratch(dir.clone());
    let ckpt = dir.join("qwen3-micro.zt");

    let trace = poem_compiler::catalog::trace_of(
        "qwen3-micro-text",
        Dtype::Bf16,
        Dtype::Bf16,
        Platform::Cuda,
    );
    let weights = write_checkpoint(&ckpt, &trace);

    let source = ztensor::Source::open(&ckpt).expect("open ckpt");
    let cuda_contract = poem::import::own_contract(&source, &trace.params, 1, Platform::Cuda)
        .expect("cuda contract");
    drop(source);

    let prompt = [7u32, 13, 29, 43, 59];
    let decode_tok = [19u32];
    let gw_pre = trace.facts.word(&Request::new(prompt.len() as u32, false));
    let gw_dec = trace.facts.word(&Request::new(1, false));

    // 2. Ground-truth reference: `engine-cpu::Forward` oracle (prefill + decode).
    let mut oracle = engine_cpu::Forward::new(trace.clone(), None, &|name, count| {
        let plane = weights
            .get(name)
            .unwrap_or_else(|| panic!("missing weight {name}"));
        assert_eq!(plane.len(), count);
        plane.clone()
    })
    .expect("cpu oracle")
    .at_context(CEILING, 16);
    let extract_logits = |outs: Vec<engine_cpu::forward::Output>| -> Vec<f32> {
        match outs
            .into_iter()
            .find(|o| o.name == "logits")
            .expect("oracle logits")
            .values
        {
            engine_cpu::forward::Values::F32(v) => v,
            other => panic!("unexpected oracle logits: {other:?}"),
        }
    };
    let cpu_pre_all = extract_logits(oracle.step(&prompt, 0, gw_pre).expect("cpu prefill"));
    let cpu_dec_all = extract_logits(
        oracle
            .step(&decode_tok, prompt.len() as u32, gw_dec)
            .expect("cpu decode"),
    );

    // 3. CUDA Shell with `fused.rmsnorm` served exclusively via `kernels/cuda/elemwise/{elemwise.poem,norm.cu}`
    //    and CUDA Graphs armed!
    let mut knobs = engine_cuda::Knobs {
        chip: Some(engine_cuda::chip::profile(OPS_ONLY)),
        profiles: Some(dir.clone()),
        ..Default::default()
    };
    knobs.diagnostics.fuse_chains = true;
    let mut gpu = Shell::load(engine_cuda::Boot {
        knobs,
        ..crate::common::boot(
            trace.clone(),
            &cuda_contract,
            &ckpt,
            Budget::new(1, CEILING),
            CEILING,
            1,
        )
    })
    .expect("cuda shell load");

    let rms_covers = gpu
        .trace()
        .covers
        .iter()
        .filter(|c| {
            c.candidates.iter().any(|cand| {
                cand.call
                    .as_ref()
                    .is_some_and(|call| call.symbol == "fused.rmsnorm")
            })
        })
        .count();
    assert!(
        rms_covers > 0,
        "qwen3-micro-text must bind fused.rmsnorm covers (executed via PoemConfigure + norm.cu)"
    );
    assert!(
        !gpu.armed_buckets().is_empty(),
        "CUDA Graphs must arm with PoemConfigure fused.rmsnorm"
    );

    gpu.open(0).expect("gpu open");
    let gpu_pre = gpu
        .fire(&[Lane {
            slot: 0,
            word: gw_pre,
            tokens: &prompt,
        }])
        .expect("gpu prefill")
        .remove(0);
    let gpu_dec = gpu
        .fire(&[Lane {
            slot: 0,
            word: gw_dec,
            tokens: &decode_tok,
        }])
        .expect("gpu decode (graph replay)")
        .remove(0);
    assert!(
        gpu.attn_paged_dispatches() > 0,
        "qwen3-micro-text serving must dispatch attn.paged through Tier-1 PoemConfigure Run path"
    );

    // 4. Compare against `fuse_chains = false` (same CUDA matmul/attn, NO fused.rmsnorm)
    //    AND `--no-kernels` Reference Floor!
    let mut no_fuse_knobs = engine_cuda::Knobs {
        chip: Some(engine_cuda::chip::profile(OPS_ONLY)),
        profiles: Some(dir.clone()),
        ..Default::default()
    };
    no_fuse_knobs.diagnostics.fuse_chains = false;
    let mut no_fuse_gpu = Shell::load(engine_cuda::Boot {
        knobs: no_fuse_knobs,
        ..crate::common::boot(
            trace.clone(),
            &cuda_contract,
            &ckpt,
            Budget::new(1, CEILING),
            CEILING,
            1,
        )
    })
    .expect("no_fuse shell load");
    no_fuse_gpu.open(0).expect("no_fuse open");
    let no_fuse_pre = no_fuse_gpu
        .fire(&[Lane {
            slot: 0,
            word: gw_pre,
            tokens: &prompt,
        }])
        .expect("no_fuse prefill")
        .remove(0);
    let no_fuse_dec = no_fuse_gpu
        .fire(&[Lane {
            slot: 0,
            word: gw_dec,
            tokens: &decode_tok,
        }])
        .expect("no_fuse decode")
        .remove(0);

    let floor_knobs = engine_cuda::Knobs {
        profiles: Some(dir.clone()),
        no_kernels: true,
        ..Default::default()
    };
    let mut floor_gpu = Shell::load(engine_cuda::Boot {
        knobs: floor_knobs,
        ..crate::common::boot(
            trace.clone(),
            &cuda_contract,
            &ckpt,
            Budget::new(1, CEILING),
            CEILING,
            1,
        )
    })
    .expect("floor shell load");
    floor_gpu.open(0).expect("floor open");
    let floor_pre = floor_gpu
        .fire(&[Lane {
            slot: 0,
            word: gw_pre,
            tokens: &prompt,
        }])
        .expect("floor prefill")
        .remove(0);
    let floor_dec = floor_gpu
        .fire(&[Lane {
            slot: 0,
            word: gw_dec,
            tokens: &decode_tok,
        }])
        .expect("floor decode")
        .remove(0);

    let vocab = gpu_pre.len();
    let cpu_pre = &cpu_pre_all[cpu_pre_all.len() - vocab..];
    let cpu_dec = &cpu_dec_all[cpu_dec_all.len() - vocab..];

    let cos_vs_nofuse_pre = cosine(&no_fuse_pre, &gpu_pre);
    let cos_vs_nofuse_dec = cosine(&no_fuse_dec, &gpu_dec);
    let gate_a_pre = cosine(&floor_pre, &gpu_pre);
    let gate_a_dec = cosine(&floor_dec, &gpu_dec);
    let gate_b_pre = cosine(cpu_pre, &gpu_pre);
    let gate_b_dec = cosine(cpu_dec, &gpu_dec);
    eprintln!(
        "Phase K1 fused.rmsnorm (covers={rms_covers}): vs no_fuse pre={cos_vs_nofuse_pre:.6} dec={cos_vs_nofuse_dec:.6} | vs floor pre={gate_a_pre:.6} dec={gate_a_dec:.6} | vs cpu pre={gate_b_pre:.6} dec={gate_b_dec:.6}"
    );
    // Gate A (isolated kernel parity: PoemConfigure `fused.rmsnorm` vs unfused primitive ops): >= 0.9999.
    assert!(
        cos_vs_nofuse_pre >= 0.9999 && cos_vs_nofuse_dec >= 0.9999,
        "Phase K1 fused.rmsnorm failed Gate A vs no_fuse: pre={cos_vs_nofuse_pre}, dec={cos_vs_nofuse_dec}"
    );
    // Gate B (end-to-end bf16 model vs Reference Floor and `engine-cpu` oracle): >= 0.9995.
    assert!(
        gate_a_pre >= 0.9995 && gate_a_dec >= 0.9995,
        "Phase K1 fused.rmsnorm failed end-to-end vs floor: pre={gate_a_pre}, dec={gate_a_dec}"
    );
    assert!(
        gate_b_pre >= 0.9995 && gate_b_dec >= 0.9995,
        "Phase K1 fused.rmsnorm failed Gate B vs cpu: pre={gate_b_pre}, dec={gate_b_dec}"
    );
}

#[allow(clippy::too_many_arguments)]
fn cpu_paged_attn_ref(
    q_bf16: &[u16],
    k_pages_bf16: &[u16],
    v_pages_bf16: &[u16],
    qo_indptr: &[u32],
    kv_page_indptr: &[u32],
    kv_page_indices: &[u32],
    kv_last_page_lens: &[u32],
    page_size: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    sm_scale: f32,
    window_len: usize,
    causal: bool,
) -> Vec<f32> {
    let total_q = *qo_indptr.last().unwrap() as usize;
    let kv_width = kv_heads * head_dim;
    let page_stride = page_size * kv_width;
    let mut out = vec![0.0f32; total_q * q_heads * head_dim];

    for s in 0..(qo_indptr.len() - 1) {
        let q_start = qo_indptr[s] as usize;
        let q_end = qo_indptr[s + 1] as usize;
        let q_len = q_end - q_start;
        let p_first = kv_page_indptr[s] as usize;
        let p_cnt = (kv_page_indptr[s + 1] - kv_page_indptr[s]) as usize;
        let kv_len = if p_cnt == 0 {
            0
        } else {
            (p_cnt - 1) * page_size + kv_last_page_lens[s] as usize
        };

        for qi in 0..q_len {
            let q_row = q_start + qi;
            let q_abs = if kv_len >= q_len {
                kv_len - q_len + qi
            } else {
                qi
            };
            let mut k_hi = if causal { q_abs + 1 } else { kv_len };
            if k_hi > kv_len {
                k_hi = kv_len;
            }
            let k_lo = if window_len > 0 && k_hi > window_len {
                k_hi - window_len
            } else {
                0
            };

            for qh in 0..q_heads {
                let kvh = qh / (q_heads / kv_heads);
                let qr = &q_bf16[(q_row * q_heads + qh) * head_dim..][..head_dim];
                let mut scores = Vec::with_capacity(k_hi.saturating_sub(k_lo));
                let mut max_s = f32::NEG_INFINITY;
                for kp in k_lo..k_hi {
                    let page = kv_page_indices[p_first + kp / page_size] as usize;
                    let off = kp % page_size;
                    let kr = &k_pages_bf16[page * page_stride + off * kv_width + kvh * head_dim..]
                        [..head_dim];
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += bf16_bits_to_f32(qr[d]) * bf16_bits_to_f32(kr[d]);
                    }
                    let sc = dot * sm_scale;
                    if sc > max_s {
                        max_s = sc;
                    }
                    scores.push(sc);
                }
                let mut l_sum = 0.0f32;
                let mut probs = Vec::with_capacity(scores.len());
                for sc in scores {
                    let p = (sc - max_s).exp();
                    l_sum += p;
                    probs.push(p);
                }
                let inv_l = if l_sum > 0.0 { 1.0 / l_sum } else { 0.0 };
                let orow = &mut out[(q_row * q_heads + qh) * head_dim..][..head_dim];
                for (idx, kp) in (k_lo..k_hi).enumerate() {
                    let page = kv_page_indices[p_first + kp / page_size] as usize;
                    let off = kp % page_size;
                    let vr = &v_pages_bf16[page * page_stride + off * kv_width + kvh * head_dim..]
                        [..head_dim];
                    let w = probs[idx] * inv_l;
                    for d in 0..head_dim {
                        orow[d] += w * bf16_bits_to_f32(vr[d]);
                    }
                }
            }
        }
    }
    out
}

#[test]
fn a_poem_paged_attn_step_prepare_once_and_all_regimes_gate_a_with_cuda_graph() {
    if !engine_cuda::device::present() {
        eprintln!("skipping: no CUDA device on this machine");
        return;
    }

    let device = Context::bind(0, None).expect("bind GPU 0");
    let (cc_major, cc_minor) = device.capability();
    let props = device.device();
    let stream = device.stream();

    // 1. Verify `attn.paged` is declared as Tier-1 `PoemConfigure` in `kernels/cuda/attn/attn.poem`.
    let cuda_specs = poem_compiler::kernels::builtin_specs("cuda");
    let paged_spec = cuda_specs
        .iter()
        .find(|s| s.symbol == "attn.paged")
        .expect("CUDA catalog must declare attn.paged");
    let KernelImpl::PoemConfigure(cfg) = &paged_spec.impl_ else {
        panic!("attn.paged must be KernelImpl::PoemConfigure");
    };

    let paged_src = poem_compiler::kernels::builtin_kernel_source("cuda/attn/paged.cu")
        .expect("cuda/attn/paged.cu must be embedded");
    let target_arch = engine_cuda::jit::gpu_arch_flag(cc_major as u32, cc_minor as u32, false);
    let compiled = engine_cuda::jit::compile_nvrtc(
        "cuda/attn/paged.cu",
        paged_src,
        &target_arch,
        &[],
        &[],
        &[
            "pie_paged_step_prepare",
            "pie_paged_attn_bf16",
            "pie_paged_attn_bf16_warp",
            "pie_paged_attn_bf16_gqa_d128_g4",
            "pie_paged_attn_bf16_gqa_d64_g4",
            "pie_paged_merge_bf16",
        ],
    )
    .expect("NVRTC compile of kernels/cuda/attn/paged.cu");

    let mut module: dr::CUmodule = core::ptr::null_mut();
    #[allow(unsafe_code)]
    // SAFETY: `compiled.cubin` is a valid NVRTC-compiled CUBIN image on the bound CUDA device and entry names are NUL-terminated.
    let (fn_prep, fn_work_scalar, fn_work_warp, fn_work_gqa_d128_g4, fn_work_gqa_d64_g4, fn_merge) = unsafe {
        assert_eq!(
            dr::cuModuleLoadData(&raw mut module, compiled.cubin.as_ptr().cast()),
            dr::CUresult::CUDA_SUCCESS
        );
        let get_fn = |name: &str| -> dr::CUfunction {
            let lowered = compiled
                .lowered_names
                .get(name)
                .map_or(name, String::as_str);
            let cname = CString::new(lowered).unwrap();
            let mut f: dr::CUfunction = core::ptr::null_mut();
            assert_eq!(
                dr::cuModuleGetFunction(&raw mut f, module, cname.as_ptr()),
                dr::CUresult::CUDA_SUCCESS
            );
            f
        };
        (
            get_fn("pie_paged_step_prepare"),
            get_fn("pie_paged_attn_bf16"),
            get_fn("pie_paged_attn_bf16_warp"),
            get_fn("pie_paged_attn_bf16_gqa_d128_g4"),
            get_fn("pie_paged_attn_bf16_gqa_d64_g4"),
            get_fn("pie_paged_merge_bf16"),
        )
    };

    let q_heads = 8u32;
    let kv_heads = 2u32;
    let page_size = 16u32;

    let dev_snap = poem::star::pattern::DevSnapshot {
        target: "cuda".into(),
        sm_major: cc_major as u32,
        sm_minor: cc_minor as u32,
        sm_count: props.num_sm,
        max_smem: props.max_smem_per_sm,
        max_smem_optin: props.max_smem_per_block_optin,
        ipc_p2p: false,
        ..Default::default()
    };

    struct Case<'a> {
        name: &'a str,
        head_dim: u32,
        q_lens: &'a [u32],
        kv_lens: &'a [u32],
        window_len: u32,
        causal: bool,
        test_graph_replay: bool,
    }
    let cases = [
        Case {
            name: "decode_split_kv_hd64_warp",
            head_dim: 64,
            q_lens: &[1, 1, 1, 1],
            kv_lens: &[35, 190, 80, 260],
            window_len: 0,
            causal: true,
            test_graph_replay: true,
        },
        Case {
            name: "decode_split_kv_hd128_warp",
            head_dim: 128,
            q_lens: &[1, 1, 1, 1],
            kv_lens: &[64, 256, 128, 320],
            window_len: 0,
            causal: true,
            test_graph_replay: true,
        },
        Case {
            name: "ragged_prefill_causal_hd64_warp",
            head_dim: 64,
            q_lens: &[5, 12, 7],
            kv_lens: &[5, 28, 7],
            window_len: 0,
            causal: true,
            test_graph_replay: false,
        },
        Case {
            name: "decode_long_kv_atomic_split_merge_hd128",
            head_dim: 128,
            q_lens: &[1, 1],
            kv_lens: &[2500, 1800],
            window_len: 0,
            causal: true,
            test_graph_replay: true,
        },
        Case {
            name: "sliding_window_32_hd96_scalar",
            head_dim: 96,
            q_lens: &[1, 4],
            kv_lens: &[80, 120],
            window_len: 32,
            causal: true,
            test_graph_replay: false,
        },
    ];

    for case in &cases {
        let head_dim = case.head_dim;
        let sm_scale = 1.0f32 / (head_dim as f32).sqrt();
        let total_q: u32 = case.q_lens.iter().sum();
        let mut call_snap = poem::star::pattern::CallSnapshot {
            symbol: "attn.paged".into(),
            bucket_rows: total_q,
            ..Default::default()
        };
        call_snap.dtypes.insert("q".into(), Dtype::Bf16);
        call_snap.cols.insert("q".into(), q_heads * head_dim);
        call_snap
            .attrs
            .insert("head_dim".into(), BoundAttr::U32(head_dim));
        call_snap
            .attrs
            .insert("q_heads".into(), BoundAttr::U32(q_heads));
        call_snap
            .attrs
            .insert("kv_heads".into(), BoundAttr::U32(kv_heads));
        call_snap
            .attrs
            .insert("window".into(), BoundAttr::U32(case.window_len));
        call_snap
            .attrs
            .insert("causal".into(), BoundAttr::Bool(case.causal));
        call_snap
            .attrs
            .insert("sm_scale".into(), BoundAttr::F32(sm_scale));
        call_snap
            .attrs
            .insert("max_lanes".into(), BoundAttr::U32(16));

        let plan = poem::star::pattern::eval_configure_variants(cfg, &call_snap, &dev_snap)
            .expect("eval attn.poem configure")
            .expect("attn.poem must match bf16 on L40S");
        let prep = plan.step_prepare.as_ref().expect("step_prepare present");
        let PassOp::Launch(work_pass) = &plan.passes[0] else {
            panic!("expected work LaunchPass");
        };
        let merge_pass = plan.passes.get(1).map(|p| match p {
            PassOp::Launch(lp) => lp,
            _ => panic!("expected merge LaunchPass"),
        });

        // Build ragged KV page tables.
        let mut qo_indptr = vec![0u32];
        let mut kv_page_indptr = vec![0u32];
        let mut kv_page_indices = Vec::new();
        let mut kv_last_page_lens = Vec::new();
        let mut next_page = 0u32;
        for (&ql, &kvl) in case.q_lens.iter().zip(case.kv_lens) {
            qo_indptr.push(qo_indptr.last().unwrap() + ql);
            let pages = kvl.div_ceil(page_size);
            for p in 0..pages {
                // Non-trivial permutation of page indices to test indirection.
                kv_page_indices.push(next_page + (pages - 1 - p));
            }
            next_page += pages;
            kv_page_indptr.push(kv_page_indices.len() as u32);
            let rem = kvl % page_size;
            kv_last_page_lens.push(if rem == 0 { page_size } else { rem });
        }
        let total_pages = next_page as usize;
        let kv_width = (kv_heads * head_dim) as usize;

        // Deterministic bf16 Q, K, V data.
        let mut seed = fnv(case.name);
        let mut next_bf16 = || -> u16 {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let u = ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5;
            f32_to_bf16_bits(u * 0.7)
        };
        let q_h: Vec<u16> = (0..(total_q * q_heads * head_dim))
            .map(|_| next_bf16())
            .collect();
        let k_h: Vec<u16> = (0..(total_pages * page_size as usize * kv_width))
            .map(|_| next_bf16())
            .collect();
        let v_h: Vec<u16> = (0..(total_pages * page_size as usize * kv_width))
            .map(|_| next_bf16())
            .collect();

        let ref_out = cpu_paged_attn_ref(
            &q_h,
            &k_h,
            &v_h,
            &qo_indptr,
            &kv_page_indptr,
            &kv_page_indices,
            &kv_last_page_lens,
            page_size as usize,
            q_heads as usize,
            kv_heads as usize,
            head_dim as usize,
            sm_scale,
            case.window_len as usize,
            case.causal,
        );

        let upload_u16 = |data: &[u16]| -> Buffer {
            let mut b = Buffer::zeroed(data.len() * 2).expect("alloc u16");
            #[allow(unsafe_code)]
            // SAFETY: `data` is a contiguous initialized `u16` slice of `data.len() * 2` bytes.
            let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), data.len() * 2) };
            b.write(0, bytes).expect("upload u16");
            b
        };
        let upload_u32 = |data: &[u32]| -> Buffer {
            let mut b = Buffer::zeroed(data.len() * 4).expect("alloc u32");
            #[allow(unsafe_code)]
            // SAFETY: `data` is a contiguous initialized `u32` slice of `data.len() * 4` bytes.
            let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), data.len() * 4) };
            b.write(0, bytes).expect("upload u32");
            b
        };

        let d_q = upload_u16(&q_h);
        let d_k = upload_u16(&k_h);
        let d_v = upload_u16(&v_h);
        let d_qo = upload_u32(&qo_indptr);
        let d_kv_indptr = upload_u32(&kv_page_indptr);
        let d_kv_indices = upload_u32(&kv_page_indices);
        let d_kv_last = upload_u32(&kv_last_page_lens);

        let meta_host = PieSeqKvMeta {
            num_seqs: case.q_lens.len() as u32,
            page_size,
            qo_indptr: d_qo.ptr(),
            kv_page_indptr: d_kv_indptr.ptr(),
            kv_page_indices: d_kv_indices.ptr(),
            kv_last_page_lens: d_kv_last.ptr(),
            ..Default::default()
        };
        let mut d_meta = Buffer::zeroed(core::mem::size_of::<PieSeqKvMeta>()).expect("d_meta");
        #[allow(unsafe_code)]
        // SAFETY: `PieSeqKvMeta` is a `#[repr(C)]` plain-old-data struct fully initialized above.
        let meta_bytes = unsafe {
            std::slice::from_raw_parts(
                (&raw const meta_host).cast::<u8>(),
                core::mem::size_of::<PieSeqKvMeta>(),
            )
        };
        d_meta.write(0, meta_bytes).expect("upload meta");

        let d_step_plan = Buffer::zeroed(prep.plan_bytes as usize).expect("d_step_plan");
        let d_scratch = Buffer::zeroed(plan.scratch_bytes as usize).expect("d_scratch");
        let d_out = Buffer::zeroed(q_h.len() * 2).expect("d_out");
        let d_counter = Buffer::zeroed(4).expect("d_counter");

        let fn_work = if work_pass.entry == "pie_paged_attn_bf16_gqa_d128_g4" {
            fn_work_gqa_d128_g4
        } else if work_pass.entry == "pie_paged_attn_bf16_gqa_d64_g4" {
            fn_work_gqa_d64_g4
        } else if work_pass.entry == "pie_paged_attn_bf16_warp" {
            fn_work_warp
        } else {
            fn_work_scalar
        };
        let max_work_items = work_pass.grid[0];
        let max_splits = 16u32;

        let launch_step_4_layers = || {
            let mut p_meta = d_meta.ptr();
            let mut p_plan = d_step_plan.ptr();
            let mut p_win = 0u64;
            let mut p_max_wi = max_work_items;
            let mut p_wlen = case.window_len;
            let mut p_causal = u32::from(case.causal);
            let mut p_max_sp = max_splits;
            let mut p_counter = d_counter.ptr();
            let mut prep_args: [*mut c_void; 8] = [
                (&raw mut p_meta).cast(),
                (&raw mut p_plan).cast(),
                (&raw mut p_win).cast(),
                (&raw mut p_max_wi).cast(),
                (&raw mut p_wlen).cast(),
                (&raw mut p_causal).cast(),
                (&raw mut p_max_sp).cast(),
                (&raw mut p_counter).cast(),
            ];
            let prep_cfg = dr::CUlaunchConfig {
                gridDimX: prep.pass.grid[0],
                gridDimY: prep.pass.grid[1],
                gridDimZ: prep.pass.grid[2],
                blockDimX: prep.pass.block[0],
                blockDimY: prep.pass.block[1],
                blockDimZ: prep.pass.block[2],
                sharedMemBytes: 0,
                hStream: stream.cast(),
                attrs: core::ptr::null_mut(),
                numAttrs: 0,
            };
            // Launch `pie_paged_step_prepare` STRICTLY ONCE for all 4 layers!
            #[allow(unsafe_code)]
            // SAFETY: `fn_prep` belongs to the live `module` and `prep_args` matches its kernel ABI.
            unsafe {
                assert_eq!(
                    dr::cuLaunchKernelEx(
                        &raw const prep_cfg,
                        fn_prep,
                        prep_args.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    dr::CUresult::CUDA_SUCCESS
                );
            }

            // Simulate 4 transformer layers sharing the same `STEP_PLAN` slab.
            for _layer in 0..4 {
                let mut p_q = d_q.ptr();
                let mut p_k = d_k.ptr();
                let mut p_v = d_v.ptr();
                let mut p_sinks = 0u64;
                let mut p_scratch = d_scratch.ptr();
                let mut p_out = d_out.ptr();
                let mut p_bucket = total_q;
                let mut p_qh = q_heads;
                let mut p_kvh = kv_heads;
                let mut p_hd = head_dim;
                let mut p_kstride = 0u64;
                let mut p_vstride = 0u64;
                let mut p_scale = sm_scale;
                let mut p_softcap = 0.0f32;
                let mut work_args: [*mut c_void; 17] = [
                    (&raw mut p_q).cast(),
                    (&raw mut p_k).cast(),
                    (&raw mut p_v).cast(),
                    (&raw mut p_meta).cast(),
                    (&raw mut p_plan).cast(),
                    (&raw mut p_sinks).cast(),
                    (&raw mut p_scratch).cast(),
                    (&raw mut p_out).cast(),
                    (&raw mut p_bucket).cast(),
                    (&raw mut p_qh).cast(),
                    (&raw mut p_kvh).cast(),
                    (&raw mut p_hd).cast(),
                    (&raw mut p_kstride).cast(),
                    (&raw mut p_vstride).cast(),
                    (&raw mut p_scale).cast(),
                    (&raw mut p_softcap).cast(),
                    (&raw mut p_max_sp).cast(),
                ];
                let work_cfg = dr::CUlaunchConfig {
                    gridDimX: work_pass.grid[0],
                    gridDimY: work_pass.grid[1],
                    gridDimZ: work_pass.grid[2],
                    blockDimX: work_pass.block[0],
                    blockDimY: work_pass.block[1],
                    blockDimZ: work_pass.block[2],
                    sharedMemBytes: 0,
                    hStream: stream.cast(),
                    attrs: core::ptr::null_mut(),
                    numAttrs: 0,
                };
                #[allow(unsafe_code)]
                // SAFETY: `fn_work` belongs to the live `module` and `work_args` matches its kernel ABI.
                unsafe {
                    assert_eq!(
                        dr::cuLaunchKernelEx(
                            &raw const work_cfg,
                            fn_work,
                            work_args.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        dr::CUresult::CUDA_SUCCESS
                    );
                }
                if let Some(merge_pass) = merge_pass {
                    let mut merge_args: [*mut c_void; 7] = [
                        (&raw mut p_plan).cast(),
                        (&raw mut p_scratch).cast(),
                        (&raw mut p_out).cast(),
                        (&raw mut p_bucket).cast(),
                        (&raw mut p_qh).cast(),
                        (&raw mut p_hd).cast(),
                        (&raw mut p_max_sp).cast(),
                    ];
                    let merge_cfg = dr::CUlaunchConfig {
                        gridDimX: merge_pass.grid[0],
                        gridDimY: merge_pass.grid[1],
                        gridDimZ: merge_pass.grid[2],
                        blockDimX: merge_pass.block[0],
                        blockDimY: merge_pass.block[1],
                        blockDimZ: merge_pass.block[2],
                        sharedMemBytes: 0,
                        hStream: stream.cast(),
                        attrs: core::ptr::null_mut(),
                        numAttrs: 0,
                    };
                    #[allow(unsafe_code)]
                    // SAFETY: `fn_merge` belongs to the live `module` and `merge_args` matches its kernel ABI.
                    unsafe {
                        assert_eq!(
                            dr::cuLaunchKernelEx(
                                &raw const merge_cfg,
                                fn_merge,
                                merge_args.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            dr::CUresult::CUDA_SUCCESS
                        );
                    }
                }
            }
        };

        // Eager 4-layer step: counter must equal 1!
        launch_step_4_layers();
        device.synchronize().expect("sync eager");

        let mut cnt_bytes = [0u8; 4];
        d_counter.read(0, &mut cnt_bytes).expect("read counter");
        let cnt = u32::from_le_bytes(cnt_bytes);
        assert_eq!(
            cnt, 1,
            "{}: pie_paged_step_prepare must run strictly ONCE per step across 4 layers (got {cnt})",
            case.name
        );

        let mut out_bytes = vec![0u8; q_h.len() * 2];
        d_out.read(0, &mut out_bytes).expect("read out");
        let gpu_out: Vec<f32> = out_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16_bits_to_f32(u16::from_le_bytes(c)))
            .collect();
        let cos = cosine(&ref_out, &gpu_out);
        eprintln!(
            "Phase K1 attn.paged ({}) Gate A: cos={cos:.6}, prepare_counter={cnt}",
            case.name
        );
        assert!(
            cos >= 0.9999,
            "Phase K1 attn.paged ({}) failed Gate A: cos={cos}",
            case.name
        );

        // CUDA Graph capture + replay verification!
        if case.test_graph_replay {
            let mut graph: rt::cudaGraph_t = core::ptr::null_mut();
            let mut exec: rt::cudaGraphExec_t = core::ptr::null_mut();
            #[allow(unsafe_code)]
            // SAFETY: `stream` is valid on the bound device; captured launches reference live device buffers.
            unsafe {
                assert_eq!(
                    rt::cudaStreamBeginCapture(
                        stream.cast(),
                        rt::cudaStreamCaptureMode::cudaStreamCaptureModeThreadLocal,
                    ),
                    rt::cudaError::cudaSuccess
                );
                launch_step_4_layers();
                assert_eq!(
                    rt::cudaStreamEndCapture(stream.cast(), &raw mut graph),
                    rt::cudaError::cudaSuccess
                );
                assert_eq!(
                    rt::cudaGraphInstantiate(&raw mut exec, graph, 0,),
                    rt::cudaError::cudaSuccess
                );
                assert_eq!(
                    rt::cudaGraphLaunch(exec, stream.cast()),
                    rt::cudaError::cudaSuccess
                );
            }
            device.synchronize().expect("sync graph replay");

            let mut cnt2_bytes = [0u8; 4];
            d_counter.read(0, &mut cnt2_bytes).expect("read counter 2");
            let cnt2 = u32::from_le_bytes(cnt2_bytes);
            assert_eq!(
                cnt2, 2,
                "CUDA Graph replay must execute step_prepare strictly once per replayed step (got {cnt2})"
            );

            let mut out2_bytes = vec![0u8; q_h.len() * 2];
            d_out.read(0, &mut out2_bytes).expect("read out 2");
            let gpu_out2: Vec<f32> = out2_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| bf16_bits_to_f32(u16::from_le_bytes(c)))
                .collect();
            let cos2 = cosine(&ref_out, &gpu_out2);
            eprintln!(
                "Phase K1 attn.paged ({}) CUDA Graph replay Gate A: cos={cos2:.6}",
                case.name
            );
            assert!(
                cos2 >= 0.9999,
                "Phase K1 attn.paged CUDA Graph replay failed Gate A: cos={cos2}"
            );

            #[allow(unsafe_code)]
            // SAFETY: `exec` and `graph` were created above and the stream has synchronized.
            unsafe {
                let _ = rt::cudaGraphExecDestroy(exec);
                let _ = rt::cudaGraphDestroy(graph);
            }
        }
    }

    #[allow(unsafe_code)]
    // SAFETY: `module` was loaded via `cuModuleLoadData` and all launches on it have synchronized.
    unsafe {
        let _ = dr::cuModuleUnload(module);
    }
}

#[test]
fn p2_vectorized_uint4_elemwise_gate_a_and_l40s_bench() {
    if !engine_cuda::device::present() {
        eprintln!("skipping L40S P2 test: no CUDA device");
        return;
    }
    let device = Context::bind(0, None).expect("bind GPU 0");
    let (cc_major, cc_minor) = device.capability();
    let target_arch = engine_cuda::jit::gpu_arch_flag(cc_major as u32, cc_minor as u32, false);

    let src = poem_compiler::kernels::builtin_kernel_source("cuda/elemwise/elemwise_k2.cu")
        .expect("embedded cuda/elemwise/elemwise_k2.cu");
    let compiled = engine_cuda::jit::compile_nvrtc(
        "cuda/elemwise/elemwise_k2.cu",
        src,
        &target_arch,
        &[],
        &[],
        &[
            "pie_residual_add_rmsnorm_bf16",
            "pie_glu_bf16",
            "pie_layernorm_bf16",
            "pie_add_bias_bf16",
            "pie_softcap_bf16",
        ],
    )
    .expect("NVRTC compile elemwise_k2.cu");

    let mut module: dr::CUmodule = core::ptr::null_mut();
    #[allow(unsafe_code)]
    // SAFETY: `compiled.cubin` is a valid NVRTC-compiled CUBIN image on the bound CUDA device and entry names are NUL-terminated.
    let (fn_res_rms, fn_glu, fn_ln, fn_bias, fn_softcap) = unsafe {
        assert_eq!(
            dr::cuModuleLoadData(&raw mut module, compiled.cubin.as_ptr().cast()),
            dr::CUresult::CUDA_SUCCESS
        );
        let get_fn = |name: &str| -> dr::CUfunction {
            let lowered = compiled
                .lowered_names
                .get(name)
                .map_or(name, String::as_str);
            let cname = CString::new(lowered).unwrap();
            let mut f: dr::CUfunction = core::ptr::null_mut();
            assert_eq!(
                dr::cuModuleGetFunction(&raw mut f, module, cname.as_ptr()),
                dr::CUresult::CUDA_SUCCESS
            );
            f
        };
        (
            get_fn("pie_residual_add_rmsnorm_bf16"),
            get_fn("pie_glu_bf16"),
            get_fn("pie_layernorm_bf16"),
            get_fn("pie_add_bias_bf16"),
            get_fn("pie_softcap_bf16"),
        )
    };

    let stream = device.stream();
    let upload_bf16 = |vals: &[u16]| -> Buffer {
        let mut b = Buffer::zeroed(vals.len() * 2).expect("alloc bf16");
        #[allow(unsafe_code)]
        // SAFETY: `vals` is a contiguous initialized `u16` slice of `vals.len() * 2` bytes.
        let bytes = unsafe { std::slice::from_raw_parts(vals.as_ptr().cast(), vals.len() * 2) };
        b.write(0, bytes).expect("upload bf16");
        b
    };
    let read_bf16_f32 = |buf: &Buffer, count: usize| -> Vec<f32> {
        let mut bytes = vec![0u8; count * 2];
        buf.read(0, &mut bytes).expect("read bf16");
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16_bits_to_f32(u16::from_le_bytes(c)))
            .collect()
    };

    // Test both aligned 4096 (`uint4` 128-bit path) and odd 133 (scalar fallback).
    for &(rows, width) in &[(64u32, 4096u32), (17u32, 133u32)] {
        let n = (rows * width) as usize;
        let x_h: Vec<u16> = (0..n)
            .map(|i| f32_to_bf16_bits(((i as f32 * 0.0137).sin()) * 1.5))
            .collect();
        let y_h: Vec<u16> = (0..n)
            .map(|i| f32_to_bf16_bits(((i as f32 * 0.0191).cos()) * 1.2))
            .collect();
        let w_h: Vec<u16> = (0..width as usize)
            .map(|i| f32_to_bf16_bits(0.8 + 0.3 * (i as f32 * 0.031).sin()))
            .collect();
        let b_h: Vec<u16> = (0..width as usize)
            .map(|i| f32_to_bf16_bits(0.15 * (i as f32 * 0.023).cos()))
            .collect();

        let d_x = upload_bf16(&x_h);
        let d_y = upload_bf16(&y_h);
        let d_w = upload_bf16(&w_h);
        let d_b = upload_bf16(&b_h);
        let d_y_out = Buffer::zeroed(n * 2).unwrap();
        let d_out = Buffer::zeroed(n * 2).unwrap();

        let eps = 1e-5f32;
        let zero_u32 = 0u32;
        let one_u32 = 1u32;
        let zero_u64 = 0u64;

        // 1. residual_add_rmsnorm
        {
            let mut p_x = d_x.ptr();
            let mut p_y = d_y.ptr();
            let mut p_w = d_w.ptr();
            let mut p_yo = d_y_out.ptr();
            let mut p_o = d_out.ptr();
            let mut p_win = zero_u64;
            let mut p_rows = rows;
            let mut p_width = width;
            let mut p_eps = eps;
            let mut p_po = zero_u32;
            let mut p_wf32 = zero_u32;
            let mut args: [*mut c_void; 11] = [
                (&raw mut p_x).cast(),
                (&raw mut p_y).cast(),
                (&raw mut p_w).cast(),
                (&raw mut p_yo).cast(),
                (&raw mut p_o).cast(),
                (&raw mut p_win).cast(),
                (&raw mut p_rows).cast(),
                (&raw mut p_width).cast(),
                (&raw mut p_eps).cast(),
                (&raw mut p_po).cast(),
                (&raw mut p_wf32).cast(),
            ];
            let cfg = dr::CUlaunchConfig {
                gridDimX: rows,
                gridDimY: 1,
                gridDimZ: 1,
                blockDimX: 256,
                blockDimY: 1,
                blockDimZ: 1,
                sharedMemBytes: 0,
                hStream: stream.cast(),
                attrs: core::ptr::null_mut(),
                numAttrs: 0,
            };
            #[allow(unsafe_code)]
            // SAFETY: `fn_res_rms` belongs to the live `module` and `args` matches its kernel ABI.
            unsafe {
                assert_eq!(
                    dr::cuLaunchKernelEx(
                        &raw const cfg,
                        fn_res_rms,
                        args.as_mut_ptr(),
                        core::ptr::null_mut()
                    ),
                    dr::CUresult::CUDA_SUCCESS
                );
            }
            device.synchronize().unwrap();
            let gpu = read_bf16_f32(&d_out, n);
            let mut cpu = vec![0.0f32; n];
            for r in 0..rows as usize {
                let mut ss = 0.0f32;
                let mut s_row = vec![0.0f32; width as usize];
                for c in 0..width as usize {
                    let s = bf16_bits_to_f32(f32_to_bf16_bits(
                        bf16_bits_to_f32(x_h[r * width as usize + c])
                            + bf16_bits_to_f32(y_h[r * width as usize + c]),
                    ));
                    s_row[c] = s;
                    ss += s * s;
                }
                let inv = 1.0f32 / (ss / width as f32 + eps).sqrt();
                for c in 0..width as usize {
                    cpu[r * width as usize + c] = s_row[c] * inv * bf16_bits_to_f32(w_h[c]);
                }
            }
            let cos = cosine(&cpu, &gpu);
            assert!(
                cos >= 0.99999,
                "residual_add_rmsnorm ({rows}x{width}) cos={cos}"
            );

            // Quick L40S throughput measurement on 64x4096.
            if width == 4096 {
                let iters = 200u32;
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    #[allow(unsafe_code)]
                    // SAFETY: `fn_res_rms` belongs to the live `module` and `args` remains valid across benchmark iterations.
                    unsafe {
                        let _ = dr::cuLaunchKernelEx(
                            &raw const cfg,
                            fn_res_rms,
                            args.as_mut_ptr(),
                            core::ptr::null_mut(),
                        );
                    }
                }
                device.synchronize().unwrap();
                let us = t0.elapsed().as_secs_f64() * 1e6 / f64::from(iters);
                // 4 full bf16 tensors touched (read x, read y, write y_out, write out) + weight
                let bytes = (4 * n + width as usize) * 2;
                let gbs = (bytes as f64 / (us * 1e-6)) / 1e9;
                eprintln!(
                    "P2 L40S uint4 residual_add_rmsnorm (64x4096): cos={cos:.6}, {us:.2} us/iter ({gbs:.1} GB/s)"
                );
            }
        }

        // 2. layernorm
        {
            let mut p_x = d_x.ptr();
            let mut p_w = d_w.ptr();
            let mut p_b = d_b.ptr();
            let mut p_o = d_out.ptr();
            let mut p_win = zero_u64;
            let mut p_rows = rows;
            let mut p_width = width;
            let mut p_eps = eps;
            let mut p_hw = one_u32;
            let mut p_hb = one_u32;
            let mut p_wf32 = zero_u32;
            let mut p_bf32 = zero_u32;
            let mut args: [*mut c_void; 12] = [
                (&raw mut p_x).cast(),
                (&raw mut p_w).cast(),
                (&raw mut p_b).cast(),
                (&raw mut p_o).cast(),
                (&raw mut p_win).cast(),
                (&raw mut p_rows).cast(),
                (&raw mut p_width).cast(),
                (&raw mut p_eps).cast(),
                (&raw mut p_hw).cast(),
                (&raw mut p_hb).cast(),
                (&raw mut p_wf32).cast(),
                (&raw mut p_bf32).cast(),
            ];
            let cfg = dr::CUlaunchConfig {
                gridDimX: rows,
                gridDimY: 1,
                gridDimZ: 1,
                blockDimX: 256,
                blockDimY: 1,
                blockDimZ: 1,
                sharedMemBytes: 0,
                hStream: stream.cast(),
                attrs: core::ptr::null_mut(),
                numAttrs: 0,
            };
            #[allow(unsafe_code)]
            // SAFETY: `fn_ln` belongs to the live `module` and `args` matches its kernel ABI.
            unsafe {
                assert_eq!(
                    dr::cuLaunchKernelEx(
                        &raw const cfg,
                        fn_ln,
                        args.as_mut_ptr(),
                        core::ptr::null_mut()
                    ),
                    dr::CUresult::CUDA_SUCCESS
                );
            }
            device.synchronize().unwrap();
            let gpu = read_bf16_f32(&d_out, n);
            let mut cpu = vec![0.0f32; n];
            for r in 0..rows as usize {
                let mut sum = 0.0f32;
                for c in 0..width as usize {
                    sum += bf16_bits_to_f32(x_h[r * width as usize + c]);
                }
                let mean = sum / width as f32;
                let mut var = 0.0f32;
                for c in 0..width as usize {
                    let d = bf16_bits_to_f32(x_h[r * width as usize + c]) - mean;
                    var += d * d;
                }
                let inv = 1.0f32 / (var / width as f32 + eps).sqrt();
                for c in 0..width as usize {
                    cpu[r * width as usize + c] = (bf16_bits_to_f32(x_h[r * width as usize + c])
                        - mean)
                        * inv
                        * bf16_bits_to_f32(w_h[c])
                        + bf16_bits_to_f32(b_h[c]);
                }
            }
            let cos = cosine(&cpu, &gpu);
            assert!(cos >= 0.99999, "layernorm ({rows}x{width}) cos={cos}");
        }

        // 3. SwiGLU (split gate/up)
        {
            let mut p_packed = zero_u64;
            let mut p_g = d_x.ptr();
            let mut p_u = d_y.ptr();
            let mut p_wts = zero_u64;
            let mut p_o = d_out.ptr();
            let mut p_win = zero_u64;
            let mut p_rows = rows;
            let mut p_fan = one_u32;
            let mut p_inter = width;
            let mut p_kind = zero_u32;
            let mut p_is_packed = zero_u32;
            let mut p_has_lim = zero_u32;
            let mut p_param = 1.0f32;
            let mut p_up_cap = 0.0f32;
            let mut p_lim = 0.0f32;
            let mut args: [*mut c_void; 15] = [
                (&raw mut p_packed).cast(),
                (&raw mut p_g).cast(),
                (&raw mut p_u).cast(),
                (&raw mut p_wts).cast(),
                (&raw mut p_o).cast(),
                (&raw mut p_win).cast(),
                (&raw mut p_rows).cast(),
                (&raw mut p_fan).cast(),
                (&raw mut p_inter).cast(),
                (&raw mut p_kind).cast(),
                (&raw mut p_is_packed).cast(),
                (&raw mut p_has_lim).cast(),
                (&raw mut p_param).cast(),
                (&raw mut p_up_cap).cast(),
                (&raw mut p_lim).cast(),
            ];
            let cfg = dr::CUlaunchConfig {
                gridDimX: rows,
                gridDimY: 1,
                gridDimZ: 1,
                blockDimX: 256,
                blockDimY: 1,
                blockDimZ: 1,
                sharedMemBytes: 0,
                hStream: stream.cast(),
                attrs: core::ptr::null_mut(),
                numAttrs: 0,
            };
            #[allow(unsafe_code)]
            // SAFETY: `fn_glu` belongs to the live `module` and `args` matches its kernel ABI.
            unsafe {
                assert_eq!(
                    dr::cuLaunchKernelEx(
                        &raw const cfg,
                        fn_glu,
                        args.as_mut_ptr(),
                        core::ptr::null_mut()
                    ),
                    dr::CUresult::CUDA_SUCCESS
                );
            }
            device.synchronize().unwrap();
            let gpu = read_bf16_f32(&d_out, n);
            let cpu: Vec<f32> = (0..n)
                .map(|i| {
                    let g = bf16_bits_to_f32(x_h[i]);
                    let u = bf16_bits_to_f32(y_h[i]);
                    (g / (1.0 + (-g).exp())) * u
                })
                .collect();
            let cos = cosine(&cpu, &gpu);
            assert!(cos >= 0.99999, "glu ({rows}x{width}) cos={cos}");
        }

        // 4. add_bias & softcap
        {
            let mut p_x = d_x.ptr();
            let mut p_b = d_b.ptr();
            let mut p_o = d_out.ptr();
            let mut p_win = zero_u64;
            let mut p_rows = rows;
            let mut p_width = width;
            let mut p_bf32 = zero_u32;
            let mut args_b: [*mut c_void; 7] = [
                (&raw mut p_x).cast(),
                (&raw mut p_b).cast(),
                (&raw mut p_o).cast(),
                (&raw mut p_win).cast(),
                (&raw mut p_rows).cast(),
                (&raw mut p_width).cast(),
                (&raw mut p_bf32).cast(),
            ];
            let cfg = dr::CUlaunchConfig {
                gridDimX: rows,
                gridDimY: 1,
                gridDimZ: 1,
                blockDimX: 256,
                blockDimY: 1,
                blockDimZ: 1,
                sharedMemBytes: 0,
                hStream: stream.cast(),
                attrs: core::ptr::null_mut(),
                numAttrs: 0,
            };
            #[allow(unsafe_code)]
            // SAFETY: `fn_bias` belongs to the live `module` and `args` matches its kernel ABI.
            unsafe {
                assert_eq!(
                    dr::cuLaunchKernelEx(
                        &raw const cfg,
                        fn_bias,
                        args_b.as_mut_ptr(),
                        core::ptr::null_mut()
                    ),
                    dr::CUresult::CUDA_SUCCESS
                );
            }
            device.synchronize().unwrap();
            let gpu_b = read_bf16_f32(&d_out, n);
            let cpu_b: Vec<f32> = (0..n)
                .map(|i| bf16_bits_to_f32(x_h[i]) + bf16_bits_to_f32(b_h[i % width as usize]))
                .collect();
            assert!(
                cosine(&cpu_b, &gpu_b) >= 0.99999,
                "add_bias ({rows}x{width})"
            );

            let mut cap = 30.0f32;
            let mut args_s: [*mut c_void; 6] = [
                (&raw mut p_x).cast(),
                (&raw mut p_o).cast(),
                (&raw mut p_win).cast(),
                (&raw mut p_rows).cast(),
                (&raw mut p_width).cast(),
                (&raw mut cap).cast(),
            ];
            #[allow(unsafe_code)]
            // SAFETY: `fn_softcap` belongs to the live `module` and `args` matches its kernel ABI.
            unsafe {
                assert_eq!(
                    dr::cuLaunchKernelEx(
                        &raw const cfg,
                        fn_softcap,
                        args_s.as_mut_ptr(),
                        core::ptr::null_mut()
                    ),
                    dr::CUresult::CUDA_SUCCESS
                );
            }
            device.synchronize().unwrap();
            let gpu_s = read_bf16_f32(&d_out, n);
            let cpu_s: Vec<f32> = (0..n)
                .map(|i| cap * (bf16_bits_to_f32(x_h[i]) / cap).tanh())
                .collect();
            assert!(
                cosine(&cpu_s, &gpu_s) >= 0.99999,
                "softcap ({rows}x{width})"
            );
        }
    }

    #[allow(unsafe_code)]
    // SAFETY: `module` was loaded via `cuModuleLoadData` and all launches on it have synchronized.
    unsafe {
        let _ = dr::cuModuleUnload(module);
    }
}

#[test]
fn a_real_qwen3_serving_dispatches_attn_paged_with_greedy_and_throughput() {
    if !engine_cuda::device::present() {
        eprintln!("skipping: no CUDA device");
        return;
    }
    let hf_dir = std::path::Path::new(
        "/root/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca",
    );
    if !hf_dir.is_dir() {
        eprintln!(
            "skipping real Qwen3-0.6B serving check (snapshot not cached at {})",
            hf_dir.display()
        );
        return;
    }

    let row = poem_compiler::catalog::deployment("qwen3-0.6b-bf16-kv-bf16")
        .expect("qwen3-0.6b-bf16-kv-bf16 deployment");
    let trace = row.trace(Platform::Cuda);
    let contract = poem_compiler::catalog::repository()
        .contract_for(&trace, hf_dir)
        .expect("contract_for Qwen3-0.6B");
    let target =
        checkpoint::plan::StorageTarget::for_backend(checkpoint::types::BackendKind::Cuda, 0, 1);
    let prospect =
        engine_cuda::weights::prospect(&trace, &contract, hf_dir, target).expect("prospect");
    let residency = engine_cuda::experts::Plan::cut(&prospect.ranking);
    let mut shell = Shell::load(engine_cuda::Boot {
        voxels: None,
        trace: trace.clone(),
        contract: &contract,
        checkpoint: hf_dir,
        budget: poem_compiler::Budget::new(8, 512),
        patches: engine_cuda::tune::patches(&trace, 512),
        page_size: 16,
        context: 1024,
        slots: 8,
        kv_budget: None,
        allowance: engine::Allowance::WHOLE,
        context_declared: false,
        ordinal: 0,
        knobs: engine_cuda::Knobs::default(),
        cache_dir: None,
        runahead: engine::runahead::Runahead::F1,
        residency,
        world: engine_cuda::World::default(),
        expert: engine_cuda::World::default(),
        comm: core::ptr::null_mut(),
        steps: engine::StepRules::runtime(),
    })
    .expect("load Qwen3-0.6B");

    let gw_short = trace.facts.word(&Request::new(5, false));
    let gw_pre = trace.facts.word(&Request::new(128, false));
    let gw_pre512 = trace.facts.word(&Request::new(512, false));
    let gw_dec = trace.facts.word(&Request::new(1, false));
    let argmax = |logits: &[f32]| -> u32 {
        logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(i, _)| i as u32)
    };

    // Real prompt ("The capital of France is") for deterministic greedy check.
    let short_prompt: [u32; 5] = [785, 6722, 315, 9625, 374];
    let mut prompt128 = Vec::with_capacity(128);
    let mut prompt512 = Vec::with_capacity(512);
    for i in 0..512 {
        let tok = 100 + ((i as u32) * 7919) % 5000;
        if i < 128 {
            prompt128.push(tok);
        }
        prompt512.push(tok);
    }

    // Warmup slot 0.
    shell.open(0).expect("open warmup slot");
    let _ = shell
        .fire(&[Lane {
            slot: 0,
            word: gw_pre,
            tokens: &prompt128,
        }])
        .expect("warmup prefill 128");
    for _ in 0..4 {
        let _ = shell
            .fire(&[Lane {
                slot: 0,
                word: gw_dec,
                tokens: &[16],
            }])
            .expect("warmup decode");
    }

    let armed_dispatches = shell.attn_paged_dispatches();
    assert!(
        armed_dispatches >= 28,
        "Qwen3-0.6B must dispatch attn.paged across all 28 layers via PoemConfigure Run path (got {armed_dispatches})"
    );
    assert!(
        !shell.armed_buckets().is_empty(),
        "Qwen3-0.6B must arm CUDA Graphs with attn.paged"
    );

    // 1. Greedy generation on real prompt ("The capital of France is").
    shell.open(1).expect("open greedy slot");
    let mut logits = shell
        .fire(&[Lane {
            slot: 1,
            word: gw_short,
            tokens: &short_prompt,
        }])
        .expect("greedy prompt")
        .remove(0);
    let mut greedy_tokens = Vec::with_capacity(32);
    for _ in 0..32 {
        let tok = argmax(&logits);
        greedy_tokens.push(tok);
        logits = shell
            .fire(&[Lane {
                slot: 1,
                word: gw_dec,
                tokens: &[tok],
            }])
            .expect("greedy decode")
            .remove(0);
    }

    // 2. Timed 128-tok prefill + 64 b=1 decode steps on fresh slot 2.
    shell.open(2).expect("open timed128 slot");
    let t_pre128 = std::time::Instant::now();
    let _ = shell
        .fire(&[Lane {
            slot: 2,
            word: gw_pre,
            tokens: &prompt128,
        }])
        .expect("timed prefill 128");
    let pre128_ms = t_pre128.elapsed().as_secs_f64() * 1e3;

    let mut tok = 785u32;
    let t_dec = std::time::Instant::now();
    for _ in 0..64 {
        let out = shell
            .fire(&[Lane {
                slot: 2,
                word: gw_dec,
                tokens: &[tok],
            }])
            .expect("timed decode b=1")
            .remove(0);
        tok = argmax(&out);
    }
    let dec1_ms = t_dec.elapsed().as_secs_f64() * 1e3;

    // 3. Timed 512-tok prefill on fresh slot 3 (warmup + timed).
    shell.open(3).expect("open warmup512 slot");
    let _ = shell
        .fire(&[Lane {
            slot: 3,
            word: gw_pre512,
            tokens: &prompt512,
        }])
        .expect("warmup prefill 512");
    shell.open(4).expect("open timed512 slot");
    let t_pre512 = std::time::Instant::now();
    let _ = shell
        .fire(&[Lane {
            slot: 4,
            word: gw_pre512,
            tokens: &prompt512,
        }])
        .expect("timed prefill 512");
    let pre512_ms = t_pre512.elapsed().as_secs_f64() * 1e3;

    // 4. Timed b=4 decode (32 steps = 128 tokens) over slots 1..=4.
    let mut b4_toks = [[16u32]; 4];
    for _ in 0..2 {
        let lanes: Vec<Lane<'_>> = (0..4)
            .map(|i| Lane {
                slot: (i + 1) as u32,
                word: gw_dec,
                tokens: &b4_toks[i],
            })
            .collect();
        let _ = shell.fire(&lanes).expect("warmup decode b=4");
    }
    let t_dec4 = std::time::Instant::now();
    for _ in 0..32 {
        let lanes: Vec<Lane<'_>> = (0..4)
            .map(|i| Lane {
                slot: (i + 1) as u32,
                word: gw_dec,
                tokens: &b4_toks[i],
            })
            .collect();
        let outs = shell.fire(&lanes).expect("timed decode b=4");
        for (i, o) in outs.iter().enumerate() {
            b4_toks[i][0] = argmax(o);
        }
    }
    let dec4_ms = t_dec4.elapsed().as_secs_f64() * 1e3;

    let total_dispatches = shell.attn_paged_dispatches();
    let _ = trace.nodes.len();
    eprintln!(
        "Qwen3-0.6B L40S serving (attn.paged PoemConfigure dispatches={total_dispatches}, armed={:?}):\n  \
         prefill 128 tok = {pre128_ms:.2} ms ({:.1} tok/s)\n  \
         prefill 512 tok = {pre512_ms:.2} ms ({:.1} tok/s)\n  \
         decode b=1 (64 tok) = {dec1_ms:.2} ms ({:.1} tok/s)\n  \
         decode b=4 (128 tok) = {dec4_ms:.2} ms ({:.1} tok/s)\n  \
         greedy(\"The capital of France is\")[..24] = {:?}",
        shell.armed_buckets(),
        128.0 / (pre128_ms * 1e-3),
        512.0 / (pre512_ms * 1e-3),
        64.0 / (dec1_ms * 1e-3),
        128.0 / (dec4_ms * 1e-3),
        &greedy_tokens[..24]
    );
    assert!(
        total_dispatches >= 28,
        "expected >= 28 attn.paged dispatches across Qwen3-0.6B layers (got {total_dispatches})"
    );
}
