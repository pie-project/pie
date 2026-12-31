#![cfg(all(feature = "device", feature = "cuda"))]

//! Phase K0b Gate B End-to-End Parity Test on L40S GPU:
//! Verifies `--no-kernels` Reference Floor (`Knobs::no_kernels = true`, 0
//! `Binding::Pack` covers) against the single ground-truth `backend-cpu` oracle
//! across prefill + decode steps on `qwen3(layers=2,size=0p6b)` and `qwen4(size=micro)`
//! (a size the test adds),
//! asserting Gate B `min_row_cos >= 0.9995` (bf16).

use crate::common::cosine;
use std::collections::HashMap;
use std::path::Path;

use crate::common::fnv;
use backend_cuda::{Lane, Shell};
use poem::{Dtype, Platform, Request};
use poem_compiler::Budget;
use poem_ir::{Binding, Trace};

const CEILING: u32 = 256;
const CONTEXT: u32 = 128;
const PAGE: u32 = 16;

fn generate_weights(path: &Path, trace: &Trace) -> HashMap<String, Vec<f32>> {
    let mut writer = ztensor::Writer::create(path).expect("checkpoint writer");
    let mut planes: Vec<_> = trace.params.iter().collect();
    planes.sort_by(|a, b| a.name.cmp(&b.name));
    let mut host_map = HashMap::with_capacity(planes.len());

    for param in planes {
        let wide = match param.dtype {
            Dtype::Bf16 => false,
            Dtype::F32 => true,
            other => panic!("unexpected param dtype {other:?} for {}", param.name),
        };
        let count: usize = param.shape.iter().product::<u64>() as usize;
        let norm = crate::common::is_norm_plane(&param.name);
        let mut seed = fnv(&param.name);
        let mut bytes = Vec::with_capacity(count * if wide { 4 } else { 2 });
        let mut f32_vals = Vec::with_capacity(count);
        for _ in 0..count {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let unit = ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5;
            let raw = if norm { 1.0 + 0.05 * unit } else { 0.08 * unit };
            if wide {
                bytes.extend_from_slice(&raw.to_le_bytes());
                f32_vals.push(raw);
            } else {
                let bf16_bits = (raw.to_bits() >> 16) as u16;
                bytes.extend_from_slice(&bf16_bits.to_le_bytes());
                f32_vals.push(f32::from_bits(u32::from(bf16_bits) << 16));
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
        host_map.insert(param.name.clone(), f32_vals);
    }
    writer.finish().expect("finish checkpoint");
    host_map
}

/// Qwen 4's graph at toy widths, its layers the real model's kinds: a size
/// the test adds to the family's `SIZES`.
const QWEN4_MICRO: &str = r#"
SIZES["micro"] = struct(
    layers = 4,
    vocab = 256,
    hidden = 64,
    attn_every = 2,
    q_heads = 4,
    kv_heads = 2,
    head_dim = 64,
    rotary_dim = 16,
    theta = 10000000.0,
    yarn_native = 262144,
    k_heads = 2,
    v_heads = 4,
    k_dim = 16,
    v_dim = 16,
    conv_kernel = 4,
    streams = 4,
    lowrank = 16,
    experts = 8,
    top_k = 2,
    inter = 32,
    shared_inter = 32,
    ple_layer = 2,
    ple_heads_per_ngram = 2,
    ple_ngram = 3,
    ple_base_vocab = 1000,
    ple_divisible_by = 128,
    ple_split_parts = 128,
    ple_seed = 1234,
    ple_conv_kernel = 4,
    index_heads = 2,
    index_head_dim = 16,
    index_budget = 32,
    index_ratio = 4,
    eos = 3,
    norm_eps = 1e-6,
    mrope_sections = [4, 2, 2],
    draft_depth = 2,
    vision_depth = 1,
    vision_hidden = 64,
    vision_heads = 2,
    vision_inter = 128,
    vision_patch = 16,
    vision_temporal = 2,
    vision_merge = 2,
    vision_grid_side = 4,
    vision_theta = 10000.0,
    vision_norm_eps = 1e-6,
)
"#;

/// The trace of `qwen4(size=micro)`, [`QWEN4_MICRO`] added to the family
/// held in memory.
fn qwen4_micro() -> Trace {
    use poem_compiler::catalog::{Deployment, one_rank, open_spelled};
    let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let mut files = poem::star::shared_files(&models).expect("the shared files are read");
    let family = std::fs::read_to_string(models.join("qwen4.poem")).expect("the family is read");
    files.retain(|(name, _)| name != "qwen4.poem");
    files.push(("qwen4.poem".to_string(), family + QWEN4_MICRO));
    let source = poem::star::Source::files(files).expect("the files are held");
    let program =
        open_spelled(&source, "qwen4(size=micro)").unwrap_or_else(|why| panic!("{}", why.0));
    Deployment::of_target(program, one_rank(Dtype::Bf16, Dtype::Bf16))
        .unwrap_or_else(|why| panic!("{}", why.0))
        .trace(Platform::Cuda)
}

fn verify_model_gate_b(
    model_name: &str,
    base_trace: Trace,
    prompt: &[u32],
    next_tok: u32,
    min_e2e_cos: f64,
) {
    let scratch = tempfile::tempdir().expect("a scratch directory");
    let dir = scratch.path().to_path_buf();
    let ckpt = dir.join(format!("{model_name}.zt"));

    let weights = generate_weights(&ckpt, &base_trace);

    let source = ztensor::Source::open(&ckpt).expect("open checkpoint");
    let contract = poem::import::own_contract(&source, &base_trace.params, 1, Platform::Cuda)
        .expect("contract");
    drop(source);

    // 1. Run `--no-kernels` Reference Floor.
    let knobs = backend_cuda::Knobs {
        profiles: Some(dir.clone()),
        no_kernels: true,
        ..Default::default()
    };
    let mut shell = Shell::load(backend_cuda::Boot {
        knobs,
        ..crate::common::boot(
            base_trace.clone(),
            &contract,
            &ckpt,
            Budget::new(1, CEILING),
            CONTEXT,
            1,
        )
    })
    .unwrap_or_else(|e| panic!("{model_name}: --no-kernels Shell::load failed: {e}"));

    let pack_covers = shell
        .trace()
        .covers
        .iter()
        .filter(|c| {
            c.candidates
                .iter()
                .any(|cand| matches!(cand.binding, Binding::Pack(_)))
        })
        .count();
    assert_eq!(
        pack_covers, 0,
        "{model_name}: --no-kernels MUST attach 0 Binding::Pack covers"
    );

    let prefill_word = base_trace
        .facts
        .word(&Request::new(prompt.len() as u32, false));
    let decode_word = base_trace.facts.word(&Request::new(1, false));

    shell.open(0).expect("open slot 0");
    let gpu_prefill = shell
        .fire(&[Lane {
            slot: 0,
            word: prefill_word,
            tokens: prompt,
        }])
        .expect("gpu floor prefill")
        .remove(0);
    let gpu_decode = shell
        .fire(&[Lane {
            slot: 0,
            word: decode_word,
            tokens: &[next_tok],
        }])
        .expect("gpu floor decode")
        .remove(0);

    // 2. The host oracle.
    let mut oracle = backend_cpu::Forward::new(base_trace.clone(), None, &|name, count| {
        let plane = &weights[name];
        assert_eq!(plane.len(), count);
        plane.clone()
    })
    .unwrap_or_else(|why| panic!("{model_name}: the host loads: {why}"))
    .at_context(CONTEXT, PAGE);
    let mut at = 0;
    for (what, tokens, word, gpu) in [
        ("prefill", prompt, prefill_word, &gpu_prefill),
        ("decode", &[next_tok][..], decode_word, &gpu_decode),
    ] {
        let outs = (oracle.step(tokens, at, word))
            .unwrap_or_else(|why| panic!("{model_name}: the host's {what}: {why}"));
        at += tokens.len() as u32;
        let logits = outs.into_iter().find(|o| o.name == "logits");
        let Some(backend_cpu::forward::Values::F32(all)) = logits.map(|o| o.values) else {
            panic!("{model_name}: the host reads out no float logits");
        };
        let cos = cosine(gpu, &all[all.len() - gpu.len()..]);
        assert!(cos >= 0.9995, "{model_name} {what}: {cos} from the host's");
    }

    // 3. Full accelerated CUDA path vs `--no-kernels` Reference Floor (Gate A).
    let accel_knobs = backend_cuda::Knobs {
        profiles: Some(dir.clone()),
        no_kernels: false,
        ..Default::default()
    };
    let mut accel_shell = Shell::load(backend_cuda::Boot {
        knobs: accel_knobs,
        ..crate::common::boot(
            base_trace,
            &contract,
            &ckpt,
            Budget::new(1, CEILING),
            CONTEXT,
            1,
        )
    })
    .unwrap_or_else(|e| panic!("{model_name}: accelerated Shell::load failed: {e}"));
    accel_shell.open(0).expect("open accel slot 0");
    let accel_prefill = accel_shell
        .fire(&[Lane {
            slot: 0,
            word: prefill_word,
            tokens: prompt,
        }])
        .expect("gpu accel prefill")
        .remove(0);
    let accel_decode = accel_shell
        .fire(&[Lane {
            slot: 0,
            word: decode_word,
            tokens: &[next_tok],
        }])
        .expect("gpu accel decode")
        .remove(0);

    let gate_a_prefill = cosine(&gpu_prefill, &accel_prefill);
    let gate_a_decode = cosine(&gpu_decode, &accel_decode);
    assert!(
        gate_a_prefill >= min_e2e_cos,
        "{model_name} prefill failed Gate A (min_row_cos >= {min_e2e_cos}): got {gate_a_prefill}"
    );
    assert!(
        gate_a_decode >= min_e2e_cos,
        "{model_name} decode failed Gate A (min_row_cos >= {min_e2e_cos}): got {gate_a_decode}"
    );
}

#[test]
fn a_no_kernels_floor_matches_cpu_oracle_gate_b() {
    if !crate::common::require_device() {
        return;
    }
    let qwen3 = "qwen3(layers=2,size=0p6b)";
    let trace = poem_compiler::catalog::trace_of(qwen3, Dtype::Bf16, Dtype::Bf16, Platform::Cuda);
    verify_model_gate_b(qwen3, trace, &[7, 13, 19, 29], 41, 0.9999);
    verify_model_gate_b(
        "qwen4(size=micro)",
        qwen4_micro(),
        &[5, 11, 17, 23],
        37,
        0.999,
    );
}
