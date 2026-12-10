#![cfg(all(feature = "device", feature = "cuda"))]
//! End-to-end GPU PEFT verification on CUDA:
//! 1. `fused.lora_shrink_expand` cover vs `--no-kernels` uncovered primitive
//!    fallback vs `backend-cpu` reference oracle across:
//!    - standard LoRA (`alpha = None`)
//!    - scaled LoRA (`alpha != rank`)
//!    - DoRA post-scale (`dora` with `alpha != rank`)
//!    - pure IA3 (`ia3`)
//!    - lower-rank adapter (`r = 6 < bank_rank = 16`, zero-padded in slot)
//! 2. 16 concurrent distinct adapters + 1 plain lane in a single batched GPU
//!    fire (proving removal of the fixed 8-adapter compile-time cap).

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use crate::common::fnv;
use crate::common_encoder::contract_for;
use backend_cuda::{AdapterPlane, AdapterSource, Boot, Graphs, Lane, Seated, Shell};
use engine::fire::Readout;
use poem::star::{Deploy, Package};
use poem_compiler::Budget;
use poem_ir::{Dtype, Platform, Request, Trace};

const MODEL: &str = "peft-gpu-micro";
const VOCAB: u32 = 64;
const HIDDEN: u64 = 128;
const INTER: u64 = 256;
const BANK_RANK: u64 = 16;
const ACTIVE_RANK: u64 = 6;
const PROMPT: [u32; 6] = [5, 19, 31, 47, 11, 23];

fn peft_trace() -> Trace {
    let src = format!(
        r#"
load("//lib/peft.poem", "lora", "dora", "ia3")

SPECS = [spec(
    "{MODEL}",
    template = template("raw", stop = ["<eos>"]),
    tokenizer = tokenizer(markers = [["<eos>"]]),
    vocab = {VOCAB},
    layers = 1,
    hidden = {HIDDEN},
    inter = {INTER},
    schema = [schema(weights = dtype.bf16, kv = dtype.bf16)],
)]

def model(c, deploy):
    s = struct(
        embed = embed(c.vocab, c.hidden, dtype.bf16),
        layers = [
            struct(
                p_std = lora(linear(c.hidden, c.hidden, dtype.bf16), rank = {BANK_RANK}),
                p_scaled = dora(linear(c.hidden, c.hidden, dtype.bf16), rank = {BANK_RANK}, alpha = 24),
                p_ia3 = ia3(linear(c.hidden, c.inter, dtype.bf16)),
                p_down = linear(c.inter, c.hidden, dtype.bf16),
            )
        ],
        head = linear(c.hidden, c.vocab, dtype.bf16),
    )

    def forward(s, inputs):
        x = s.embed(inputs.tokens())
        for l in s.layers:
            x = l.p_std(x)
            x = l.p_scaled(x)
            x = l.p_down(ops.elemwise.silu(l.p_ia3(x)))
        output("logits", s.head(x))

    return module(s, forward)

def checkpoints(m):
    return []
"#
    );
    let files = [
        (
            "//lib/elemwise.poem",
            include_str!("../../../../models/lib/elemwise.poem"),
        ),
        (
            "//lib/peft.poem",
            include_str!("../../../../models/lib/peft.poem"),
        ),
        ("peft_gpu.poem", src.as_str()),
    ];
    let pkg = Package::new("peft_gpu_micro", &files).expect("peft gpu package loads");
    let deploy = Deploy {
        ..poem_compiler::catalog::one_rank(Dtype::Bf16, Dtype::Bf16)
    };
    pkg.trace(MODEL, &deploy, MODEL, Platform::Cuda)
        .expect("peft gpu traces")
}

fn write_weights(path: &Path, trace: &Trace) -> HashMap<String, Vec<f32>> {
    let mut writer = ztensor::Writer::create(path).expect("ztensor writer");
    let mut params: Vec<_> = trace.params.iter().collect();
    params.sort_by(|a, b| a.name.cmp(&b.name));
    let mut host = HashMap::with_capacity(params.len());
    for param in params {
        let count: usize = param.shape.iter().product::<u64>() as usize;
        let mut seed = fnv(&param.name);
        let mut bytes = Vec::with_capacity(count * 2);
        let mut vals = Vec::with_capacity(count);
        for _ in 0..count {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let unit = ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5;
            let raw = 0.35 * unit;
            let bf16 = crate::common::bf16_bits(raw);
            bytes.extend_from_slice(&bf16.to_le_bytes());
            vals.push(f32::from_bits(u32::from(bf16) << 16));
        }
        writer
            .add(
                param.name.as_str(),
                param.shape.clone(),
                ztensor::Leaf::BF16,
                &bytes,
            )
            .expect("write param");
        host.insert(param.name.clone(), vals);
    }
    writer.finish().expect("finish weights");
    host
}

type GpuPlanes = Vec<(String, Vec<u8>)>;
type CpuPlanes = BTreeMap<String, Vec<f32>>;

/// Builds bf16 bytes and matching quantized f32 values for an adapter with
/// effective rank `active_rank <= BANK_RANK` (zero-padded to `BANK_RANK`).
fn make_adapter_planes(trace: &Trace, tag: u32, active_rank: u64) -> (GpuPlanes, CpuPlanes) {
    let mut gpu_planes = Vec::with_capacity(trace.banks.len());
    let mut cpu_planes = BTreeMap::new();
    for bank in &trace.banks {
        let mut seed = fnv(&format!("adp-{tag}-{}", bank.name));
        let mut next_bf16 = |bias: f32, scale: f32| -> (u16, f32) {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let unit = ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5;
            let bf16 = crate::common::bf16_bits(bias + scale * unit);
            (bf16, f32::from_bits(u32::from(bf16) << 16))
        };
        let mut bytes = Vec::new();
        let mut vals = Vec::new();
        match bank.shape.as_slice() {
            &[r, c] if bank.name.ends_with(".lora_a") => {
                for row in 0..r {
                    for _col in 0..c {
                        let (bits, f) = if row < active_rank {
                            next_bf16(0.0, 0.45)
                        } else {
                            (0u16, 0.0f32)
                        };
                        bytes.extend_from_slice(&bits.to_le_bytes());
                        vals.push(f);
                    }
                }
            }
            &[r, c] if bank.name.ends_with(".lora_b") => {
                for _row in 0..r {
                    for col in 0..c {
                        let (bits, f) = if col < active_rank {
                            next_bf16(0.0, 0.45)
                        } else {
                            (0u16, 0.0f32)
                        };
                        bytes.extend_from_slice(&bits.to_le_bytes());
                        vals.push(f);
                    }
                }
            }
            &[d] if bank.name.ends_with(".scale") => {
                for _ in 0..d {
                    let (bits, f) = next_bf16(1.0, 0.35);
                    bytes.extend_from_slice(&bits.to_le_bytes());
                    vals.push(f);
                }
            }
            other => panic!("unexpected bank shape {other:?} for {}", bank.name),
        }
        gpu_planes.push((bank.name.clone(), bytes));
        cpu_planes.insert(bank.name.clone(), vals);
    }
    (gpu_planes, cpu_planes)
}

fn load_shell(trace: Trace, path: &Path, lanes: u32, no_kernels: bool) -> Shell {
    let contract = contract_for(&trace, path).expect("contract fits trace");
    Shell::load(Boot {
        knobs: backend_cuda::Knobs {
            pin: Some((Graphs::Off, None)),
            no_kernels,
            ..backend_cuda::Knobs::default()
        },
        ..crate::common::boot(trace, &contract, path, Budget::new(lanes, 256), 64, lanes)
    })
    .expect("shell loads")
}

fn bind_own(shell: &mut Shell, instance_id: u64, planes: &[(String, Vec<u8>)]) -> u32 {
    let borrowed: Vec<AdapterPlane<'_>> = planes
        .iter()
        .map(|(bank, bytes)| AdapterPlane {
            bank: bank.as_str(),
            bytes: bytes.as_slice(),
        })
        .collect();
    shell
        .bind_adapter(AdapterSource::Own {
            instance: engine::InstanceId(instance_id),
            planes: &borrowed,
        })
        .expect("bind adapter")
        .slot
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        dot += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn peft_cover_uncovered_fallback_cpu_parity_and_sixteen_concurrent_adapters() {
    if !backend_cuda::device::present() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let trace = peft_trace();
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("weights.zt");
    let host_weights = write_weights(&path, &trace);

    // 1. Parity: covered (`fused.lora_shrink_expand`) vs uncovered (`no_kernels`) vs `backend-cpu`.
    let (adp_gpu, adp_cpu) = make_adapter_planes(&trace, 101, ACTIVE_RANK);
    let mut covered_shell = load_shell(trace.clone(), &path, 24, false);
    let mut uncovered_shell = load_shell(trace.clone(), &path, 8, true);

    assert!(
        covered_shell.trace().covers.iter().any(|c| {
            c.candidates.iter().any(|cand| {
                cand.call
                    .as_ref()
                    .is_some_and(|call| call.symbol == "fused.lora_shrink_expand")
            })
        }),
        "default CUDA shell must annotate `fused.lora_shrink_expand` covers"
    );
    assert!(
        !uncovered_shell.trace().covers.iter().any(|c| {
            c.candidates.iter().any(|cand| {
                cand.call
                    .as_ref()
                    .is_some_and(|call| call.symbol == "fused.lora_shrink_expand")
            })
        }),
        "`no_kernels` shell must execute uncovered primitive fallback for LoRA"
    );

    let cov_id = bind_own(&mut covered_shell, 1, &adp_gpu);
    let uncov_id = bind_own(&mut uncovered_shell, 1, &adp_gpu);

    let word = |rows: u32, adapted: bool| {
        trace
            .facts
            .word(&Request::new(rows, false).adapted(adapted))
    };
    let fire_one = |shell: &mut Shell, slot: u32, adapter: Option<u32>| -> Vec<f32> {
        let seated = [Seated {
            adapter,
            ..Seated::of(Lane {
                slot,
                word: word(PROMPT.len() as u32, adapter.is_some()),
                tokens: &PROMPT,
            })
        }];
        shell
            .fire_rows(&seated, &[Readout::Last])
            .expect("gpu fire")
            .swap_remove(0)
    };

    let cov_plain = fire_one(&mut covered_shell, 0, None);
    let cov_adp = fire_one(&mut covered_shell, 1, Some(cov_id));
    let uncov_adp = fire_one(&mut uncovered_shell, 0, Some(uncov_id));

    let mut cpu = backend_cpu::Forward::new(trace.clone(), None, &|name, count| {
        let v = host_weights
            .get(name)
            .unwrap_or_else(|| panic!("missing host weight `{name}`"));
        assert_eq!(v.len(), count);
        v.clone()
    })
    .expect("cpu forward loads");
    cpu.bind_adapter(0, &adp_cpu).expect("cpu bind adapter");
    let cpu_outs = cpu
        .step_adapted(
            &PROMPT,
            0,
            word(PROMPT.len() as u32, true),
            &vec![0i32; PROMPT.len()],
        )
        .expect("cpu step_adapted");
    let cpu_all = match cpu_outs.into_iter().find(|o| o.name == "logits") {
        Some(backend_cpu::forward::Output {
            values: backend_cpu::forward::Values::F32(v),
            ..
        }) => v,
        _ => panic!("missing cpu logits"),
    };
    let cpu_last = &cpu_all[(PROMPT.len() - 1) * VOCAB as usize..];

    let cos_cov_cpu = cosine(&cov_adp, cpu_last);
    let cos_uncov_cpu = cosine(&uncov_adp, cpu_last);
    let cos_cov_uncov = cosine(&cov_adp, &uncov_adp);
    assert!(
        cos_cov_cpu >= 0.999,
        "covered GPU vs CPU cosine too low: {cos_cov_cpu}"
    );
    assert!(
        cos_uncov_cpu >= 0.999,
        "uncovered GPU vs CPU cosine too low: {cos_uncov_cpu}"
    );
    assert!(
        cos_cov_uncov >= 0.9995,
        "covered vs uncovered GPU cosine too low: {cos_cov_uncov}"
    );
    assert!(
        max_abs_diff(&cov_plain, &cov_adp) > 1e-2,
        "adapted output must visibly differ from plain output"
    );

    // 2. 16 concurrent distinct adapters + 1 plain lane in ONE batched GPU fire (proving >8 cap gone).
    const MANY: usize = 16;
    let mut ids = Vec::with_capacity(MANY);
    let mut solos = Vec::with_capacity(MANY);
    for i in 0..MANY {
        let rank = if i % 2 == 0 { BANK_RANK } else { ACTIVE_RANK };
        let (planes, _) = make_adapter_planes(&trace, 1000 + i as u32, rank);
        let id = bind_own(&mut covered_shell, 100 + i as u64, &planes);
        ids.push(id);
        solos.push(fire_one(&mut covered_shell, 2 + i as u32, Some(id)));
    }

    let mut seated = Vec::with_capacity(MANY + 1);
    seated.push(Seated {
        adapter: None,
        ..Seated::of(Lane {
            slot: 0,
            word: word(PROMPT.len() as u32, false),
            tokens: &PROMPT,
        })
    });
    for (i, &id) in ids.iter().enumerate() {
        seated.push(Seated {
            adapter: Some(id),
            ..Seated::of(Lane {
                slot: 2 + i as u32,
                word: word(PROMPT.len() as u32, true),
                tokens: &PROMPT,
            })
        });
    }
    let readouts = vec![Readout::Last; seated.len()];
    let batched = covered_shell
        .fire_rows(&seated, &readouts)
        .expect("16-adapter + plain batched fire succeeds");
    assert_eq!(batched.len(), MANY + 1);

    let plain_cos = cosine(&batched[0], &cov_plain);
    assert!(plain_cos >= 0.9999, "batched plain lane cosine {plain_cos}");
    for i in 0..MANY {
        let cos = cosine(&batched[1 + i], &solos[i]);
        assert!(
            cos >= 0.9995,
            "adapter {i} (slot {}) batched vs solo cosine {cos}",
            ids[i]
        );
        assert!(
            max_abs_diff(&batched[1 + i], &batched[0]) > 1e-2,
            "adapter {i} must differ from plain lane"
        );
        if i > 0 {
            assert!(
                max_abs_diff(&batched[1 + i], &batched[i]) > 1e-3,
                "adapter {i} must differ from adapter {}",
                i - 1
            );
        }
    }
}

fn peft_decoder_trace() -> Trace {
    let src = format!(
        r#"
load("//lib/elemwise.poem", "residual_add")
load("//lib/nn.poem", "attention", "rmsnorm", "swiglu")

SPECS = [spec(
    "peft-decoder-aba",
    template = template("raw", stop = ["<eos>"]),
    tokenizer = tokenizer(markers = [["<eos>"]]),
    vocab = {VOCAB},
    layers = 1,
    hidden = {HIDDEN},
    q_heads = 2,
    kv_heads = 2,
    head_dim = 64,
    inter = {INTER},
    theta = 10000.0,
    norm_eps = 1e-6,
    schema = [schema(weights = dtype.bf16, kv = dtype.bf16)],
)]

def model(c, deploy):
    kv = state([tokens, 2, c.kv_heads, c.head_dim], deploy.kv)
    s = struct(
        embed = embed(c.vocab, c.hidden, dtype.bf16),
        attn_norm = rmsnorm(c.hidden, eps = c.norm_eps),
        attn = attention(
            c.hidden, c.q_heads, c.kv_heads, c.head_dim,
            dtype.bf16, kv, c.theta, eps = c.norm_eps,
            qk_norm = "head", adapted = True,
        ),
        mlp_norm = rmsnorm(c.hidden, eps = c.norm_eps),
        mlp = swiglu(c.hidden, c.inter, dtype.bf16),
        final_norm = rmsnorm(c.hidden, eps = c.norm_eps),
        head = linear(c.hidden, c.vocab, dtype.bf16),
    )

    def forward(s, inputs):
        positions = inputs.positions()
        y = s.embed(inputs.tokens())
        y = residual_add(s.attn(s.attn_norm(y), inputs, positions), y)
        y = residual_add(s.mlp(s.mlp_norm(y)), y)
        x = ops.gather.rows(s.final_norm(y), inputs.readout_rows())
        output("logits", ops.linear.lm_head(x, s.head))

    return module(s, forward)

def checkpoints(m):
    return []
"#
    );
    let files = [
        (
            "//lib/elemwise.poem",
            include_str!("../../../../models/lib/elemwise.poem"),
        ),
        (
            "//lib/norm.poem",
            include_str!("../../../../models/lib/norm.poem"),
        ),
        (
            "//lib/peft.poem",
            include_str!("../../../../models/lib/peft.poem"),
        ),
        (
            "//lib/attn.poem",
            include_str!("../../../../models/lib/attn.poem"),
        ),
        (
            "//lib/mlp.poem",
            include_str!("../../../../models/lib/mlp.poem"),
        ),
        (
            "//lib/nn.poem",
            include_str!("../../../../models/lib/nn.poem"),
        ),
        ("peft_decoder_aba.poem", src.as_str()),
    ];
    let pkg = Package::new("peft_decoder_aba", &files).expect("peft decoder package loads");
    let deploy = Deploy {
        ..poem_compiler::catalog::one_rank(Dtype::Bf16, Dtype::Bf16)
    };
    pkg.trace(
        "peft-decoder-aba",
        &deploy,
        "peft-decoder-aba",
        Platform::Cuda,
    )
    .expect("peft decoder traces")
}
