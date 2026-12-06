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
        ("//lib/elemwise.poem", include_str!("../../../../models/lib/elemwise.poem")),
        ("//lib/norm.poem", include_str!("../../../../models/lib/norm.poem")),
        ("//lib/peft.poem", include_str!("../../../../models/lib/peft.poem")),
        ("//lib/attn.poem", include_str!("../../../../models/lib/attn.poem")),
        ("//lib/mlp.poem", include_str!("../../../../models/lib/mlp.poem")),
        ("//lib/nn.poem", include_str!("../../../../models/lib/nn.poem")),
        ("peft_decoder_aba.poem", src.as_str()),
    ];
    let pkg = Package::new("peft_decoder_aba", &files).expect("peft decoder package loads");
    let deploy = Deploy {
        ..poem_compiler::catalog::one_rank(Dtype::Bf16, Dtype::Bf16)
    };
    pkg.trace("peft-decoder-aba", &deploy, "peft-decoder-aba", Platform::Cuda)
        .expect("peft decoder traces")
}

/// Regression: replay the SAME captured CUDA graph body with
/// adapter A, then adapter B, then adapter A again (for both multi-token prefill
/// padded to octave bucket 8 and 1-token decode at bucket 1, plus mixed plain+adapted
/// decode at bucket 2), verifying zero eager fallback and exact parity with
/// `Graphs::Off` eager execution plus bit-identical A1 == A2 repeatability.
#[test]
fn captured_graph_replay_adapter_a_then_b_then_a_matches_eager() {
    if !backend_cuda::device::present() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let trace = peft_decoder_trace();
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("weights_aba.zt");
    let _ = write_weights(&path, &trace);

    let contract = contract_for(&trace, &path).expect("contract fits trace");
    // Include non-power-of-two bucket `6` so 6-token adapted prefill exercises
    // octave-rung padding up to bucket 8 with padding rows routed to adapter -1.
    let mut budget = Budget::new(8, 256);
    budget.buckets = vec![1, 2, 4, 6, 8, 16, 32, 64, 128, 256];
    let mut graph_shell = Shell::load(Boot {
        knobs: backend_cuda::Knobs {
            pin: Some((Graphs::On, None)),
            weights: backend_cuda::WeightPin::Dense,
            ..backend_cuda::Knobs::default()
        },
        ..crate::common::boot(trace.clone(), &contract, &path, budget.clone(), 64, 8)
    })
    .expect("graph-captured shell loads");
    let mut eager_shell = Shell::load(Boot {
        knobs: backend_cuda::Knobs {
            pin: Some((Graphs::Off, None)),
            weights: backend_cuda::WeightPin::Dense,
            ..backend_cuda::Knobs::default()
        },
        ..crate::common::boot(trace.clone(), &contract, &path, budget, 64, 8)
    })
    .expect("eager shell loads");

    for slot in 0..8u32 {
        graph_shell.open(slot).expect("graph slot opens");
        eager_shell.open(slot).expect("eager slot opens");
    }

    let (planes_a, _) = make_adapter_planes(&trace, 201, BANK_RANK);
    let (planes_b, _) = make_adapter_planes(&trace, 202, BANK_RANK);
    let g_id_a = bind_own(&mut graph_shell, 1, &planes_a);
    let g_id_b = bind_own(&mut graph_shell, 2, &planes_b);
    let e_id_a = bind_own(&mut eager_shell, 1, &planes_a);
    let e_id_b = bind_own(&mut eager_shell, 2, &planes_b);
    assert_ne!(g_id_a, g_id_b, "adapters A and B must occupy distinct adapter ids");

    let word = |rows: u32, adapted: bool| {
        trace
            .facts
            .word(&Request::new(rows, false).adapted(adapted))
    };

    let pages_of = |slot: u32| -> [u32; 4] {
        let base = slot * 4;
        [base, base + 1, base + 2, base + 3]
    };

    let fire_one = |shell: &mut Shell, slot: u32, adapter: Option<u32>, tokens: &[u32]| -> Vec<f32> {
        let pages = pages_of(slot);
        let seated = [Seated {
            adapter,
            pages: &pages,
            ..Seated::of(Lane {
                slot,
                word: word(tokens.len() as u32, adapter.is_some()),
                tokens,
            })
        }];
        shell
            .fire_rows(&seated, &[Readout::Last])
            .expect("gpu fire")
            .swap_remove(0)
    };

    // 1) Multi-token prefill (6 tokens -> padded to octave bucket 8): A -> B -> A
    {
        let eager_before = graph_shell.tallied(engine::live::Tally::Eager);
        let hits_before = graph_shell.body_stats().tally.hits;

        let g_a1 = fire_one(&mut graph_shell, 0, Some(g_id_a), &PROMPT);
        let key_a1 = graph_shell.replayed_body().cloned().unwrap_or_else(|| {
            panic!(
                "prefill A1 replays graph: stats={:?} eager={} unrec={}",
                graph_shell.body_stats(),
                graph_shell.tallied(engine::live::Tally::Eager),
                graph_shell.tallied(engine::live::Tally::Unrecorded),
            )
        });
        let g_b = fire_one(&mut graph_shell, 1, Some(g_id_b), &PROMPT);
        let key_b = graph_shell.replayed_body().cloned().expect("prefill B replays graph");
        let g_a2 = fire_one(&mut graph_shell, 2, Some(g_id_a), &PROMPT);
        let key_a2 = graph_shell.replayed_body().cloned().expect("prefill A2 replays graph");

        assert_eq!(graph_shell.tallied(engine::live::Tally::Eager) - eager_before, 0);
        assert_eq!(graph_shell.body_stats().tally.hits - hits_before, 3);
        assert_eq!(key_a1, key_b, "prefill A and B must replay the SAME captured graph body");
        assert_eq!(key_a1, key_a2, "prefill A1 and A2 must replay the SAME captured graph body");

        let e_a1 = fire_one(&mut eager_shell, 0, Some(e_id_a), &PROMPT);
        let e_b = fire_one(&mut eager_shell, 1, Some(e_id_b), &PROMPT);
        let e_a2 = fire_one(&mut eager_shell, 2, Some(e_id_a), &PROMPT);

        assert!(max_abs_diff(&g_a1, &g_b) > 1e-2, "prefill A and B must differ");
        assert_eq!(g_a1, g_a2, "prefill A1 and A2 must be bit-identical after switching through B");
        assert!(max_abs_diff(&g_a1, &e_a1) <= 1e-3 && cosine(&g_a1, &e_a1) >= 0.99999);
        assert!(max_abs_diff(&g_b, &e_b) <= 1e-3 && cosine(&g_b, &e_b) >= 0.99999);
        assert!(max_abs_diff(&g_a2, &e_a2) <= 1e-3 && cosine(&g_a2, &e_a2) >= 0.99999);
    }

    // 2) Single-token decode (1 token at bucket 1, continuing slots 0/1/2): A -> B -> A
    {
        let dec = [7u32];
        let eager_before = graph_shell.tallied(engine::live::Tally::Eager);
        let hits_before = graph_shell.body_stats().tally.hits;

        let g_a1 = fire_one(&mut graph_shell, 0, Some(g_id_a), &dec);
        let key_a1 = graph_shell.replayed_body().cloned().expect("decode A1 replays graph");
        let g_b = fire_one(&mut graph_shell, 1, Some(g_id_b), &dec);
        let key_b = graph_shell.replayed_body().cloned().expect("decode B replays graph");
        let g_a2 = fire_one(&mut graph_shell, 2, Some(g_id_a), &dec);
        let key_a2 = graph_shell.replayed_body().cloned().expect("decode A2 replays graph");

        assert_eq!(graph_shell.tallied(engine::live::Tally::Eager) - eager_before, 0);
        assert_eq!(graph_shell.body_stats().tally.hits - hits_before, 3);
        assert_eq!(key_a1, key_b, "decode A and B must replay the SAME captured graph body");
        assert_eq!(key_a1, key_a2, "decode A1 and A2 must replay the SAME captured graph body");

        let e_a1 = fire_one(&mut eager_shell, 0, Some(e_id_a), &dec);
        let e_b = fire_one(&mut eager_shell, 1, Some(e_id_b), &dec);
        let e_a2 = fire_one(&mut eager_shell, 2, Some(e_id_a), &dec);

        assert!(max_abs_diff(&g_a1, &g_b) > 1e-2, "decode A and B must differ");
        assert_eq!(g_a1, g_a2, "decode A1 and A2 must be bit-identical after switching through B");
        assert!(max_abs_diff(&g_a1, &e_a1) <= 1e-3 && cosine(&g_a1, &e_a1) >= 0.99999);
        assert!(max_abs_diff(&g_b, &e_b) <= 1e-3 && cosine(&g_b, &e_b) >= 0.99999);
        assert!(max_abs_diff(&g_a2, &e_a2) <= 1e-3 && cosine(&g_a2, &e_a2) >= 0.99999);
    }

    // 3) Mixed plain + adapted 2-lane decode in ONE captured CUDA graph (plain+A, plain+B, plain+A)
    {
        // Prefill plain slot 3 first on both shells so it has matching KV state.
        let _ = fire_one(&mut graph_shell, 3, None, &PROMPT);
        let _ = fire_one(&mut eager_shell, 3, None, &PROMPT);
        let _ = fire_one(&mut graph_shell, 3, None, &[7u32]);
        let _ = fire_one(&mut eager_shell, 3, None, &[7u32]);

        let fire_mix = |shell: &mut Shell, ad_slot: u32, ad_id: u32, tok: u32| -> Vec<Vec<f32>> {
            let p_plain = pages_of(3);
            let p_ad = pages_of(ad_slot);
            let t = [tok];
            let seated = [
                Seated {
                    adapter: None,
                    pages: &p_plain,
                    ..Seated::of(Lane {
                        slot: 3,
                        word: word(1, false),
                        tokens: &t,
                    })
                },
                Seated {
                    adapter: Some(ad_id),
                    pages: &p_ad,
                    ..Seated::of(Lane {
                        slot: ad_slot,
                        word: word(1, true),
                        tokens: &t,
                    })
                },
            ];
            shell
                .fire_rows(&seated, &[Readout::Last, Readout::Last])
                .expect("mixed plain+adapted decode fire")
        };

        let eager_before = graph_shell.tallied(engine::live::Tally::Eager);
        let hits_before = graph_shell.body_stats().tally.hits;
        let gm_a = fire_mix(&mut graph_shell, 0, g_id_a, 13);
        let gm_b = fire_mix(&mut graph_shell, 1, g_id_b, 13);
        let em_a = fire_mix(&mut eager_shell, 0, e_id_a, 13);
        let em_b = fire_mix(&mut eager_shell, 1, e_id_b, 13);

        assert_eq!(graph_shell.tallied(engine::live::Tally::Eager) - eager_before, 0);
        assert_eq!(graph_shell.body_stats().tally.hits - hits_before, 2);
        assert!(max_abs_diff(&gm_a[0], &em_a[0]) <= 1e-3 && cosine(&gm_a[0], &em_a[0]) >= 0.99999);
        assert!(max_abs_diff(&gm_a[1], &em_a[1]) <= 1e-3 && cosine(&gm_a[1], &em_a[1]) >= 0.99999);
        assert!(max_abs_diff(&gm_b[0], &em_b[0]) <= 1e-3 && cosine(&gm_b[0], &em_b[0]) >= 0.99999);
        assert!(max_abs_diff(&gm_b[1], &em_b[1]) <= 1e-3 && cosine(&gm_b[1], &em_b[1]) >= 0.99999);
        assert!(max_abs_diff(&gm_a[1], &gm_b[1]) > 1e-2, "mixed adapted lane A vs B must differ");
    }

    // 4) Slotted landing overlap + concurrent 3-lane (plain + A + B) captured graph replay:
    //    If adapter A's idle landing on slots [0, 1] is partially overlapped by adapter B landing
    //    on slots [1, 2], `active_landings` MUST detect the overlap on slot 1 and evict idle A
    //    instead of silently overwriting slot 1 and letting A's fast-path reuse corrupted weights.
    {
        let ad_spc = graph_shell
            .chunk_facts()
            .expect("chunk_facts")
            .shapes
            .iter()
            .find(|s| s.role == engine::chunk::SlotRole::Adapter)
            .expect("adapter shape in chunk_facts")
            .slots_per_chunk;
        // Pick a non-null chunk (chunk 20 is clear of reserved/KV chunks in this 43-chunk pool).
        let base = 20 * ad_spc;
        let slots_a = [base, base + 1];
        let slots_b = [base + 1, base + 2];
        let slots_a_fresh = [base + 3, base + 4];
        let ch_a = vec![engine::ChannelId(100), engine::ChannelId(101)];
        let ch_b = vec![engine::ChannelId(200), engine::ChannelId(201)];
        let inst_a1 = engine::InstanceId(1001);
        let inst_b1 = engine::InstanceId(1002);
        let inst_a2 = engine::InstanceId(1003);

        let id_a1 = graph_shell
            .land_adapter(inst_a1, &slots_a, planes_a.clone(), ch_a.clone())
            .expect("land A on slots_a");
        // Detach A1 while channels ch_a stay open -> landing A stays idle & pinned.
        graph_shell.detach_adapter(inst_a1);

        // Land B on partially overlapping slots_b (slots_b[0] != slots_a[0]).
        let id_b1 = graph_shell
            .land_adapter(inst_b1, &slots_b, planes_b.clone(), ch_b.clone())
            .expect("land B on partially overlapping slots_b");

        // Fast-path reuse of A on slots_a MUST fail (return None) because slot base+1 was
        // overwritten by B, so re-landing A on disjoint slots_a_fresh uploads clean A weights.
        let id_a2 = match graph_shell.attach_existing_adapter(inst_a2, &slots_a, &ch_a) {
            Some(stale_id) => stale_id,
            None => graph_shell
                .land_adapter(inst_a2, &slots_a_fresh, planes_a.clone(), ch_a.clone())
                .expect("re-land A on disjoint slots_a_fresh"),
        };
        let _ = id_a1;

        // Fire concurrent 3-lane batch (plain + A + B) in ONE captured CUDA graph (bucket 4).
        let p_plain = pages_of(3);
        let p_a = pages_of(0);
        let p_b = pages_of(1);
        let t = [19u32];
        let g_seated = [
            Seated {
                adapter: None,
                pages: &p_plain,
                ..Seated::of(Lane { slot: 3, word: word(1, false), tokens: &t })
            },
            Seated {
                adapter: Some(id_a2),
                pages: &p_a,
                ..Seated::of(Lane { slot: 0, word: word(1, true), tokens: &t })
            },
            Seated {
                adapter: Some(id_b1),
                pages: &p_b,
                ..Seated::of(Lane { slot: 1, word: word(1, true), tokens: &t })
            },
        ];
        let e_seated = [
            Seated {
                adapter: None,
                pages: &p_plain,
                ..Seated::of(Lane { slot: 3, word: word(1, false), tokens: &t })
            },
            Seated {
                adapter: Some(e_id_a),
                pages: &p_a,
                ..Seated::of(Lane { slot: 0, word: word(1, true), tokens: &t })
            },
            Seated {
                adapter: Some(e_id_b),
                pages: &p_b,
                ..Seated::of(Lane { slot: 1, word: word(1, true), tokens: &t })
            },
        ];
        let g_out = graph_shell
            .fire_rows(&g_seated, &[Readout::Last, Readout::Last, Readout::Last])
            .expect("3-lane graph fire");
        let e_out = eager_shell
            .fire_rows(&e_seated, &[Readout::Last, Readout::Last, Readout::Last])
            .expect("3-lane eager fire");
        for (idx, name) in [(0, "plain"), (1, "adapter_A"), (2, "adapter_B")] {
            let diff = max_abs_diff(&g_out[idx], &e_out[idx]);
            let cos = cosine(&g_out[idx], &e_out[idx]);
            assert!(
                diff <= 1e-3 && cos >= 0.99999,
                "3-lane concurrent {name} diverged from eager (diff={diff}, cos={cos})"
            );
        }
        graph_shell.detach_adapter(inst_a2);
        graph_shell.detach_adapter(inst_b1);
    }
}
