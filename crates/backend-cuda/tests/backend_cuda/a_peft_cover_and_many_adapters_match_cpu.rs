#![cfg(all(feature = "device", feature = "cuda"))]
//! End-to-end GPU PEFT verification on CUDA:
//! 1. `fused.lora_shrink_expand` cover vs `--no-kernels` uncovered primitive
//!    fallback vs `backend-cpu` reference oracle across:
//!    - projections that keep their width and one that widens
//!    - lower-rank adapter (`r = 6 < bank_rank = 16`, zero-padded in slot)
//! 2. 16 concurrent distinct adapters + 1 plain lane in a single batched GPU
//!    fire (proving removal of the fixed 8-adapter compile-time cap).
//! 3. Adapters of a routed bank, a page an expert, beside a plain lane.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use crate::common::fnv;
use crate::common_encoder::contract_for;
use backend_cuda::{AdapterPlane, AdapterSource, Boot, Graphs, Lane, Seated, Shell};
use engine::fire::Readout;
use poem::star::{Knobs, Program, Source};
use poem_compiler::Budget;
use poem_compiler::testing;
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
s = struct(
    embed = embed({VOCAB}, {HIDDEN}, dtype.bf16),
    layers = [
        struct(
            p_in = linear({HIDDEN}, {HIDDEN}, dtype.bf16),
            p_out = linear({HIDDEN}, {HIDDEN}, dtype.bf16),
            p_up = linear({HIDDEN}, {INTER}, dtype.bf16),
            p_down = linear({INTER}, {HIDDEN}, dtype.bf16),
        )
    ],
    head = linear({HIDDEN}, {VOCAB}, dtype.bf16),
)

def forward(s, inputs):
    x = s.embed(inputs.tokens())
    for l in s.layers:
        x = l.p_in(x)
        x = l.p_out(x)
        x = l.p_down(ops.elemwise.silu(l.p_up(x)))
    output("logits", s.head(x))

def model():
    return program(s, forward)
"#
    );
    let knobs = Knobs {
        adapters: ["p_in", "p_out", "p_up"]
            .map(|leaf| (format!("layers.0.{leaf}"), BANK_RANK as u32))
            .into(),
        ..Knobs::default()
    };
    let source = Source::files([("peft_gpu.poem", src.as_str())]).unwrap();
    Program::open(&source, "peft_gpu.poem")
        .and_then(|p| p.trace(MODEL, Platform::Cuda, &knobs))
        .unwrap_or_else(|e| panic!("{e:#}"))
}

/// A small mixture of two layers, its adapters' places at the banks `placed` of
/// each.
fn routed_trace(placed: &[&str]) -> Trace {
    let deploy = poem::star::Deploy {
        layers: Some(2),
        ..poem_compiler::catalog::one_rank(Dtype::Bf16, Dtype::Bf16)
    };
    let model = format!(
        "qwen3_moe(vocab={VOCAB},hidden={HIDDEN},inter={INTER},q_heads=2,kv_heads=2,head_dim=64,\
         experts=6,top_k=2)"
    );
    let sites =
        (0..2).flat_map(|layer| placed.iter().map(move |at| format!("layers.{layer}.{at}")));
    let sites = sites.map(|path| (path, BANK_RANK as u32)).collect();
    poem_compiler::catalog::target(&model, deploy)
        .and_then(|model| model.adapting(sites).recorded(Platform::Cuda))
        .unwrap_or_else(|why| panic!("{}", why.0))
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
/// effective rank `active_rank <= BANK_RANK` (zero-padded to `BANK_RANK`), its
/// values spread over `spread`.
fn make_adapter_planes(
    trace: &Trace,
    tag: u32,
    active_rank: u64,
    spread: f32,
) -> (GpuPlanes, CpuPlanes) {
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
            // (an expert's page after another)
            &[ref pages @ .., r, c] if bank.name.ends_with(".lora_a") => {
                for row in 0..pages.iter().product::<u64>() * r {
                    for _col in 0..c {
                        let (bits, f) = if row % r < active_rank {
                            next_bf16(0.0, spread)
                        } else {
                            (0u16, 0.0f32)
                        };
                        bytes.extend_from_slice(&bits.to_le_bytes());
                        vals.push(f);
                    }
                }
            }
            &[ref pages @ .., r, c] if bank.name.ends_with(".lora_b") => {
                for _row in 0..pages.iter().product::<u64>() * r {
                    for col in 0..c {
                        let (bits, f) = if col < active_rank {
                            next_bf16(0.0, spread)
                        } else {
                            (0u16, 0.0f32)
                        };
                        bytes.extend_from_slice(&bits.to_le_bytes());
                        vals.push(f);
                    }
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
    shell_of(trace, path, lanes, no_kernels, Graphs::Off)
}

fn shell_of(trace: Trace, path: &Path, lanes: u32, no_kernels: bool, graphs: Graphs) -> Shell {
    let contract = contract_for(&trace, path).expect("contract fits trace");
    Shell::load(Boot {
        knobs: backend_cuda::Knobs {
            pin: Some((graphs, None)),
            no_kernels,
            // Its experts seated with the rest, so its bodies are recorded at
            // load.
            weights_held: matches!(graphs, Graphs::On),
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

#[test]
fn peft_cover_uncovered_fallback_cpu_parity_and_sixteen_concurrent_adapters() {
    if !crate::common::require_device() {
        return;
    }
    let trace = peft_trace();
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("weights.zt");
    let host_weights = write_weights(&path, &trace);

    // 1. Parity: covered (`fused.lora_shrink_expand`) vs uncovered (`no_kernels`) vs `backend-cpu`.
    let (adp_gpu, adp_cpu) = make_adapter_planes(&trace, 101, ACTIVE_RANK, 0.45);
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
        testing::worst(&cov_plain, &cov_adp) > 1e-2,
        "adapted output must visibly differ from plain output"
    );

    // 2. 16 concurrent distinct adapters + 1 plain lane in ONE batched GPU fire (proving >8 cap gone).
    const MANY: usize = 16;
    let mut ids = Vec::with_capacity(MANY);
    let mut solos = Vec::with_capacity(MANY);
    for i in 0..MANY {
        let rank = if i % 2 == 0 { BANK_RANK } else { ACTIVE_RANK };
        let (planes, _) = make_adapter_planes(&trace, 1000 + i as u32, rank, 0.45);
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
            testing::worst(&batched[1 + i], &batched[0]) > 1e-2,
            "adapter {i} must differ from plain lane"
        );
        if i > 0 {
            assert!(
                testing::worst(&batched[1 + i], &batched[i]) > 1e-3,
                "adapter {i} must differ from adapter {}",
                i - 1
            );
        }
    }
}

/// Lanes of two adapters of a mixture's experts and a plain one in one fire, over
/// a prompt and the decodes after it: each adapted lane answers as the CPU engine
/// does, the plain one as it does alone, bit for bit, and as a load without
/// places does. A served load records its decodes: they are replayed.
#[test]
fn an_adapter_corrects_each_expert_beside_a_plain_lane() {
    let (plain, trace) = (routed_trace(&[]), routed_trace(&["gate", "up", "down"]));
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("weights.zt");
    let host = write_weights(&path, &trace);
    let mut cpu = backend_cpu::Forward::new(trace.clone(), None, &|name, _| host[name].clone())
        .expect("the host loads");
    let adapters = [(0, BANK_RANK), (1, ACTIVE_RANK)].map(|(slot, rank)| {
        let (planes, held) = make_adapter_planes(&trace, 7 + slot as u32, rank, 2.0);
        cpu.bind_adapter(slot, &held).expect("the host binds it");
        planes
    });
    let word = |rows: usize, adapted: bool| {
        let request = Request::new(rows as u32, false).adapted(adapted);
        trace.facts.word(&request)
    };
    // The prompt, and then a token at a time.
    let steps = [0..3, 3..4, 4..5, 5..6];
    let own = steps.clone().map(|step| {
        [0, 1].map(|slot| {
            let heard = &PROMPT[..step.end];
            let routes = vec![slot; heard.len()];
            let outs = cpu.step_adapted(heard, 0, word(heard.len(), true), &routes);
            let mut outs = outs.expect("the host runs").into_iter();
            match outs.find(|out| out.name == "logits").map(|out| out.values) {
                Some(backend_cpu::forward::Values::F32(v)) => {
                    v[v.len() - VOCAB as usize..].to_vec()
                }
                _ => panic!("no logits"),
            }
        })
    });
    for [first, second] in &own {
        let near = cosine(first, second);
        assert!(near < 0.99, "the adapters are told apart: {near}");
    }
    if !crate::common::require_device() {
        return;
    }
    for graphs in [Graphs::On, Graphs::Off] {
        let mut bare = shell_of(plain.clone(), &path, 4, false, graphs);
        let mut shell = shell_of(trace.clone(), &path, 4, false, graphs);
        let [first, second] = [0, 1].map(|at| bind_own(&mut shell, 1 + at as u64, &adapters[at]));
        let pages: Vec<Vec<u32>> = (0..4).map(|slot| vec![slot]).collect();
        for slot in 0..4 {
            shell.open(slot).expect("a slot opens");
        }
        bare.open(0).expect("a slot opens");
        for (step, own) in steps.iter().cloned().zip(&own) {
            let last = |shell: &mut Shell, lanes: &[(u32, Option<u32>)]| {
                let tokens = &PROMPT[step.clone()];
                let seated: Vec<Seated<'_>> = (lanes.iter())
                    .map(|&(slot, adapter)| Seated {
                        pages: &pages[slot as usize],
                        held: Some(step.start as u32),
                        adapter,
                        ..Seated::of(Lane {
                            slot,
                            word: word(tokens.len(), adapter.is_some()),
                            tokens,
                        })
                    })
                    .collect();
                let hits = shell.body_stats().tally.hits;
                let rows = shell.fire_rows(&seated, &vec![Readout::Last; lanes.len()]);
                if tokens.len() == 1 {
                    let replayed = shell.body_stats().tally.hits > hits;
                    let served = matches!(graphs, Graphs::On);
                    assert_eq!(
                        replayed,
                        served,
                        "{step:?}: {lanes:?}, replayed of {:?}",
                        shell.armed_buckets()
                    );
                }
                rows.expect("it fires")
            };
            let without = last(&mut bare, &[(0, None)]).swap_remove(0);
            let alone = last(&mut shell, &[(0, None)]).swap_remove(0);
            let beside = last(
                &mut shell,
                &[(1, Some(first)), (2, None), (3, Some(second))],
            );
            assert_eq!(beside[1], alone, "{graphs:?} {step:?}: bit for bit");
            for (got, want, least) in [
                (&alone, &without, 0.9999),
                (&beside[0], &own[0], 0.999),
                (&beside[2], &own[1], 0.999),
            ] {
                let near = cosine(got, want);
                assert!(near >= least, "{graphs:?} {step:?}: {near} of {least}");
            }
            // (another's correction, or none, would land further by far)
            for (got, other) in [
                (&beside[0], &own[1]),
                (&beside[2], &own[0]),
                (&beside[0], &alone),
            ] {
                let near = cosine(got, other);
                assert!(
                    near < 0.99,
                    "{graphs:?} {step:?}: corrected as another, {near}"
                );
            }
        }
    }
}
