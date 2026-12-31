#![cfg(all(feature = "device", feature = "cuda"))]
//! Adapters of a routed bank, a page an expert, beside a plain lane, and more
//! adapters in one fire than a kernel once had places for.

use crate::common::{contract_for, cosine};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use crate::common::fnv;
use backend_cuda::{AdapterPlane, AdapterSource, Boot, Graphs, Lane, Seated, Shell};
use engine::fire::Readout;
use poem::star::{Knobs, Program, Source};
use poem_compiler::Budget;
use poem_ir::{Dtype, Platform, Request, Trace};

const VOCAB: u32 = 64;
const HIDDEN: u64 = 128;
const INTER: u64 = 256;
const BANK_RANK: u64 = 16;
const ACTIVE_RANK: u64 = 6;
const PROMPT: [u32; 6] = [5, 19, 31, 47, 11, 23];

/// Three projections with an adapter's place each, one of them widening.
fn dense_trace() -> Trace {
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
        .and_then(|p| p.trace("peft-gpu-micro", Platform::Cuda, &knobs))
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

/// Sixteen adapters, no two alike, and a plain lane share one fire of the
/// kernel that corrects dense projections: each answers as it does alone, and
/// not as its neighbour.
#[test]
fn sixteen_adapters_share_one_fire() {
    if !crate::common::require_device() {
        return;
    }
    const MANY: usize = 16;
    let trace = dense_trace();
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("weights.zt");
    write_weights(&path, &trace);
    let mut shell = shell_of(trace.clone(), &path, MANY as u32 + 1, false, Graphs::Off);
    let kernel = |cover: &poem_ir::Cover| {
        (cover
            .candidates
            .iter()
            .filter_map(|cand| cand.call.as_ref()))
        .any(|call| call.symbol == "fused.lora_shrink_expand")
    };
    assert!(
        shell.trace().covers.iter().any(kernel),
        "one kernel corrects"
    );
    let mut lanes = vec![None];
    for at in 0..MANY {
        let rank = [BANK_RANK, ACTIVE_RANK][at % 2];
        let (planes, _) = make_adapter_planes(&trace, 1000 + at as u32, rank, 0.45);
        lanes.push(Some(bind_own(&mut shell, 100 + at as u64, &planes)));
    }
    let fire = |shell: &mut Shell, lanes: &[(u32, Option<u32>)]| {
        let seated: Vec<Seated<'_>> = (lanes.iter())
            .map(|&(slot, adapter)| Seated {
                adapter,
                ..Seated::of(Lane {
                    slot,
                    word: (trace.facts)
                        .word(&Request::new(PROMPT.len() as u32, false).adapted(adapter.is_some())),
                    tokens: &PROMPT,
                })
            })
            .collect();
        shell
            .fire_rows(&seated, &vec![Readout::Last; lanes.len()])
            .expect("it fires")
    };
    let lanes: Vec<(u32, Option<u32>)> = (0..).zip(lanes).collect();
    let alone: Vec<Vec<f32>> = (lanes.iter())
        .map(|&lane| fire(&mut shell, &[lane]).swap_remove(0))
        .collect();
    let beside = fire(&mut shell, &lanes);
    for (at, (got, want)) in beside.iter().zip(&alone).enumerate() {
        let near = cosine(got, want);
        assert!(near >= 0.9995, "lane {at}: {near} from itself alone");
        for (other, theirs) in alone.iter().enumerate().filter(|&(other, _)| other != at) {
            let apart = poem_compiler::testing::worst(got, theirs);
            assert!(apart > 1e-3, "lane {at} answers as lane {other}: {apart}");
        }
    }
}
