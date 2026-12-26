//! An encoder-decoder's lane through whole fires, with values: its memory
//! appended in one pass, a prompt and steps after it, each program the shell
//! traces run on the pool the fires before it left. What the kernels answer
//! alone (`kernels_attn`), the walk must hand them: a step whose bounds were
//! dropped on the way would read every key of its lane, and say nothing.

use std::collections::HashMap;
use std::path::Path;

use poem::ops::{attn, elemwise, gather, linear};
use poem::{Dtype, ForwardHybrid, Input, Platform, Request, StateRows, Weight, fact};
use poem_ir::InputAxis;

use super::readout_value::params_of;
use super::{Boot, InputCell, Lane, Seated, Shell};
use crate::api::DeviceBoot;
use crate::bench::{Bench, round_bf16};
use crate::trace::Source;

/// (a page of it is eight pool rows, which a read of a few takes with no DMA)
const WIDTH: usize = 128;
const HEADS: usize = 2;
const HEAD: usize = WIDTH / HEADS;
const VOCAB: usize = 32;
const LAYERS: usize = 2;
const MEMORY: usize = 20;
const SCALE: f32 = 0.5;

struct Small;

fn kv(layer: usize) -> &'static str {
    ["kv0", "kv1"][layer]
}

impl ForwardHybrid for Small {
    fn states(&self) -> StateRows {
        let mut states = StateRows::new();
        for layer in 0..LAYERS {
            let plane = WIDTH as u64;
            states.kv(kv(layer), Dtype::Bf16, [plane, plane], HEAD as u32);
        }
        states
    }

    fn forward(&self, inputs: Input) {
        let streams = ["tokens", "memory"];
        inputs.recorder().declare_switch("stream", &streams);
        let [tokens, memory] = streams.map(|name| inputs.on(fact::switch_is("stream", name)));
        let square = |name: &str, layer: usize| {
            Weight::sym(format!("{name}{layer}"), [WIDTH as u64; 2], Dtype::Bf16)
        };
        let width = WIDTH as u32;
        let held = memory.input("memory", Dtype::Bf16, InputAxis::Row, width, None);
        let table = Weight::sym("embed", [VOCAB as u64, WIDTH as u64], Dtype::Bf16);
        let mut x = gather::embed(&tokens.tokens(), &table, VOCAB as u32);
        let first = tokens.input("first", Dtype::I32, InputAxis::Row, 1, None);
        let last = tokens.input("last", Dtype::I32, InputAxis::Row, 1, None);
        let (heads, head) = (HEADS as u32, HEAD as u32);
        for layer in 0..LAYERS {
            let w = |name| square(name, layer);
            let append = |arm: &Input, k, v| {
                let (page, at) = (arm.write_page(kv(layer)), arm.write_offset(kv(layer)));
                attn::kv_append(&k, Some(&v), arm.kv(kv(layer)), &page, &at);
            };
            append(
                &memory,
                linear::matmul(&held, &w("mk")),
                linear::matmul(&held, &w("mv")),
            );
            append(
                &tokens,
                linear::matmul(&x, &w("k")),
                linear::matmul(&x, &w("v")),
            );
            let plan = attn::plan(&tokens, heads, heads, head, None);
            let read = |q: &poem::Value, floor, ceiling| {
                let opts = attn::PagedOpts {
                    causal: true,
                    floor,
                    ceiling,
                    ..Default::default()
                };
                let pages = tokens.kv(kv(layer));
                attn::paged(q, &plan, pages, head, heads, SCALE, opts)
                    .unwrap()
                    .0
            };
            let own = read(&linear::matmul(&x, &w("q")), Some(&first), None);
            x = elemwise::add(&x, &own);
            let of_memory = read(&linear::matmul(&x, &w("mq")), None, Some(&last));
            x = elemwise::add(&x, &of_memory);
        }
        poem::output("rows", &x, None);
    }
}

fn weight(name: &str, n: usize) -> Vec<f32> {
    let gain = if name == "embed" { 12.0 } else { 3.0 };
    let seeded = backend_cpu::deterministic_weights(11);
    let v = seeded(name, n);
    v.iter().map(|x| round_bf16(x * gain)).collect()
}

fn through(x: &[f32], w: &[f32]) -> Vec<f32> {
    let dot = |row: &[f32]| row.iter().zip(x).map(|(a, b)| a * b).sum::<f32>();
    w.chunks(x.len()).map(|row| round_bf16(dot(row))).collect()
}

/// `q`'s row over the keys and values `held`, every one.
fn attends(q: &[f32], held: &[(Vec<f32>, Vec<f32>)]) -> Vec<f32> {
    let mut out = Vec::with_capacity(WIDTH);
    for h in 0..HEADS {
        let cut = h * HEAD..(h + 1) * HEAD;
        let score = |k: &[f32]| -> f32 {
            let (q, k) = (&q[cut.clone()], &k[cut.clone()]);
            SCALE * q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>()
        };
        let scores: Vec<f32> = held.iter().map(|(k, _)| score(k)).collect();
        let top = scores.iter().copied().fold(f32::MIN, f32::max);
        let share: Vec<f32> = scores.iter().map(|s| (s - top).exp()).collect();
        let sum: f32 = share.iter().sum();
        for c in cut {
            let mixed: f32 = held.iter().zip(&share).map(|((_, v), p)| p * v[c]).sum();
            out.push(round_bf16(mixed / sum));
        }
    }
    out
}

/// Each token's row as the program's text says it, a token at a time.
fn written(memory: &[f32], tokens: &[u32]) -> Vec<f32> {
    let w = |name: &str, layer| weight(&format!("{name}{layer}"), WIDTH * WIDTH);
    let embed = weight("embed", VOCAB * WIDTH);
    let of_memory: Vec<Vec<_>> = (0..LAYERS)
        .map(|layer| {
            let (k, v) = (w("mk", layer), w("mv", layer));
            (memory
                .chunks(WIDTH)
                .map(|m| (through(m, &k), through(m, &v))))
            .collect()
        })
        .collect();
    let mut own: Vec<Vec<(Vec<f32>, Vec<f32>)>> = vec![Vec::new(); LAYERS];
    let mut out = Vec::new();
    for &t in tokens {
        let mut x = embed[t as usize * WIDTH..][..WIDTH].to_vec();
        for layer in 0..LAYERS {
            let kv = (through(&x, &w("k", layer)), through(&x, &w("v", layer)));
            own[layer].push(kv);
            for (q, held) in [("q", &own[layer]), ("mq", &of_memory[layer])] {
                let o = attends(&through(&x, &w(q, layer)), held);
                x = x.iter().zip(&o).map(|(a, b)| round_bf16(a + b)).collect();
            }
        }
        out.extend(x);
    }
    out
}

#[test]
fn a_step_through_a_whole_fire_reads_its_memory_and_its_own_rows() {
    let trace = poem::trace_hybrid("small encoder-decoder", &Small, Platform::Xla);
    let contract = checkpoint::contract::ModelContract {
        alignment: 1,
        tensors: Vec::new(),
        groups: Vec::new(),
        factors: Default::default(),
    };
    let mut shell = Shell::load_dry(
        Boot {
            trace: trace.clone(),
            contract: &contract,
            checkpoint: Path::new("/dev/null"),
            budget: poem_compiler::Budget::new(2, 64),
            patches: None,
            page_size: 16,
            context: 64,
            slots: 2,
            kv_budget: None,
            allowance: engine::Allowance::WHOLE,
            device: &DeviceBoot::default(),
            steps: None,
        },
        None,
        false,
    )
    .unwrap();
    // (no on-chip memory: the walks any backend runs, for a TPU's kernels)
    shell.tuning.vmem_bytes = 0;
    let decls = shell.input_decls();
    let id = |name: &str| decls.iter().position(|d| d.name == name).unwrap() as u32;
    let pages = shell.pools().scratch(0, 4).pages;
    let memory: Vec<f32> = weight("memory", MEMORY * WIDTH);
    let tokens = [3u32, 17, 9, 30, 4, 21];
    let want = written(&memory, &tokens);

    // What the fires before left of each buffer a program reads and writes.
    let mut kept: HashMap<Source, Vec<u8>> = HashMap::new();
    let mut text = String::new();
    let (mut held, mut got) = (0u32, Vec::new());
    for fire in [None, Some(0..4), Some(4..5), Some(5..6)] {
        let ids = fire
            .clone()
            .map_or(vec![0; MEMORY], |at| tokens[at].to_vec());
        let rows = ids.len();
        let stream = if fire.is_some() { "tokens" } else { "memory" };
        let request = Request::new(rows as u32, false).switched("stream", stream);
        let bytes = |v: i32| v.to_le_bytes().repeat(rows);
        let halves = |v: &f32| ((v.to_bits() >> 16) as u16).to_le_bytes();
        let (of_memory, first, last) = (
            memory.iter().flat_map(halves).collect::<Vec<u8>>(),
            bytes(MEMORY as i32),
            bytes(MEMORY as i32 - 1),
        );
        let cell = |name, bytes| InputCell {
            id: id(name),
            bytes,
        };
        let cells = match fire {
            None => vec![cell("memory", &of_memory)],
            Some(_) => vec![cell("first", &first), cell("last", &last)],
        };
        let lane = Seated {
            pages: &pages,
            held: Some(held),
            quiet: fire.is_none(),
            inputs: &cells,
            ..Seated::of(Lane {
                slot: 0,
                word: trace.facts.word(&request),
                tokens: &ids,
            })
        };
        let traced = shell.device().dry_texts().len();
        shell.fire_full(&[lane]).unwrap();
        held += rows as u32;
        // (a step of the shape before runs its program again)
        if let Some(new) = shell
            .device()
            .dry_texts()
            .get(traced..)
            .and_then(<[_]>::last)
        {
            text.clone_from(new);
        }
        let (sig, image) = shell.dry_fired.take().unwrap();

        let mut b = Bench::new();
        let mut params = Vec::new();
        for (source, (dims, elem)) in sig.params.iter().zip(params_of(&text)) {
            let (r, w) = (dims[0], dims.get(1).copied().unwrap_or(1));
            let dtype = match elem.as_str() {
                "ui32" => Dtype::U32,
                "f32" => Dtype::F32,
                "bf16" => Dtype::Bf16,
                other => panic!("{source:?} lies in {other}"),
            };
            params.push(match *source {
                Source::Stage => {
                    let mut words = image.clone();
                    words.resize((r * w) as usize, 0);
                    b.u32(r, w, &words)
                }
                Source::Weight {
                    param, transposed, ..
                } => {
                    let v = weight(&trace.params[param as usize].name, (r * w) as usize);
                    let (r, w) = (r as usize, w as usize);
                    let v: Vec<f32> = match transposed {
                        true => (0..r * w).map(|i| v[i % w * r + i / w]).collect(),
                        false => v,
                    };
                    b.bf16(r as u32, w as u32, &v)
                }
                source => match kept.get(&source) {
                    Some(bytes) => b.raw(dtype, r, w, bytes.clone()),
                    None => b.zeros(dtype, r, w),
                },
            });
        }
        let ids: Vec<u32> = params.iter().map(|t| t.buf).collect();
        let results: Vec<usize> = (sig.results.iter())
            .map(|result| result.expect("every result is a buffer the fire keeps").1)
            .collect();
        let to: Vec<u32> = results.iter().map(|&at| ids[at]).collect();
        if !b.run_module(&text, &ids, &to).unwrap() {
            return;
        }
        for &at in &results {
            kept.insert(sig.params[at], b.bytes(params[at]).to_vec());
            if fire.is_some() && matches!(sig.params[at], Source::Readout { .. }) {
                got.extend(b.read_f32(params[at])[..rows * WIDTH].to_vec());
            }
        }
    }
    assert_eq!(got.len(), want.len());
    for (i, (got, want)) in got.iter().zip(&want).enumerate() {
        assert!(
            (got - want).abs() <= 0.02 * (1.0 + want.abs()),
            "token {} column {}: {got}, not {want}",
            i / WIDTH,
            i % WIDTH
        );
    }
}
