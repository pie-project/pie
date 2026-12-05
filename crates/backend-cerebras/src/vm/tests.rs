//! The VM answers as the interpreter does: each standard sampler shape, lowered and run over the
//! same logits and bank, draws the same token and leaves the same channel values, pass after pass.

use std::collections::BTreeMap;

use eta_compiler::codegen::launch::LaunchPackage;
use eta_exec::{Interpreted, PassInputs, StepOutcome, Value};
use eta_ir::container::ChanDType;
use eta_ir::registry::Stage;

use super::exec::{Lanes, run, run_on};
use super::isa::Ty;
use super::lower::lower;
use super::rows::Rows;
use super::suite::package;

const VOCAB: u32 = 1000;

struct Draw(u64);

impl Draw {
    fn next(&mut self) -> u64 {
        self.0 = eta_ir::rng::splitmix64(self.0);
        self.0
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

fn lanes(value: &Value) -> Lanes {
    match value {
        Value::F32(v) => Lanes::F(v.clone()),
        Value::Bf16(v) => Lanes::F(v.iter().map(|&b| eta_ir::types::bf16_to_f32(b)).collect()),
        Value::Bool(v) => Lanes::B(v.clone()),
        Value::I32(v) => Lanes::I(v.iter().map(|&x| i64::from(x)).collect()),
        Value::U32(v) => Lanes::I(v.iter().map(|&x| i64::from(x)).collect()),
    }
}

/// A seed for each channel the pass reads: knobs in (0.05, 1], top-k in 1..=64, counts in 0..4.
fn seeds(p: &LaunchPackage, plan: &eta_exec::ExecPlan, draw: &mut Draw) -> BTreeMap<u32, Value> {
    let mut out = BTreeMap::new();
    for (i, c) in p.channels.iter().enumerate() {
        let n = c.shape.iter().product::<u32>().max(1) as usize;
        let read = plan.takes_channel(i as u32, Stage::Epilogue)
            || plan.reads_channel(i as u32, Stage::Epilogue);
        let ChanDType::Concrete(dtype) = c.dtype else {
            continue;
        };
        if !read {
            continue;
        }
        let value = match (dtype, n) {
            (eta_ir::Dtype::F32, 1) => Value::F32(vec![0.05 + 0.95 * draw.unit()]),
            (eta_ir::Dtype::F32, _) => {
                Value::F32((0..n).map(|_| (draw.next() % 4) as f32).collect())
            }
            (eta_ir::Dtype::U32, 1) => Value::U32(vec![1 + (draw.next() % 64) as u32]),
            (eta_ir::Dtype::U32, _) => Value::U32((0..n).map(|_| draw.next() as u32).collect()),
            (eta_ir::Dtype::I32, _) => Value::I32(vec![0; n]),
            _ => continue,
        };
        out.insert(i as u32, value);
    }
    out
}

#[test]
fn vm_draws_as_the_interpreter() {
    let mut draw = Draw(0x5eed);
    let mut ran = 0;
    let (mut rows_same, mut rows_n) = (0usize, 0usize);
    for (name, shape) in eta_dsl::sampler::standard() {
        let p = package(VOCAB, &shape);
        let program = match lower(&p, "logits") {
            Ok(program) => program,
            Err(why) => panic!("{name} does not lower: {why}"),
        };
        let plan = eta_exec::adopt_launch_package(p.clone()).expect("the sampler adopts");
        let seeded = seeds(&p, &plan, &mut draw);
        let mut inst = eta_exec::make_host_instance(&plan, &BTreeMap::new(), &seeded);
        let mut bank: Vec<Lanes> = program
            .bank
            .iter()
            .map(|s| {
                seeded
                    .get(&s.channel)
                    .map_or_else(|| Lanes::zeros(s.decl), lanes)
            })
            .collect();
        for pass in 0..6 {
            let logits: Vec<f32> = (0..VOCAB)
                .map(|i| {
                    if pass == 5 && i % 7 == 0 {
                        4.0
                    } else {
                        6.0 * draw.unit() - 3.0
                    }
                })
                .collect();
            let outputs = [("logits".to_string(), 0u32, Value::F32(logits.clone()))];
            let inputs = PassInputs { outputs: &outputs };
            match eta_exec::step_with(&mut inst, &plan, &inputs, &mut Interpreted, Stage::Epilogue)
            {
                StepOutcome::Committed => {}
                other => panic!("{name} pass {pass}: the interpreter {other:?}"),
            }
            let split = bank.clone();
            let token = run(&program, &logits, &mut bank).unwrap_or_else(|e| panic!("{name}: {e}"));
            // (the head's rows split it the same: only an f32 sum's order differs; but a nucleus,
            // whose cut over an exp's row the wafer approximates, rows.rs mass_nonneg)
            let tied = shape.top_p;
            for vr in [112usize, 199].into_iter().filter(|_| !tied) {
                let mut split = split.clone();
                let rows = Rows {
                    vr,
                    width: VOCAB as usize,
                    wafer: false,
                };
                let got = run_on(&program, &logits, &mut split, &rows).unwrap();
                rows_same += usize::from(got == token && split == bank);
                rows_n += 1;
            }
            for (slot, lanes_) in program.bank.iter().zip(&bank) {
                let ring = &inst.channels[slot.channel as usize];
                let want = lanes(&ring.current());
                assert_eq!(
                    &want, lanes_,
                    "{name} pass {pass}: channel {} differs",
                    slot.channel
                );
                if ring.capacity() > 1 && !plan.takes_channel(slot.channel, Stage::Epilogue) {
                    while ring.pop().is_some() {}
                }
            }
            // (the token's channels the pass only puts, which the host's commit lands)
            let drawn = p.stages.iter().flat_map(|s| &s.puts).any(|put| {
                inst.channels[put.channel as usize].current() == Value::I32(vec![token as i32])
            });
            assert!(
                drawn,
                "{name} pass {pass}: the interpreter lands no token {token}"
            );
            for put in p.stages.iter().flat_map(|s| &s.puts) {
                let ring = &inst.channels[put.channel as usize];
                if ring.capacity() > 1 && !plan.takes_channel(put.channel, Stage::Epilogue) {
                    while ring.pop().is_some() {}
                }
            }
        }
        ran += 1;
    }
    assert_eq!(ran, 16, "every standard shape");
    eprintln!("the head's rows: {rows_same} the same of {rows_n}");
    assert_eq!(rows_same, rows_n, "the head's rows split a draw otherwise");
}

/// Each shape's draw, and a pass given only the token it drew keeps what the full pass keeps.
#[test]
fn bound_keeps_what_the_interpreter_keeps() {
    let mut draw = Draw(0xb0b);
    for (name, shape) in eta_dsl::sampler::standard() {
        let p = package(VOCAB, &shape);
        let found = super::draw::draw(&p, "logits");
        let Ok(program) = lower(&p, "logits") else {
            assert_eq!(
                found, None,
                "{name}: logprobs need the logits past the draw"
            );
            continue;
        };
        let Some(found) = found else {
            assert!(shape.logprobs.is_some(), "{name} draws nowhere");
            continue;
        };
        let greedy = !shape.temperature && !shape.repetition;
        assert_eq!(
            found.argmax, greedy,
            "{name}: argmax of the logits themselves"
        );
        let plan = eta_exec::adopt_launch_package(p.clone()).expect("the sampler adopts");
        let seeded = seeds(&p, &plan, &mut draw);
        let mut full = eta_exec::make_host_instance(&plan, &BTreeMap::new(), &seeded);
        let mut bound = eta_exec::make_host_instance(&plan, &BTreeMap::new(), &seeded);
        let mut bank: Vec<Lanes> = program
            .bank
            .iter()
            .map(|s| {
                seeded
                    .get(&s.channel)
                    .map_or_else(|| Lanes::zeros(s.decl), lanes)
            })
            .collect();
        for pass in 0..4 {
            let logits: Vec<f32> = (0..VOCAB).map(|_| 6.0 * draw.unit() - 3.0).collect();
            let token = run(&program, &logits, &mut bank).expect("the VM runs");
            let outputs = [("logits".to_string(), 0u32, Value::F32(logits))];
            let inputs = PassInputs { outputs: &outputs };
            let full_out =
                eta_exec::step_with(&mut full, &plan, &inputs, &mut Interpreted, Stage::Epilogue);
            let mut runner = super::bound::Bound {
                output: "logits",
                draw: found.value,
                tokens: vec![token as i32],
            };
            let none = PassInputs { outputs: &[] };
            let bound_out =
                eta_exec::step_with(&mut bound, &plan, &none, &mut runner, Stage::Epilogue);
            assert_eq!(full_out, StepOutcome::Committed, "{name} pass {pass}");
            assert_eq!(bound_out, StepOutcome::Committed, "{name} pass {pass}");
            for (c, (a, b)) in full.channels.iter().zip(&bound.channels).enumerate() {
                assert_eq!(a.current(), b.current(), "{name} pass {pass}: channel {c}");
                if a.capacity() > 1 && !plan.takes_channel(c as u32, Stage::Epilogue) {
                    while a.pop().is_some() {}
                    while b.pop().is_some() {}
                }
            }
        }
    }
}

/// The wafer draws a plain temperature itself (draw's `garg`); a draw whose logits a knob changes
/// or whose keep set a knob cuts it leaves to the host.
#[test]
fn the_wafer_draws_a_plain_temperature() {
    use eta_dsl::sampler::Shape;
    let garg =
        |shape: Shape| super::draw::draw(&package(VOCAB, &shape), "logits").and_then(|d| d.garg);
    let t = Shape {
        temperature: true,
        ..eta_dsl::sampler::Shape::GREEDY
    };
    assert!(garg(t).is_some());
    assert!(garg(Shape::GREEDY).is_none());
    for knob in [
        Shape { top_k: true, ..t },
        Shape { top_p: true, ..t },
        Shape { min_p: true, ..t },
        Shape {
            repetition: true,
            ..t
        },
        Shape {
            presence: true,
            ..t
        },
    ] {
        assert!(garg(knob).is_none(), "{knob:?}");
    }
}

/// The head's split Gumbel draw (vm_lane.csl): each control PE's VR rows from vocabulary id
/// `base`, padding never drawn, the rows' (value, id) max-reduced with ties to the lower id, is
/// the VM's GARG token.
#[test]
fn the_heads_rows_draw_as_garg() {
    use eta_dsl::sampler::Shape;
    let p = package(
        VOCAB,
        &Shape {
            temperature: true,
            ..Shape::GREEDY
        },
    );
    let prog = lower(&p, "logits").unwrap();
    let mut rng = Draw(0x5eed);
    for pass in 0..40 {
        let logits: Vec<f32> = (0..VOCAB).map(|_| 8.0 * rng.unit() - 4.0).collect();
        let scale = 0.2 + 2.0 * rng.unit();
        let (key, ctr) = (rng.next() as u32, rng.next() as u32);
        let mut bank = vec![
            Lanes::F(vec![scale]),
            Lanes::I(vec![i64::from(key), i64::from(ctr)]),
            Lanes::I(vec![0]),
            Lanes::I(vec![0]),
        ];
        let token = run(&prog, &logits, &mut bank).unwrap();
        let seed = eta_ir::rng::keyed_seed(key, ctr);
        for vr in [64usize, 199, 1000] {
            let mut best = (f32::NEG_INFINITY, 0usize);
            for base in (0..VOCAB as usize).step_by(vr) {
                let mut row = (f32::NEG_INFINITY, 0usize);
                for i in 0..vr {
                    let id = base + i;
                    let v = if id >= VOCAB as usize {
                        -f32::MAX
                    } else {
                        let u = eta_ir::rng::hash_uniform(seed, id as u32);
                        logits[id] * scale + -((-(u.ln())).ln())
                    };
                    if v > row.0 {
                        row = (v, id);
                    }
                }
                if row.0 > best.0 || (row.0 == best.0 && row.1 < best.1) {
                    best = row;
                }
            }
            assert_eq!(best.1 as i64, token, "pass {pass} vr {vr}");
        }
    }
}

#[test]
fn the_heads_rows_draw_tier2_as_the_vm() {
    use eta_dsl::sampler::Shape;
    let t = Shape {
        temperature: true,
        ..eta_dsl::sampler::Shape::GREEDY
    };
    let shapes = [
        ("top_k", Shape { top_k: true, ..t }),
        ("top_p", Shape { top_p: true, ..t }),
        ("min_p", Shape { min_p: true, ..t }),
        (
            "k+p",
            Shape {
                top_k: true,
                top_p: true,
                ..t
            },
        ),
    ];
    for (name, shape) in shapes {
        let prog = lower(&package(VOCAB, &shape), "logits").unwrap();
        let mut rng = Draw(0x7e2 ^ name.len() as u64);
        let (mut same, mut n) = (0, 0);
        for _ in 0..300 {
            // (a language model's shape: Zipf over a shuffled vocabulary, with noise)
            let alpha = 1.0 + 3.0 * rng.unit();
            let mut logits: Vec<f32> = (0..VOCAB)
                .map(|r| -alpha * (1.0 + r as f32).ln() + 0.3 * rng.unit())
                .collect();
            for i in (1..logits.len()).rev() {
                logits.swap(i, (rng.next() % (i as u64 + 1)) as usize);
            }
            let scale = 0.3 + 1.5 * rng.unit();
            let k = 1 + (rng.next() % 48) as usize;
            let p = 0.5 + 0.45 * rng.unit();
            let mp = 0.02 + 0.2 * rng.unit();
            let (key, ctr) = (rng.next() as u32, rng.next() as u32);
            // the bank by its slots' types, in order: scale, then k (u32) or p / min_p (f32), then rng
            let mut floats = vec![scale, if shape.min_p { mp } else { p }].into_iter();
            let mut bank: Vec<Lanes> = prog
                .bank
                .iter()
                .map(|slot| match (slot.decl.ty, slot.decl.lanes) {
                    (Ty::F32, _) => Lanes::F(vec![floats.next().unwrap()]),
                    (Ty::U32, 1) => Lanes::I(vec![k as i64]),
                    (Ty::U32, _) => Lanes::I(vec![i64::from(key), i64::from(ctr)]),
                    _ => Lanes::I(vec![0]),
                })
                .collect();
            let fresh = bank.clone();
            let token = run(&prog, &logits, &mut bank).unwrap();
            for vr in [64usize, 112, 199] {
                n += 1;
                let mut split = fresh.clone();
                let rows = Rows {
                    vr,
                    width: VOCAB as usize,
                    wafer: false,
                };
                let got = run_on(&prog, &logits, &mut split, &rows).unwrap();
                same += usize::from(got == token && split == bank);
            }
        }
        eprintln!("{name}: {same} the same of {n}");
        // (only the f32 sums' order differs: a near-tie's rounding)
        assert!(same * 100 >= n * 99, "{name}: {same} of {n}");
    }
}

/// The device VM's fixtures (scratch/c0/vmexec): each standard shape's passes over a head of
/// `PIE_VM_ROWS` rows of `PIE_VM_VR` ids (the vocabulary short of its last row's end), placed
/// (device::place), the token and bank as the head's rows draw them with the wafer's noise. Written
/// to `PIE_VM_FIXTURES` as JSON.
#[test]
#[ignore = "writes the device VM's fixtures"]
fn device_vm_fixtures() {
    use super::device::place;
    let env = |k: &str, d: usize| std::env::var(k).map_or(d, |v| v.parse().unwrap());
    let (rows, vr) = (env("PIE_VM_ROWS", 5), env("PIE_VM_VR", 16));
    let vocab = rows * vr - vr / 3;
    let mut rng = Draw(0xf1c5);
    let mut out = Vec::new();
    // (the standard shapes, then the chip bench's top-k and min-p draws)
    let bench = |top_k, min_p| eta_dsl::sampler::Shape {
        temperature: true,
        top_k,
        min_p,
        ..eta_dsl::sampler::Shape::GREEDY
    };
    let mut shapes: Vec<(String, eta_dsl::sampler::Shape)> = eta_dsl::sampler::standard()
        .into_iter()
        .map(|(n, s)| (n.to_string(), s))
        .collect();
    shapes.push(("top-k".into(), bench(true, false)));
    shapes.push(("min-p".into(), bench(false, true)));
    for (name, shape) in shapes {
        let Ok(prog) = lower(&package(vocab as u32, &shape), "logits") else {
            continue;
        };
        let dev = place(&prog, vocab as u32, 64).unwrap();
        for pass in 0..4 {
            let logits: Vec<f32> = (0..vocab)
                .map(|i| {
                    if pass == 3 && i % 5 == 0 {
                        2.5
                    } else {
                        6.0 * rng.unit() - 3.0
                    }
                })
                .collect();
            let mut bank: Vec<Lanes> = prog
                .bank
                .iter()
                .map(|s| {
                    let n = s.decl.lanes as usize;
                    match s.decl.ty {
                        Ty::F32 | Ty::Bf16 if n == vocab => {
                            Lanes::F((0..n).map(|_| (rng.next() % 3) as f32).collect())
                        }
                        Ty::F32 | Ty::Bf16 => {
                            Lanes::F((0..n).map(|_| 0.3 + 0.6 * rng.unit()).collect())
                        }
                        Ty::U32 if n == 1 => Lanes::I(vec![1 + (rng.next() % 12) as i64]),
                        Ty::U32 => Lanes::I((0..n).map(|_| i64::from(rng.next() as u32)).collect()),
                        Ty::I32 => {
                            Lanes::I((0..n).map(|_| (rng.next() % vocab as u64) as i64).collect())
                        }
                        Ty::Bool => {
                            Lanes::B((0..n).map(|_| rng.next().is_multiple_of(2)).collect())
                        }
                    }
                })
                .collect();
            let before = bank.clone();
            let wide = Rows {
                vr,
                width: vocab,
                wafer: true,
            };
            let token = run_on(&prog, &logits, &mut bank, &wide).unwrap();
            out.push(super::corpus::fixture(
                &format!("{name}#{pass}"),
                &prog,
                &dev,
                vocab,
                vr,
                &logits,
                &before,
                &bank,
                token,
            ));
        }
    }
    let path = std::env::var("PIE_VM_FIXTURES").unwrap_or_else(|_| "/tmp/vm_fixtures.json".into());
    std::fs::write(&path, serde_json::to_string(&out).unwrap()).unwrap();
    eprintln!("{} fixtures to {path}", out.len());
}
