//! Every eta-ir op the VM runs, each in a pass of its own, as the interpreter runs it: the same
//! channel values, lane for lane.

use std::collections::BTreeMap;

use eta_compiler::codegen::launch::LaunchPackage;
use eta_dsl::channel::Channel;
use eta_dsl::value::{self as v, Tensor};
use eta_dsl::{Builder, dtype};
use eta_exec::{Interpreted, PassInputs, StepOutcome, Value};
use eta_ir::container::ChanDType;
use eta_ir::registry::{Axis, OutputDecl, Stage};

use super::exec::{Lanes, run};
use super::lower::lower;

pub(super) const VOCAB: u32 = 64;

fn leak<T>(t: T) -> &'static T {
    Box::leak(Box::new(t))
}

/// A pass over the logits `x` (VOCAB lanes) putting what `body` computes into channels of its
/// own, the logits' argmax its token; `ins` the channels it reads (shape, dtype).
pub(super) fn package(ins: &[(&[u32], eta_ir::Dtype)], body: Body) -> LaunchPackage {
    let decl = OutputDecl {
        name: "logits".into(),
        axis: Axis::Row,
        width: VOCAB,
        dtype: eta_ir::Dtype::F32,
        layers: 0,
        readout: true,
    };
    let ins: Vec<&'static Channel> = ins
        .iter()
        .map(|(s, d)| {
            let shape = eta_ir::Shape::new(s).expect("a shape");
            let n = shape.numel() as usize;
            leak(match *d {
                eta_ir::Dtype::F32 => Channel::from_shaped(shape, vec![0f32; n]),
                eta_ir::Dtype::I32 => Channel::from_shaped(shape, vec![0i32; n]),
                _ => Channel::from_shaped(shape, vec![0u32; n]),
            })
        })
        .collect();
    let out = leak(Channel::new([1], dtype::i32).capacity(4));
    let indptr = leak(Channel::from(vec![0u32, 1]));
    let mut b = Builder::new(VOCAB, 16);
    b.outputs(vec![vec![decl.clone()]]);
    b.bind_port(eta_ir::registry::Port::EmbedIndptr, indptr);
    b.stage(Stage::Epilogue, move || {
        let x = v::reshape(eta_dsl::intrinsics::output(0, "logits"), [VOCAB]);
        let read: Vec<Tensor> = ins.iter().map(|c| c.read()).collect();
        for t in body(&x, &read) {
            let c = leak(Channel::new(t.shape(), t.dtype()));
            c.put(&t);
        }
        out.put(v::reshape(v::reduce_argmax(&x), [1]));
    });
    let traced = b.build().expect("the case traces");
    let bound = eta_ir::validate::bind(
        traced.container().clone(),
        vec![vec![decl]],
        eta_ir::registry::EngineCaps::default(),
    )
    .expect("the case binds");
    let stages = eta_compiler::plan::compile_bound(&bound);
    eta_compiler::codegen::launch::build(&bound, &stages)
}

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

/// Equal lane for lane, NaNs equal.
fn same(a: &Lanes, b: &Lanes) -> bool {
    match (a, b) {
        (Lanes::F(x), Lanes::F(y)) => {
            x.len() == y.len()
                && x.iter()
                    .zip(y)
                    .all(|(p, q)| p.to_bits() == q.to_bits() || (p.is_nan() && q.is_nan()))
        }
        _ => a == b,
    }
}

/// Runs case `name` for a few passes: integer inputs drawn below `bound` (a u32 mask word
/// anywhere).
fn check(name: &str, ins: &[(&[u32], eta_ir::Dtype)], bound: u64, body: Body) {
    let p = package(ins, body);
    let program = lower(&p, "logits").unwrap_or_else(|e| panic!("{name} does not lower: {e}"));
    let plan = eta_exec::adopt_launch_package(p.clone()).expect("the case adopts");
    let mut draw = Draw(0xc0de ^ name.len() as u64);
    for pass in 0..4 {
        let mut seeded = BTreeMap::new();
        for (i, c) in p.channels.iter().enumerate() {
            let read = plan.takes_channel(i as u32, Stage::Epilogue)
                || plan.reads_channel(i as u32, Stage::Epilogue);
            let ChanDType::Concrete(dtype) = c.dtype else {
                continue;
            };
            if !read {
                continue;
            }
            let n = c.shape.iter().product::<u32>().max(1) as usize;
            let value = match dtype {
                eta_ir::Dtype::F32 => Value::F32((0..n).map(|_| 6.0 * draw.unit() - 3.0).collect()),
                eta_ir::Dtype::U32 => {
                    Value::U32((0..n).map(|_| (draw.next() % bound) as u32).collect())
                }
                eta_ir::Dtype::I32 => Value::I32(
                    (0..n)
                        .map(|_| (draw.next() % bound) as i32 - (bound / 4) as i32)
                        .collect(),
                ),
                eta_ir::Dtype::Bool => Value::Bool((0..n).map(|_| draw.next() & 1 == 1).collect()),
                _ => continue,
            };
            seeded.insert(i as u32, value);
        }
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
        let logits: Vec<f32> = (0..VOCAB)
            .map(|i| {
                if pass == 3 && i % 5 == 0 {
                    0.0
                } else {
                    6.0 * draw.unit() - 3.0
                }
            })
            .collect();
        let outputs = [("logits".to_string(), 0u32, Value::F32(logits.clone()))];
        let inputs = PassInputs { outputs: &outputs };
        match eta_exec::step_with(&mut inst, &plan, &inputs, &mut Interpreted, Stage::Epilogue) {
            StepOutcome::Committed => {}
            other => panic!("{name} pass {pass}: the interpreter {other:?}"),
        }
        run(&program, &logits, &mut bank).unwrap_or_else(|e| panic!("{name}: {e}"));
        for (slot, got) in program.bank.iter().zip(&bank) {
            let want = lanes(&inst.channels[slot.channel as usize].current());
            assert!(
                same(&want, got),
                "{name} pass {pass}: channel {}: interpreter {want:?}, VM {got:?}",
                slot.channel
            );
        }
    }
}

const F: eta_ir::Dtype = eta_ir::Dtype::F32;
const U: eta_ir::Dtype = eta_ir::Dtype::U32;
const I: eta_ir::Dtype = eta_ir::Dtype::I32;

type Body = fn(&Tensor, &[Tensor]) -> Vec<Tensor>;

pub(super) struct Case {
    pub name: &'static str,
    pub ins: Vec<(&'static [u32], eta_ir::Dtype)>,
    pub bound: u64,
    pub body: Body,
}

fn add(
    out: &mut Vec<Case>,
    name: &'static str,
    ins: &[(&'static [u32], eta_ir::Dtype)],
    bound: u64,
    body: Body,
) {
    out.push(Case {
        name,
        ins: ins.to_vec(),
        bound,
        body,
    });
}

/// The cases: a name, the channels read, the integers' bound, the pass's body.
pub(super) fn cases() -> Vec<Case> {
    let mut out = Vec::new();
    add(&mut out, "maps", &[], 1, |x, _| {
        let a = v::abs(x);
        vec![
            v::neg(x),
            a.clone(),
            v::sign(x),
            v::recip(x),
            v::exp(x),
            v::log(&a),
            v::sin(x),
            v::cos(x),
            v::sqrt(&a),
            v::rsqrt(&a),
        ]
    });
    add(&mut out, "bf16", &[], 1, |x, _| {
        let h = v::cast(x, dtype::bf16);
        vec![v::exp(&h), v::cumsum(&h), v::sort_desc(&h).0, h]
    });
    add(&mut out, "ints", &[(&[8], I), (&[8], U)], 40, |_, r| {
        vec![
            v::abs(&r[0]),
            v::sign(&r[0]),
            v::rem(&r[0], v::cast(&r[1], dtype::i32)),
            v::rem(&r[1], 7u32),
            v::neg(&r[0]),
            v::cumsum(&r[1]),
            v::cumprod(&r[0]),
            v::cast(&r[0], dtype::f32),
        ]
    });
    add(&mut out, "rem", &[], 1, |x, _| vec![v::rem(x, 1.3f32)]);
    add(&mut out, "scans", &[], 1, |x, _| {
        let m = v::reshape(x, [8, 8]);
        vec![v::cumsum(&m), v::cumprod(&m), v::cumsum(x)]
    });
    add(&mut out, "order", &[], 1, |x, _| {
        let m = v::reshape(x, [8, 8]);
        let (sv, si) = v::sort_desc(x);
        let (kv, ki) = v::top_k(&m, 3);
        let (tv, ti) = v::top_k(x, 5);
        vec![sv, si, kv, ki, tv, ti]
    });
    add(&mut out, "shapes", &[(&[8], F)], 1, |x, r| {
        let m = v::reshape(x, [8, 8]);
        let col = v::reshape(&r[0], [8, 1]);
        vec![
            v::transpose(&m),
            v::transpose(v::reshape(x, [4, 16])),
            v::broadcast(v::reduce_max(x), [8, 8]),
            v::broadcast(&r[0], [8, 8]),
            v::broadcast(&col, [8, 8]),
        ]
    });
    add(&mut out, "matmul", &[], 1, |x, _| {
        let a = v::reshape(x, [4, 16]);
        vec![v::matmul(&a, v::transpose(&a))]
    });
    add(&mut out, "gathers", &[(&[5], U), (&[8], U)], 10, |x, r| {
        let m = v::reshape(x, [8, 8]);
        vec![
            v::gather(&m, &r[0]),
            v::gather(x, &r[1]),
            v::gather_row(&m, &r[1]),
        ]
    });
    add(
        &mut out,
        "scatters",
        &[(&[6], U), (&[6], F), (&[3], U), (&[3, 8], F)],
        12,
        |x, r| {
            let m = v::reshape(x, [8, 8]);
            vec![
                v::scatter_set(x, &r[0], &r[1]),
                v::scatter_add(x, &r[0], &r[1]),
                v::scatter_add(x, &r[0], 1.5f32),
                v::scatter_set(&m, &r[2], &r[3]),
            ]
        },
    );
    add(
        &mut out,
        "masks",
        &[(&[2], U)],
        u64::from(u32::MAX),
        |x, r| vec![v::mask_apply_packed(x, &r[0])],
    );
    add(&mut out, "windows", &[(&[3], U)], 20, |_, r| {
        vec![
            v::causal_mask(&r[0], 16),
            v::sliding_window_mask(&r[0], 16, 4),
            v::sink_window_mask(&r[0], 16, 2, 4),
        ]
    });
    add(&mut out, "rng", &[(&[2], U)], 1000, |_, r| {
        vec![
            v::rng(&r[0], [16]),
            v::gumbel(&r[0], [16]),
            v::normal(&r[0], [16]),
        ]
    });
    add(&mut out, "rows", &[(&[8], U)], 10, |x, r| {
        let m = v::reshape(x, [8, 8]);
        let k = v::cast(&r[0], dtype::i32);
        vec![
            v::reduce_sum(&m),
            v::reduce_max(&m),
            v::reduce_min(&m),
            v::reduce_argmax(&m),
            v::pivot_threshold(&m, v::rank_le(&k)),
        ]
    });
    out
}

#[test]
fn every_op_runs_as_the_interpreter() {
    for c in cases() {
        check(c.name, &c.ins, c.bound, c.body);
    }
}

/// A pass's fixture for the head (scratch/c0/vmexec): the program as `dev` places it over rows
/// of `vr` lanes, its logits, its bank before and after as the wafer holds it (narrow words, and
/// each row's wide and packed slots: a packed one the words its ids' bits fall in), the token.
#[allow(clippy::too_many_arguments)]
pub(super) fn fixture(
    name: &str,
    prog: &super::isa::Program,
    dev: &super::device::Device,
    vocab: usize,
    vr: usize,
    logits: &[f32],
    before: &[Lanes],
    after: &[Lanes],
    token: i64,
) -> serde_json::Value {
    let rows = vocab.div_ceil(vr);
    let lay = |b: &[Lanes]| {
        let bank = super::image::bank(dev, b, vocab, vr);
        (bank.narrow, bank.wide)
    };
    let (n0, w0) = lay(before);
    let (n1, w1) = lay(after);
    let mut lg = vec![vec![-3.0e38f32; vr]; rows];
    for (i, &x) in logits.iter().enumerate() {
        lg[i / vr][i % vr] = x;
    }
    // which bank words hold floats (compared to a tolerance: an order the head sums in)
    let mut fnarrow = vec![false; dev.bank_words as usize];
    let mut fwide = vec![false; dev.wide_bank as usize];
    for (s, slot) in prog.bank.iter().enumerate() {
        let (w, at) = (dev.slots[s], (dev.slots[s] & 0xffff) as usize);
        let f = slot.decl.ty.float();
        if w >> 30 != 0 {
            fwide[at] = f;
        } else {
            fnarrow[at..at + slot.decl.lanes as usize].fill(f);
        }
    }
    serde_json::json!({
        "name": name, "vocab": vocab, "vr": vr,
        "code": prog.code.iter().flatten().collect::<Vec<_>>(),
        "regs": dev.regs, "slots": dev.slots, "aux": prog.aux, "token_reg": prog.token,
        "wide": dev.wide, "pool": dev.pool, "wide_bank": dev.wide_bank, "bank_words": dev.bank_words,
        "logits": lg, "narrow": n0, "wbank": w0,
        "token": token, "narrow_after": n1, "wbank_after": w1,
        "fnarrow": fnarrow, "fwide": fwide,
    })
}

/// Every case's passes as fixtures for the head (`PIE_VM_VR` lanes a row, narrow registers at
/// most `PIE_VM_NS`; the mask case again with its words packed) into `PIE_VM_FIXTURES`.
#[test]
#[ignore = "writes the head's fixtures"]
fn device_corpus_fixtures() {
    use super::device::place;
    use super::rows::Rows;
    let env = |k: &str, d: usize| std::env::var(k).map_or(d, |v| v.parse().unwrap());
    let (vr, ns) = (env("PIE_VM_VR", 14), env("PIE_VM_NS", 48));
    let vocab = VOCAB as usize;
    let mut out = Vec::new();
    let mut draw = Draw(0xf1c5);
    for c in cases() {
        let p = package(&c.ins, c.body);
        let prog = lower(&p, "logits").unwrap();
        let mut placements = vec![(c.name.to_string(), ns)];
        if c.name == "masks" {
            placements.push(("masks-packed".into(), 1));
        }
        for (name, ns) in placements {
            let dev = place(&prog, VOCAB, ns as u32).unwrap_or_else(|e| panic!("{name}: {e}"));
            for pass in 0..3 {
                let before: Vec<Lanes> = prog
                    .bank
                    .iter()
                    .map(|s| {
                        let n = s.decl.lanes as usize;
                        match s.decl.ty {
                            super::isa::Ty::F32 | super::isa::Ty::Bf16 => {
                                Lanes::F((0..n).map(|_| 6.0 * draw.unit() - 3.0).collect())
                            }
                            super::isa::Ty::Bool => {
                                Lanes::B((0..n).map(|_| draw.next() & 1 == 1).collect())
                            }
                            super::isa::Ty::U32 => Lanes::I(
                                (0..n)
                                    .map(|_| i64::from((draw.next() % c.bound) as u32))
                                    .collect(),
                            ),
                            super::isa::Ty::I32 => Lanes::I(
                                (0..n)
                                    .map(|_| {
                                        i64::from(
                                            (draw.next() % c.bound) as i32 - (c.bound / 4) as i32,
                                        )
                                    })
                                    .collect(),
                            ),
                        }
                    })
                    .collect();
                let logits: Vec<f32> = (0..vocab)
                    .map(|i| {
                        if pass == 2 && i % 5 == 0 {
                            0.0
                        } else {
                            6.0 * draw.unit() - 3.0
                        }
                    })
                    .collect();
                let mut after = before.clone();
                let rows = Rows {
                    vr,
                    width: vocab,
                    wafer: true,
                };
                let token = super::exec::run_on(&prog, &logits, &mut after, &rows).unwrap();
                out.push(fixture(
                    &format!("{name}#{pass}"),
                    &prog,
                    &dev,
                    vocab,
                    vr,
                    &logits,
                    &before,
                    &after,
                    token,
                ));
            }
        }
    }
    let path = std::env::var("PIE_VM_FIXTURES").unwrap_or_else(|_| "/tmp/vm_corpus.json".into());
    std::fs::write(&path, serde_json::to_string(&out).unwrap()).unwrap();
    eprintln!("{} fixtures to {path}", out.len());
}
