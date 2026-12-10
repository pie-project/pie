//! The VM's reference: what a program computes over a logits row and a seat's bank. Each op
//! computes in f32 over bf16 lanes widened, rounds a bf16 result once, and reduces in the
//! interpreter's canonical order (`eta_ir::types`' rules), so the wafer has one answer to match.

use std::cmp::Ordering;

use super::isa::{
    Decl, Fields, Program, Ty, bin, cmp, gath, logic, map, op, piv, red, rng, scan, scat, wmask,
};

/// A register's or a bank slot's lanes.
#[derive(Clone, Debug, PartialEq)]
pub enum Lanes {
    F(Vec<f32>),
    B(Vec<bool>),
    I(Vec<i64>),
}

impl Lanes {
    /// `decl`'s zeros.
    #[must_use]
    pub fn zeros(decl: Decl) -> Lanes {
        let n = decl.lanes as usize;
        match decl.ty {
            Ty::F32 | Ty::Bf16 => Lanes::F(vec![0.0; n]),
            Ty::Bool => Lanes::B(vec![false; n]),
            Ty::I32 | Ty::U32 => Lanes::I(vec![0; n]),
        }
    }

    fn len(&self) -> usize {
        match self {
            Lanes::F(v) => v.len(),
            Lanes::B(v) => v.len(),
            Lanes::I(v) => v.len(),
        }
    }

    fn f(&self) -> Vec<f32> {
        match self {
            Lanes::F(v) => v.clone(),
            Lanes::B(v) => v.iter().map(|&b| f32::from(u8::from(b))).collect(),
            Lanes::I(v) => v.iter().map(|&x| x as f32).collect(),
        }
    }

    fn i(&self) -> Vec<i64> {
        match self {
            Lanes::F(v) => v.iter().map(|&x| x as i64).collect(),
            Lanes::B(v) => v.iter().map(|&b| i64::from(b)).collect(),
            Lanes::I(v) => v.clone(),
        }
    }

    fn b(&self) -> Vec<bool> {
        match self {
            Lanes::B(v) => v.clone(),
            other => other.f().iter().map(|&x| x != 0.0).collect(),
        }
    }

    /// The lanes at `at`, a zero (false) where none.
    fn gather(&self, at: &[Option<usize>]) -> Lanes {
        fn g<T: Copy>(v: &[T], at: &[Option<usize>], zero: T) -> Vec<T> {
            at.iter().map(|i| i.map_or(zero, |i| v[i])).collect()
        }
        match self {
            Lanes::F(v) => Lanes::F(g(v, at, 0.0)),
            Lanes::B(v) => Lanes::B(g(v, at, false)),
            Lanes::I(v) => Lanes::I(g(v, at, 0)),
        }
    }
}

/// An index into `n` lanes, none where out of range.
fn within(i: i64, n: usize) -> Option<usize> {
    (i >= 0 && (i as usize) < n).then_some(i as usize)
}

/// Each `len`-lane row of `x` by `f`, the rows' answers in order.
fn rows_of<T: Clone, U>(x: &[T], len: usize, mut f: impl FnMut(usize, &[T]) -> Vec<U>) -> Vec<U> {
    if len == 0 {
        return Vec::new();
    }
    x.chunks(len)
        .enumerate()
        .flat_map(|(r, c)| f(r, c))
        .collect()
}

fn pick(len: usize, i: usize) -> usize {
    if len == 1 { 0 } else { i }
}

fn bf16(x: f32) -> f32 {
    eta_ir::types::bf16_to_f32(eta_ir::types::bf16_bits(x))
}

/// `x` as `ty` holds it: a bf16 rounded, an integer wrapped to 32 bits.
fn store(ty: Ty, value: Lanes) -> Lanes {
    match (ty, value) {
        (Ty::Bf16, Lanes::F(v)) => Lanes::F(v.into_iter().map(bf16).collect()),
        (Ty::I32, Lanes::I(v)) => Lanes::I(v.into_iter().map(|x| i64::from(x as i32)).collect()),
        (Ty::U32, Lanes::I(v)) => Lanes::I(v.into_iter().map(|x| i64::from(x as u32)).collect()),
        (_, v) => v,
    }
}

fn canonical<T: Copy>(row: &[T], identity: T, combine: impl Fn(T, T) -> T + Copy) -> T {
    if row.is_empty() {
        return identity;
    }
    let mut level = row.to_vec();
    while level.len() > 1 {
        let mut next = Vec::with_capacity(level.len().div_ceil(32));
        for chunk in level.chunks(32) {
            let mut lanes = [identity; 32];
            lanes[..chunk.len()].copy_from_slice(chunk);
            for offset in [16usize, 8, 4, 2, 1] {
                for lane in 0..offset {
                    lanes[lane] = combine(lanes[lane], lanes[lane + offset]);
                }
            }
            next.push(lanes[0]);
        }
        level = next;
    }
    level[0]
}

/// The extremum of two lanes: a NaN loses; both NaN, `nan`; signed zeros by sign.
fn extremum(l: f32, r: f32, max: bool, nan: Option<f32>) -> f32 {
    match (l.is_nan(), r.is_nan()) {
        (true, true) => nan.unwrap_or(l),
        (true, false) => r,
        (false, true) => l,
        (false, false) if l == 0.0 && r == 0.0 => {
            let negative = if max {
                l.is_sign_negative() && r.is_sign_negative()
            } else {
                l.is_sign_negative() || r.is_sign_negative()
            };
            if negative { -0.0 } else { 0.0 }
        }
        (false, false) => {
            if (l > r) == max {
                l
            } else {
                r
            }
        }
    }
}

/// The first lane holding the row's largest (a NaN never), 0 where none does.
fn argmax(row: &[f32]) -> i64 {
    let top = row
        .iter()
        .fold(f32::NEG_INFINITY, |t, &x| if x > t { x } else { t });
    row.iter().position(|&x| x == top).unwrap_or(0) as i64
}

fn desc(row: &[f32], a: u32, b: u32) -> Ordering {
    let (x, y) = (row[a as usize], row[b as usize]);
    match (x.is_nan(), y.is_nan()) {
        (true, true) => a.cmp(&b),
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => y.partial_cmp(&x).unwrap_or(Ordering::Equal).then(a.cmp(&b)),
    }
}

/// The nucleus cut: each lane, in descending order, kept while the mass before it is under `p`.
/// The 64 largest first, the whole row sorted only where they don't hold `p`, as the
/// interpreter walks it.
pub(super) fn nucleus(row: &[f32], p: f32) -> Vec<bool> {
    const WIDE: usize = 64;
    const GIVE_UP: usize = 32 * WIDE;
    let mut keep = vec![false; row.len()];
    let prefix = || -> Option<Vec<u32>> {
        if p.is_nan() || WIDE >= row.len() {
            return None;
        }
        let mut best: Vec<u32> = Vec::with_capacity(WIDE + 1);
        let mut inserts = 0usize;
        for (i, &value) in row.iter().enumerate() {
            if value.is_nan() || value < 0.0 {
                return None;
            }
            let i = i as u32;
            if best.len() == WIDE && desc(row, i, best[WIDE - 1]) != Ordering::Less {
                continue;
            }
            let at = best.partition_point(|&b| desc(row, b, i) == Ordering::Less);
            best.insert(at, i);
            best.truncate(WIDE);
            inserts += 1;
            if inserts > GIVE_UP {
                return None;
            }
        }
        Some(best)
    };
    if let Some(best) = prefix() {
        let mut excl = 0.0f32;
        let mut held = Vec::new();
        for &i in &best {
            if excl >= p {
                break;
            }
            held.push(i);
            excl += row[i as usize];
        }
        if excl >= p {
            for i in held {
                keep[i as usize] = true;
            }
            return keep;
        }
    }
    let mut order: Vec<u32> = (0..row.len() as u32).collect();
    order.sort_by(|&a, &b| desc(row, a, b));
    let mut excl = 0.0f32;
    for i in order {
        keep[i as usize] = excl < p;
        excl += row[i as usize];
    }
    keep
}

/// How a program's ops over a whole row come to their one answer: an f32 sum, the rank cut and
/// the nucleus cut. [`Whole`] as the interpreter, over the row in its canonical order; the
/// wafer's split over the head's rows answers to [`super::rows::Rows`]. (A max, a min and an
/// argmax have one answer in any order.)
pub trait Wide {
    /// The row's f32 sum.
    fn sum(&self, row: &[f32]) -> f32 {
        canonical(row, 0.0, |a, b| a + b)
    }
    /// Each lane at least the `k`-th largest (NaNs never).
    fn rank(&self, row: &[f32], k: usize) -> Vec<bool> {
        let mut keep = vec![false; row.len()];
        eta_ir::rank::rank_cut(row, k, |i| keep[i] = true);
        keep
    }
    /// The nucleus cut ([`nucleus`]).
    fn mass(&self, row: &[f32], p: f32) -> Vec<bool> {
        nucleus(row, p)
    }
    /// The nucleus cut of the row normalized ([`piv::RELMASS`]): the mass under `p` times its
    /// [`Wide::sum`].
    fn relmass(&self, row: &[f32], p: f32) -> Vec<bool> {
        self.mass(row, p * self.sum(row))
    }
    /// A mass cut ([`piv::MASS`], or `rel` [`piv::RELMASS`]) over a nonnegative row (an exp's,
    /// [`super::device::NONNEG`]): the wafer's is approximate ([`super::rows::Rows`]), the
    /// interpreter's [`Wide::mass`] / [`Wide::relmass`].
    fn mass_nonneg(&self, row: &[f32], p: f32, rel: bool) -> Vec<bool> {
        if rel {
            self.relmass(row, p)
        } else {
            self.mass(row, p)
        }
    }
    /// `n` lanes of noise of `kind` ([`rng`]), keyed by (key, counter) or, `stream`, ambient:
    /// eta-ir's.
    fn rng(&self, keyed: Option<(u32, u32)>, stream: u32, n: usize, kind: u8) -> Vec<f32> {
        let seed = match keyed {
            Some((key, counter)) => eta_ir::rng::keyed_seed(key, counter),
            None => eta_ir::rng::seed_eff_stream(0, stream),
        };
        (0..n as u32)
            .map(|i| match kind {
                rng::UNIFORM => eta_ir::rng::hash_uniform(seed, i),
                rng::GUMBEL => -((-(eta_ir::rng::hash_uniform(seed, i).ln())).ln()),
                _ => eta_ir::rng::hash_normal(seed, i),
            })
            .collect()
    }
    /// The Gumbel noise -ln(-ln u) of the rng state (key, counter) at ids 0..n: eta-ir's.
    fn noise(&self, key: u32, counter: u32, n: usize) -> Vec<f32> {
        let seed = eta_ir::rng::keyed_seed(key, counter);
        (0..n)
            .map(|i| -((-(eta_ir::rng::hash_uniform(seed, i as u32).ln())).ln()))
            .collect()
    }
}

/// The interpreter's whole-row answers.
pub struct Whole;

impl Wide for Whole {}

/// Runs `program` over the logits row `logits` and the seat's `bank` (its slots' lanes,
/// written back by the program's stores): the token drawn.
///
/// # Errors
/// A malformed program (a register read before written, an unknown opcode).
pub fn run(program: &Program, logits: &[f32], bank: &mut [Lanes]) -> Result<i64, String> {
    run_on(program, logits, bank, &Whole)
}

/// [`run`], with `wide`'s answers to the whole-row ops.
///
/// # Errors
/// As [`run`].
pub fn run_on(
    program: &Program,
    logits: &[f32],
    bank: &mut [Lanes],
    wide: &dyn Wide,
) -> Result<i64, String> {
    let mut regs: Vec<Option<Lanes>> = vec![None; program.regs.len()];
    regs[0] = Some(Lanes::F(logits.to_vec()));
    let get = |regs: &[Option<Lanes>], r: u32| -> Result<Lanes, String> {
        regs.get(r as usize)
            .cloned()
            .flatten()
            .ok_or_else(|| format!("register {r} is read before it is written"))
    };
    for instr in &program.code {
        let f = Fields::decode(instr);
        let ty = f.ty;
        let value = match f.op {
            op::LOAD => bank[f.imm as usize].clone(),
            op::STORE => {
                bank[f.imm as usize] = get(&regs, f.a)?;
                continue;
            }
            op::CONST => match ty {
                Ty::F32 | Ty::Bf16 => Lanes::F(vec![f32::from_bits(f.imm)]),
                Ty::Bool => Lanes::B(vec![f.imm != 0]),
                Ty::I32 => Lanes::I(vec![i64::from(f.imm as i32)]),
                Ty::U32 => Lanes::I(vec![i64::from(f.imm)]),
            },
            op::MAP => {
                let a = get(&regs, f.a)?;
                match f.sub {
                    map::EXP => Lanes::F(a.f().into_iter().map(f32::exp).collect()),
                    map::LOG => Lanes::F(a.f().into_iter().map(f32::ln).collect()),
                    map::NEG => match a {
                        Lanes::I(v) => Lanes::I(v.into_iter().map(|x| x.wrapping_neg()).collect()),
                        other => Lanes::F(other.f().into_iter().map(|x| -x).collect()),
                    },
                    map::RECIP => Lanes::F(a.f().into_iter().map(|x| 1.0 / x).collect()),
                    map::SIN => Lanes::F(a.f().into_iter().map(f32::sin).collect()),
                    map::COS => Lanes::F(a.f().into_iter().map(f32::cos).collect()),
                    map::SQRT => Lanes::F(a.f().into_iter().map(f32::sqrt).collect()),
                    map::RSQRT => Lanes::F(a.f().into_iter().map(|x| 1.0 / x.sqrt()).collect()),
                    map::ABS => match a {
                        Lanes::I(v) => Lanes::I(v.into_iter().map(i64::abs).collect()),
                        Lanes::B(v) => Lanes::B(v),
                        Lanes::F(v) => Lanes::F(v.into_iter().map(f32::abs).collect()),
                    },
                    map::SIGN => match a {
                        Lanes::I(v) => Lanes::I(v.into_iter().map(i64::signum).collect()),
                        other => Lanes::F(
                            other
                                .f()
                                .into_iter()
                                .map(|x| {
                                    if x > 0.0 {
                                        1.0
                                    } else if x < 0.0 {
                                        -1.0
                                    } else {
                                        0.0
                                    }
                                })
                                .collect(),
                        ),
                    },
                    map::CAST => match ty {
                        Ty::F32 | Ty::Bf16 => Lanes::F(a.f()),
                        Ty::Bool => Lanes::B(a.f().into_iter().map(|x| x != 0.0).collect()),
                        Ty::I32 => match a {
                            Lanes::F(v) => {
                                Lanes::I(v.into_iter().map(|x| i64::from(x as i32)).collect())
                            }
                            other => Lanes::I(other.i()),
                        },
                        Ty::U32 => match a {
                            Lanes::F(v) => {
                                Lanes::I(v.into_iter().map(|x| i64::from(x as u32)).collect())
                            }
                            other => Lanes::I(other.i()),
                        },
                    },
                    s => return Err(format!("no map {s}")),
                }
            }
            op::BIN => {
                let (a, b) = (get(&regs, f.a)?, get(&regs, f.b)?);
                let n = a.len().max(b.len());
                if matches!(a, Lanes::F(_)) {
                    let (x, y) = (a.f(), b.f());
                    let g: fn(f32, f32) -> f32 = match f.sub {
                        bin::ADD => |x, y| x + y,
                        bin::SUB => |x, y| x - y,
                        bin::MUL => |x, y| x * y,
                        bin::DIV => |x, y| x / y,
                        bin::MAX => |x, y| extremum(x, y, true, None),
                        bin::MIN => |x, y| extremum(x, y, false, None),
                        bin::REM => |x, y| x % y,
                        s => return Err(format!("no bin {s}")),
                    };
                    Lanes::F(
                        (0..n)
                            .map(|i| g(x[pick(x.len(), i)], y[pick(y.len(), i)]))
                            .collect(),
                    )
                } else {
                    let (x, y) = (a.i(), b.i());
                    let g: fn(i64, i64) -> i64 = match f.sub {
                        bin::ADD => i64::wrapping_add,
                        bin::SUB => i64::wrapping_sub,
                        bin::MUL => i64::wrapping_mul,
                        bin::DIV => |x, y| if y == 0 { 0 } else { x.wrapping_div(y) },
                        bin::MAX => i64::max,
                        bin::MIN => i64::min,
                        bin::REM => |x, y| if y == 0 { 0 } else { x.wrapping_rem(y) },
                        s => return Err(format!("no bin {s}")),
                    };
                    Lanes::I(
                        (0..n)
                            .map(|i| g(x[pick(x.len(), i)], y[pick(y.len(), i)]))
                            .collect(),
                    )
                }
            }
            op::CMP => {
                let (a, b) = (get(&regs, f.a)?, get(&regs, f.b)?);
                let n = a.len().max(b.len());
                let k = f.sub;
                let ord = |o: Option<Ordering>| match k {
                    cmp::GT => o == Some(Ordering::Greater),
                    cmp::GE => matches!(o, Some(Ordering::Greater | Ordering::Equal)),
                    cmp::EQ => o == Some(Ordering::Equal),
                    cmp::NE => o != Some(Ordering::Equal),
                    cmp::LT => o == Some(Ordering::Less),
                    _ => matches!(o, Some(Ordering::Less | Ordering::Equal)),
                };
                if matches!(a, Lanes::F(_)) {
                    let (x, y) = (a.f(), b.f());
                    Lanes::B(
                        (0..n)
                            .map(|i| ord(x[pick(x.len(), i)].partial_cmp(&y[pick(y.len(), i)])))
                            .collect(),
                    )
                } else {
                    let (x, y) = (a.i(), b.i());
                    Lanes::B(
                        (0..n)
                            .map(|i| ord(Some(x[pick(x.len(), i)].cmp(&y[pick(y.len(), i)]))))
                            .collect(),
                    )
                }
            }
            op::LOGIC => {
                let a = get(&regs, f.a)?.b();
                if f.sub == logic::NOT {
                    Lanes::B(a.into_iter().map(|x| !x).collect())
                } else {
                    let b = get(&regs, f.b)?.b();
                    let n = a.len().max(b.len());
                    let and = f.sub == logic::AND;
                    Lanes::B(
                        (0..n)
                            .map(|i| {
                                let (p, q) = (a[pick(a.len(), i)], b[pick(b.len(), i)]);
                                if and { p && q } else { p || q }
                            })
                            .collect(),
                    )
                }
            }
            op::SEL => {
                let c = get(&regs, f.a)?.b();
                let (a, b) = (get(&regs, f.b)?, get(&regs, f.c)?);
                let n = c.len().max(a.len()).max(b.len());
                let s = |i: usize| c[pick(c.len(), i)];
                match ty {
                    Ty::Bool => {
                        let (x, y) = (a.b(), b.b());
                        Lanes::B(
                            (0..n)
                                .map(|i| {
                                    if s(i) {
                                        x[pick(x.len(), i)]
                                    } else {
                                        y[pick(y.len(), i)]
                                    }
                                })
                                .collect(),
                        )
                    }
                    Ty::I32 | Ty::U32 => {
                        let (x, y) = (a.i(), b.i());
                        Lanes::I(
                            (0..n)
                                .map(|i| {
                                    if s(i) {
                                        x[pick(x.len(), i)]
                                    } else {
                                        y[pick(y.len(), i)]
                                    }
                                })
                                .collect(),
                        )
                    }
                    _ => {
                        let (x, y) = (a.f(), b.f());
                        Lanes::F(
                            (0..n)
                                .map(|i| {
                                    if s(i) {
                                        x[pick(x.len(), i)]
                                    } else {
                                        y[pick(y.len(), i)]
                                    }
                                })
                                .collect(),
                        )
                    }
                }
            }
            op::RED => {
                let a = get(&regs, f.a)?;
                let rows = (program.regs[f.d as usize].lanes as usize).max(1);
                let len = a.len() / rows;
                match (f.sub, &a) {
                    (red::ARGMAX, Lanes::F(x)) => Lanes::I(rows_of(x, len, |_, r| vec![argmax(r)])),
                    (red::ARGMAX, other) => Lanes::I(rows_of(&other.i(), len, |_, x| {
                        let top = x.iter().copied().max().unwrap_or(0);
                        vec![x.iter().position(|&v| v == top).unwrap_or(0) as i64]
                    })),
                    (s, Lanes::F(x)) => Lanes::F(rows_of(x, len, |_, x| {
                        vec![match s {
                            red::SUM => wide.sum(x),
                            red::MAX => canonical(x, f32::NEG_INFINITY, |a, b| {
                                extremum(a, b, true, Some(f32::NEG_INFINITY))
                            }),
                            _ => canonical(x, f32::INFINITY, |a, b| {
                                extremum(a, b, false, Some(f32::INFINITY))
                            }),
                        }]
                    })),
                    (s, other) => Lanes::I(rows_of(&other.i(), len, |_, x| {
                        vec![match s {
                            red::SUM => canonical(x, 0, i64::wrapping_add),
                            red::MAX => canonical(x, i64::MIN, i64::max),
                            _ => canonical(x, i64::MAX, i64::min),
                        }]
                    })),
                }
            }
            op::PIV => {
                let nonneg = instr[0] & super::device::NONNEG != 0;
                let x = get(&regs, f.a)?.f();
                let payload = get(&regs, f.b)?;
                let len = if f.imm == 0 { x.len() } else { f.imm as usize };
                let (pi, pf) = (payload.i(), payload.f());
                Lanes::B(rows_of(&x, len, |r, x| match f.sub {
                    piv::RANK => {
                        let k = pi[pick(pi.len(), r)].clamp(0, x.len() as i64) as usize;
                        wide.rank(x, k)
                    }
                    piv::MASS | piv::RELMASS if nonneg => {
                        wide.mass_nonneg(x, pf[pick(pf.len(), r)], f.sub == piv::RELMASS)
                    }
                    piv::MASS => wide.mass(x, pf[pick(pf.len(), r)]),
                    piv::RELMASS => wide.relmass(x, pf[pick(pf.len(), r)]),
                    _ => {
                        let t = pf[pick(pf.len(), r)];
                        x.iter().map(|&v| v >= t).collect()
                    }
                }))
            }
            op::GARG => {
                let x = get(&regs, f.a)?.f();
                let keep = get(&regs, f.b)?.b();
                let s = get(&regs, f.c)?.f()[0];
                let state = get(&regs, f.imm)?.i();
                let g = wide.noise(state[0] as u32, state[1] as u32, x.len());
                let perturbed: Vec<f32> = (0..x.len())
                    .map(|i| {
                        if keep[pick(keep.len(), i)] {
                            x[i] * s + g[i]
                        } else {
                            f32::NEG_INFINITY
                        }
                    })
                    .collect();
                let rows = (program.regs[f.d as usize].lanes as usize).max(1);
                Lanes::I(rows_of(&perturbed, perturbed.len() / rows, |_, r| {
                    vec![argmax(r)]
                }))
            }
            op::SCAT => {
                let base = get(&regs, f.a)?;
                let idx = get(&regs, f.b)?.i();
                let vals = get(&regs, f.c)?;
                let rest = (f.imm as usize).max(1);
                let n0 = base.len() / rest;
                let one = vals.len() == 1 && idx.len() * rest != 1;
                let add = f.sub == scat::ADD;
                let at = |k: usize, r: usize| if one { 0 } else { k * rest + r };
                match base {
                    Lanes::F(mut out) => {
                        let v = vals.f();
                        for (k, &i) in idx.iter().enumerate() {
                            let Some(i) = within(i, n0) else { continue };
                            for r in 0..rest {
                                let (d, x) = (&mut out[i * rest + r], v[at(k, r)]);
                                if add { *d += x } else { *d = x }
                            }
                        }
                        Lanes::F(out)
                    }
                    other => {
                        let boolean = matches!(other, Lanes::B(_));
                        let mut out = other.i();
                        let v = vals.i();
                        for (k, &i) in idx.iter().enumerate() {
                            let Some(i) = within(i, n0) else { continue };
                            for r in 0..rest {
                                let (d, x) = (&mut out[i * rest + r], v[at(k, r)]);
                                if add { *d = d.wrapping_add(x) } else { *d = x }
                            }
                        }
                        if boolean {
                            Lanes::B(out.into_iter().map(|x| x != 0).collect())
                        } else {
                            Lanes::I(out)
                        }
                    }
                }
            }
            op::IOTA => Lanes::I((0..i64::from(f.imm)).collect()),
            op::SCAN => {
                let a = get(&regs, f.a)?;
                let len = f.imm as usize;
                let sum = f.sub == scan::SUM;
                match a {
                    Lanes::I(x) => Lanes::I(rows_of(&x, len, |_, r| {
                        let mut acc = i64::from(!sum);
                        r.iter()
                            .map(|&v| {
                                acc = if sum {
                                    acc.wrapping_add(v)
                                } else {
                                    acc.wrapping_mul(v)
                                };
                                acc
                            })
                            .collect()
                    })),
                    other => Lanes::F(rows_of(&other.f(), len, |_, r| {
                        let mut acc = if sum { 0.0 } else { 1.0 };
                        r.iter()
                            .map(|&v| {
                                acc = if sum { acc + v } else { acc * v };
                                acc
                            })
                            .collect()
                    })),
                }
            }
            op::SORT => {
                let x = get(&regs, f.a)?.f();
                let (len, k) = (f.c as usize, f.imm as usize);
                let order = rows_of(&x, len, |_, r| {
                    let mut o: Vec<u32> = (0..r.len() as u32).collect();
                    o.sort_by(|&a, &b| desc(r, a, b));
                    o.truncate(k);
                    o
                });
                if f.sub == 0 {
                    Lanes::F(
                        order
                            .iter()
                            .enumerate()
                            .map(|(j, &i)| x[j / k * len + i as usize])
                            .collect(),
                    )
                } else {
                    Lanes::I(order.into_iter().map(i64::from).collect())
                }
            }
            op::XPOSE => {
                let a = get(&regs, f.a)?;
                let m = (f.imm as usize).max(1);
                let n = a.len() / m;
                let at: Vec<Option<usize>> =
                    (0..a.len()).map(|o| Some(o % m * n + o / m)).collect();
                a.gather(&at)
            }
            op::BCAST => {
                let a = get(&regs, f.a)?;
                let at0 = f.imm as usize;
                let r = program.aux[at0] as usize;
                let dims = &program.aux[at0 + 1..at0 + 1 + 2 * r];
                let n = program.regs[f.d as usize].lanes as usize;
                let at: Vec<Option<usize>> = (0..n)
                    .map(|o| {
                        let (mut rem, mut src) = (o, 0usize);
                        for d in dims.chunks(2) {
                            let t = (d[0] as usize).max(1);
                            src += rem / t * d[1] as usize;
                            rem %= t;
                        }
                        Some(src.min(a.len() - 1))
                    })
                    .collect();
                a.gather(&at)
            }
            op::MATMUL => {
                let (x, y) = (get(&regs, f.a)?.f(), get(&regs, f.b)?.f());
                let k = (f.imm as usize).max(1);
                let (m, n) = (x.len() / k, y.len() / k);
                let mut out = vec![0.0f32; m * n];
                for i in 0..m {
                    for l in 0..k {
                        let xv = x[i * k + l];
                        if xv == 0.0 {
                            continue;
                        }
                        for j in 0..n {
                            out[i * n + j] += xv * y[l * n + j];
                        }
                    }
                }
                Lanes::F(out)
            }
            op::GATH => {
                let a = get(&regs, f.a)?;
                let idx = get(&regs, f.b)?.i();
                let w = (f.imm as usize).max(1);
                let at: Vec<Option<usize>> = if f.sub == gath::ROWS {
                    let n0 = a.len() / w;
                    idx.iter()
                        .flat_map(|&i| {
                            let row = within(i, n0);
                            (0..w).map(move |r| row.map(|i| i * w + r))
                        })
                        .collect()
                } else {
                    (0..a.len() / w)
                        .map(|i| within(idx[i], w).map(|c| i * w + c))
                        .collect()
                };
                a.gather(&at)
            }
            op::MASKW => {
                let x = get(&regs, f.a)?.f();
                let words = get(&regs, f.b)?.i();
                let n = (f.imm as usize).max(1);
                Lanes::F(
                    x.iter()
                        .enumerate()
                        .map(|(j, &l)| {
                            let c = j % n;
                            let bit = words.get(c >> 5).map_or(0, |&w| (w >> (c & 31)) & 1);
                            if bit == 1 { l } else { f32::NEG_INFINITY }
                        })
                        .collect(),
                )
            }
            op::WMASK => {
                let pos = get(&regs, f.a)?.i();
                let (len, window, sink) = (f.imm, f.b, f.c);
                Lanes::B(
                    pos.iter()
                        .flat_map(|&p| {
                            let p = p as u32;
                            (0..len).map(move |key| {
                                key <= p
                                    && match f.sub {
                                        wmask::CAUSAL => true,
                                        wmask::SLIDING => key.saturating_add(window) > p,
                                        _ => key < sink || key.saturating_add(window) > p,
                                    }
                            })
                        })
                        .collect(),
                )
            }
            op::RNG => {
                let keyed = if f.sub & rng::AMBIENT == 0 {
                    let st = get(&regs, f.a)?.i();
                    Some((st[0] as u32, st[1] as u32))
                } else {
                    None
                };
                Lanes::F(wide.rng(keyed, f.c, f.imm as usize, f.sub & !rng::AMBIENT))
            }
            o => return Err(format!("no opcode {o}")),
        };
        regs[f.d as usize] = Some(store(ty, value));
    }
    match get(&regs, program.token)? {
        Lanes::I(v) => Ok(v[0]),
        _ => Err("the token is not an integer".into()),
    }
}
