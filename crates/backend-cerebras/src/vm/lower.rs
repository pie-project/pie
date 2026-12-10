//! A launch package's epilogue as a VM [`Program`], or why not, by name.

use std::collections::HashMap;

use eta_compiler::codegen::launch::{LaunchPackage, LaunchValue, ValueOrigin};
use eta_ir::Predicate;
use eta_ir::op::Op;
use eta_ir::registry::Stage;

use eta_ir::RngKind;

use super::isa::{
    Decl, Fields, Program, Slot, Ty, bin, cmp, gath, logic, map, op, piv, red, rng, scan, scat,
    wmask,
};

type R<T> = Result<T, String>;

struct Lower<'a> {
    values: HashMap<u32, &'a LaunchValue>,
    output: &'a str,
    regs: Vec<Decl>,
    bank: Vec<Slot>,
    code: Vec<Fields>,
    aux: Vec<u32>,
    of: HashMap<u32, u32>,
}

fn lanes(shape: &[u32]) -> u32 {
    shape.iter().product::<u32>().max(1)
}

impl<'a> Lower<'a> {
    fn decl(&self, id: u32) -> R<Decl> {
        let v = self
            .values
            .get(&id)
            .ok_or_else(|| format!("value {id} is not the package's"))?;
        let ty = Ty::of(v.dtype).ok_or_else(|| format!("value {id} is a {:?}", v.dtype))?;
        Ok(Decl {
            ty,
            lanes: lanes(&v.shape),
        })
    }

    fn shape(&self, id: u32) -> R<Vec<u32>> {
        self.values
            .get(&id)
            .map(|v| v.shape.clone())
            .ok_or_else(|| format!("value {id} is not the package's"))
    }

    /// The lanes of `id`'s last axis (1 for a scalar).
    fn row(&self, id: u32) -> R<u32> {
        Ok(self.shape(id)?.last().copied().unwrap_or(1).max(1))
    }

    fn fresh(&mut self, decl: Decl) -> u32 {
        self.regs.push(decl);
        (self.regs.len() - 1) as u32
    }

    fn slot(&mut self, channel: u32, decl: Decl) -> u32 {
        if let Some(at) = self.bank.iter().position(|s| s.channel == channel) {
            return at as u32;
        }
        self.bank.push(Slot { channel, decl });
        (self.bank.len() - 1) as u32
    }

    fn emit(&mut self, op: u8, sub: u8, d: u32, [a, b, c]: [u32; 3], imm: u32) {
        let ty = self.regs[d as usize].ty;
        self.code.push(Fields {
            op,
            sub,
            ty,
            d,
            a,
            b,
            c,
            imm,
        });
    }

    /// The register holding value `id`, loading what the pass reads into one first.
    fn reg(&mut self, id: u32) -> R<u32> {
        if let Some(&r) = self.of.get(&id) {
            return Ok(r);
        }
        let v = *self
            .values
            .get(&id)
            .ok_or_else(|| format!("value {id} is not the package's"))?;
        let decl = self.decl(id)?;
        let r = match v.source {
            ValueOrigin::ChannelRead | ValueOrigin::ChannelTake => {
                let slot = self.slot(v.channel, decl);
                let r = self.fresh(decl);
                self.emit(op::LOAD, 0, r, [0, 0, 0], slot);
                r
            }
            ValueOrigin::Const => {
                let r = self.fresh(decl);
                self.emit(op::CONST, 0, r, [0, 0, 0], v.literal_bits);
                r
            }
            ValueOrigin::Output if v.output.as_deref() == Some(self.output) => 0,
            ValueOrigin::Output => {
                return Err(format!("reads output {:?}, not the logits", v.output));
            }
            other => return Err(format!("value {id} comes from {other:?}")),
        };
        self.of.insert(id, r);
        Ok(r)
    }

    fn op(&mut self, result: u32, op_: &Op) -> R<Option<u32>> {
        let mut token = None;
        let decl = self.decl(result)?;
        let unary = |l: &mut Self, sub: u8, a: u32| -> R<u32> {
            let a = l.reg(a)?;
            let d = l.fresh(decl);
            l.emit(op::MAP, sub, d, [a, 0, 0], 0);
            Ok(d)
        };
        let binary = |l: &mut Self, code: u8, sub: u8, a: u32, b: u32| -> R<u32> {
            let (a, b) = (l.reg(a)?, l.reg(b)?);
            let d = l.fresh(decl);
            l.emit(code, sub, d, [a, b, 0], 0);
            Ok(d)
        };
        let d = match *op_ {
            Op::Reshape { value, .. } => {
                let r = self.reg(value)?;
                if self.regs[r as usize].lanes != decl.lanes {
                    return Err(format!("reshape of value {value} changes its lanes"));
                }
                r
            }
            Op::Cast { value, .. } => unary(self, map::CAST, value)?,
            Op::Exp(a) => unary(self, map::EXP, a)?,
            Op::Log(a) => unary(self, map::LOG, a)?,
            Op::Neg(a) => unary(self, map::NEG, a)?,
            Op::Recip(a) => unary(self, map::RECIP, a)?,
            Op::Sin(a) => unary(self, map::SIN, a)?,
            Op::Cos(a) => unary(self, map::COS, a)?,
            Op::Sqrt(a) => unary(self, map::SQRT, a)?,
            Op::Rsqrt(a) => unary(self, map::RSQRT, a)?,
            Op::Abs(a) => unary(self, map::ABS, a)?,
            Op::Sign(a) => unary(self, map::SIGN, a)?,
            Op::Rem(a, b) => binary(self, op::BIN, bin::REM, a, b)?,
            Op::Add(a, b) => binary(self, op::BIN, bin::ADD, a, b)?,
            Op::Sub(a, b) => binary(self, op::BIN, bin::SUB, a, b)?,
            Op::Mul(a, b) => binary(self, op::BIN, bin::MUL, a, b)?,
            Op::Div(a, b) => binary(self, op::BIN, bin::DIV, a, b)?,
            Op::MaxElem(a, b) => binary(self, op::BIN, bin::MAX, a, b)?,
            Op::MinElem(a, b) => binary(self, op::BIN, bin::MIN, a, b)?,
            Op::Gt(a, b) => binary(self, op::CMP, cmp::GT, a, b)?,
            Op::Ge(a, b) => binary(self, op::CMP, cmp::GE, a, b)?,
            Op::Eq(a, b) => binary(self, op::CMP, cmp::EQ, a, b)?,
            Op::Ne(a, b) => binary(self, op::CMP, cmp::NE, a, b)?,
            Op::Lt(a, b) => binary(self, op::CMP, cmp::LT, a, b)?,
            Op::Le(a, b) => binary(self, op::CMP, cmp::LE, a, b)?,
            Op::And(a, b) => binary(self, op::LOGIC, logic::AND, a, b)?,
            Op::Or(a, b) => binary(self, op::LOGIC, logic::OR, a, b)?,
            Op::Not(a) => {
                let a = self.reg(a)?;
                let d = self.fresh(decl);
                self.emit(op::LOGIC, logic::NOT, d, [a, 0, 0], 0);
                d
            }
            Op::Select { cond, a, b } => {
                let (c, a, b) = (self.reg(cond)?, self.reg(a)?, self.reg(b)?);
                let d = self.fresh(decl);
                self.emit(op::SEL, 0, d, [c, a, b], 0);
                d
            }
            Op::ReduceSum(a) | Op::ReduceMax(a) | Op::ReduceMin(a) | Op::ReduceArgmax(a) => {
                let sub = match op_ {
                    Op::ReduceSum(_) => red::SUM,
                    Op::ReduceMax(_) => red::MAX,
                    Op::ReduceMin(_) => red::MIN,
                    _ => red::ARGMAX,
                };
                let a = self.reg(a)?;
                let d = self.fresh(decl);
                self.emit(op::RED, sub, d, [a, 0, 0], 0);
                if sub == red::ARGMAX && decl.lanes == 1 {
                    token = Some(d);
                }
                d
            }
            Op::PivotThreshold { input, predicate } => {
                let (sub, payload) = match predicate {
                    Predicate::RankLe(p) => (piv::RANK, p),
                    Predicate::CummassLe(p) => (piv::MASS, p),
                    Predicate::ProbGe(p) => (piv::PROB, p),
                };
                let n = self.row(input)?;
                let (a, b) = (self.reg(input)?, self.reg(payload)?);
                let d = self.fresh(decl);
                self.emit(op::PIV, sub, d, [a, b, 0], n);
                d
            }
            Op::GumbelArgmax {
                logits,
                keep,
                scale,
                state,
            } => {
                let (a, b, c, s) = (
                    self.reg(logits)?,
                    self.reg(keep)?,
                    self.reg(scale)?,
                    self.reg(state)?,
                );
                let d = self.fresh(decl);
                self.emit(op::GARG, 0, d, [a, b, c], s);
                if decl.lanes == 1 {
                    token = Some(d);
                }
                d
            }
            Op::ScatterAdd { base, idx, vals } | Op::ScatterSet { base, idx, vals } => {
                let sub = if matches!(op_, Op::ScatterAdd { .. }) {
                    scat::ADD
                } else {
                    scat::SET
                };
                let rest = lanes(&self.shape(base)?[1..]);
                let (a, b, c) = (self.reg(base)?, self.reg(idx)?, self.reg(vals)?);
                let d = self.fresh(decl);
                self.emit(op::SCAT, sub, d, [a, b, c], rest);
                d
            }
            Op::CumSum(a) | Op::CumProd(a) => {
                let sub = if matches!(op_, Op::CumSum(_)) {
                    scan::SUM
                } else {
                    scan::PROD
                };
                let n = self.row(a)?;
                let a = self.reg(a)?;
                let d = self.fresh(decl);
                self.emit(op::SCAN, sub, d, [a, 0, 0], n);
                d
            }
            Op::SortDesc(input) | Op::TopK { input, .. } => {
                let n = self.row(input)?;
                let k = match *op_ {
                    Op::TopK { k, .. } => k,
                    _ => n,
                };
                let a = self.reg(input)?;
                let d = self.fresh(decl);
                self.emit(op::SORT, 0, d, [a, 0, n], k);
                let ids = self.decl(result + 1)?;
                let e = self.fresh(ids);
                self.emit(op::SORT, 1, e, [a, 0, n], k);
                self.of.insert(result + 1, e);
                d
            }
            Op::Transpose(a) => {
                let m = self.shape(a)?.first().copied().unwrap_or(1);
                let a = self.reg(a)?;
                let d = self.fresh(decl);
                self.emit(op::XPOSE, 0, d, [a, 0, 0], m);
                d
            }
            Op::Broadcast { value, ref shape } => {
                let src = self.shape(value)?;
                let dst: Vec<u32> = shape.dims().to_vec();
                let r = dst.len();
                // `src` aligned to `dst`'s leading axes, as eta's broadcast_value reads it
                let sdim = |i: usize| src.get(i).copied().unwrap_or(1);
                let at = self.aux.len() as u32;
                self.aux.push(r as u32);
                let (mut ts, mut ss) = (vec![1u32; r], vec![1u32; r]);
                for i in (0..r.saturating_sub(1)).rev() {
                    ts[i] = ts[i + 1] * dst[i + 1];
                    ss[i] = ss[i + 1] * sdim(i + 1);
                }
                for i in 0..r {
                    self.aux.push(ts[i]);
                    self.aux.push(if sdim(i) == 1 { 0 } else { ss[i] });
                }
                let a = self.reg(value)?;
                let d = self.fresh(decl);
                self.emit(op::BCAST, 0, d, [a, 0, 0], at);
                d
            }
            Op::MatMul(a, b) => {
                let k = self.row(a)?;
                let (a, b) = (self.reg(a)?, self.reg(b)?);
                let d = self.fresh(decl);
                self.emit(op::MATMUL, 0, d, [a, b, 0], k);
                d
            }
            Op::Gather { src, idx } => {
                let rest = lanes(&self.shape(src)?[1..]);
                let (a, b) = (self.reg(src)?, self.reg(idx)?);
                let d = self.fresh(decl);
                self.emit(op::GATH, gath::ROWS, d, [a, b, 0], rest);
                d
            }
            Op::GatherRow { src, idx } => {
                let n = self.row(src)?;
                let (a, b) = (self.reg(src)?, self.reg(idx)?);
                let d = self.fresh(decl);
                self.emit(op::GATH, gath::LANE, d, [a, b, 0], n);
                d
            }
            Op::MaskApply { logits, mask } => {
                let n = self.row(logits)?;
                let (a, b) = (self.reg(logits)?, self.reg(mask)?);
                let d = self.fresh(decl);
                self.emit(op::MASKW, 0, d, [a, b, 0], n);
                d
            }
            Op::CausalMask { positions, len }
            | Op::SlidingWindowMask { positions, len, .. }
            | Op::SinkWindowMask { positions, len, .. } => {
                let (sub, window, sink) = match *op_ {
                    Op::CausalMask { .. } => (wmask::CAUSAL, 0, 0),
                    Op::SlidingWindowMask { window, .. } => (wmask::SLIDING, window, 0),
                    Op::SinkWindowMask { window, sink, .. } => (wmask::SINK, window, sink),
                    _ => unreachable!(),
                };
                let a = self.reg(positions)?;
                let d = self.fresh(decl);
                self.emit(op::WMASK, sub, d, [a, window, sink], len);
                d
            }
            Op::Rng { kind, .. } | Op::RngKeyed { kind, .. } => {
                let sub = match kind {
                    RngKind::Uniform => rng::UNIFORM,
                    RngKind::Gumbel => rng::GUMBEL,
                    RngKind::Normal => rng::NORMAL,
                };
                let d = self.fresh(decl);
                if let Op::RngKeyed { state, .. } = *op_ {
                    let a = self.reg(state)?;
                    self.emit(op::RNG, sub, d, [a, 0, 0], decl.lanes);
                } else if let Op::Rng { stream, .. } = *op_ {
                    self.emit(op::RNG, sub | rng::AMBIENT, d, [0, 0, stream], decl.lanes);
                }
                d
            }
            Op::Iota { len } => {
                let d = self.fresh(decl);
                self.emit(op::IOTA, 0, d, [0, 0, 0], len);
                d
            }
            ref other => {
                let name = format!("{other:?}");
                let name = name
                    .split(['(', ' ', '{'])
                    .next()
                    .unwrap_or("?")
                    .to_string();
                return Err(format!("the VM runs no {name}"));
            }
        };
        self.of.insert(result, d);
        Ok(token)
    }
}

/// `package`'s epilogue over output `output` (the logits row) as a VM program, or why not.
pub fn lower(package: &LaunchPackage, output: &str) -> R<Program> {
    let mut stages = package
        .stages
        .iter()
        .filter(|s| !s.ops.is_empty() || !s.puts.is_empty());
    let stage = match (stages.next(), stages.next()) {
        (Some(s), None) if s.stage == Stage::Epilogue => s,
        (Some(s), None) => return Err(format!("its pass is a {:?}, not an epilogue", s.stage)),
        (None, _) => return Err("it runs no pass".into()),
        (Some(_), Some(_)) => return Err("it runs more than one stage".into()),
    };
    let mut l = Lower {
        values: package.values.iter().map(|v| (v.id, v)).collect(),
        output,
        regs: Vec::new(),
        bank: Vec::new(),
        code: Vec::new(),
        aux: Vec::new(),
        of: HashMap::new(),
    };
    let row = package
        .values
        .iter()
        .find(|v| v.source == ValueOrigin::Output && v.output.as_deref() == Some(output))
        .ok_or_else(|| format!("it reads no output {output}"))?;
    let decl = l.decl(row.id)?;
    l.regs.push(decl);
    let mut token = None;
    for o in &stage.ops {
        let op_ = o
            .to_op()
            .ok_or_else(|| format!("op tag {:#x} does not decode", o.tag))?;
        if let Some(t) = l.op(o.result_id, &op_)?
            && token.replace(t).is_some()
        {
            return Err("it draws more than one token".into());
        }
    }
    // (a channel the pass puts and never takes is the next lap's only by the host, which puts
    // every channel given the token: a prefill's carried histogram)
    for put in &stage.puts {
        let Some(slot) = l.bank.iter().position(|s| s.channel == put.channel) else {
            continue;
        };
        let slot = slot as u32;
        let r = l.reg(put.value)?;
        l.code.push(Fields {
            op: op::STORE,
            sub: 0,
            ty: l.regs[r as usize].ty,
            d: 0,
            a: r,
            b: 0,
            c: 0,
            imm: slot,
        });
    }
    let token = token.ok_or("it draws no token")?;
    relmass(&mut l.code, &l.regs, token);
    max_of_exp(&mut l.code, &mut l.regs, token);
    Ok(Program {
        regs: l.regs,
        bank: l.bank,
        code: (0..l.code.len())
            .map(|k| {
                let mut w = l.code[k].encode();
                if super::device::local(&l.code, k, token) {
                    w[0] |= super::device::LOCAL;
                }
                let f = l.code[k];
                if f.op == op::PIV
                    && l.code
                        .iter()
                        .any(|g| g.d == f.a && g.op == op::MAP && g.sub == map::EXP)
                {
                    w[0] |= super::device::NONNEG;
                }
                w
            })
            .collect(),
        aux: l.aux,
        token,
    })
}

/// The max of a softmax's exps, `RED MAX e` with `e = EXP((x - c) * s)` (`x` a wide row, `c`
/// and `s` scalars, `RED MAX x` already held as `m`), read on scalars instead:
/// `EXP((m - c) * s)` cast to the max's type. Each step is a correctly rounded op monotone in its
/// row operand for `s >= 0` (a temperature's reciprocal), so the largest lane's chain is the
/// largest result: the wide fold is dropped. (A negative `s`, no temperature, reads the
/// opposite end: out of the sampler's domain.)
fn max_of_exp(code: &mut Vec<Fields>, regs: &mut Vec<Decl>, token: u32) {
    let def = |code: &[Fields], r: u32| code.iter().position(|g| g.d == r && g.op != op::STORE);
    let mut k = 0;
    while k < code.len() {
        let f = code[k];
        let plan = (|| {
            if f.op != op::RED || f.sub != red::MAX || regs[f.d as usize].lanes != 1 || f.d == token
            {
                return None;
            }
            let ex = code[def(code, f.a)?];
            if ex.op != op::MAP || ex.sub != map::EXP {
                return None;
            }
            let mu = code[def(code, ex.a)?];
            if mu.op != op::BIN || mu.sub != bin::MUL {
                return None;
            }
            let lanes = |r: u32| regs[r as usize].lanes;
            let (u, sc) = if lanes(mu.b) == 1 && lanes(mu.a) > 1 {
                (mu.a, mu.b)
            } else {
                return None;
            };
            let su = code[def(code, u)?];
            if su.op != op::BIN || su.sub != bin::SUB || lanes(su.a) <= 1 || lanes(su.b) != 1 {
                return None;
            }
            let x = su.a;
            let dm = code[..k].iter().position(|g| {
                g.op == op::RED
                    && g.sub == red::MAX
                    && g.a == x
                    && lanes(g.d) == 1
                    && g.d != 0
                    && code
                        .iter()
                        .filter(|h| h.d == g.d && h.op != op::STORE)
                        .count()
                        == 1
            })?;
            Some((code[dm].d, su, mu, ex, sc))
        })();
        if let Some((m, su, mu, ex, sc)) = plan {
            let mut fresh = |ty| {
                regs.push(Decl { ty, lanes: 1 });
                (regs.len() - 1) as u32
            };
            let (r1, r2, r3) = (fresh(su.ty), fresh(mu.ty), fresh(ex.ty));
            let one = [
                Fields {
                    d: r1,
                    a: m,
                    b: su.b,
                    ..su
                },
                Fields {
                    d: r2,
                    a: r1,
                    b: sc,
                    ..mu
                },
                Fields { d: r3, a: r2, ..ex },
                Fields {
                    op: op::MAP,
                    sub: map::CAST,
                    ty: f.ty,
                    d: f.d,
                    a: r3,
                    b: 0,
                    c: 0,
                    imm: 0,
                },
            ];
            code.splice(k..=k, one);
            k += 4;
            continue;
        }
        k += 1;
    }
}

/// A logits-wide row normalized by its own sum, `q = e / RED SUM e` (`e` an exp's: no lane
/// below 0), read only where a positive scale changes nothing, is read as `e` itself and the sum
/// and the quotient dropped (the same answers up to the quotient's rounding; the device's wide
/// one-segment cuts):
/// - a rank cut `PIV RANK q`: `PIV RANK e`;
/// - a nucleus cut `PIV MASS q` (one segment): `PIV RELMASS e`, its threshold scaled by the sum;
/// - a min-p cut, `CMP q, (RED MAX q) * c`, `RED MAX q` read only by that product, the product
///   only by such compares: both on `e`.
fn relmass(code: &mut Vec<Fields>, regs: &[Decl], token: u32) {
    let readers = |code: &[Fields], r: u32| -> Vec<usize> {
        (0..code.len())
            .filter(|&k| {
                let f = code[k];
                [f.a, f.b, f.c].contains(&r)
                    || (f.op == op::GARG && f.imm == r)
                    || (f.op == op::STORE && f.a == r)
            })
            .collect()
    };
    let def = |code: &[Fields], r: u32| code.iter().position(|g| g.d == r && g.op != op::STORE);
    let wide = regs[0].lanes;
    let mut k = 0;
    while k < code.len() {
        let div = code[k];
        let plan = (|| {
            if div.op != op::BIN || div.sub != bin::DIV || div.a == 0 || div.b == 0 {
                return None;
            }
            let (q, e, s) = (div.d, div.a, div.b);
            if regs[q as usize].lanes != wide
                || regs[e as usize].lanes != wide
                || regs[s as usize].lanes != 1
                || [q, s].contains(&token)
            {
                return None;
            }
            let ds = def(code, s)?;
            let sum = code[ds];
            if sum.op != op::RED || sum.sub != red::SUM || sum.a != e || readers(code, s) != [k] {
                return None;
            }
            let de = def(code, e)?;
            if code[de].op != op::MAP || code[de].sub != map::EXP {
                return None;
            }
            // every reader of q scale-free
            let mut rewrite = Vec::new();
            for r in readers(code, q) {
                let f = code[r];
                let ok = match f.op {
                    op::PIV if f.a == q && f.b != q && (f.imm == 0 || f.imm == wide) => {
                        f.sub == piv::RANK || f.sub == piv::MASS
                    }
                    op::RED if f.sub == red::MAX && f.a == q && regs[f.d as usize].lanes == 1 => {
                        // its max read only by a product with a scalar, that only by compares of q
                        let m = f.d;
                        let mr = readers(code, m);
                        mr.len() == 1 && {
                            let g = code[mr[0]];
                            g.op == op::BIN
                                && g.sub == bin::MUL
                                && (g.a == m) != (g.b == m)
                                && ![g.a, g.b].contains(&q)
                                && readers(code, g.d).iter().all(|&c| {
                                    let h = code[c];
                                    h.op == op::CMP
                                        && h.sub != cmp::EQ
                                        && h.sub != cmp::NE
                                        && ((h.a == q && h.b == g.d) || (h.b == q && h.a == g.d))
                                })
                                && !readers(code, g.d).is_empty()
                                && g.d != token
                        }
                    }
                    op::CMP => true, // (checked through its RED MAX above)
                    _ => false,
                };
                if !ok {
                    return None;
                }
                rewrite.push(r);
            }
            // a compare of q must be one the max's product feeds
            for &r in &rewrite {
                let f = code[r];
                if f.op == op::CMP {
                    let t = if f.a == q { f.b } else { f.a };
                    let dt = def(code, t)?;
                    let g = code[dt];
                    let m = if g.a == q || g.b == q {
                        return None;
                    } else if def(code, g.a)
                        .is_some_and(|x| code[x].op == op::RED && code[x].a == q)
                    {
                        g.a
                    } else {
                        g.b
                    };
                    let dm = def(code, m)?;
                    if g.op != op::BIN
                        || g.sub != bin::MUL
                        || code[dm].op != op::RED
                        || code[dm].a != q
                    {
                        return None;
                    }
                }
            }
            if rewrite.is_empty() {
                return None;
            }
            Some((rewrite, q, e, ds))
        })();
        if let Some((rewrite, q, e, ds)) = plan {
            for r in rewrite {
                let f = &mut code[r];
                if f.a == q {
                    f.a = e;
                }
                if f.b == q {
                    f.b = e;
                }
                if f.op == op::PIV && f.sub == piv::MASS {
                    f.sub = piv::RELMASS;
                }
            }
            let (hi, lo) = (k.max(ds), k.min(ds));
            code.remove(hi);
            code.remove(lo);
            k = 0;
            continue;
        }
        k += 1;
    }
}
