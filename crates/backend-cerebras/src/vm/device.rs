//! A program as the head's control PEs hold it (ops/vm_exec.csl): its instructions as they are,
//! and a word per register and per bank slot saying where it lives. Every row of the head holds
//! its own part of a register:
//! - wide: as many lanes as the row (the vocabulary), each row its own VR, in a wide slot;
//! - packed: one word per 32 of the row's lanes (a mask's bits, more than a narrow one holds),
//!   each row the words its ids' bits fall in, in a wide slot;
//! - narrow: at most `ns` lanes, whole on every row, at its offset in the narrow pool.
//!
//! A wide or packed slot is reused once no later op reads its register. A bank slot likewise: a
//! wide or packed one in the seat's wide bank, a narrow one at its offset in its narrow words.

use super::isa::{Decl, Fields, Program, logic, op, rng};

/// Where a register lives ([`word`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    Wide,
    Packed,
    Narrow,
}

/// A register's or a slot's word: bit 31 wide, bit 30 packed, bits 24.. its type, 16.. a narrow
/// one's lanes, 0.. its offset (a wide slot's index, else a word offset).
#[must_use]
pub fn word(class: Class, decl: Decl, offset: u32) -> u32 {
    let narrow = class == Class::Narrow;
    u32::from(class == Class::Wide) << 31
        | u32::from(class == Class::Packed) << 30
        | (decl.ty as u32) << 24
        | (if narrow { decl.lanes } else { 0 }) << 16
        | offset
}

/// A program's placement on the head.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Device {
    /// A word per register ([`word`]).
    pub regs: Vec<u32>,
    /// A word per bank slot ([`word`]).
    pub slots: Vec<u32>,
    /// The wide slots its registers take.
    pub wide: u32,
    /// The narrow pool's words.
    pub pool: u32,
    /// A seat's wide bank slots.
    pub wide_bank: u32,
    /// A seat's narrow bank words.
    pub bank_words: u32,
}

/// The device socket that runs opcode `o` (vm_exec.csl `sock`): 0, 1 or 2, or 3 for every
/// socket.
pub(crate) fn socket(o: u8) -> u8 {
    match o {
        3 | 13 => 3,
        10 | 12 | 14 | 15 | 18 => 2,
        9 | 11 | 16 | 17 | 19 | 22 => 1,
        _ => 0,
    }
}

/// The bit of an instruction's first word ([`LOCAL`]) set where no other socket reads its
/// result: the device neither sends it nor takes it. Not the token's (every socket returns it),
/// a store's or an every-socket op's.
pub const LOCAL: u32 = 1 << 24;

/// The bit of a PIV's first word set where its row `a` is an exp's (no lane below +0, NaN
/// aside): the device's first histogram pass folds the upper half of the order keys alone.
pub const NONNEG: u32 = 1 << 25;

/// Instruction `k`'s result read by no socket but its own (see [`LOCAL`]).
pub(crate) fn local(code: &[Fields], k: usize, token: u32) -> bool {
    let f = code[k];
    let s = socket(f.op);
    if f.op == op::STORE || s == 3 || f.d == token {
        return false;
    }
    code[k + 1..]
        .iter()
        .take_while(|g| g.op == op::STORE || g.d != f.d)
        .all(|g| !reads(g).contains(&f.d) || socket(g.op) == s)
}

/// The registers instruction `f` reads.
pub(crate) fn reads(f: &Fields) -> Vec<u32> {
    match f.op {
        op::LOAD | op::CONST | op::IOTA => vec![],
        op::RNG if f.sub & rng::AMBIENT != 0 => vec![],
        op::STORE
        | op::MAP
        | op::RED
        | op::SCAN
        | op::SORT
        | op::XPOSE
        | op::BCAST
        | op::WMASK
        | op::RNG => vec![f.a],
        op::LOGIC if f.sub == logic::NOT => vec![f.a],
        op::BIN | op::CMP | op::PIV | op::LOGIC | op::MATMUL | op::GATH | op::MASKW => {
            vec![f.a, f.b]
        }
        op::SEL | op::SCAT => vec![f.a, f.b, f.c],
        op::GARG => vec![f.a, f.b, f.c, f.imm],
        _ => vec![],
    }
}

/// The class of `decl` over a row `width` wide, a narrow register at most `ns` lanes.
///
/// # Errors
/// A register of neither the row's lanes, its packed words' nor at most `ns`.
pub fn class(decl: Decl, width: u32, ns: u32) -> Result<Class, String> {
    if decl.lanes == width {
        Ok(Class::Wide)
    } else if decl.lanes <= ns.min(255) {
        Ok(Class::Narrow)
    } else if decl.lanes == width.div_ceil(32) {
        Ok(Class::Packed)
    } else {
        Err(format!(
            "{} lanes: neither the row's {width}, its {} mask words, nor at most {}",
            decl.lanes,
            width.div_ceil(32),
            ns.min(255)
        ))
    }
}

/// Why the head can't run `f` over registers of these classes, if it can't: a product of two
/// wide operands but into a narrow result, or an op on a packed register but an elementwise one
/// (a load, a store) or a mask's.
fn runs(f: &Fields, c: &dyn Fn(u32) -> Class) -> Result<(), String> {
    let (cd, ca, cb) = (c(f.d), c(f.a), c(f.b));
    let packed = [cd, ca, cb].contains(&Class::Packed)
        || (matches!(f.op, op::SEL | op::SCAT) && c(f.c) == Class::Packed);
    let elementwise = matches!(
        f.op,
        op::LOAD | op::STORE | op::CONST | op::MAP | op::BIN | op::CMP | op::LOGIC | op::SEL
    );
    if packed && !elementwise && !(f.op == op::MASKW && cb == Class::Packed) {
        return Err(format!("opcode {} over mask words", f.op));
    }
    if f.op == op::MATMUL && cd == Class::Wide && (ca == Class::Wide || cb == Class::Wide) {
        return Err("a wide product of a wide operand".into());
    }
    Ok(())
}

/// `program` placed over a row `width` lanes wide, narrow registers at most `ns` lanes.
///
/// # Errors
/// A register or slot of no class ([`class`]), or an op the head can't run over its
/// registers' classes ([`runs`]).
pub fn place(program: &Program, width: u32, ns: u32) -> Result<Device, String> {
    let code: Vec<Fields> = program.code.iter().map(Fields::decode).collect();
    let n = program.regs.len();
    let classes: Vec<Class> = program
        .regs
        .iter()
        .enumerate()
        .map(|(r, &d)| class(d, width, ns).map_err(|e| format!("register {r}: {e}")))
        .collect::<Result<_, _>>()?;
    for (i, f) in code.iter().enumerate() {
        let c = |r: u32| classes.get(r as usize).copied().unwrap_or(Class::Narrow);
        runs(f, &c).map_err(|e| format!("instruction {i}: {e}"))?;
    }
    // each register's last read (the token's: past the end)
    let mut last = vec![0usize; n];
    for (i, f) in code.iter().enumerate() {
        for r in reads(f) {
            if let Some(l) = last.get_mut(r as usize) {
                *l = i;
            }
        }
    }
    if let Some(l) = last.get_mut(program.token as usize) {
        *l = usize::MAX;
    }
    let mut regs = vec![0u32; n];
    let (mut pool, mut held): (u32, Vec<Option<usize>>) = (0, Vec::new());
    let mut place_reg = |r: usize, held: &mut Vec<Option<usize>>, regs: &mut Vec<u32>| {
        let d = program.regs[r];
        if classes[r] == Class::Narrow {
            regs[r] = word(Class::Narrow, d, pool);
            pool += d.lanes;
            return;
        }
        let at = held.iter().position(Option::is_none).unwrap_or_else(|| {
            held.push(None);
            held.len() - 1
        });
        held[at] = Some(r);
        regs[r] = word(classes[r], d, at as u32);
    };
    place_reg(0, &mut held, &mut regs);
    let mut placed = vec![false; n];
    placed[0] = true;
    for (i, f) in code.iter().enumerate() {
        let d = f.d as usize;
        if f.op != op::STORE && d < n && !placed[d] {
            place_reg(d, &mut held, &mut regs);
            placed[d] = true;
        }
        // (a slot is free again after the last op reading its register: no op writes in place)
        for h in held.iter_mut() {
            if h.is_some_and(|r| last[r] <= i) {
                *h = None;
            }
        }
    }
    let wide = held.len() as u32;
    let (mut wide_bank, mut bank_words) = (0u32, 0u32);
    let mut slots = Vec::with_capacity(program.bank.len());
    for (s, slot) in program.bank.iter().enumerate() {
        match class(slot.decl, width, ns).map_err(|e| format!("bank slot {s}: {e}"))? {
            Class::Narrow => {
                slots.push(word(Class::Narrow, slot.decl, bank_words));
                bank_words += slot.decl.lanes;
            }
            c => {
                slots.push(word(c, slot.decl, wide_bank));
                wide_bank += 1;
            }
        }
    }
    Ok(Device {
        regs,
        slots,
        wide,
        pool,
        wide_bank,
        bank_words,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vm::{lower::lower, suite::package};

    /// Every standard shape places, and no two wide registers live at once share a slot.
    #[test]
    fn wide_registers_never_share_a_slot_while_live() {
        const VOCAB: u32 = 1000;
        for (name, shape) in eta_dsl::sampler::standard() {
            let Ok(prog) = lower(&package(VOCAB, &shape), "logits") else {
                continue;
            };
            let dev = place(&prog, VOCAB, 64).unwrap();
            let code: Vec<Fields> = prog.code.iter().map(Fields::decode).collect();
            // each register's live range [written, last read]
            let n = prog.regs.len();
            let mut range = vec![(usize::MAX, 0usize); n];
            range[0].0 = 0;
            for (i, f) in code.iter().enumerate() {
                if f.op != op::STORE && (f.d as usize) < n {
                    range[f.d as usize].0 = range[f.d as usize].0.min(i);
                }
                for r in reads(f) {
                    range[r as usize].1 = i;
                }
            }
            range[prog.token as usize].1 = usize::MAX;
            for a in 0..n {
                for b in a + 1..n {
                    let (wa, wb) = (dev.regs[a], dev.regs[b]);
                    if wa >> 30 != 0 && wb >> 30 != 0 && wa & 0xffff == wb & 0xffff {
                        let (ra, rb) = (range[a], range[b]);
                        assert!(
                            ra.1 < rb.0 || rb.1 < ra.0,
                            "{name}: r{a} {ra:?} and r{b} {rb:?} share wide slot {}",
                            wa & 0xffff
                        );
                    }
                }
            }
            eprintln!(
                "{name}: {} wide slots of {} registers, pool {} words",
                dev.wide, n, dev.pool
            );
        }
    }
}
