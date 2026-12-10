//! A seat's program as the EtaVm's sockets hold it (`kernels/runtime/eta_vm.csl`, its arenas
//! `ops/vm_exec.csl`'s): placed ([`Placed`]), the seats' programs packed into one arena
//! ([`pack`]), and a seat's bank laid out from its channels ([`bank`]).

use std::hash::{Hash, Hasher};

use eta_exec::Value;

use super::device::{Device, place};
use super::exec::Lanes;
use super::isa::{Fields, Program, op};
use super::lower::lower;

type R<T> = Result<T, String>;

/// A socket PE's arenas ([`crate::kernels_cerebras::compile::emit::host::EtaHost`]) and the head's rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Arena {
    pub vr: u32,
    pub wide_slots: u32,
    pub narrow: u32,
    pub scratch: u32,
    pub code: u32,
    pub rtab: u32,
    pub bank: u32,
    pub wide_bank: u32,
}

impl Arena {
    /// The arenas `host` states (none: no sockets).
    #[must_use]
    pub fn of(host: &crate::kernels_cerebras::compile::emit::host::HostLayout) -> Option<Arena> {
        host.eta.as_ref().map(|e| Arena {
            vr: host.vocab_rows,
            wide_slots: e.wide_slots,
            narrow: e.narrow,
            scratch: e.scratch,
            code: e.code,
            rtab: e.rtab,
            bank: e.bank,
            wide_bank: e.wide_bank,
        })
    }
}

/// A program placed in a socket's arenas: its instructions, and its register, slot and aux words
/// (one table).
#[derive(Debug, PartialEq)]
pub struct Placed {
    pub program: Program,
    pub device: Device,
    pub code: Vec<u32>,
    pub table: Vec<u32>,
    /// The bank slots a pass stores (the rest the pass's knobs).
    pub stored: Vec<bool>,
    /// Whether the pass takes a channel it does not put back (a prompt's last: its rng): it
    /// runs once, no row after its own drawn by it.
    pub once: bool,
}

/// `package`'s pass over output `output` placed in `arena` over `vocab` lanes, or why it does
/// not fit.
pub fn placed(
    package: &eta_compiler::codegen::launch::LaunchPackage,
    output: &str,
    vocab: u32,
    arena: &Arena,
) -> R<Placed> {
    let program = lower(package, output)?;
    let device = place(&program, vocab, arena.scratch)?;
    let code: Vec<u32> = program.code.iter().flatten().copied().collect();
    let table: Vec<u32> = device
        .regs
        .iter()
        .chain(&device.slots)
        .chain(&program.aux)
        .copied()
        .collect();
    let over = [
        ("wide slots", device.wide, arena.wide_slots),
        ("narrow words", device.pool, arena.narrow),
        ("wide bank slots", device.wide_bank, arena.wide_bank),
        ("bank words", device.bank_words, arena.bank),
        ("code words", code.len() as u32, arena.code),
        ("table words", table.len() as u32, arena.rtab),
    ];
    if let Some((what, n, most)) = over.iter().find(|(_, n, most)| n > most) {
        return Err(format!("the pass takes {n} {what}, a socket {most}"));
    }
    let mut stored = vec![false; program.bank.len()];
    for f in program.code.iter().map(Fields::decode) {
        if f.op == op::STORE
            && let Some(s) = stored.get_mut(f.imm as usize)
        {
            *s = true;
        }
    }
    let taken = |c: u32| {
        package.values.iter().any(|v| {
            v.source == eta_compiler::codegen::launch::ValueOrigin::ChannelTake && v.channel == c
        })
    };
    let once = program
        .bank
        .iter()
        .zip(&stored)
        .any(|(slot, &st)| !st && taken(slot.channel));
    Ok(Placed {
        once,
        program,
        device,
        code,
        table,
        stored,
    })
}

/// The seats' programs in one socket's arenas: `vcode`, `vrtab` and each seat's `vprog` entry (its
/// first instruction word, instructions, first register word, first slot word, token register,
/// first aux word); a program two seats run is there once.
pub fn pack(seats: &[Option<&Placed>], arena: &Arena) -> R<(Vec<u32>, Vec<u32>, Vec<u32>)> {
    pack_keeping(&[], seats, arena).map(|(code, table, prog, _)| (code, table, prog))
}

/// [`pack`], the programs `keep` first where every one fits beside the seats' (a socket's code
/// then stays as it was while the seats change programs among them), else the seats' alone; and
/// the programs laid out, in order.
#[allow(clippy::type_complexity)]
pub fn pack_keeping<'a>(
    keep: &[&'a Placed],
    seats: &[Option<&'a Placed>],
    arena: &Arena,
) -> R<(Vec<u32>, Vec<u32>, Vec<u32>, Vec<&'a Placed>)> {
    let lay = |first: &[&'a Placed]| {
        let (mut code, mut table, mut prog) = (Vec::new(), Vec::new(), vec![0u32; 6 * seats.len()]);
        let mut at: Vec<(&'a Placed, [u32; 6])> = Vec::new();
        let mut entry = |p: &'a Placed, code: &mut Vec<u32>, table: &mut Vec<u32>| match at
            .iter()
            .find(|(q, _)| std::ptr::eq(*q, p) || **q == *p)
        {
            Some((_, e)) => *e,
            None => {
                let (c0, t0) = (code.len() as u32, table.len() as u32);
                let (regs, slots) = (p.device.regs.len() as u32, p.device.slots.len() as u32);
                let e = [
                    c0,
                    (p.code.len() / 6) as u32,
                    t0,
                    t0 + regs,
                    p.program.token,
                    t0 + regs + slots,
                ];
                code.extend_from_slice(&p.code);
                table.extend_from_slice(&p.table);
                at.push((p, e));
                e
            }
        };
        for &p in first {
            entry(p, &mut code, &mut table);
        }
        for (j, p) in seats.iter().enumerate() {
            let Some(p) = *p else { continue };
            let e = entry(p, &mut code, &mut table);
            prog[6 * j..6 * j + 6].copy_from_slice(&e);
        }
        let fits = code.len() <= arena.code as usize && table.len() <= arena.rtab as usize;
        let laid = at.into_iter().map(|(p, _)| p).collect::<Vec<_>>();
        (code, table, prog, laid, fits)
    };
    let (code, table, prog, laid, fits) = lay(keep);
    if fits {
        return Ok((code, table, prog, laid));
    }
    let (code, table, prog, laid, fits) = lay(&[]);
    if !fits {
        return Err(format!(
            "the seats' programs take {} code and {} table words, a socket {} and {}",
            code.len(),
            table.len(),
            arena.code,
            arena.rtab
        ));
    }
    Ok((code, table, prog, laid))
}

/// A channel's value as the VM's lanes.
#[must_use]
pub fn lanes(value: &Value) -> Lanes {
    match value {
        Value::F32(v) => Lanes::F(v.clone()),
        Value::Bf16(v) => Lanes::F(v.iter().map(|&b| eta_ir::types::bf16_to_f32(b)).collect()),
        Value::Bool(v) => Lanes::B(v.clone()),
        Value::I32(v) => Lanes::I(v.iter().map(|&x| i64::from(x)).collect()),
        Value::U32(v) => Lanes::I(v.iter().map(|&x| i64::from(x)).collect()),
    }
}

fn words(l: &Lanes) -> Vec<u32> {
    match l {
        Lanes::F(v) => v.iter().map(|x| x.to_bits()).collect(),
        Lanes::B(v) => v.iter().map(|&b| u32::from(b)).collect(),
        Lanes::I(v) => v.iter().map(|&x| x as u32).collect(),
    }
}

/// A seat's bank as socket 0 holds it: its narrow words (every row the same), and each head
/// row's wide slots (`wide_bank` × `vr` words a row).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bank {
    pub narrow: Vec<u32>,
    pub wide: Vec<Vec<u32>>,
}

/// `values` (a lane set a bank slot) laid out as `dev` places the slots over `vocab` lanes,
/// `vr` a row.
#[must_use]
pub fn bank(dev: &Device, values: &[Lanes], vocab: usize, vr: usize) -> Bank {
    let rows = vocab.div_ceil(vr);
    let mut narrow = vec![0u32; dev.bank_words as usize];
    let mut wide = vec![vec![0u32; dev.wide_bank as usize * vr]; rows];
    for (s, l) in values.iter().enumerate() {
        let (w, at) = (dev.slots[s], (dev.slots[s] & 0xffff) as usize);
        let v = words(l);
        if w >> 31 == 1 {
            for (i, x) in v.into_iter().enumerate() {
                if let Some(row) = wide.get_mut(i / vr) {
                    row[at * vr + i % vr] = x;
                }
            }
        } else if w >> 30 == 1 {
            for (r, row) in wide.iter_mut().enumerate() {
                let lo = r * vr / 32;
                let hi = ((r * vr + vr).min(vocab)).div_ceil(32);
                for j in lo..hi.min(v.len()) {
                    row[at * vr + j - lo] = v[j];
                }
            }
        } else {
            let n = v.len().min(narrow.len().saturating_sub(at));
            narrow[at..at + n].copy_from_slice(&v[..n]);
        }
    }
    Bank { narrow, wide }
}

/// The knobs of `values` (the slots no pass stores), hashed: a seat's draw is the same while they
/// are.
#[must_use]
pub fn knobs(p: &Placed, values: &[Lanes]) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for (v, _) in values.iter().zip(&p.stored).filter(|(_, s)| !**s) {
        words(v).hash(&mut h);
    }
    h.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels_cerebras::compile::block::eta_sockets as e;
    use eta_dsl::sampler::Shape;

    /// A prompt's last and the decode, kept laid out together: the seats moving from the one to
    /// the other change their entries alone, the code as it was.
    #[test]
    fn programs_kept_beside_the_seats_leave_the_code_as_it_was() {
        let arena = Arena {
            vr: 112,
            wide_slots: e::WS,
            narrow: e::NP,
            scratch: e::NS,
            code: e::CODE,
            rtab: e::RTAB,
            bank: e::NB,
            wide_bank: e::WB,
        };
        let vocab = 128_256;
        let shape = Shape {
            temperature: true,
            top_p: true,
            top_k: false,
            min_p: false,
            repetition: false,
            frequency: false,
            presence: false,
            logprobs: None,
        };
        let fill = placed(
            &crate::vm::suite::fire(vocab, &shape, true),
            "logits",
            vocab,
            &arena,
        )
        .unwrap();
        let dec = placed(
            &crate::vm::suite::fire(vocab, &shape, false),
            "logits",
            vocab,
            &arena,
        )
        .unwrap();
        let (c0, t0, p0, laid) = pack_keeping(&[], &[Some(&fill), None], &arena).unwrap();
        assert_eq!(laid.len(), 1);
        let (c1, t1, p1, laid) = pack_keeping(&laid, &[Some(&dec), Some(&fill)], &arena).unwrap();
        assert_eq!(laid.len(), 2);
        assert!(c1.starts_with(&c0) && t1.starts_with(&t0) && p1 != p0);
        let (c2, t2, p2, laid) = pack_keeping(&laid, &[Some(&dec), Some(&dec)], &arena).unwrap();
        assert_eq!((c2, t2, laid.len()), (c1, t1, 2));
        assert_eq!(p2[..6], p1[..6]);
        assert_eq!(p2[6..], p1[..6]);
    }

    /// Every standard sampler (each knob on or off, logprobs or not, a decode fire or a prompt's
    /// last with its histogram carried on) places in the sockets' arenas
    /// over Llama 3's vocabulary at its head's 112 rows a PE.
    #[test]
    fn every_standard_sampler_places_in_the_sockets() {
        let arena = Arena {
            vr: 112,
            wide_slots: e::WS,
            narrow: e::NP,
            scratch: e::NS,
            code: e::CODE,
            rtab: e::RTAB,
            bank: e::NB,
            wide_bank: e::WB,
        };
        let vocab = 128_256;
        let mut bad = Vec::new();
        for bits in 0..128u32 {
            let on = |i: u32| bits >> i & 1 == 1;
            let shape = Shape {
                temperature: true,
                top_p: on(0),
                top_k: on(1),
                min_p: on(2),
                repetition: on(3),
                frequency: on(4),
                presence: on(5),
                logprobs: on(6).then_some(5),
            };
            for prefill in [false, true] {
                let p = crate::vm::suite::fire(vocab, &shape, prefill);
                // (a prompt's last takes its rng and puts none back: it runs once)
                match placed(&p, "logits", vocab, &arena) {
                    Err(why) => bad.push(format!("{shape:?} prefill {prefill}: {why}")),
                    Ok(pl) if pl.once != prefill => {
                        bad.push(format!("{shape:?} prefill {prefill}: once {}", pl.once));
                    }
                    Ok(_) => {}
                }
            }
        }
        assert!(
            bad.is_empty(),
            "{} of 256 do not place:\n{}",
            bad.len(),
            bad.join("\n")
        );
    }
}
