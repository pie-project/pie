//! A ring of seats: the program holds `m` sequences at once, a launch's passes seat `j`'s first
//! streamed rows a pass after another, then laps of the seats (`ops/seats.csl`). Each seat has its
//! own KV window of the shared pool (CY's `sbase`) and position and streamed rows (CY's `spos`); a
//! launch's first `m` passes take their x from CX's `xs` (the host's, or the launch before's last
//! laps'), a later pass the token of the pass `m` before (the head's `force`).
//!
//! The kernels' seat code is in their sources' lines marked `//+seats` (written only for a ring)
//! and the one-sequence lines they replace, `//-seats` (written only without one): a program of
//! one seat is the sources' text before the seats, byte for byte ([`source`]).

use crate::kernels_cerebras::compile::abi::{Kernels, Value};
use crate::kernels_cerebras::compile::program::Program;
use crate::kernels_cerebras::compile::role::Kind;

use super::Block;

type R<T> = Result<T, String>;

/// Marks a line written only for a ring, and one written only without one.
const RING: &str = " //+seats";
const ONE: &str = " //-seats";

/// The seats' exported names (CY, CX), the last with per-layer inputs.
const SYMBOLS: &[(&str, &str)] = &[
    ("spos", "u32"),
    ("sbase", "u32"),
    ("xs", "f32"),
    ("pls", "f32"),
];

/// The seats a ring may hold: CY's word to the attention carries 2 seat + 1 under 2^7.
const MOST: u32 = 63;

/// `m` seats (1: one sequence; the block then only writes the sources); `ple`: per-layer inputs.
pub struct Seats {
    pub m: u32,
    pub ple: bool,
}

/// `text` as a program of `m` seats writes it: the ring's lines (`//+seats`) or the one-sequence
/// lines (`//-seats`), their marks dropped.
#[must_use]
pub fn source(text: &str, m: u32) -> String {
    let mut out = String::with_capacity(text.len());
    for line in text.split_inclusive('\n') {
        let (body, end) = line.strip_suffix('\n').map_or((line, ""), |b| (b, "\n"));
        let keep = if let Some(b) = body.strip_suffix(RING) {
            (m > 1).then_some(b)
        } else if let Some(b) = body.strip_suffix(ONE) {
            (m == 1).then_some(b)
        } else {
            Some(body)
        };
        if let Some(b) = keep {
            out.push_str(b);
            out.push_str(end);
        }
    }
    out
}

impl Block for Seats {
    fn kernels(&self, prog: &Program, ks: &mut Kernels) -> R<()> {
        let m = self.m;
        if m == 1 {
            return Ok(());
        }
        let (plan, p) = (&prog.plan, &prog.plan.partition);
        if !plan.contract.token_loop {
            return Err(format!(
                "seats: {m} seats want the token loop ({} here)",
                prog.roles.name()
            ));
        }
        if let Some(e) = crate::kernels_cerebras::sources::get("head_ctl.csl").and_then(|t| {
            crate::kernels_cerebras::compile::check::hazard::seat_turns(&source(t, m))
        }) {
            return Err(format!("seats: {e}"));
        }
        let pool = p.kv_entries.per_row * p.kv_rows;
        if let Some(e) = crate::kernels_cerebras::compile::check::hazard::seat_pool(pool) {
            return Err(format!("seats: {e}"));
        }
        if m > MOST {
            return Err(format!("seats: {m} seats, past the {MOST} a ring holds"));
        }
        let ne = p.kv_entries.per_row;
        if ne < m {
            return Err(format!("seats: {m} seats over {ne} KV entries a row"));
        }
        for kb in ks.values_mut() {
            let owns: &[&str] = match kb.source {
                "weight.csl" | "head_ctl.csl" => &[],
                "cx.csl" => &["xs"],
                "cy.csl" => &["spos", "sbase"],
                _ => continue,
            };
            kb.params.set("SEATS", Value::Int(i64::from(m)));
            // (the FIFO at a seat a unit or more: below, the loop's latency bounds the lap anyway)
            if kb.source == "cx.csl" && m >= p.units {
                kb.params.set("EMQ", Value::Int(1));
            }
            // (a shared-KV unit's slot ring only where one receive a pass would bound the lap)
            if kb.source == "weight.csl"
                && !crate::kernels_cerebras::compile::cost::time::slot_ring(plan)
            {
                kb.params.set("KRING", Value::Int(0));
            }
            // (a head by row groups: a group's root takes its rows' embedding words a pass)
            if let (true, Some(g), Some(&Value::Int(hc))) = (
                kb.source == "cx.csl",
                p.head.groups.as_ref(),
                kb.params.get("Hc"),
            ) {
                let rows = g.iter().map(Vec::len).max().unwrap_or(1) as i64;
                kb.params.set("EMW", Value::Int(hc * rows));
            }
            kb.owns.extend(owns.iter().copied());
        }
        // the per-layer inputs of a launch's first lap: the host's (`pls`)
        if self.ple {
            let lv = prog
                .floor
                .stores
                .iter()
                .map(|st| super::ple::levels(plan, st.units.len()));
            let lv = lv.max().unwrap_or(0);
            if let Some(e) =
                crate::kernels_cerebras::compile::check::hazard::seat_bus(plan.contract.cap, lv)
            {
                return Err(format!("seats: {e}"));
            }
            let cy = ks.get_mut(&Kind::CY).ok_or("seats: no CY kernel")?;
            cy.params.set("PLV", Value::Int(i64::from(lv)));
            cy.owns.push("pls");
        }
        Ok(())
    }

    fn symbols(&self) -> &'static [(&'static str, &'static str)] {
        match (self.m > 1, self.ple) {
            (false, _) => &[],
            (true, false) => &SYMBOLS[..3],
            (true, true) => SYMBOLS,
        }
    }

    fn source(&self, name: &str, text: String) -> Option<String> {
        if name == "seats.csl" && self.m == 1 {
            return None;
        }
        Some(source(&text, self.m))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One seat writes every source as it was before the seats.
    #[test]
    fn one_seat_writes_the_sources_as_they_were() {
        for (name, text) in crate::kernels_cerebras::sources::KERNELS
            .iter()
            .chain(crate::kernels_cerebras::sources::OPS)
        {
            let one = source(text, 1);
            assert!(!one.contains("//+seats"), "{name}: a seat line at one seat");
            let plain: Vec<&str> = text
                .lines()
                .filter(|l| !l.ends_with(RING) && !l.ends_with(ONE))
                .collect();
            let ring = source(text, 3);
            assert!(
                !ring.contains("//-seats") && !ring.contains("//+seats"),
                "{name}"
            );
            for l in plain {
                assert!(one.contains(l) && ring.contains(l), "{name}: {l}");
            }
        }
        assert_eq!(source("a\nb //-seats\nc //+seats\nd", 1), "a\nb\nd");
        assert_eq!(source("a\nb //-seats\nc //+seats\nd", 2), "a\nc\nd");
    }
}
