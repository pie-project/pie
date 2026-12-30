//! The digest of a load's whole schedule: its kernel plan, its covers, the
//! arena they are cut in and its generated regions.

use std::hash::{Hash, Hasher};

use poem_compiler::arena::{ArenaMap, Placement};
use poem_ir::{Binding, Guard, PlanDigest, RealizeGuard, Trace};

struct Fnv64(u64);

impl Fnv64 {
    const fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    fn write_u8(&mut self, v: u8) {
        self.write_bytes(&[v]);
    }

    fn write_u32(&mut self, v: u32) {
        self.write_bytes(&v.to_le_bytes());
    }

    fn write_u64(&mut self, v: u64) {
        self.write_bytes(&v.to_le_bytes());
    }
}

impl Hasher for Fnv64 {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        self.write_bytes(bytes);
    }
}

fn hash_guard(h: &mut Fnv64, g: &Guard) {
    match g {
        Guard::Always => h.write_u8(0),
        Guard::Fact(f) => {
            h.write_u8(1);
            h.write_u8(*f);
        }
        Guard::Not(inner) => {
            h.write_u8(2);
            hash_guard(h, inner);
        }
        Guard::And(a, b) => {
            h.write_u8(3);
            hash_guard(h, a);
            hash_guard(h, b);
        }
        Guard::Or(a, b) => {
            h.write_u8(4);
            hash_guard(h, a);
            hash_guard(h, b);
        }
    }
}

fn hash_arena(h: &mut Fnv64, arena: &ArenaMap) {
    h.write_u64(arena.bytes);
    h.write_u64(arena.placements.len() as u64);
    for p in &arena.placements {
        match p {
            Placement::Runtime(r) => {
                h.write_u8(1);
                r.hash(h);
            }
            Placement::Param(id) => {
                h.write_u8(2);
                h.write_u32(*id);
            }
            Placement::Bank(id) => {
                h.write_u8(9);
                h.write_u32(*id);
            }
            Placement::Cache(id) => {
                h.write_u8(3);
                h.write_u32(*id);
            }
            Placement::Arena {
                offset,
                bytes,
                width,
                dtype,
                ..
            } => {
                h.write_u8(4);
                h.write_u64(*offset);
                h.write_u64(*bytes);
                h.write_u64(*width);
                h.write_u8(*dtype as u8);
            }
            Placement::Alias(root) => {
                h.write_u8(5);
                h.write_u32(root.0);
            }
            Placement::Struct(kind) => {
                h.write_u8(6);
                h.write_u8(*kind as u8);
            }
            Placement::Capture { dtype, .. } => {
                h.write_u8(7);
                h.write_u8(*dtype as u8);
            }
            Placement::Elided => {
                h.write_u8(8);
            }
        }
    }
}

/// The digest of what a load runs: its plan's digest, every laminar
/// [`poem_ir::Cover`] and its realizations, the placements of its
/// [`ArenaMap`]s, and its generated regions' fingerprint.
#[must_use]
pub fn schedule_hash(
    plan_digest: PlanDigest,
    trace: &Trace,
    arena: &ArenaMap,
    arena_forked: Option<&ArenaMap>,
    regions_fingerprint: u64,
) -> u64 {
    let mut h = Fnv64::new();
    h.write_bytes(&plan_digest.0);
    h.write_u64(regions_fingerprint);
    h.write_u64(trace.covers.len() as u64);
    for cover in &trace.covers {
        h.write_u32(cover.span.start);
        h.write_u32(cover.span.end);
        h.write_u64(cover.children.len() as u64);
        for c in &cover.children {
            h.write_u32(c.0);
        }
        h.write_u64(cover.ins.len() as u64);
        for v in &cover.ins {
            h.write_u32(v.0);
        }
        h.write_u64(cover.outs.len() as u64);
        for v in &cover.outs {
            h.write_u32(v.0);
        }
        h.write_u64(cover.candidates.len() as u64);
        for cand in &cover.candidates {
            match &cand.guard {
                RealizeGuard::Unconditional => h.write_u8(0),
                RealizeGuard::StaticFact(g) => {
                    h.write_u8(1);
                    hash_guard(&mut h, g);
                }
                RealizeGuard::Dynamic { batch_dep } => {
                    h.write_u8(2);
                    h.write_u8(u8::from(*batch_dep));
                }
                RealizeGuard::BucketRange { min_rows, max_rows } => {
                    h.write_u8(3);
                    h.write_u32(*min_rows);
                    h.write_u32(max_rows.unwrap_or(u32::MAX));
                }
            }
            h.write_u8(u8::from(cand.may_decline));
            h.write_u64(cand.scratch.ephemeral_bytes);
            h.write_u64(cand.scratch.ephemeral_per_row_bytes);
            h.write_u64(cand.scratch.zeroed_bytes);
            h.write_u8(cand.mode as u8);
            match cand.binding {
                Binding::Pack(id) => {
                    h.write_u8(0);
                    h.write_u32(id.0);
                }
                Binding::SynthRegion(k) => {
                    h.write_u8(1);
                    h.write_u64(k);
                }
                Binding::SynthAnchored(k) => {
                    h.write_u8(2);
                    h.write_u64(k);
                }
                Binding::SynthEpilogue(k) => {
                    h.write_u8(3);
                    h.write_u64(k);
                }
            }
            h.write_u64(cand.aliases.len() as u64);
            for &(a, b) in &cand.aliases {
                h.write_u32(a.0);
                h.write_u32(b.0);
            }
            h.write_u64(cand.layout_reqs.len() as u64);
            for &(idx, req) in &cand.layout_reqs {
                h.write_u8(idx);
                h.write_u8(req as u8);
            }
            if let Some(synth) = &cand.synth {
                h.write_u8(1);
                h.write_u32(synth.width);
                h.write_u8(u8::from(synth.cache.is_some()));
                if let Some(c) = synth.cache {
                    h.write_u32(c.0);
                }
                h.write_u64(synth.reads.len() as u64);
                for r in &synth.reads {
                    h.write_u8(u8::from(r.by.is_some()));
                    if let Some(by) = r.by {
                        h.write_u32(by);
                    }
                    h.write_u32(r.from);
                }
            } else {
                h.write_u8(0);
            }
            h.write_u32(cand.cost_us.to_bits());
        }
    }
    hash_arena(&mut h, arena);
    if let Some(forked) = arena_forked {
        h.write_u8(1);
        hash_arena(&mut h, forked);
    } else {
        h.write_u8(0);
    }
    h.0
}
