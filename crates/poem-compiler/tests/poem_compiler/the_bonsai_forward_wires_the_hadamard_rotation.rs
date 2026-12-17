//! The Bonsai qwen36-27b forward wires the online-Hadamard rotation-undo at
//! exactly the sites the fork rotates, keyed by input width — and every
//! non-Bonsai deployment is byte-unchanged (no Hadamard appears).
//!
//! This is a GRAPH-STRUCTURE oracle: it traces the real forward and counts the
//! `elemwise.hadamard` nodes and the sign bank each one references, then
//! asserts the per-width usage matches the fork's own counts from the reference
//! oracle (`wiki/quantize-coding/bonsai-oracle.md` §6):
//!
//! * `bonsai.hidden` (5120 wide) × **130** — the residual-stream sites: the
//!   mixer input on all 64 blocks (`in_qkvz` / `attn_q`+`attn_k`), the FFN
//!   `gate`+`up` input on all 64, the output head, and the token-embedding
//!   inverse (1 signed pass) = 64 + 64 + 1 + 1.
//! * `bonsai.ssm` (6144 wide) × **64** — `ssm_out` on the 48 GDN blocks plus
//!   `attn_output` (o-proj) on the 16 full-attention blocks (both have input
//!   width `v_heads·v_dim` = `q_heads·head_dim` = 6144).
//! * `bonsai.ffn_down` (17408 wide) × **64** — the FFN `down` input on all 64.
//!
//! Total signed = 258, matching the fork's 258 sign-multiply / H-matmul nodes.
//! pie adds 2 EXTRA plain (unsigned) Hadamards: the token-embedding inverse is
//! `S·H` (sign AFTER the butterfly), spelled with the identity
//! `S·H·y = H(H·S(H·y))` since `H·H = I`, so it costs three FWHT passes (two
//! plain + one signed) rather than the fork's single node. Numeric equivalence of
//! that spelling and of the block-1024 normalized-Sylvester `H` and the signs
//! themselves is checked offline against the oracle activation dumps.
//!
//! Loyal 6GB (`qwen36-27b-loyal`) is the same trunk with the signs on the
//! other side (`explicit-post`: the weight is stored `W·H·S`), so each of its
//! turns is the plain FWHT and then the sign diagonal, and its embedding and
//! head are stored unturned.

use std::collections::{BTreeMap, BTreeSet};

use poem::{Def, Dtype, Elemwise, Linear, Operation, Platform, Trace, ValueId};
use poem_compiler::catalog::trace_of;

/// The width of the sign bank a Hadamard node references, or `None` for a plain
/// (unsigned) Hadamard: its param, one of the layout's `bonsai` sign banks, is
/// `[1, W]`.
fn signed_width(trace: &Trace, signs: Option<ValueId>) -> Option<u32> {
    let s = signs?;
    let Def::Weight(at) = trace.values[s.0 as usize].def else {
        panic!("a Hadamard's sign diagonal is a parameter bank, not a live value");
    };
    let param = &trace.params[at as usize];
    assert!(
        param.name.starts_with("bonsai."),
        "a rotated site reads `{}`, not one of the `bonsai` sign banks",
        param.name
    );
    Some(u32::try_from(param.shape[1]).expect("a sign width fits u32"))
}

/// Scan `trace.nodes` for every lowered Hadamard FWHT butterfly sequence and
/// return `(block, signs, x_out)` per occurrence.
fn find_hadamards(trace: &Trace) -> Vec<(u32, Option<ValueId>, ValueId)> {
    let mut found = Vec::new();
    let n = trace.nodes.len();
    let mut i = 0;
    while i < n {
        if let Operation::Elemwise(Elemwise::Cast { .. }) = &trace.nodes[i].op {
            let (signs, iota_idx) = match trace.nodes.get(i + 1).map(|nd| &nd.op) {
                Some(Operation::Elemwise(Elemwise::Binary {
                    y: s,
                    op: poem_ir::BinaryOp::Mul,
                    ..
                })) if matches!(
                    trace.nodes.get(i + 2).map(|nd| &nd.op),
                    Some(Operation::Elemwise(Elemwise::Iota { .. }))
                ) =>
                {
                    (Some(*s), i + 2)
                }
                Some(Operation::Elemwise(Elemwise::Iota { .. })) => (None, i + 1),
                _ => {
                    i += 1;
                    continue;
                }
            };
            // Count consecutive 13-node butterfly stages (`Fill, Mod, Fill, Ge, Fill, Sub,
            // Fill, Add, Select, Peer, Sub, Add, Select`: `models/lib`'s spelling, which
            // the `fused.hadamard` cover matches).
            let mut cur = iota_idx + 1;
            let mut stages = 0u32;
            while cur + 13 <= n
                && matches!(
                    trace.nodes[cur + 9].op,
                    Operation::Elemwise(Elemwise::Peer { .. })
                )
                && matches!(
                    trace.nodes[cur + 12].op,
                    Operation::Elemwise(Elemwise::Select { .. })
                )
            {
                stages += 1;
                cur += 13;
            }
            if (6..=10).contains(&stages)
                && let Some(Operation::Elemwise(Elemwise::Cast { y: x_out, .. })) =
                    trace.nodes.get(cur + 2).map(|nd| &nd.op)
            {
                found.push((1u32 << stages, signs, *x_out));
                i = cur + 3;
                continue;
            }
        }
        i += 1;
    }
    found
}

/// `(total hadamards, signed hadamards, per-width signed counts as (5120, 6144, 17408))`.
fn tally(trace: &Trace) -> (usize, usize, (usize, usize, usize)) {
    let (mut total, mut signed) = (0, 0);
    let (mut w5120, mut w6144, mut w17408) = (0, 0, 0);
    for (block, signs, _) in find_hadamards(trace) {
        assert_eq!(block, 1024, "the Bonsai transform is block-1024");
        total += 1;
        if let Some(w) = signed_width(trace, signs) {
            signed += 1;
            match w {
                5120 => w5120 += 1,
                6144 => w6144 += 1,
                17408 => w17408 += 1,
                other => panic!("no Bonsai site rotates width {other}"),
            }
        }
    }
    (total, signed, (w5120, w6144, w17408))
}

#[test]
fn the_bonsai_forward_wires_the_hadamard_rotation_every_case() {
    the_bonsai_flag_declares_three_width_keyed_sign_banks();
    a_non_bonsai_qwen36_27b_wires_no_hadamard_on_any_platform(poem_compiler::catalog::sample());
    the_bonsai_forward_rotates_every_site_by_input_width();
    the_attention_q_k_v_share_the_one_rotated_input("qwen36-27b-bonsai", Dtype::Bf16);
    every_metal_rotation_lands_on_the_butterfly_kernel();
    the_loyal_forward_signs_each_input_after_its_turn();
    the_attention_q_k_v_share_the_one_rotated_input("qwen36-27b-loyal", Dtype::Ptq1_0);
}

/// The sign width of the multiply that takes a plain Hadamard's output `x_out`,
/// or `None` when nothing signs it: Loyal's post-sign turn.
fn signed_after(trace: &Trace, x_out: ValueId) -> Option<(u32, ValueId)> {
    trace.nodes.iter().find_map(|node| match &node.op {
        Operation::Elemwise(Elemwise::Binary {
            x,
            y,
            op: poem_ir::BinaryOp::Mul,
            z,
        }) if *x == x_out && matches!(trace.values[y.0 as usize].def, Def::Weight(_)) => {
            Some((signed_width(trace, Some(*y))?, *z))
        }
        _ => None,
    })
}

/// Loyal turns every input it turns as `S·(H·x)`: no Hadamard of its forward is
/// signed before its butterfly, and each one's output is multiplied by the sign
/// bank of its width. The sites are Bonsai's mixer, FFN and `ssm_out`/o-proj
/// inputs, without the head and the embedding, which Loyal stores unturned.
fn the_loyal_forward_signs_each_input_after_its_turn() {
    let trace = trace_of(
        "qwen36-27b-loyal",
        Dtype::Ptq1_0,
        Dtype::Bf16,
        Platform::Metal,
    );
    let mut widths: BTreeMap<u32, usize> = BTreeMap::new();
    for (block, signs, x_out) in find_hadamards(&trace) {
        assert_eq!(block, 1024, "the Loyal transform is block-1024");
        assert!(
            signs.is_none(),
            "a Loyal turn signs after its butterfly, never before"
        );
        let (width, _) = signed_after(&trace, x_out)
            .unwrap_or_else(|| panic!("a Loyal turn's output {x_out:?} is never signed"));
        *widths.entry(width).or_default() += 1;
    }
    assert_eq!(
        widths,
        BTreeMap::from([(5120, 128), (6144, 64), (17408, 64)]),
        "Loyal turns the mixer and FFN gate/up inputs (5120 × 128), ssm_out and \
         o-proj (6144 × 64) and ffn_down (17408 × 64), and not its ends"
    );

    // Its plain butterflies land on Metal's one FWHT kernel too.
    use poem_compiler::fuse::select::annotate_specs;
    let catalog = poem_compiler::kernels::builtin_catalog("metal");
    let covered = annotate_specs(trace, &catalog, &BTreeMap::new());
    let fused = covered
        .covers
        .iter()
        .filter(|c| {
            c.candidates
                .first()
                .and_then(|cand| cand.call.as_ref())
                .is_some_and(|call| call.symbol == "fused.hadamard")
        })
        .count();
    assert_eq!(
        fused, 256,
        "each of Loyal's 256 turns is one `fused.hadamard`"
    );
}

/// Every rotation the Bonsai forward spells is covered whole by Metal's
/// `fused.hadamard` (one FWHT launch), not left as its ~130 elementwise ops:
/// the linear's turn and the embedding's inverse are spelled op for op as
/// the cover's `models/lib` pattern. Left uncovered, a 27B token paid ~29000
/// tiny launches for its 260 turns.
fn every_metal_rotation_lands_on_the_butterfly_kernel() {
    use poem_compiler::fuse::select::annotate_specs;
    let trace = trace_of(
        "qwen36-27b-bonsai-mini",
        Dtype::U2g128,
        Dtype::Bf16,
        Platform::Metal,
    );
    let turns = find_hadamards(&trace).len();
    let catalog = poem_compiler::kernels::builtin_catalog("metal");
    let covered = annotate_specs(trace, &catalog, &BTreeMap::new());
    let fused = covered
        .covers
        .iter()
        .filter(|c| {
            c.candidates
                .first()
                .and_then(|cand| cand.call.as_ref())
                .is_some_and(|call| call.symbol == "fused.hadamard")
        })
        .count();
    assert_eq!(
        (turns, fused),
        (20, 20),
        "the 4-layer Bonsai trunk's 20 turns (4 a layer, the head's, the embedding's 3) \
         are each one `fused.hadamard`"
    );
}

/// The exact guard that would have caught the V-bug: in every full-attention
/// layer the `q`, `k`, and `v` projections must all consume the SAME value, and
/// that value must be a Hadamard-rotated one — not the bare residual. The buggy
/// serve built `v` from the unrotated residual while `q`/`k` were rotated; that
/// leaves the Hadamard COUNT unchanged (the count-based assertion above cannot
/// see it) but diverges the trunk. This is a pure graph-structure check — no
/// GGUF, no Metal.
fn the_attention_q_k_v_share_the_one_rotated_input(id: &str, weights: Dtype) {
    let trace = trace_of(id, weights, Dtype::Bf16, Platform::Metal);

    // Every rotated copy, by raw index: what a Hadamard produces, or the sign
    // multiply after it where the signs come after (Loyal).
    let rotated: BTreeSet<u32> = find_hadamards(&trace)
        .into_iter()
        .map(|(_, _, x_out)| signed_after(&trace, x_out).map_or(x_out, |(_, z)| z).0)
        .collect();

    let weight_name = |w: ValueId| -> &str {
        let Def::Weight(at) = trace.values[w.0 as usize].def else {
            panic!("a matmul's weight is a parameter bank, not a live value");
        };
        trace.params[at as usize].name.as_str()
    };
    // Map an attention projection weight name to its slot (q/k/v), else `None`.
    let slot_of = |name: &str| -> Option<usize> {
        if name.ends_with("qg_proj") {
            Some(0)
        } else if name.ends_with("k_proj") {
            Some(1)
        } else if name.ends_with("v_proj") {
            Some(2)
        } else {
            None
        }
    };

    // Per layer (the weight name minus its projection suffix), the input ValueId
    // each of q/k/v reads.
    let mut by_layer: BTreeMap<String, [Option<ValueId>; 3]> = BTreeMap::new();
    for node in &trace.nodes {
        let Operation::Linear(Linear::Matmul {
            act,
            w,
            quant: None,
            logits: false,
            ..
        }) = &node.op
        else {
            continue;
        };
        let name = weight_name(*w);
        let Some(slot) = slot_of(name) else { continue };
        let layer = name
            .rsplit_once('.')
            .map(|(prefix, _)| prefix.to_string())
            .unwrap_or_default();
        let seat = &mut by_layer.entry(layer).or_default()[slot];
        assert!(seat.is_none(), "`{name}` appears twice in one layer");
        *seat = Some(*act);
    }

    let mut checked = 0usize;
    for (layer, [q, k, v]) in &by_layer {
        let (Some(q), Some(k), Some(v)) = (q, k, v) else {
            continue;
        };
        assert_eq!(q, k, "{layer}: k_proj reads a different input than q_proj");
        assert_eq!(
            q, v,
            "{layer}: v_proj reads a different input than q_proj — the V-bug (v built \
             from the bare residual, not the one Hadamard-rotated qkv input)",
        );
        assert!(
            rotated.contains(&q.0),
            "{layer}: the shared q/k/v input is the bare residual, not a Hadamard-rotated value",
        );
        checked += 1;
    }
    assert!(
        checked >= 1,
        "the {id} trace carried no full-attention layer to guard",
    );
}

fn the_bonsai_flag_declares_three_width_keyed_sign_banks() {
    let signs = |trace: &Trace| -> Vec<poem::Param> {
        trace
            .params
            .iter()
            .filter(|p| p.name.starts_with("bonsai."))
            .cloned()
            .collect()
    };
    let plain = trace_of("qwen36-27b", Dtype::Bf16, Dtype::Bf16, Platform::Metal);
    assert!(
        signs(&plain).is_empty(),
        "a plain qwen36-27b arms no rotation and reads no signs",
    );

    let b = trace_of(
        "qwen36-27b-bonsai",
        Dtype::Ptq1_0,
        Dtype::Bf16,
        Platform::Metal,
    );
    let banks = signs(&b);
    assert_eq!(banks.len(), 3, "{banks:?}");
    for width in [5120u64, 6144, 17408] {
        let w = banks
            .iter()
            .find(|w| w.shape == vec![1, width])
            .unwrap_or_else(|| panic!("no {width}-wide sign diagonal in {banks:?}"));
        assert_eq!(w.shape, vec![1, width]);
        // Declared in the activation compute dtype (bf16 for the Ptq1_0 serve),
        // as the Metal Hadamard kernel binds `signs.dtype == activation.dtype`.
        assert_eq!(w.dtype, Dtype::Bf16);
        // The artifact carries the signs, decoded from the GGUF's metadata at
        // import: nothing registers them at load.
        assert!(!w.name.is_empty());
    }
}

/// The non-Bonsai half of [`the_bonsai_forward_wires_the_hadamard_rotation_every_case`]
/// (Loyal is Bonsai's trunk, and turns as it does)
/// over every row and split the catalog builds, not a sample of them.
#[test]
#[ignore = "every row: the nightly sweep"]
fn no_non_bonsai_row_wires_a_hadamard_every_row() {
    a_non_bonsai_qwen36_27b_wires_no_hadamard_on_any_platform(poem_compiler::catalog::every());
}

fn a_non_bonsai_qwen36_27b_wires_no_hadamard_on_any_platform(
    rows: impl Iterator<Item = &'static poem_compiler::catalog::Deployment>,
) {
    for platform in [Platform::Metal, Platform::Cuda] {
        let trace = trace_of("qwen36-27b", Dtype::Bf16, Dtype::Bf16, platform);
        let (total, ..) = tally(&trace);
        assert_eq!(
            total, 0,
            "a non-Bonsai qwen36-27b must be byte-unchanged: it wires no Hadamard, found {total} on {platform:?}",
        );
    }

    // Every listed deployment but Bonsai's and Loyal's stays Hadamard-free.
    for row in rows.filter(|row| !row.name.contains("bonsai") && !row.name.contains("loyal")) {
        let trace = row.trace(Platform::Metal);
        let (total, ..) = tally(&trace);
        assert_eq!(
            total, 0,
            "`{}` unexpectedly wires {total} Hadamard(s)",
            row.name
        );
    }
}

fn the_bonsai_forward_rotates_every_site_by_input_width() {
    let trace = trace_of(
        "qwen36-27b-bonsai",
        Dtype::Bf16,
        Dtype::Bf16,
        Platform::Metal,
    );
    let (total, signed, (w5120, w6144, w17408)) = tally(&trace);

    // Per-width signed counts reproduce the fork's oracle §6 usage EXACTLY.
    assert_eq!(
        w5120, 130,
        "signs.5120: mixer×64 + ffn gate/up×64 + head + embed"
    );
    assert_eq!(
        w6144, 64,
        "signs.6144: ssm_out×48 (GDN) + attn_output×16 (attn)"
    );
    assert_eq!(w17408, 64, "signs.17408: ffn_down×64");
    assert_eq!(
        signed, 258,
        "258 rotated sites, matching the fork's 258 H-matmuls"
    );

    // The token-embedding inverse spends 2 extra PLAIN passes (S·H = H·(H·S·H)).
    assert_eq!(
        total - signed,
        2,
        "the embed inverse adds two plain FWHT passes"
    );
    assert_eq!(total, 260);
}
