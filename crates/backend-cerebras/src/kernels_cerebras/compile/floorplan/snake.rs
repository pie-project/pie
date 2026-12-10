//! The snake constructor (Qwen3.5, Qwen3, Llama 3): a snake of PX x PY units (at most one gap
//! slot, whose PEs relay), the scores segments on every weight row, GDN's multicast and o-norm
//! segments where there are GDN layers, the head east of the units, the token loop.
//! Kernels: [`crate::kernels_cerebras::compile::kernels::snake`]; cut: [`crate::kernels_cerebras::compile::tiles::snake`].

use crate::kernels_cerebras::compile::floorplan::units_of;
use crate::kernels_cerebras::compile::plan::{
    Contract, HeadPartition, KvEntries, LayerKind, Partition, Plan, Preset, ReduceGroups, RowRun,
    Segments, Shape,
};

type R<T> = Result<T, String>;

/// Preset keys: weight columns and rows a unit (PX, PY), unit slots (UNX x UNY; one short of the
/// units leaves a gap slot), layers a unit (K), head rows and vocabulary rows a head PE (HR, VR),
/// KV entries a row (NE). Overrides: the reduction groups (`G2`, `G2X` / `G2Y` / `G2H`, `G2W`,
/// `G3W`), RoPE levels and digit bits (`RLV`, `RBITS`), `CTX`, `CAP`, `LOOP`, `WL`, `SEATS`.
pub fn plan(s: &Shape, pr: &Preset) -> R<Plan> {
    let (px, py, k) = (pr.need("PX")?, pr.need("PY")?, pr.need("K")?);
    let unit_grid = (pr.need("UNX")?, pr.need("UNY")?);
    let units = units_of(&s.layers, k, "snake")?;
    snake_gap(units, unit_grid)?;
    let pattern = &s.layers[..k as usize];
    if s.layers.chunks(k as usize).any(|u| u != pattern) {
        return Err("snake: every unit the same layer kinds".into());
    }
    let per = |heads: u32, what: &str| {
        if heads == 0 || !px.is_multiple_of(heads) {
            return Err(format!("snake: {heads} {what} over {px} columns"));
        }
        Ok(px / heads)
    };
    // a head's dims split evenly over its columns
    let split = |dims: u32, cols: u32, what: &str| {
        if dims.is_multiple_of(cols) {
            Ok(())
        } else {
            Err(format!("snake: {what}'s {dims} dims over {cols} columns"))
        }
    };
    let scores = per(s.attn.kv_heads, "KV heads")?;
    split(s.attn.head_dim, scores, "an attention head")?;
    // (a column's rotated dims lie in pairs side by side: two or more a column)
    if s.rope.rotary_dims > 0 && !(s.attn.head_dim / scores).is_multiple_of(2) {
        return Err(format!(
            "snake: an attention head's {} dims over {scores} columns leave a RoPE pair split",
            s.attn.head_dim
        ));
    }
    let (gdn, onorm) = match s.gdn {
        Some(g) => {
            let (gdn, onorm) = (
                per(g.key_heads, "key heads")?,
                per(g.value_heads, "value heads")?,
            );
            split(g.key_dim, gdn, "a key head")?;
            split(g.value_dim, onorm, "a value head")?;
            // a GDN layer's state row k lives on weight row k ([`crate::kernels_cerebras::compile::block::gdn`])
            if s.layers.iter().any(|l| matches!(l, LayerKind::Gdn)) && py < g.key_dim {
                return Err(format!(
                    "snake: {py} rows hold a key head's {} state rows",
                    g.key_dim
                ));
            }
            (gdn, onorm)
        }
        None => (scores, scores),
    };
    // the MLP's columns split evenly over the unit's (the cut has no padded column)
    if !s.mlp.intermediate.is_multiple_of(px) {
        return Err(format!(
            "snake: the MLP's {} over {px} columns",
            s.mlp.intermediate
        ));
    }
    let g2 = pr.int("G2").unwrap_or(0);
    let ne = pr.need("NE")?;
    // a ring of seats shares the KV pool: a sequence holds what the others' least windows leave
    let seats = pr.int("SEATS").unwrap_or(1).max(1);
    let cap = pr.int("CAP").unwrap_or(256);
    let least = (cap / seats).max(1).div_ceil(py) * py;
    if seats > ne || (seats - 1) * least >= ne * py {
        return Err(format!("snake: {seats} seats over {ne} KV entries a row"));
    }
    // a position is RLV digits of RBITS bits, enough for the context NE PY (at least 4 levels)
    let rope_bits = pr.int("RBITS").unwrap_or(3);
    let reach = pr.int("CTX").map_or(ne * py, |c| c.min(ne * py));
    let rope_levels = pr
        .int("RLV")
        .unwrap_or(4.max((32 - (reach - 1).leading_zeros()).div_ceil(rope_bits)));
    let partition = Partition {
        units,
        layers_per_unit: k,
        unit_grid: Some(unit_grid),
        rows: py,
        cols: px,
        row_dims: vec![RowRun {
            rows: (0, py),
            dims: s.hidden.div_ceil(py),
            attention: pattern.iter().any(|l| !matches!(l, LayerKind::Gdn)),
        }],
        kv_rows: py,
        kv_entries: KvEntries {
            per_row: ne,
            ..Default::default()
        },
        reduce: ReduceGroups {
            row: pr.int("G2X").unwrap_or(g2),
            col: pr.int("G2Y").unwrap_or(g2),
            head: pr.int("G2H").unwrap_or(g2),
            token_loop: pr.int("G2W").unwrap_or(24),
            token_loop3: pr.int("G3W").unwrap_or(0),
        },
        segments: Segments {
            scores,
            gdn,
            onorm,
            ..Default::default()
        },
        attn_cols: None,
        head: HeadPartition {
            cols: py / 2,
            rows: pr.need("HR")?,
            vocab_rows: pr.need("VR")?,
            ..Default::default()
        },
        arrangement: None,
    };
    let contract = Contract {
        // bounded by the CY's RoPE tables: RLV digits of RBITS bits
        positions: (ne * py - (seats - 1) * least).min(1 << (rope_bits * rope_levels).min(31)),
        rope_levels,
        rope_bits,
        cap,
        loop_len: pr
            .int("LOOP")
            .unwrap_or(crate::kernels_cerebras::compile::cold::LOOP),
        token_loop: pr.int("WL").unwrap_or(0) != 0,
        logit_scale: 1.0,
    };
    Ok(Plan {
        shape: s.clone(),
        partition,
        contract,
        levers: pr.levers.clone(),
        eta: pr.int("ETA").unwrap_or(0) != 0,
        head_across: pr.int("HH").unwrap_or(0) != 0,
        seats,
    })
}

/// The unit slots' gap: none when the units fill the grid; one slot short, the last column's
/// row-1 slot stays out of the snake so the last unit still ends on row 0.
pub fn snake_gap(units: u32, (unx, uny): (u32, u32)) -> R<Option<(u32, u32)>> {
    match (unx * uny).checked_sub(units) {
        Some(0) => Ok(None),
        Some(1) if unx % 2 == 0 && uny >= 3 => Ok(Some((unx - 1, 1))),
        _ => Err(format!(
            "snake: {units} units on {unx} x {uny} slots (at most one gap slot, on an even number of unit columns, below the turn row)"
        )),
    }
}
