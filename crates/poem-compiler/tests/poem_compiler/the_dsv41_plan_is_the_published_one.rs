//! DeepSeek-V4.1-Flash's package lays out the release's plan: an Engram
//! table as tall as the checkpoint states (`engram_num_embeddings:
//! [384006168, 384016682]`), and CSA2's cross-layer reuse — a reuse layer
//! reads its source's pool and index keys rather than writing its own —
//! and its Causal Encoder-Decoder's bounded replay, where a prompt's
//! leading rows run the encoder alone.

use poem_ir::{Attn, Builtin, CacheRow, Fact, Operands, Operation, Platform, Sampling};

#[test]
fn the_dsv41_plan_is_the_published_one() {
    let row = poem_compiler::catalog::deployment("dsv41-flash-bf16-mxfp4-kv-bf16")
        .expect("the V4.1 row ships");
    let trace = row.trace(Platform::Cuda);
    let rows_of = |name: &str| {
        trace
            .params
            .iter()
            .find(|p| p.name == name)
            .unwrap_or_else(|| panic!("no `{name}`"))
            .shape[0]
    };
    assert_eq!(rows_of("layers.1.engram.table"), 384_006_168);
    assert_eq!(rows_of("layers.14.engram.table"), 384_016_682);
    assert!(
        trace
            .params
            .iter()
            .all(|p| !p.name.starts_with("layers.0.engram"))
    );

    let kv_rows: Vec<&str> = trace
        .caches
        .iter()
        .filter_map(|row| match row {
            CacheRow::Kv { name, .. } => Some(name.as_str()),
            _ => None,
        })
        .collect();
    // Layers 2, 8, 14 and 20 are the KV sources; every other pooling layer
    // reads theirs.
    for source in [2, 8, 14, 20] {
        assert!(
            kv_rows.contains(&format!("layers.{source}.attn.pool.entries").as_str()),
            "{kv_rows:?}"
        );
        assert!(
            kv_rows.contains(&format!("layers.{source}.attn.indexer.keys").as_str()),
            "{kv_rows:?}"
        );
    }
    for reuse in [3, 21, 24] {
        assert!(
            !kv_rows.contains(&format!("layers.{reuse}.attn.pool.entries").as_str()),
            "{kv_rows:?}"
        );
        assert!(
            !kv_rows.contains(&format!("layers.{reuse}.attn.indexer.keys").as_str()),
            "{kv_rows:?}"
        );
    }
    // The ratio-2 sources gate their compressor; the ratio-1 one projects.
    assert!(
        trace
            .params
            .iter()
            .any(|p| p.name == "layers.2.attn.pool.compressor.wgate")
    );
    assert!(
        trace
            .params
            .iter()
            .all(|p| p.name != "layers.20.attn.pool.compressor.wgate")
    );
    assert!(
        trace
            .params
            .iter()
            .any(|p| p.name == "layers.20.attn.indexer.wk")
    );
    assert!(
        trace
            .params
            .iter()
            .all(|p| p.name != "layers.24.attn.indexer.wk")
    );

    // Bounded replay: a prompt's encoder-only rows run the encoder and the
    // decoder's sources (layer 20's pool and index keys, from the encoder's
    // last hidden states), and nothing past them; every decoder window
    // reads above its rows' replay floor.
    let encode = trace
        .facts
        .table
        .iter()
        .position(|fact| *fact == Fact::Builtin(Builtin::Encode))
        .expect("the trace reads the encode flag");
    let skipped = 1u64 << encode;
    let cache_name = |v: poem_ir::ValueId| -> Option<&str> {
        let poem_ir::Def::Cache(c) = trace.values.get(v.0 as usize)?.def else {
            return None;
        };
        match trace.caches.get(c as usize)? {
            CacheRow::Kv { name, .. } | CacheRow::State { name, .. } => Some(name.as_str()),
        }
    };
    let mut windows = Vec::new();
    let mut layer20_sources = 0usize;
    for (at, node) in trace.nodes.iter().enumerate() {
        let runs_skipped = node.guard.holds(skipped);
        match &node.op {
            Operation::Attn(Attn::PoolKvAppend { pool, .. })
                if cache_name(*pool).is_some_and(|n| n.starts_with("layers.20.")) =>
            {
                assert!(
                    runs_skipped,
                    "layer 20's `{}` skips encoder-only rows",
                    node.op.name()
                );
                layer20_sources += 1;
            }
            Operation::Attn(Attn::PoolBoundary { .. }) => {
                assert!(
                    runs_skipped,
                    "`{}` skips encoder-only rows",
                    node.op.name()
                );
            }
            Operation::Attn(Attn::Paged {
                floor,
                mask: None,
                selection: None,
                bias: None,
                lse: Some(_),
                ..
            }) => {
                windows.push((at, floor.is_some(), runs_skipped));
            }
            _ => {}
        }
    }
    assert!(layer20_sources > 0, "layer 20 writes its pool/index sources");
    assert_eq!(windows.len(), 40, "20 encoder + 20 decoder windowed layers");
    let mut floored = 0;
    for (i, &(_, has_floor, runs_skipped)) in windows.iter().enumerate() {
        assert_eq!(has_floor, i >= 20, "layer {i}'s window floor");
        assert_eq!(runs_skipped, i < 20, "layer {i}'s encode guard");
        floored += usize::from(has_floor);
    }
    assert_eq!(floored, 20, "every decoder layer's window is floored");
    // Layer 20 narrows `x` after writing its pool sources, and `hc_fold`
    // propagates `~encode` onto `streams`; every node from layer 21 onward
    // skips encoder-only rows.
    let decoder_start = windows[21].0;
    let decoder_end = windows[39].0;
    for (at, node) in trace.nodes[decoder_start..=decoder_end].iter().enumerate() {
        let at = decoder_start + at;
        assert!(
            !node.guard.holds(skipped),
            "decoder node {at} (`{}`) runs on encoder-only rows",
            node.op.name()
        );
    }
}

/// V4.1's DSpark head beside its release format: three stages, each over a
/// window of its own one block wider than the trunk's, keyed from the
/// target layers' inputs, and the Markov head walking the block's readouts.
#[test]
fn the_dsv41_dspark_head_drafts_through_its_stages() {
    let row = poem_compiler::catalog::deployments()
        .find(|d| d.name.starts_with("dsv41-flash-mini") && d.name.contains("dspark"))
        .unwrap_or_else(|| {
            panic!(
                "no V4.1 DSpark row in {:?}",
                poem_compiler::catalog::deployments()
                    .map(|d| d.name.as_str())
                    .filter(|n| n.starts_with("dsv41"))
                    .collect::<Vec<_>>()
            )
        });
    let trace = row.trace(Platform::Cuda);
    let kv_rows: Vec<&str> = trace
        .caches
        .iter()
        .filter_map(|row| match row {
            CacheRow::Kv { name, .. } => Some(name.as_str()),
            _ => None,
        })
        .collect();
    for stage in 0..3 {
        assert!(
            kv_rows.contains(&format!("dspark.stages.{stage}.attn.kv").as_str()),
            "{kv_rows:?}"
        );
    }
    let count = |want: fn(&Operation) -> bool| trace.nodes.iter().filter(|n| want(&n.op)).count();
    assert_eq!(
        count(|op| matches!(op, Operation::Attn(Attn::WindowSink { window: 133, .. }))),
        3,
        "a stage's window reads the trunk's 128 and the block's 5"
    );
    assert_eq!(
        count(|op| matches!(
            op,
            Operation::Sampling(Sampling::MarkovWalk { block: 5, .. })
        )),
        1
    );
    assert!(trace.params.iter().any(|p| p.name == "dspark.main_proj"));
    assert!(
        trace
            .params
            .iter()
            .any(|p| p.name == "dspark.stages.2.mlp.down")
    );
}
