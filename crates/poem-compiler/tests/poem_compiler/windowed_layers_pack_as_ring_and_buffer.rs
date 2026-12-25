//! A windowed recipe (CONTRACT-BC 19, 21): an engine that serves windowed
//! layers as ring + buffer asks `chunk::plan_windowed` with its ring hook.
//! The windowed rows' unfolded rows lie in one window buffer (a list of the
//! kv page's rows of every windowed layer), the ring region in the record
//! (or at chunk starts), sized as the hook answers, and no window list is
//! left. The facts an engine states from it hold together as the engine
//! crate's `ChunkFacts::validate` checks them.

use poem_compiler::chunk::{
    self, ChunkProfile, ChunkRecipe, RingLayout, RingPlacement, RingRegion, RowId, SlotLayout,
    WindowBufferSlot, WindowedRow,
};
use poem_compiler::{Budget, Budgets, DeviceProfile};
use poem_ir::{CacheRow, Platform, Trace};

fn on(chunk: ChunkProfile) -> DeviceProfile {
    DeviceProfile {
        chunk,
        ..DeviceProfile::default()
    }
}

fn trace(name: &str) -> Trace {
    poem_compiler::testing::deployment(name).trace(Platform::Cuda)
}

/// An engine indexing per-layer rings: the plain form.
struct Plain(u64);

impl RingLayout for Plain {
    fn ring_region(&self, layers: &[WindowedRow], _: &WindowBufferSlot<'_>) -> RingRegion {
        chunk::plain_rings(layers, self.0).region
    }
}

/// An engine whose ring is pages laid like window-buffer slots, on the slot
/// grid from a chunk's start (Metal's): `R / P` pages, `R = ceil(W / P) * P
/// + P` rows of the widest window, `P` the buffer's rows.
struct Paged;

impl RingLayout for Paged {
    fn ring_region(&self, layers: &[WindowedRow], buffer: &WindowBufferSlot<'_>) -> RingRegion {
        let p = u64::from(buffer.tokens);
        let w = layers
            .iter()
            .map(|l| u64::from(l.window))
            .max()
            .unwrap_or(0);
        let pages = w.div_ceil(p) + 1;
        let bytes = pages * buffer.bytes;
        let mut layer_bytes: Vec<u64> = layers
            .iter()
            .map(|layer| {
                pages
                    * buffer
                        .rows
                        .iter()
                        .filter(|run| layer.rows.contains(&run.row))
                        .map(|run| p * run.per_token)
                        .sum::<u64>()
            })
            .collect();
        let laid: u64 = layer_bytes.iter().sum();
        if let Some(last) = layer_bytes.last_mut() {
            *last += bytes - laid;
        }
        RingRegion {
            bytes,
            atom: buffer.bytes,
            placement: RingPlacement::ChunkStart,
            layer_bytes,
        }
    }
}

fn plan(trace: &Trace, hook: &dyn RingLayout) -> ChunkRecipe {
    chunk::plan_windowed(
        trace,
        &Budgets::of(Budget::default()),
        &on(ChunkProfile::SERVER_CUDA),
        hook,
    )
    .expect("a windowed recipe")
}

/// The record's bytes: the state record (the ring inside it, where it lies
/// there) and the ring shape's.
fn record_bytes(recipe: &ChunkRecipe) -> u64 {
    let of = |shape: Option<&SlotLayout>| match shape {
        Some(SlotLayout::Fixed { record, .. }) => *record,
        _ => 0,
    };
    let windowed = recipe.windowed.as_ref().expect("windowed");
    of(recipe.fixed()) + of(windowed.ring_shape(recipe))
}

/// What the engine crate's `ChunkFacts::validate` asks of the facts an
/// engine states from the recipe: layers ascending and distinct, each ring
/// of some rows and bytes, the record holding them all, one window buffer
/// (a list of rate 1 and no window) and no window list.
fn facts_hold(recipe: &ChunkRecipe) {
    let windowed = recipe.windowed.as_ref().expect("windowed");
    let layers: Vec<u32> = windowed
        .layers
        .iter()
        .map(|l| l.layer.expect("a windowed layer is a layer's"))
        .collect();
    assert!(layers.windows(2).all(|p| p[0] < p[1]), "{layers:?}");
    for (layer, bytes) in windowed.layers.iter().zip(&windowed.region.layer_bytes) {
        assert!(layer.window > 0 && *bytes > 0, "{layer:?}: {bytes}");
        assert!(*bytes >= u64::from(layer.window) * layer.per_token);
    }
    let rings: u64 = windowed.region.layer_bytes.iter().sum();
    assert_eq!(
        rings, windowed.region.bytes,
        "the facts state what the hook answered"
    );
    assert!(
        rings <= record_bytes(recipe),
        "{rings} past the record's {}",
        record_bytes(recipe)
    );
    assert!(
        matches!(
            recipe.window_buffer(),
            Some(SlotLayout::List { window: None, .. })
        ),
        "{}",
        recipe.shapes()
    );
    assert_eq!(
        recipe.windows().count(),
        0,
        "no window list: {}",
        recipe.shapes()
    );
    let run = windowed.ring_run(recipe).expect("the ring's run");
    assert_eq!(run.row, RowId::Ring);
}

fn windowed_rows(trace: &Trace) -> Vec<(u32, u32)> {
    trace
        .caches
        .iter()
        .enumerate()
        .filter_map(|(at, row)| match row {
            CacheRow::Kv {
                window: Some(w), ..
            } => Some((at as u32, *w)),
            _ => None,
        })
        .collect()
}

#[test]
fn a_gemma_window_lies_in_the_record_beside_its_global_kv_list() {
    let trace = trace("gemma4(layers=6,size=e4b,vision=false)-bf16-kv-bf16");
    let windowed = windowed_rows(&trace);
    assert!(!windowed.is_empty(), "gemma has windowed rows");
    let recipe = plan(&trace, &Plain(256));
    facts_hold(&recipe);
    let ring = recipe.windowed.as_ref().unwrap();
    // The global layers keep the kv list; the buffer is not it.
    let (
        Some(SlotLayout::List {
            tokens: page,
            rows: kv,
            ..
        }),
        Some(SlotLayout::List { tokens, rows, .. }),
    ) = (recipe.list(), recipe.window_buffer())
    else {
        panic!("a kv list and a window buffer: {}", recipe.shapes());
    };
    assert_eq!(tokens, page, "the buffer's slot is the kv page");
    assert!(
        kv.iter()
            .all(|run| !windowed.iter().any(|(at, _)| run.row == RowId::Cache(*at)))
    );
    assert_eq!(
        rows.len(),
        windowed.len(),
        "every windowed row in the buffer"
    );
    // The ring lies first in the record, at its slot's start, aligned.
    let run = ring.ring_run(&recipe).unwrap();
    assert_eq!((run.offset, run.slots.first().copied()), (0, Some(0)));
    assert!(ring.ring_shape.is_none());
    assert_eq!(chunk::plain_rings(&ring.layers, 256).region, ring.region);
    let offsets = chunk::plain_rings(&ring.layers, 256).offsets;
    assert!(offsets.windows(2).all(|p| p[0] < p[1]) && offsets[0] == 0);
    // Each layer's rows run in the buffer slot where its runs say.
    assert!(!ring.buffer_runs(&recipe, 0).is_empty());
    // A ring laid at chunk starts (the paged hook) is a shape of its own.
    let paged = plan(&trace, &Paged);
    facts_hold(&paged);
    assert!(paged.windowed.as_ref().unwrap().ring_shape.is_some());
}

// The shard maps a growing ring's next piece once the rows of the pages a
// piece's slot holds are full (`ChunkFacts::ring_grows`), and pads the pieces
// not mapped with the first: cut any shorter, a page past the cut would be
// written over the ring's first pages.
#[test]
fn a_ring_piece_holds_the_pages_the_shard_counts_it_by() {
    // The families with a window whose rings take several pieces, at a server
    // card's chunks and others about them.
    let names = [
        "csm(size=1b)",
        "deepseek4(size=v4_flash)",
        "gemma3(size=4b)",
        "gemma4_diffusion(size=26b_a4b)",
        "infix(size=v1)",
        "inkling(size=l66)",
        "inkling2(size=mini)",
        "llama4(size=scout)",
        "qwen3_tts(size=0p6b)",
    ];
    let uneven = |name: &str| -> Vec<u32> {
        let trace = trace(&format!("{name}-bf16-kv-bf16"));
        let at = |mib: u64| {
            let mut profile = ChunkProfile::SERVER_CUDA.paged(16, 32 * 1024);
            profile.target_chunk_bytes = mib << 20;
            let recipe = chunk::plan_windowed(
                &trace,
                &Budgets::of(Budget::default()),
                &on(profile),
                &Paged,
            )
            .expect("a windowed recipe");
            let windowed = recipe.windowed.as_ref().expect("windowed");
            let run = windowed.ring_run(&recipe).expect("the ring's run");
            let (
                Some(SlotLayout::Fixed { bytes: piece, .. }),
                Some(SlotLayout::List { bytes, .. }),
            ) = (windowed.ring_shape(&recipe), recipe.window_buffer())
            else {
                panic!(
                    "{name}: a ring shape and a window buffer: {}",
                    recipe.shapes()
                );
            };
            if run.pieces == 1 {
                return None;
            }
            assert_eq!(windowed.region.atom, *bytes, "a ring page is a buffer slot");
            assert_eq!(run.atoms_per_piece, piece / bytes, "{name} at {mib} MiB");
            let pages = windowed.region.bytes / windowed.region.atom;
            assert_eq!(u64::from(run.pieces), pages.div_ceil(run.atoms_per_piece));
            let even = pages.div_ceil(u64::from(run.pieces)) == run.atoms_per_piece;
            (!even).then_some(run.pieces.min(3))
        };
        [2, 4, 8, 16, 32, 64].into_iter().filter_map(at).collect()
    };
    let uneven: std::collections::BTreeSet<u32> = std::thread::scope(|scope| {
        let all: Vec<_> = names
            .iter()
            .map(|name| scope.spawn(|| uneven(name)))
            .collect();
        all.into_iter()
            .flat_map(|of| of.join().expect("a ring counted as its pieces are cut"))
            .collect()
    });
    assert!(uneven.is_superset(&[2, 3].into()), "{uneven:?}");
}

// Mistral 7B v0.1 holds windowed kv rows alone: no kv list, so every
// backend pages its working sets by a kv list of no bytes beside the rings.
#[test]
fn a_recipe_windowed_in_every_kv_row_lays_no_kv_list() {
    let all = trace("llama(layers=2,size=mistral_7b_v0p1)-bf16-kv-bf16");
    assert!(chunk::windowed_throughout(&all));
    let recipe = plan(&all, &Plain(256));
    assert!(recipe.list().is_none() && recipe.window_buffer().is_some());
    for name in [
        "gemma4(layers=6,size=e4b,vision=false)-bf16-kv-bf16",
        "qwen3(layers=2,size=0p6b)-bf16-kv-bf16",
    ] {
        let held = trace(name);
        assert!(!chunk::windowed_throughout(&held), "{name}");
        assert!(plan(&held, &Plain(256)).list().is_some(), "{name}");
    }
}

#[test]
fn each_rank_holds_each_layer_ring_at_its_own_layers_cut() {
    let trace = trace("gpt_oss(experts=16,layers=5,size=20b)-bf16-mxfp4-kv-bf16@experts=mxfp4");
    let recipe = plan(&trace, &Plain(256));
    let windowed = recipe.windowed.as_ref().unwrap();
    let whole = windowed.rank_layer_bytes(&recipe, 1);
    assert_eq!(
        whole, windowed.region.layer_bytes,
        "one rank holds the region"
    );
    let halves = windowed.rank_layer_bytes(&recipe, 2);
    for (whole, half) in whole.iter().zip(&halves) {
        assert!(
            *half < *whole && *half >= whole.div_ceil(2),
            "{half} of {whole}"
        );
    }
    // The ranks' recipe sizes the ring from the layers' shares.
    let rank = recipe.per_rank(2);
    let run = windowed.ring_run(&recipe).unwrap();
    let ring = rank
        .fixed
        .iter()
        .find(|r| r.row == RowId::Ring)
        .expect("the ring on a rank");
    let held = ring.piece_bytes * u64::from(run.pieces);
    assert!(held >= halves.iter().sum::<u64>() && held < whole.iter().sum::<u64>());

    // A layer whose rows the ranks do not cut keeps its share whole on
    // each rank; the others still halve.
    let mut kept = trace.clone();
    let first = kept
        .caches
        .iter()
        .position(|row| {
            matches!(
                row,
                CacheRow::Kv {
                    window: Some(_),
                    ..
                }
            )
        })
        .unwrap();
    if let CacheRow::Kv { shard, .. } = &mut kept.caches[first] {
        *shard = poem_ir::Split::Replicated;
    }
    let recipe = plan(&kept, &Plain(256));
    let windowed = recipe.windowed.as_ref().unwrap();
    let halves = windowed.rank_layer_bytes(&recipe, 2);
    assert_eq!(
        halves[0], windowed.region.layer_bytes[0],
        "its own cut: none"
    );
    assert!(halves[1] < windowed.region.layer_bytes[1]);
}

// A plain ring cut no finer than a layer: Gemma 2's 4096-row ring of a
// layer is 16 MiB, past twice a 4 MiB target. The range reaches that piece
// for this plan, which else had no chunk to hold the record.
#[test]
fn a_ring_piece_past_the_range_takes_a_chunk_of_its_own() {
    let trace = trace("gemma2(layers=4,size=2b)-bf16-kv-bf16");
    let mut profile = ChunkProfile::SERVER_CUDA.paged(16, 32 * 1024);
    profile.target_chunk_bytes = 4 << 20;
    let (_, hi) = profile.range();
    let recipe = chunk::plan_windowed(
        &trace,
        &Budgets::of(Budget::default()),
        &on(profile),
        &Plain(256),
    )
    .expect("a windowed recipe");
    facts_hold(&recipe);
    let windowed = recipe.windowed.as_ref().unwrap();
    let layer = windowed.region.layer_bytes.iter().copied().max().unwrap();
    assert!(layer > hi, "a layer's ring ({layer}) past the range ({hi})");
    assert!(
        recipe.chunk_bytes >= layer && recipe.chunk_bytes <= profile.most(),
        "{} for a ring piece of {layer}: {}",
        recipe.chunk_bytes,
        recipe.shapes()
    );
}
