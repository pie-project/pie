//! A load that stands serves a request: past a fire's activation and its
//! guests' chunks, its pool holds one set of the state its program keeps. No
//! device is opened: the loads are fitted to stated ones.

use backend_gpu::named::Facts;
use backend_gpu::serve::{Seats, Serve};
use poem::ops::{attn, conv, elemwise, gather};
use poem::{Dtype, ForwardHybrid, Input, InputAxis, StateRows, Weight, fact, trace_hybrid};
use poem_compiler::{Budget, VoxelLadder};

use super::declared_context::{Layer, Stored, layer_weights};
use crate::backend;

/// The attention layer, beside a reading of a table a fire's rows are
/// streamed of: 16 MiB of a pass of 1,024 rows, of 64.
struct LayerAndTable;

const ROWS: u64 = 4096;
const WIDE: u64 = 8192;
const CONTEXT: u32 = 4096;

fn table() -> Weight {
    Weight::sym("table", [ROWS, WIDE], Dtype::Bf16)
}

impl ForwardHybrid for LayerAndTable {
    fn states(&self) -> StateRows {
        Layer.states()
    }

    fn forward(&self, inputs: Input) {
        let x = gather::embed(&inputs.tokens(), &table(), ROWS as u32);
        let x = gather::slice(&x, 0, 8);
        poem::output("read", &elemwise::add(&x, &x), None);
        Layer.forward(inputs);
    }
}

fn seats(stored: &Stored, mib: u64) -> Option<Seats> {
    let mut trace = trace_hybrid("table", &LayerAndTable, backend::PLATFORM);
    // (a pass no guest cuts: the widest rung is laid wherever it lies)
    trace.facts.fire_rows = Some(1024);
    let device = (Facts::roomy().of_capacity(mib << 20), 0);
    stored.seats(trace, None, device, CONTEXT, None).ok()
}

#[test]
fn a_load_that_stands_holds_the_state_of_one_request() {
    let mut weights = layer_weights();
    weights.push(table());
    let stored = Stored::new(&weights).held();
    let mut streamed = Vec::new();
    let mut alone = 0;
    for mib in (12..160).step_by(2) {
        let Some(seats) = seats(&stored, mib) else {
            continue;
        };
        let pool = &seats.pool;
        let act = pool.act_chunks.last().map_or(0, |&(_, chunks)| chunks);
        let whole: u32 = (pool.weights.iter())
            .map(|shape| shape.count.div_ceil(shape.slots_per_chunk))
            .sum();
        assert!(
            whole > 0,
            "the table is streamed or held by the pool: {pool:?}"
        );
        let guests = 1 + u32::from(<backend::Api as Serve>::CHANNEL_CELLS);
        // (a context's pages of 16 tokens, 17 KiB each)
        let set = (u64::from(CONTEXT) / 16 * (17 << 10)).div_ceil(pool.chunk_bytes) as u32;
        let state = pool.total_chunks - act - 1;
        // (as the runtime sets them apart, `VmPool::boot_weights`)
        let held = engine::chunk::holds_whole(state, whole, pool.fire_chunks);
        let kept = if held { whole } else { 0 };
        assert!(
            state >= kept + guests + set,
            "{mib} MiB: {state} chunks beside {kept} of the table, a set of {set}: {seats:?}"
        );
        if !held {
            streamed.push((mib, seats.top));
            alone += u32::from(state > whole && seats.top == 1024);
        }
    }
    assert!(
        alone > 0,
        "some device holds the table, but not beside a set, and streams it at the widest pass: \
         (MiB, top) {streamed:?}"
    );
}

/// A prompt's lane, which reads the table and keeps its rows, beside a
/// picture's pass that keeps none and reads neither.
struct PromptAndPicture;

const HEAD: u32 = 64;

impl ForwardHybrid for PromptAndPicture {
    fn states(&self) -> StateRows {
        Layer.states()
    }

    fn forward(&self, inputs: Input) {
        inputs
            .recorder()
            .declare_switch("reading", &["prompt", "paint"]);
        let prompt = inputs.on(fact::switch_is("reading", "prompt"));
        let x = gather::embed(&prompt.tokens(), &table(), ROWS as u32);
        let x = gather::slice(&x, 0, 8);
        poem::output("read", &elemwise::add(&x, &x), None);
        Layer.forward(prompt);
        let paint = inputs.on(fact::switch_is("reading", "paint"));
        let x = paint.input("patches", Dtype::Bf16, InputAxis::Voxel, HEAD, None);
        let tokens = paint.token_grid([1, 1, 1]);
        let rows = conv::patchify(&x, &paint.grid(), [1, 1, 1], &tokens);
        let wide = gather::concat_cols(&[&rows; 16]);
        poem::output("rows", &elemwise::add(&wide, &wide), Some(&tokens));
        let (x, grid) = conv::pixel_unshuffle(&x, &paint.grid(), [1, 1, 1]);
        let y = attn::dense(&x, &x, &x, &paint.group_indptr_at(&grid), HEAD, 0.125);
        poem::output("coarse", &y, Some(&grid));
    }
}

/// Of devices a chunk apart, none loses what a smaller one serves: the widest
/// pass, the lanes and the voxel ceiling are searched with what a request lies
/// in beside them.
#[test]
fn a_larger_device_keeps_what_a_smaller_serves() {
    let mut weights = layer_weights();
    weights.push(table());
    let stored = Stored::new(&weights).held();
    let mut stood: Vec<(u64, u32, u32, u32)> = Vec::new();
    for mib in (16..160).step_by(2).chain((160..=1024).step_by(48)) {
        let mut trace = trace_hybrid("prompted", &PromptAndPicture, backend::PLATFORM);
        trace.facts.fire_rows = Some(4096);
        let mut ladder = VoxelLadder::new(1, 4);
        (ladder.max_voxels, ladder.max_clips) = (0, 4);
        let device = (Facts::roomy().of_capacity(mib << 20), 0);
        let budget = Budget::new(64, 256);
        let load = stored.seats_of(trace, budget, Some(ladder), device, CONTEXT, None);
        let seats = match load {
            Ok(seats) => seats,
            Err(why) => {
                assert!(stood.is_empty(), "{mib} MiB, past {stood:?}: {why}");
                continue;
            }
        };
        let now = (seats.top, seats.lanes, seats.voxels);
        if let Some(&(_, top, lanes, voxels)) = stood.last() {
            assert!(now >= (top, lanes, voxels), "{mib} MiB {now:?}: {stood:?}");
        }
        stood.push((mib, now.0, now.1, now.2));
    }
    assert!(
        stood.iter().any(|&(_, top, ..)| top < 4096)
            && stood.iter().any(|&(_, top, ..)| top == 4096),
        "some device is short of the pass: {stood:?}"
    );
}
