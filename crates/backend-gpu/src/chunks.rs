//! The compiler's GPU recipe a load's one chunk pool is laid by (the chunk
//! profile of a Vulkan or WebGPU device, and the plan under it), and what a
//! load tells the runtime about its pool: the chunk facts of the one chunk
//! pool, and the pool facts beside them.

use poem_compiler::chunk::ChunkProfile;
use poem_compiler::{Budgets, DeviceProfile};

use engine::caps::PoolFacts;
use engine::chunk::ChunkFacts;

use crate::error::{Fault, Result};
use crate::serve::{Serve, Shell};

/// The chunk profile of a Vulkan or WebGPU device whose one binding spans
/// `binding` bytes: chunks of a few MiB, segments no larger than a binding
/// (a pool is at most four of them, `kernels/prim/pool.slang`), kv pages
/// of the load's `page_size`, windowed rows as ring + buffer (CONTRACT-BC
/// 19, 21: [`Rings`]), state rows in f32.
#[must_use]
pub fn profile(page_size: u32, context: u32, binding: u64, target: Option<u64>) -> ChunkProfile {
    ChunkProfile {
        target_chunk_bytes: target.unwrap_or(crate::store::layout::TARGET_CHUNK),
        least_chunk_bytes: 0,
        segment_bytes: binding,
        segment_grain: 256,
        max_binding_bytes: binding,
        row_align: 256,
        tile_bytes: 0,
        concurrency: 4,
        context,
        // An expert is one slot (the expert table names one place an
        // expert): the chunk is never smaller than an expert.
        cut_experts: false,
        layer_floor: false,
        tma_rows: false,
        state_f32: true,
        // A gated-delta decode step reads its carried rows as a linear
        // attention over their keys and corrected values
        // (`kernels/ssm/gdn_carried.slang`).
        rs_corrected: true,
        rs_scalars: true,
        token_slot: Some(page_size),
        // A window as wide as the context keeps every token: a list row.
        full_from: Some(context),
    }
}

/// The compiler's GPU recipe for `trace` under `budgets`: the pool's one
/// layout source.
pub fn recipe(
    trace: &poem_ir::Trace,
    budgets: &Budgets,
    page_size: u32,
    context: u32,
    binding: u64,
    target: Option<u64>,
) -> Result<poem_compiler::chunk::ChunkRecipe> {
    let device = DeviceProfile {
        chunk: profile(page_size, context, binding, target),
        ..DeviceProfile::default()
    };
    poem_compiler::chunk::plan_windowed(trace, budgets, &device, &Rings).map_err(|why| {
        Fault::Unbound {
            what: format!("the GPU chunk recipe of this trace: {why}"),
        }
    })
}

/// What a ring's rows align to inside the record: a row of any kv head
/// width starts on a word, and a ring at the record's row alignment.
const RING_ALIGN: u64 = 256;

/// This backend's ring hook: the plain per-layer rings, each layer's W rows
/// of its keys then as many of its values at [`RING_ALIGN`]
/// (`crate::kernels_slang::Ring`), row `r` at place `r % W`. Rings of unequal
/// sizes are cut only between strides of the largest, none crossing one: a
/// layer's kernel reads its keys, and its values, in one piece.
pub struct Rings;

impl poem_compiler::chunk::RingLayout for Rings {
    fn ring_region(
        &self,
        layers: &[poem_compiler::chunk::WindowedRow],
        _buffer: &poem_compiler::chunk::WindowBufferSlot<'_>,
    ) -> poem_compiler::chunk::RingRegion {
        rings(layers).region
    }
}

/// The rings of `layers` in this backend's region, and where each starts.
pub(crate) fn rings(
    layers: &[poem_compiler::chunk::WindowedRow],
) -> poem_compiler::chunk::PlainRings {
    whole_rings(poem_compiler::chunk::plain_rings(layers, RING_ALIGN))
}

/// `plain` with no layer's ring across a cut.
fn whole_rings(mut plain: poem_compiler::chunk::PlainRings) -> poem_compiler::chunk::PlainRings {
    let rings = plain.region.layer_bytes.clone();
    let stride = rings.iter().copied().max().unwrap_or(0);
    if rings.iter().all(|&bytes| bytes == stride) {
        return plain;
    }
    let mut at = 0u64;
    for (layer, &ring) in rings.iter().enumerate() {
        plain.offsets[layer] = at;
        // What the next ring would cross, or the last stride's rest, is the
        // layer's own.
        let end = at + ring;
        let left = end.next_multiple_of(stride) - end;
        let kept = (rings.get(layer + 1)).is_some_and(|&next| next <= left);
        at = if kept { end } else { end + left };
        plain.region.layer_bytes[layer] = at - plain.offsets[layer];
    }
    plain.region.atom = stride;
    plain.region.bytes = at;
    plain
}

impl<B: Serve> Shell<B> {
    /// What the load states beside its chunk facts: its adapter banks (its
    /// windowed layers are ring + buffer, stated in the chunk facts).
    pub fn pool_facts(&self) -> Result<PoolFacts> {
        Ok(PoolFacts {
            adapter_banks: u32::try_from(self.banks().len()).unwrap_or(u32::MAX),
        })
    }

    /// The pool as chunks: shared slot shapes over one chunk space.
    pub fn chunk_facts(&self) -> Result<ChunkFacts> {
        let mut facts = self.pool_chunk_facts();
        facts.windowed = self.pools().windowed().to_vec();
        facts.record_bytes = self.state_slot_bytes() + facts.ring_bytes();
        facts.validate().map_err(|why| Fault::Unbound {
            what: format!("the pool's chunk facts: {why}"),
        })?;
        Ok(facts)
    }
}

#[cfg(test)]
mod tests {
    use poem_compiler::chunk::{PlainRings, RingPlacement, RingRegion};

    /// Rings of 6, 2, 2, 4 and 1 strided by 6: each inside one stride, the
    /// region whole strides, its shares its bytes.
    #[test]
    fn unequal_rings_cross_no_cut() {
        let laid = super::whole_rings(PlainRings {
            region: RingRegion {
                bytes: 15,
                atom: 1,
                placement: RingPlacement::Aligned(1),
                layer_bytes: vec![6, 2, 2, 4, 1],
            },
            offsets: vec![0, 6, 8, 10, 14],
        });
        assert_eq!(laid.offsets, [0, 6, 8, 12, 16]);
        assert_eq!(laid.region.layer_bytes, [6, 2, 4, 4, 2]);
        assert_eq!((laid.region.atom, laid.region.bytes), (6, 18));
    }
}
