//! The host's side of the kernel cases: seeded values, and a kv pool of two
//! requests' pages.

use backend_xla::bench::{Bench, round_bf16};
use backend_xla::handle::{KvPool, Tensor};
use backend_xla::lower::stablehlo::tensor::PageMap;

/// `n` bf16 values in `[-1, 1)`, of `seed`.
pub fn data(n: usize, seed: u32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let h = (i as u32)
                .wrapping_mul(2_654_435_761)
                .wrapping_add(seed.wrapping_mul(40503));
            round_bf16(((h >> 8) % 2000) as f32 / 1000.0 - 1.0)
        })
        .collect()
}

pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    pub fn bf16s(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| round_bf16(self.next() * scale)).collect()
    }
}

/// Rows a page.
pub const PS: usize = 4;
/// Request 0 holds pages 3, 1, 4; request 1 pages 0, 2.
pub const PAGES: [&[i32]; 2] = [&[3, 1, 4], &[0, 2]];
pub const CELLS: usize = 5 * PS;

/// Where position `pos` of request `req` lies.
pub fn cell(req: usize, pos: usize) -> usize {
    PAGES[req][pos / PS] as usize * PS + pos % PS
}

/// `keys` as both planes of a pool of one head, by [`PAGES`].
pub fn kv_pool(b: &mut Bench, keys: Tensor) -> KvPool {
    let indices = PAGES.concat();
    KvPool {
        keys,
        values: keys,
        page_indices: b.i32(indices.len() as u32, 1, &indices),
        page_indptr: b.i32(3, 1, &[0, 3, 5]),
        page_size: PS as i32,
        max_pages: 3,
        seq_stride: u64::from(keys.width),
        head_stride: u64::from(keys.width),
        keys_map: PageMap::IDENTITY,
        values_map: PageMap::IDENTITY,
    }
}
