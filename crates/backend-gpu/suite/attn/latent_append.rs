//! Latent rows and their rope tails filed into their pages: each row in the
//! slot its write tables name, its bits as they were, where the rows and the
//! tables start apart (a fire's readouts and its tokens), and no other slot
//! written.

use backend_gpu::kernels_slang::attn::kv_append::Rows;
use backend_gpu::kernels_slang::attn::{index, mla};
use backend_gpu::kernels_slang::ssm::RowSpan;
use backend_gpu::kernels_slang::{KvPool, Tensor};
use poem_ir::Dtype;

use crate::gpu::{Gpu, noise};

const PAGE: usize = 4;
const PAGES: usize = 3;
const LATENT: usize = 64;
const ROPE: usize = 32;

#[test]
fn latent_rows_land_where_their_tables_say_whatever_row_each_starts_at() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let t = |b: u32, r: usize, w: usize, d: Dtype| Tensor::new(b, r as u32, w as u32, d);
    // Five rows, their slots over two pages, out of order.
    let slots = [(2usize, 1usize), (0, 3), (2, 0), (0, 0), (2, 3)];
    let rows = slots.len();
    for (ahead, tokens_ahead) in [(0usize, 0usize), (1, 1), (1, 3), (2, 0), (3, 7)] {
        for rope in [ROPE, 0] {
            let what = format!("{ahead} rows and {tokens_ahead} of the tables ahead, rope {rope}");
            let mut page = vec![1u32; tokens_ahead];
            let mut offset = vec![2u32; tokens_ahead];
            page.extend(slots.map(|(page, _)| page as u32));
            offset.extend(slots.map(|(_, offset)| offset as u32));
            let held = ahead + rows;
            let (latents, kv) = gpu.up(&noise(3, held * LATENT));
            let (tails, pe) = gpu.up(&noise(5, held * ROPE));
            let keys = gpu.zeros_planes(PAGES * PAGE * LATENT, PAGES * PAGE * ROPE);
            let pages = gpu.up_u32(&[0, 1, 2]);
            let ends = gpu.up_u32(&[0, 3]);
            let pool = KvPool::planes(
                t(keys.0, PAGES * PAGE, LATENT, Dtype::Bf16),
                t(keys.1, PAGES * PAGE, ROPE, Dtype::Bf16),
                t(pages, PAGES, 1, Dtype::U32),
                t(ends, 2, 1, Dtype::U32),
                PAGE as i32,
                LATENT as u64,
                ROPE as u64,
            );
            let tables = [&page, &offset].map(|table| {
                let rows = table.len();
                t(gpu.up_u32(table), rows, 1, Dtype::U32)
            });
            let at = Rows {
                window: RowSpan {
                    row0: ahead as u32,
                    rows: rows as u32,
                },
                tables: tokens_ahead as u32,
            };
            let latent = t(latents, held, LATENT, Dtype::Bf16);
            gpu.run(|c| {
                if rope == 0 {
                    return index::kv_append(c, latent, &pool, tables[0], tables[1], at);
                }
                let tail = t(tails, held, ROPE, Dtype::Bf16);
                mla::kv_append(c, latent, tail, &pool, tables[0], tables[1], at)
            });
            for (plane, wide, of, filed) in
                [(keys.0, LATENT, &kv, true), (keys.1, ROPE, &pe, rope != 0)]
            {
                let mut want = vec![0.0f32; PAGES * PAGE * wide];
                for (row, (page, offset)) in slots.into_iter().enumerate().filter(|_| filed) {
                    want[(page * PAGE + offset) * wide..][..wide]
                        .copy_from_slice(&of[(ahead + row) * wide..][..wide]);
                }
                assert_eq!(gpu.down(plane, want.len()), want, "{what}");
            }
        }
    }
}
