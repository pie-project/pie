//! Live `Shard -> Pool -> Shard` asymmetric KV & hybrid-state
//! resharding using pinned-DRAM `pool::Pool`, `transport::tcp`, and `state::reshard::plan`.

#![cfg(feature = "net")]

use std::sync::Arc;

use server::reshard::{shard_layer_offsets, token_head_vec_bytes};
use state::shard_layout::{
    ElementEncoding, HeadDistribution, LayerKind, LayerLayout, PageAxisOrder, ShardLayout,
};

fn build_shard_bytes(layout: &ShardLayout, num_pages: usize) -> Vec<u8> {
    let (offsets, page_bytes) = shard_layer_offsets(layout);
    let mut out = vec![0u8; page_bytes * num_pages];
    let page_tokens = layout.page_tokens as usize;
    for page in 0..num_pages {
        let page_slice = &mut out[page * page_bytes..(page + 1) * page_bytes];
        for (&layer_id, (off, layer)) in &offsets {
            match layer.kind {
                LayerKind::Recurrent { state_bytes } => {
                    for (i, b) in page_slice[*off..*off + state_bytes as usize]
                        .iter_mut()
                        .enumerate()
                    {
                        *b = ((layer_id as usize * 31 + page * 17 + i * 7 + 3) & 0xFF) as u8;
                    }
                }
                LayerKind::FullKv | LayerKind::WindowedKv { .. } | LayerKind::Latent { .. } => {
                    let (planes, heads, vec_bytes) = (
                        layer.planes as usize,
                        layer.heads.local_heads() as usize,
                        token_head_vec_bytes(layer),
                    );
                    let plane_stride = heads * page_tokens * vec_bytes;
                    let start_gh = match layer.heads {
                        HeadDistribution::HeadSharded { head_start, .. } => head_start as usize,
                        HeadDistribution::Replicated => 0,
                    };
                    let slab = &mut page_slice[*off..];
                    for plane in 0..planes {
                        let p = &mut slab[plane * plane_stride..][..plane_stride];
                        for lh in 0..heads {
                            let gh = start_gh + lh;
                            for tok in 0..page_tokens {
                                let idx = match layer.axis_order {
                                    PageAxisOrder::Hnd => (lh * page_tokens + tok) * vec_bytes,
                                    PageAxisOrder::Nhd => (tok * heads + lh) * vec_bytes,
                                };
                                for b in 0..vec_bytes {
                                    p[idx + b] = ((layer_id as usize * 53
                                        + plane * 41
                                        + gh * 29
                                        + tok * 13
                                        + page * 11
                                        + b * 5
                                        + 1)
                                        & 0xFF)
                                        as u8;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

fn make_gqa_mla_hybrid_shard(
    shard_id: u32,
    pp_stage: u32,
    tp_rank: u32,
    tp_size: u32,
    layers_range: std::ops::Range<u32>,
    gqa_heads: HeadDistribution,
    axis_order: PageAxisOrder,
) -> ShardLayout {
    let layers = layers_range
        .map(|l| match l % 3 {
            0 => LayerLayout {
                layer: l,
                kind: LayerKind::FullKv,
                planes: 2,
                heads: gqa_heads,
                head_dim: 8,
                encoding: ElementEncoding::Dense { dtype_bits: 16 },
                axis_order,
            },
            1 => LayerLayout {
                layer: l,
                kind: LayerKind::Latent { latent_dim: 16 },
                planes: 1,
                heads: HeadDistribution::Replicated,
                head_dim: 16,
                encoding: ElementEncoding::Dense { dtype_bits: 16 },
                axis_order,
            },
            _ => LayerLayout {
                layer: l,
                kind: LayerKind::Recurrent { state_bytes: 96 },
                planes: 0,
                heads: HeadDistribution::Replicated,
                head_dim: 0,
                encoding: ElementEncoding::Dense { dtype_bits: 32 },
                axis_order,
            },
        })
        .collect();
    ShardLayout {
        shard_id,
        pp_stage,
        tp_rank,
        tp_size,
        page_tokens: 16,
        layers,
        hybrid_boundary: None,
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn two_shards_pages_come_back_through_a_pool_as_one_shards() {
    use transport::reshard::{fetch_resharded_from_pool, push_shard_to_pool};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let pool = pool::Pool::new(64 << 20);
    let served = tokio::spawn(transport::tcp::serve(listener, Arc::new(pool)));

    let keys: Vec<[u8; 32]> = (0u8..4).map(|i| [i + 11; 32]).collect();
    let hs = |start, count| HeadDistribution::HeadSharded {
        total_heads: 4,
        head_start: start,
        head_count: count,
    };
    let src_tp2 = vec![
        make_gqa_mla_hybrid_shard(0, 0, 0, 2, 0..6, hs(0, 2), PageAxisOrder::Nhd),
        make_gqa_mla_hybrid_shard(1, 0, 1, 2, 0..6, hs(2, 2), PageAxisOrder::Nhd),
    ];
    let mut pushed = 0;
    for shard in &src_tp2 {
        let bytes = build_shard_bytes(shard, keys.len());
        pushed += push_shard_to_pool(&addr, shard, &keys, bytes)
            .await
            .unwrap();
    }

    let dst_tp1 = vec![make_gqa_mla_hybrid_shard(
        10,
        0,
        0,
        1,
        0..6,
        hs(0, 4),
        PageAxisOrder::Hnd,
    )];
    let (plan, out, fetched) = fetch_resharded_from_pool(&addr, &src_tp2, &dst_tp1, &keys)
        .await
        .unwrap();
    assert!(!plan.is_one_to_one_direct() && plan.hybrid_ops.len() == 2);
    assert_eq!(out[&10], build_shard_bytes(&dst_tp1[0], keys.len()));
    assert_eq!(pushed, fetched);
    served.abort();
}
