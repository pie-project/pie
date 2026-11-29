//! Phase 3c Gate: Live TCP `Shard -> Pool -> Shard` asymmetric KV & hybrid-state
//! resharding using pinned-DRAM `pool::Pool`, `transport::tcp`, and
//! `state::reshard::plan`.

use std::sync::Arc;

use state::shard_layout::{
    ElementEncoding, HeadDistribution, LayerKind, LayerLayout, PageAxisOrder, ShardLayout,
};
use worker::reshard::{
    fetch_resharded_from_pool_tcp, push_shard_to_pool_tcp, shard_layer_offsets,
    token_head_vec_bytes,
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
                    let slab = &mut page_slice[*off..*off + state_bytes as usize];
                    for (i, b) in slab.iter_mut().enumerate() {
                        *b = ((layer_id as usize * 31 + page * 17 + i * 7 + 3) & 0xFF) as u8;
                    }
                }
                LayerKind::FullKv | LayerKind::WindowedKv { .. } | LayerKind::Latent { .. } => {
                    let planes = layer.planes as usize;
                    let heads = layer.heads.local_heads() as usize;
                    let vec_bytes = token_head_vec_bytes(layer);
                    let plane_stride = heads * page_tokens * vec_bytes;
                    let start_global_head = match layer.heads {
                        HeadDistribution::HeadSharded { head_start, .. } => head_start as usize,
                        HeadDistribution::Replicated => 0,
                    };
                    let slab = &mut page_slice[*off..];
                    for plane in 0..planes {
                        let p = &mut slab[plane * plane_stride..][..plane_stride];
                        for lh in 0..heads {
                            let gh = start_global_head + lh;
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
                                        & 0xFF) as u8;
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
    layer_range: std::ops::Range<u32>,
    gqa_heads: HeadDistribution,
    axis_order: PageAxisOrder,
) -> ShardLayout {
    let mut layers = Vec::new();
    for l in layer_range {
        match l % 3 {
            0 => layers.push(LayerLayout {
                layer: l,
                kind: LayerKind::FullKv,
                planes: 2,
                heads: gqa_heads,
                head_dim: 8,
                encoding: ElementEncoding::Dense { dtype_bits: 16 },
                axis_order,
            }),
            1 => layers.push(LayerLayout {
                layer: l,
                kind: LayerKind::Latent { latent_dim: 16 },
                planes: 1,
                heads: HeadDistribution::Replicated,
                head_dim: 16,
                encoding: ElementEncoding::Dense { dtype_bits: 16 },
                axis_order,
            }),
            _ => layers.push(LayerLayout {
                layer: l,
                kind: LayerKind::Recurrent { state_bytes: 96 },
                planes: 0,
                heads: HeadDistribution::Replicated,
                head_dim: 0,
                encoding: ElementEncoding::Dense { dtype_bits: 32 },
                axis_order,
            }),
        }
    }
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
async fn shard_to_pool_asymmetric_reshard_over_live_tcp_is_bitwise_exact() {
    // Boot a live pinned-DRAM Pool serving over TCP on an ephemeral loopback port.
    let pool = pool::Pool::new(64 << 20);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let pool_addr = listener.local_addr().unwrap().to_string();
    let server = tokio::spawn(transport::tcp::serve(listener, Arc::new(pool.clone())));

    let keys: Vec<[u8; 32]> = (0u8..4).map(|i| [i + 1; 32]).collect();

    // Case 1: TP=2 (NHD) -> Pool (TCP) -> TP=1 (HND) with GQA Sharded + MLA Replicated + Recurrent.
    let src_tp2 = vec![
        make_gqa_mla_hybrid_shard(
            0,
            0,
            0,
            2,
            0..6,
            HeadDistribution::HeadSharded {
                total_heads: 4,
                head_start: 0,
                head_count: 2,
            },
            PageAxisOrder::Nhd,
        ),
        make_gqa_mla_hybrid_shard(
            1,
            0,
            1,
            2,
            0..6,
            HeadDistribution::HeadSharded {
                total_heads: 4,
                head_start: 2,
                head_count: 2,
            },
            PageAxisOrder::Nhd,
        ),
    ];
    for shard in &src_tp2 {
        let bytes = build_shard_bytes(shard, keys.len());
        push_shard_to_pool_tcp(&pool_addr, shard, &keys, bytes)
            .await
            .expect("push TP=2 shard to TCP pool");
    }
    assert!(pool.bytes() > 0, "pool should hold pushed shard pages");

    // Destination A: Monolithic TP=1 (HND) — verifies head gathering + NHD->HND transpose + MLA dedup + Recurrent.
    let dst_tp1 = vec![make_gqa_mla_hybrid_shard(
        10,
        0,
        0,
        1,
        0..6,
        HeadDistribution::HeadSharded {
            total_heads: 4,
            head_start: 0,
            head_count: 4,
        },
        PageAxisOrder::Hnd,
    )];
    let (plan_tp1, out_tp1, _bytes_tp1) =
        fetch_resharded_from_pool_tcp(&pool_addr, &src_tp2, &dst_tp1, &keys)
            .await
            .expect("fetch resharded TP=1 from TCP pool");
    assert!(!plan_tp1.is_one_to_one_direct());
    assert_eq!(plan_tp1.hybrid_ops.len(), 2, "2 recurrent layers (2 and 5)");
    let expected_tp1 = build_shard_bytes(&dst_tp1[0], keys.len());
    assert_eq!(
        out_tp1[&10], expected_tp1,
        "TP=2 (NHD) -> Pool (TCP) -> TP=1 (HND) must be 100% bitwise identical"
    );

    // Destination B: Asymmetric PP=2×TP=1 (HND) from the SAME Pool pages!
    let dst_pp2 = vec![
        make_gqa_mla_hybrid_shard(
            20,
            0,
            0,
            1,
            0..3,
            HeadDistribution::HeadSharded {
                total_heads: 4,
                head_start: 0,
                head_count: 4,
            },
            PageAxisOrder::Hnd,
        ),
        make_gqa_mla_hybrid_shard(
            21,
            1,
            0,
            1,
            3..6,
            HeadDistribution::HeadSharded {
                total_heads: 4,
                head_start: 0,
                head_count: 4,
            },
            PageAxisOrder::Hnd,
        ),
    ];
    let (_plan_pp2, out_pp2, _bytes_pp2) =
        fetch_resharded_from_pool_tcp(&pool_addr, &src_tp2, &dst_pp2, &keys)
            .await
            .expect("fetch resharded PP=2 from TCP pool");
    assert_eq!(
        out_pp2[&20],
        build_shard_bytes(&dst_pp2[0], keys.len()),
        "PP stage 0 must be bitwise identical"
    );
    assert_eq!(
        out_pp2[&21],
        build_shard_bytes(&dst_pp2[1], keys.len()),
        "PP stage 1 must be bitwise identical"
    );

    // Case 2: Push TP=1 (HND) to Pool -> Reshard to TP=4 (NHD) (1 -> 4 asymmetric head split).
    push_shard_to_pool_tcp(&pool_addr, &dst_tp1[0], &keys, expected_tp1)
        .await
        .expect("push TP=1 shard to TCP pool");
    let dst_tp4: Vec<ShardLayout> = (0u32..4)
        .map(|r| {
            make_gqa_mla_hybrid_shard(
                30 + r,
                0,
                r,
                4,
                0..6,
                HeadDistribution::HeadSharded {
                    total_heads: 4,
                    head_start: r,
                    head_count: 1,
                },
                PageAxisOrder::Nhd,
            )
        })
        .collect();
    let (_plan_tp4, out_tp4, _bytes_tp4) =
        fetch_resharded_from_pool_tcp(&pool_addr, &dst_tp1, &dst_tp4, &keys)
            .await
            .expect("fetch resharded TP=4 from TCP pool");
    for shard in &dst_tp4 {
        assert_eq!(
            out_tp4[&shard.shard_id],
            build_shard_bytes(shard, keys.len()),
            "TP=1 -> Pool (TCP) -> TP=4 rank {} must be bitwise identical",
            shard.tp_rank
        );
    }

    server.abort();
}

#[tokio::test]
async fn hybrid_pd_recurrent_and_windowed_boundary_snapshot_attaches_over_peer_link() {
    use fabric::gateway::dispatch_codec;
    use fabric::peer::{Delivery, Hello, PEER_MAX_FRAME_BYTES, Pages, Peer, PeerClient, Prefill};
    use futures::StreamExt;
    use ids::WorkerId;
    use state::{
        BlockScaleFormat, ElementEncoding, HeadDistribution, HybridBoundaryLayout,
        HybridBoundarySnapshot, LayerKind, LayerLayout, NumericsClass, PageAxisOrder, Planes,
        ShardLayout, StateFormat,
    };
    use tarpc::serde_transport::tcp;
    use tarpc::server::{BaseChannel, Channel};

    // 1. Executor seals a hybrid boundary snapshot (Mamba/GDN recurrent state + sliding-window ring)
    //    into `runtime::offload::prefill`'s live boundary registry keyed by the boundary page hash.
    let boundary_key = [0xA5u8; 32];
    let want_snapshot = HybridBoundarySnapshot {
        recurrent: vec![
            (2, (0u8..64).map(|b| b.wrapping_mul(3)).collect()),
            (5, (0u8..48).map(|b| b.wrapping_add(0x40)).collect()),
        ],
        windowed: vec![(1, (0u8..96).map(|b| b ^ 0x5A).collect())],
    };
    runtime::offload::prefill::record_hybrid_boundary(boundary_key, want_snapshot.clone());

    // 2. Stand up a real `fabric::peer::Peer` TCP server (matching `worker::link::peer::PeerServer`)
    //    that attaches the recorded hybrid boundary snapshot to `Pages::hybrid` on `prefill()`.
    #[derive(Clone)]
    struct HybridPeerServer {
        boundary_key: [u8; 32],
    }

    impl Peer for HybridPeerServer {
        async fn hello(self, _: tarpc::context::Context, _: Hello) -> Result<Hello, String> {
            Ok(Hello {
                worker: WorkerId(10),
                class: None,
                format: None,
                identity: None,
                kv: None,
                shard_layouts: Vec::new(),
            })
        }

        async fn prefill(self, _: tarpc::context::Context, _req: Prefill) -> Result<Pages, String> {
            let hybrid = runtime::offload::prefill::take_hybrid_boundary(&self.boundary_key);
            Ok(Pages {
                start: 0,
                count: 4,
                class: NumericsClass {
                    engine: "cpu".into(),
                    weights: "hybrid-qwen-gdn".into(),
                    kv: String::new(),
                },
                format: StateFormat {
                    layers: 6,
                    planes: Planes::KeyValue,
                    kv_heads: 4,
                    head_dim: 16,
                    page_tokens: 16,
                    dtype: "bf16".into(),
                    dtype_bits: 16,
                    head_major: false,
                    rank: 0,
                    ranks: 1,
                },
                bulk: "127.0.0.1:0".into(),
                held: None,
                hybrid,
                pool: None,
                shard_layouts: Vec::new(),
            })
        }

        async fn release(self, _: tarpc::context::Context, _lease: u64) -> Result<(), String> {
            Ok(())
        }
    }

    let mut incoming = tcp::listen("127.0.0.1:0", dispatch_codec)
        .await
        .expect("bind peer TCP listener");
    incoming.config_mut().max_frame_length(PEER_MAX_FRAME_BYTES);
    let peer_addr = incoming.local_addr();
    let srv = tokio::spawn(async move {
        let server = HybridPeerServer { boundary_key };
        while let Some(Ok(transport)) = incoming.next().await {
            let channel = BaseChannel::with_defaults(transport);
            tokio::spawn(channel.execute(server.clone().serve()).for_each(|r| async {
                tokio::spawn(r);
            }));
        }
    });

    // 3. Asker dials the live TCP Peer RPC, receives `Pages { hybrid: Some(...) }`, and lands
    //    the attached recurrent + windowed boundary snapshot into its local decode registry.
    let mut conn = tcp::connect(peer_addr, dispatch_codec);
    conn.config_mut().max_frame_length(PEER_MAX_FRAME_BYTES);
    let transport = conn.await.expect("connect peer TCP");
    let client = PeerClient::new(tarpc::client::Config::default(), transport).spawn();
    let reply = client
        .prefill(
            tarpc::context::current(),
            Prefill {
                domain: [1u8; 32],
                tokens: vec![1, 2, 3, 4],
                from_page: 0,
                home: None,
                delivery: Delivery::Fetched,
                pool: None,
            },
        )
        .await
        .expect("peer rpc transport")
        .expect("peer prefill ok");

    let landed_hybrid = reply
        .hybrid
        .expect("Peer::prefill must attach HybridBoundarySnapshot over TCP");
    assert_eq!(landed_hybrid, want_snapshot);
    assert_eq!(landed_hybrid.total_bytes(), 64 + 48 + 96);

    // Asker records the landed snapshot and the resuming decode working set restores it verbatim.
    let asker_boundary_key = [0x5Au8; 32];
    runtime::offload::prefill::record_hybrid_boundary(asker_boundary_key, landed_hybrid);
    let restored = runtime::offload::prefill::take_hybrid_boundary(&asker_boundary_key)
        .expect("resuming decode working set must retrieve attached hybrid boundary");
    assert_eq!(restored, want_snapshot);
    assert!(
        runtime::offload::prefill::lookup_hybrid_boundary(&asker_boundary_key).is_none(),
        "take_hybrid_boundary consumes the snapshot cleanly"
    );

    // 4. Verify `state::reshard::plan` pairs the hybrid layout's Recurrent + WindowedKv + FullKv layers.
    let make_hybrid = |shard_id: u32| ShardLayout {
        shard_id,
        pp_stage: 0,
        tp_rank: 0,
        tp_size: 1,
        page_tokens: 16,
        layers: vec![
            LayerLayout {
                layer: 0,
                kind: LayerKind::FullKv,
                planes: 2,
                heads: HeadDistribution::HeadSharded {
                    total_heads: 4,
                    head_start: 0,
                    head_count: 4,
                },
                head_dim: 16,
                axis_order: PageAxisOrder::Nhd,
                encoding: ElementEncoding::BlockScaled(BlockScaleFormat::Fp8 { width: 128 }),
            },
            LayerLayout {
                layer: 1,
                kind: LayerKind::WindowedKv { window: 128 },
                planes: 2,
                heads: HeadDistribution::HeadSharded {
                    total_heads: 4,
                    head_start: 0,
                    head_count: 4,
                },
                head_dim: 16,
                axis_order: PageAxisOrder::Nhd,
                encoding: ElementEncoding::Dense { dtype_bits: 16 },
            },
            LayerLayout {
                layer: 2,
                kind: LayerKind::Recurrent { state_bytes: 64 },
                planes: 0,
                heads: HeadDistribution::Replicated,
                head_dim: 0,
                axis_order: PageAxisOrder::Nhd,
                encoding: ElementEncoding::Dense { dtype_bits: 16 },
            },
        ],
        hybrid_boundary: Some(HybridBoundaryLayout {
            recurrent_state_bytes: 112,
            recurrent_layers: vec![2, 5],
            windowed_layers: vec![(1, 128)],
        }),
    };
    let plan = state::reshard::plan(&[make_hybrid(0)], &[make_hybrid(1)]).expect("hybrid plan");
    assert_eq!(plan.hybrid_ops.len(), 1);
    assert_eq!(plan.hybrid_ops[0].layer, 2);
    assert_eq!(plan.hybrid_ops[0].state_bytes, 64);

    srv.abort();
}
