//! Phase 3c Gate: Live TCP `Shard -> Pool -> Shard` asymmetric KV & hybrid-state
//! resharding using pinned-DRAM `pool::Pool`, `transport::tcp`, and `state::reshard::plan`.

#![cfg(feature = "net")]

use std::sync::Arc;

use server::reshard::{
    fetch_resharded_from_pool_tcp, push_shard_to_pool_tcp, shard_layer_offsets,
    token_head_vec_bytes,
};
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
async fn shard_to_pool_asymmetric_reshard_over_live_tcp_is_bitwise_exact() {
    let pool = pool::Pool::new(64 << 20);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let pool_addr = listener.local_addr().unwrap().to_string();
    let server = tokio::spawn(transport::tcp::serve(listener, Arc::new(pool.clone())));
    let keys: Vec<[u8; 32]> = (0u8..4).map(|i| [i + 1; 32]).collect();
    let hs = |start, count| HeadDistribution::HeadSharded {
        total_heads: 4,
        head_start: start,
        head_count: count,
    };

    // Case 1: TP=2 (NHD) -> Pool (TCP) -> TP=1 (HND) & PP=2xTP=1 (HND).
    let src_tp2 = vec![
        make_gqa_mla_hybrid_shard(0, 0, 0, 2, 0..6, hs(0, 2), PageAxisOrder::Nhd),
        make_gqa_mla_hybrid_shard(1, 0, 1, 2, 0..6, hs(2, 2), PageAxisOrder::Nhd),
    ];
    for shard in &src_tp2 {
        push_shard_to_pool_tcp(
            &pool_addr,
            shard,
            &keys,
            build_shard_bytes(shard, keys.len()),
        )
        .await
        .unwrap();
    }
    assert!(pool.bytes() > 0);

    let dst_tp1 = vec![make_gqa_mla_hybrid_shard(
        10,
        0,
        0,
        1,
        0..6,
        hs(0, 4),
        PageAxisOrder::Hnd,
    )];
    let (plan_tp1, out_tp1, _) =
        fetch_resharded_from_pool_tcp(&pool_addr, &src_tp2, &dst_tp1, &keys)
            .await
            .unwrap();
    assert!(!plan_tp1.is_one_to_one_direct() && plan_tp1.hybrid_ops.len() == 2);
    let expected_tp1 = build_shard_bytes(&dst_tp1[0], keys.len());
    assert_eq!(out_tp1[&10], expected_tp1);

    let dst_pp2 = vec![
        make_gqa_mla_hybrid_shard(20, 0, 0, 1, 0..3, hs(0, 4), PageAxisOrder::Hnd),
        make_gqa_mla_hybrid_shard(21, 1, 0, 1, 3..6, hs(0, 4), PageAxisOrder::Hnd),
    ];
    let (_, out_pp2, _) = fetch_resharded_from_pool_tcp(&pool_addr, &src_tp2, &dst_pp2, &keys)
        .await
        .unwrap();
    assert_eq!(out_pp2[&20], build_shard_bytes(&dst_pp2[0], keys.len()));
    assert_eq!(out_pp2[&21], build_shard_bytes(&dst_pp2[1], keys.len()));

    // Case 2: TP=1 (HND) -> Pool (TCP) -> TP=4 (NHD).
    push_shard_to_pool_tcp(&pool_addr, &dst_tp1[0], &keys, expected_tp1)
        .await
        .unwrap();
    let dst_tp4: Vec<_> = (0u32..4)
        .map(|r| make_gqa_mla_hybrid_shard(30 + r, 0, r, 4, 0..6, hs(r, 1), PageAxisOrder::Nhd))
        .collect();
    let (_, out_tp4, _) = fetch_resharded_from_pool_tcp(&pool_addr, &dst_tp1, &dst_tp4, &keys)
        .await
        .unwrap();
    for shard in &dst_tp4 {
        assert_eq!(
            out_tp4[&shard.shard_id],
            build_shard_bytes(shard, keys.len())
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
        BlockScaleFormat, HybridBoundaryLayout, HybridBoundarySnapshot, NumericsClass, Planes,
        StateFormat,
    };
    use tarpc::serde_transport::tcp;
    use tarpc::server::{BaseChannel, Channel};

    let boundary_key = [0xA5u8; 32];
    let want_snapshot = HybridBoundarySnapshot {
        recurrent: vec![
            (2, (0u8..64).map(|b| b.wrapping_mul(3)).collect()),
            (5, (0u8..48).map(|b| b.wrapping_add(0x40)).collect()),
        ],
        windowed: vec![(1, (0u8..96).map(|b| b ^ 0x5A).collect())],
    };
    runtime::offload::prefill::record_hybrid_boundary(boundary_key, want_snapshot.clone());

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
        async fn prefill(self, _: tarpc::context::Context, _: Prefill) -> Result<Pages, String> {
            Ok(Pages {
                start: 0,
                count: 4,
                class: NumericsClass {
                    engine: "cpu".into(),
                    weights: "hybrid-qwen-gdn".into(),
                    kv: String::new(),
                    cover_fingerprint: None,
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
                hybrid: runtime::offload::prefill::take_hybrid_boundary(&self.boundary_key),
                pool: None,
                shard_layouts: Vec::new(),
            })
        }
        async fn release(self, _: tarpc::context::Context, _: u64) -> Result<(), String> {
            Ok(())
        }
    }

    let mut incoming = tcp::listen("127.0.0.1:0", dispatch_codec).await.unwrap();
    incoming.config_mut().max_frame_length(PEER_MAX_FRAME_BYTES);
    let peer_addr = incoming.local_addr();
    let srv = tokio::spawn(async move {
        let server = HybridPeerServer { boundary_key };
        while let Some(Ok(t)) = incoming.next().await {
            tokio::spawn(
                BaseChannel::with_defaults(t)
                    .execute(server.clone().serve())
                    .for_each(|r| async {
                        tokio::spawn(r);
                    }),
            );
        }
    });

    let mut conn = tcp::connect(peer_addr, dispatch_codec);
    conn.config_mut().max_frame_length(PEER_MAX_FRAME_BYTES);
    let client = PeerClient::new(tarpc::client::Config::default(), conn.await.unwrap()).spawn();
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
        .unwrap()
        .unwrap();
    let landed = reply
        .hybrid
        .expect("Peer::prefill must attach HybridBoundarySnapshot");
    assert_eq!(landed, want_snapshot);
    assert_eq!(landed.total_bytes(), 64 + 48 + 96);

    let asker_key = [0x5Au8; 32];
    runtime::offload::prefill::record_hybrid_boundary(asker_key, landed);
    assert_eq!(
        runtime::offload::prefill::take_hybrid_boundary(&asker_key).unwrap(),
        want_snapshot
    );
    assert!(runtime::offload::prefill::lookup_hybrid_boundary(&asker_key).is_none());

    let make_hybrid = |shard_id| ShardLayout {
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
    let plan = state::reshard::plan(&[make_hybrid(0)], &[make_hybrid(1)]).unwrap();
    assert_eq!(
        (
            plan.hybrid_ops.len(),
            plan.hybrid_ops[0].layer,
            plan.hybrid_ops[0].state_bytes
        ),
        (1, 2, 64)
    );
    srv.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn shard_to_pool_asymmetric_reshard_over_rdma_with_tcp_fallback() {
    use std::sync::atomic::{AtomicU64, Ordering};
    use transport::reshard::{RdmaByteMover, fetch_resharded_from_pool, push_shard_to_pool};

    struct LoopbackRdmaMover {
        slab_base: u64,
        slab_len: u64,
        write_bytes: AtomicU64,
        read_bytes: AtomicU64,
    }

    impl RdmaByteMover for LoopbackRdmaMover {
        fn rdma_write(
            &self,
            remote_metadata: &[u8],
            local_bytes: &[u8],
            remote_addr: u64,
        ) -> Result<(), String> {
            assert_eq!(remote_metadata, b"pool-nixl-md");
            let end = remote_addr.checked_add(local_bytes.len() as u64).unwrap();
            assert!(remote_addr >= self.slab_base && end <= self.slab_base + self.slab_len);
            #[allow(unsafe_code)]
            // SAFETY: bounds checked strictly inside the live Pool RDMA slab,
            // exclusively reserved by `PIER ReservePut` before `PIER CommitPut`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    local_bytes.as_ptr(),
                    remote_addr as *mut u8,
                    local_bytes.len(),
                );
            }
            self.write_bytes
                .fetch_add(local_bytes.len() as u64, Ordering::Relaxed);
            Ok(())
        }

        fn rdma_read(
            &self,
            remote_metadata: &[u8],
            remote_addr: u64,
            local_dst: &mut [u8],
        ) -> Result<(), String> {
            assert_eq!(remote_metadata, b"pool-nixl-md");
            let end = remote_addr.checked_add(local_dst.len() as u64).unwrap();
            assert!(remote_addr >= self.slab_base && end <= self.slab_base + self.slab_len);
            #[allow(unsafe_code)]
            // SAFETY: bounds checked strictly inside the live Pool RDMA slab,
            // pinned against eviction by `PIER LocateGet` until `PIER ReleaseGet`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    remote_addr as *const u8,
                    local_dst.as_mut_ptr(),
                    local_dst.len(),
                );
            }
            self.read_bytes
                .fetch_add(local_dst.len() as u64, Ordering::Relaxed);
            Ok(())
        }
    }

    let rdma_pool = pool::Pool::new(64 << 20).with_rdma_slab(b"pool-nixl-md".to_vec());
    let info = rdma_pool.rdma_info().expect("RDMA slab attached");
    let mover = LoopbackRdmaMover {
        slab_base: info.base_addr,
        slab_len: info.len,
        write_bytes: AtomicU64::new(0),
        read_bytes: AtomicU64::new(0),
    };
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let rdma_addr = listener.local_addr().unwrap().to_string();
    let rdma_srv = tokio::spawn(transport::tcp::serve(listener, Arc::new(rdma_pool.clone())));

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
    for shard in &src_tp2 {
        let (bytes, used_rdma) = push_shard_to_pool(
            &rdma_addr,
            shard,
            &keys,
            build_shard_bytes(shard, keys.len()),
            Some(&mover),
        )
        .await
        .unwrap();
        assert!(used_rdma, "RDMA-enabled pool must use 1-sided RDMA WRITE");
        assert!(bytes > 0);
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
    let (plan, out, fetched, used_rdma) =
        fetch_resharded_from_pool(&rdma_addr, &src_tp2, &dst_tp1, &keys, Some(&mover))
            .await
            .unwrap();
    assert!(used_rdma, "RDMA-enabled pool must use 1-sided RDMA READ");
    assert!(!plan.is_one_to_one_direct() && plan.hybrid_ops.len() == 2);
    assert_eq!(out[&10], build_shard_bytes(&dst_tp1[0], keys.len()));
    assert_eq!(mover.write_bytes.load(Ordering::Relaxed), fetched);
    assert_eq!(mover.read_bytes.load(Ordering::Relaxed), fetched);
    rdma_srv.abort();

    // Non-RDMA pool: same mover transparently falls back to TCP with bitwise-exact output.
    let tcp_pool = pool::Pool::new(64 << 20);
    let tcp_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let tcp_addr = tcp_listener.local_addr().unwrap().to_string();
    let tcp_srv = tokio::spawn(transport::tcp::serve(tcp_listener, Arc::new(tcp_pool)));
    for shard in &src_tp2 {
        let (_, used_rdma) = push_shard_to_pool(
            &tcp_addr,
            shard,
            &keys,
            build_shard_bytes(shard, keys.len()),
            Some(&mover),
        )
        .await
        .unwrap();
        assert!(
            !used_rdma,
            "non-RDMA pool must transparently fall back to TCP"
        );
    }
    let (_, out_tcp, _, used_rdma) =
        fetch_resharded_from_pool(&tcp_addr, &src_tp2, &dst_tp1, &keys, Some(&mover))
            .await
            .unwrap();
    assert!(!used_rdma);
    assert_eq!(out_tcp[&10], build_shard_bytes(&dst_tp1[0], keys.len()));
    tcp_srv.abort();
}
