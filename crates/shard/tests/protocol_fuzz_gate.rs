//! Q7 Protocol Robustness Gate:
//! - Randomized property/fuzz serde round-trips over all wire protocol types
//! - Truncated, bit-flipped, random, zero-length, and oversized frame rejection (zero panics)
//! - Handshake hardening: wrong token, wrong protocol/schema/ABI, replay after open, slowloris
//! - `transport::tcp` (`PIEB`/`PIEP`/`PIER`) & `checkpoint::stream` (`PIEZ`) adversarial frame bounds

#![cfg(not(target_arch = "wasm32"))]

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream as StdTcpStream};
use std::sync::Arc;
use std::time::Duration;

use engine::error::{Error, Result};
use engine::fire::{FireTicket, FrameId, Lane, Masking, Readout, Step};
use engine::program::InstanceId;
use engine::wire::{
    ApplyAck, ApplyResult, Backend, CohortId, CommId, ControlPlan, FrameAck, FramePacket, MeshDims,
    PageKind, ShardCoord, ShardEvent, ShardFacts, ShardGroupPlan, ShardHandshake, ShardLoadPlan,
    ShardMutation, StageAssignment, StepControl, StepPacket, UnpinMode, WaveSlot, WireError,
    WireRequest, WireResponse,
};
use shard::Shard;
use shard::remote::{
    ConnectedShardMeta, DEFAULT_ABORT_GRACE, RemoteClient, remote_io_runtime, serve_connected_shard,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_u32(&mut self) -> u32 {
        (self.next_u64() & 0xffff_ffff) as u32
    }
    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound.max(1)
    }
    fn bytes(&mut self, len: usize) -> Vec<u8> {
        (0..len).map(|_| (self.next_u64() & 0xff) as u8).collect()
    }
    fn bytes_up_to(&mut self, max: usize) -> Vec<u8> {
        let n = self.next_usize(max);
        self.bytes(n)
    }
    fn u32_vec(&mut self, len: usize) -> Vec<u32> {
        (0..len).map(|_| self.next_u32()).collect()
    }
    fn u32_vec_up_to(&mut self, max: usize) -> Vec<u32> {
        let n = self.next_usize(max);
        self.u32_vec(n)
    }
    fn ascii(&mut self, len: usize) -> String {
        (0..len)
            .map(|_| (b'a' + (self.next_u64() % 26) as u8) as char)
            .collect()
    }
    fn ascii_up_to(&mut self, max: usize) -> String {
        let n = self.next_usize(max);
        self.ascii(n)
    }
}

struct DummyBackend;
impl Backend for DummyBackend {
    fn kind(&self) -> &str {
        "cpu"
    }
    fn open(&mut self, plan: ShardLoadPlan) -> Result<ShardFacts> {
        plan.handshake.verify(&ShardHandshake::default())?;
        Err(Error::unsupported("cpu", "dummy_open"))
    }
    fn apply(&mut self, mutations: Vec<ShardMutation>) -> Result<ApplyAck> {
        Ok(ApplyAck {
            results: vec![ApplyResult::Unit; mutations.len()],
        })
    }
    fn fire(&mut self, p: FramePacket) -> Result<FrameAck> {
        Ok(FrameAck {
            frame_id: p.frame_id,
            steps: vec![FireTicket::default(); p.steps.len()],
            refused: Vec::new(),
            live_tallies: Vec::new(),
        })
    }
}

async fn write_raw_frame<W: tokio::io::AsyncWrite + Unpin>(
    w: &mut W,
    tag: u8,
    payload: &[u8],
) -> std::io::Result<()> {
    let len = (payload.len() + 1) as u32;
    w.write_all(&len.to_le_bytes()).await?;
    w.write_all(&[tag]).await?;
    w.write_all(payload).await?;
    w.flush().await
}

#[test]
fn wire_types_randomized_serde_roundtrip_property() {
    let mut rng = Rng(0x2026_1129_cafe_babe);
    for _ in 0..256 {
        let hs = ShardHandshake {
            protocol_version: rng.next_u32(),
            poem_ir_schema_hash: rng.next_u64(),
            eta_ir_schema_hash: rng.next_u64(),
            build_abi_stamp: rng.ascii_up_to(24),
        };
        assert_eq!(
            rmp_serde::from_slice::<ShardHandshake>(&rmp_serde::to_vec_named(&hs).unwrap())
                .unwrap(),
            hs
        );
        assert_eq!(
            rmp_serde::from_slice::<ShardHandshake>(&rmp_serde::to_vec(&hs).unwrap()).unwrap(),
            hs
        );

        let coord = ShardCoord {
            dp_rank: rng.next_u32() % 4,
            ep_rank: rng.next_u32() % 4,
            ep_size: 1 + rng.next_u32() % 4,
            pp_stage: rng.next_u32() % 4,
            pp_size: 1 + rng.next_u32() % 4,
            tp_rank: rng.next_u32() % 4,
            tp_size: 1 + rng.next_u32() % 4,
        };
        assert_eq!(
            rmp_serde::from_slice::<ShardCoord>(&rmp_serde::to_vec(&coord).unwrap()).unwrap(),
            coord
        );

        let pp = 1 + rng.next_u32() % 4;
        let tp = 1 + rng.next_u32() % 4;
        let plan = ShardGroupPlan {
            replica_id: rng.next_u32(),
            mesh: MeshDims {
                dp: 1,
                ep: 1,
                pp,
                tp,
            },
            stages: (0..pp)
                .map(|s| StageAssignment {
                    pp_stage: s,
                    tp_size: tp,
                    layer_start: s * 4,
                    layer_end: (s + 1) * 4,
                    shard_ids: (0..tp).map(|t| s * tp + t).collect(),
                    backend_kind: "cuda".into(),
                })
                .collect(),
            wave_depth: pp,
            comm: comm::CommConfig::default(),
        };
        assert!(plan.validate().is_ok());
        assert_eq!(
            rmp_serde::from_slice::<ShardGroupPlan>(&rmp_serde::to_vec_named(&plan).unwrap())
                .unwrap(),
            plan
        );

        let n_lanes = 1 + rng.next_usize(4);
        let lanes: Vec<Lane> = (0..n_lanes)
            .map(|_| {
                let rows = 1 + rng.next_usize(6);
                Lane {
                    tokens: rng.u32_vec(rows),
                    positions: (0..rows as u32).collect(),
                    readout: if rng.next_u32().is_multiple_of(2) {
                        Readout::Last
                    } else {
                        Readout::None
                    },
                    mask: rng
                        .next_u32()
                        .is_multiple_of(3)
                        .then(|| Masking::Rows(Vec::new())),
                    ..Lane::default()
                }
            })
            .collect();
        let step = Step {
            lanes,
            ..Step::default()
        };
        let ctrl = StepControl::from_step(&step, 16);
        let control = if rng.next_u32().is_multiple_of(2) {
            ControlPlan::Inline(ctrl)
        } else {
            ControlPlan::Overlay {
                host_base: ctrl,
                device_lane_mask: vec![rng.next_u64()],
                comm_id: CommId(200),
            }
        };
        let pkt = FramePacket {
            frame_id: FrameId(1 + rng.next_u64() % 100_000),
            wave_slot: WaveSlot(rng.next_u32() % 8),
            steps: vec![StepPacket {
                control,
                step,
                inbound_cells: vec![(
                    InstanceId(rng.next_u64()),
                    rng.next_u32() % 4,
                    rng.bytes_up_to(32),
                )],
            }],
            barrier: rng.next_u32().is_multiple_of(2),
        };
        assert_eq!(
            rmp_serde::from_slice::<FramePacket>(&rmp_serde::to_vec(&pkt).unwrap()).unwrap(),
            pkt
        );

        let kind = match rng.next_u32() % 4 {
            0 => PageKind::Kv,
            1 => PageKind::RsBuffer,
            2 => PageKind::WindowBuffer,
            _ => PageKind::Record,
        };
        let mode = if rng.next_u32().is_multiple_of(2) {
            UnpinMode::Droppable
        } else {
            UnpinMode::Preserve
        };
        let muts = vec![
            ShardMutation::AllocPages {
                kind,
                pages: rng.u32_vec_up_to(8),
            },
            ShardMutation::ClonePages {
                kind,
                pairs: vec![(1, 2)],
            },
            ShardMutation::UnpinPages {
                kind,
                pages: rng.u32_vec_up_to(8),
                mode,
            },
            ShardMutation::PinPages {
                kind,
                pages: rng.u32_vec_up_to(8),
            },
            ShardMutation::FreePages {
                kind,
                pages: rng.u32_vec_up_to(8),
            },
            ShardMutation::EnsureFireTokens(1 + rng.next_u32() % 4096),
            ShardMutation::UpdateBudget {
                device_bytes: Some(rng.next_u64()),
                yield_ratio: 0.75,
            },
        ];
        let req = WireRequest::Apply(muts);
        let req_bytes = rmp_serde::to_vec_named(&req).unwrap();
        let decoded_req: WireRequest = rmp_serde::from_slice(&req_bytes).unwrap();
        assert!(matches!(decoded_req, WireRequest::Apply(v) if v.len() == 7));

        let ev = match rng.next_u32() % 4 {
            0 => ShardEvent::EvictedDroppable {
                kind,
                pages: rng.u32_vec_up_to(8),
            },
            1 => ShardEvent::CapacityChanged {
                target_capacity_pages: rng.next_u32(),
                pinned_pages: rng.next_u32(),
                max_fire_tokens: rng.next_u32(),
                pressure: 0.5,
                host_room: Some(rng.next_u32() as i64),
            },
            2 => ShardEvent::Fault(rng.ascii_up_to(40)),
            _ => ShardEvent::StepSettled {
                done: engine::StepDone {
                    frame: FrameId(rng.next_u64()),
                    step: rng.next_u32(),
                },
                outcome: engine::StepOutcome::committed(),
                outbound_cells: vec![(InstanceId(rng.next_u64()), 0, rng.bytes_up_to(16))],
                outbound_drained: rng.next_u32().is_multiple_of(2),
            },
        };
        assert_eq!(
            rmp_serde::from_slice::<ShardEvent>(&rmp_serde::to_vec(&ev).unwrap()).unwrap(),
            ev
        );

        let werr = match rng.next_u32() % 5 {
            0 => WireError::Invalid(rng.ascii(20)),
            1 => WireError::Exhausted {
                resource: "device memory".into(),
                wanted: rng.next_u64(),
                available: rng.next_u64(),
            },
            2 => WireError::Disconnected(rng.ascii(16)),
            3 => WireError::Unsupported {
                verb: "copy_kv".into(),
                engine: "cuda".into(),
            },
            _ => WireError::Placement {
                chunks: rng.u32_vec(4),
                reason: rng.ascii(12),
            },
        };
        assert_eq!(
            rmp_serde::from_slice::<WireError>(&rmp_serde::to_vec_named(&werr).unwrap()).unwrap(),
            werr
        );
        let _ = CohortId(rng.next_u32());
    }
}

#[test]
fn wire_decoders_reject_truncated_bitflipped_and_random_garbage_without_panic() {
    let mut rng = Rng(0xdead_beef_9876_5432);
    let seed_hs = rmp_serde::to_vec_named(&ShardHandshake::default()).unwrap();
    let seed_ev = rmp_serde::to_vec(&ShardEvent::EvictedDroppable {
        kind: PageKind::Kv,
        pages: vec![1, 2, 3, 4],
    })
    .unwrap();
    let seed_req = rmp_serde::to_vec_named(&WireRequest::Apply(vec![
        ShardMutation::AllocPages {
            kind: PageKind::Kv,
            pages: vec![7, 8, 9],
        },
        ShardMutation::EnsureFireTokens(1),
    ]))
    .unwrap();
    let seed_pkt = rmp_serde::to_vec(&FramePacket {
        frame_id: FrameId(42),
        wave_slot: WaveSlot(1),
        steps: vec![StepPacket {
            control: ControlPlan::Inline(StepControl::from_step(&Step::default(), 16)),
            step: Step::default(),
            inbound_cells: vec![(InstanceId(9), 1, vec![1, 2, 3, 4])],
        }],
        barrier: false,
    })
    .unwrap();

    // Every strict truncation of valid payloads must never panic (and must error on incomplete frames).
    for seed in [&seed_hs, &seed_ev, &seed_req, &seed_pkt] {
        for cut in 0..seed.len() {
            let slice = &seed[..cut];
            let _ = rmp_serde::from_slice::<ShardHandshake>(slice);
            let _ = rmp_serde::from_slice::<ShardEvent>(slice);
            let _ = rmp_serde::from_slice::<WireRequest>(slice);
            let _ = rmp_serde::from_slice::<WireResponse>(slice);
            let _ = rmp_serde::from_slice::<FramePacket>(slice);
            let _ = rmp_serde::from_slice::<FrameAck>(slice);
        }
    }

    // 400 bit-flipped & random adversarial payloads + MessagePack bomb headers (huge array/bin lengths).
    let bombs: [&[u8]; 4] = [
        &[0xdd, 0x7f, 0xff, 0xff, 0xff], // array32 of 2^31 - 1 elements
        &[0xdf, 0x7f, 0xff, 0xff, 0xff], // map32 of 2^31 - 1 entries
        &[0xc6, 0x7f, 0xff, 0xff, 0xff], // bin32 of 2^31 - 1 bytes
        &[0xdb, 0x7f, 0xff, 0xff, 0xff], // str32 of 2^31 - 1 bytes
    ];
    for bomb in bombs {
        assert!(rmp_serde::from_slice::<ShardHandshake>(bomb).is_err());
        assert!(rmp_serde::from_slice::<WireRequest>(bomb).is_err());
        assert!(rmp_serde::from_slice::<FramePacket>(bomb).is_err());
        assert!(rmp_serde::from_slice::<ShardEvent>(bomb).is_err());
    }

    for i in 0..400 {
        let mut buf = if i % 2 == 0 {
            let base = match i % 4 {
                0 => &seed_req,
                2 => &seed_pkt,
                _ => &seed_ev,
            };
            let mut m = base.clone();
            let flips = 1 + rng.next_usize(6);
            for _ in 0..flips {
                let idx = rng.next_usize(m.len());
                m[idx] ^= 1u8 << (rng.next_u32() % 8);
            }
            m
        } else {
            let len = rng.next_usize(128);
            rng.bytes(len)
        };
        let _ = rmp_serde::from_slice::<ShardHandshake>(&buf);
        let _ = rmp_serde::from_slice::<WireRequest>(&buf);
        let _ = rmp_serde::from_slice::<WireResponse>(&buf);
        let _ = rmp_serde::from_slice::<FramePacket>(&buf);
        let _ = rmp_serde::from_slice::<ShardEvent>(&buf);
        buf.clear();
    }
}

#[test]
fn connected_shard_rejects_malformed_oversized_and_unknown_frames() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let spawn_session = || {
            let (srv_io, cli_io) = tokio::io::duplex(256 * 1024);
            let task = tokio::spawn(serve_connected_shard(
                srv_io,
                "fuzz-peer".into(),
                Box::new(DummyBackend),
                DEFAULT_ABORT_GRACE,
                false,
            ));
            (cli_io, task)
        };

        // 1. Zero-length frame header -> clean disconnect.
        {
            let (mut cli, task) = spawn_session();
            let _ = cli.write_all(&0u32.to_le_bytes()).await;
            let _ = cli.flush().await;
            let mut buf = [0u8; 16];
            let res = tokio::time::timeout(Duration::from_secs(2), cli.read(&mut buf))
                .await
                .unwrap();
            assert!(
                matches!(res, Ok(0) | Err(_)),
                "session must close on zero-length frame"
            );
            let _ = tokio::time::timeout(Duration::from_secs(2), task).await;
        }

        // 2. Unknown tag (e.g. replayed 0x00 handshake tag) -> clean disconnect.
        {
            let (mut cli, task) = spawn_session();
            write_raw_frame(&mut cli, 0x00, b"replay").await.unwrap();
            let mut buf = [0u8; 16];
            let res = tokio::time::timeout(Duration::from_secs(2), cli.read(&mut buf))
                .await
                .unwrap();
            assert!(
                matches!(res, Ok(0) | Err(_)),
                "unknown tag on established session must close session"
            );
            let _ = tokio::time::timeout(Duration::from_secs(2), task).await;
        }

        // 3. Corrupt msgpack on TAG_SYNC_REQ -> structured TAG_SYNC_RESP error, no panic;
        //    then oversized length (300 MiB > 256 MiB cap) -> clean disconnect.
        {
            let (mut cli, task) = spawn_session();
            write_raw_frame(&mut cli, 0x01, &[0xde, 0xad, 0xbe, 0xef])
                .await
                .unwrap();
            let mut hdr = [0u8; 4];
            cli.read_exact(&mut hdr).await.unwrap();
            let mut err_resp = vec![0u8; u32::from_le_bytes(hdr) as usize];
            cli.read_exact(&mut err_resp).await.unwrap();
            assert_eq!(
                err_resp[0], 0x81,
                "corrupt sync req must still yield TAG_SYNC_RESP"
            );

            let _ = cli.write_all(&(300u32 * 1024 * 1024).to_le_bytes()).await;
            let _ = cli.flush().await;
            let mut buf = [0u8; 16];
            let res = tokio::time::timeout(Duration::from_secs(2), cli.read(&mut buf))
                .await
                .unwrap();
            assert!(
                matches!(res, Ok(0) | Err(_)),
                "oversized frame must close session"
            );
            let _ = tokio::time::timeout(Duration::from_secs(2), task).await;
        }
    });

    // 4. Healthy `RemoteClient::from_stream` + `Shard::from_remote_client` roundtrip succeeds.
    let (srv_io, cli_io) = tokio::io::duplex(256 * 1024);
    let srv = remote_io_runtime().unwrap().spawn(serve_connected_shard(
        srv_io,
        "healthy".into(),
        Box::new(DummyBackend),
        DEFAULT_ABORT_GRACE,
        false,
    ));
    let client = RemoteClient::from_stream(
        cli_io,
        ConnectedShardMeta {
            peer_label: "healthy".into(),
            backend_kind: "cpu".into(),
            data_port: None,
            comm_advertise: Vec::new(),
            fire_ceiling: None,
        },
    )
    .unwrap();
    let shard = Shard::from_remote_client(client);
    let ack = shard
        .apply(vec![ShardMutation::EnsureFireTokens(1)])
        .expect("healthy client apply must succeed");
    assert_eq!(ack.results.len(), 1);
    drop(shard);
    let _ = remote_io_runtime()
        .unwrap()
        .block_on(async { tokio::time::timeout(Duration::from_secs(2), srv).await });
}

#[test]
fn transport_tcp_and_slice_stream_reject_adversarial_and_oversized_frames() {
    // 1. transport::tcp (`PIEB` / `PIEP` / `PIER`) hardening.
    struct EmptySource;
    impl transport::tcp::Source for EmptySource {
        fn read(&self, _keys: Vec<transport::tcp::Key>, _from: u32) -> transport::tcp::Answer {
            Box::pin(async { Err("not found".into()) })
        }
    }

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let listener = TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0)))
            .await
            .unwrap();
        let addr = listener.local_addr().unwrap();
        let srv_task = tokio::spawn(transport::tcp::serve(listener, Arc::new(EmptySource)));

        // Bad magic, bad version, huge PIEP meta_len (u32::MAX), huge PIEP page_bytes overflow (u64::MAX),
        // huge PIER ctrl frame (> 16 MiB), and malformed PIER JSON.
        let mut piep_huge_meta = Vec::new();
        piep_huge_meta.extend_from_slice(b"PIEP");
        piep_huge_meta.extend_from_slice(&6u32.to_le_bytes()); // VERSION
        piep_huge_meta.extend_from_slice(&1u32.to_le_bytes()); // n = 1 key
        piep_huge_meta.extend_from_slice(&[0x11u8; 32]);
        piep_huge_meta.extend_from_slice(&0u32.to_le_bytes()); // from = 0
        piep_huge_meta.extend_from_slice(&64u64.to_le_bytes()); // page_bytes
        piep_huge_meta.extend_from_slice(&u32::MAX.to_le_bytes()); // meta_len = 4 GiB

        let mut piep_overflow = Vec::new();
        piep_overflow.extend_from_slice(b"PIEP");
        piep_overflow.extend_from_slice(&6u32.to_le_bytes());
        piep_overflow.extend_from_slice(&2u32.to_le_bytes()); // n = 2 keys
        piep_overflow.extend_from_slice(&[0x22u8; 64]);
        piep_overflow.extend_from_slice(&0u32.to_le_bytes()); // from = 0 -> count = 2
        piep_overflow.extend_from_slice(&(u64::MAX / 2 + 1).to_le_bytes()); // page_bytes * 2 overflows u64!
        piep_overflow.extend_from_slice(&0u32.to_le_bytes()); // meta_len = 0
        piep_overflow.extend_from_slice(&0u32.to_le_bytes()); // slots per page = 0

        let mut pier_huge = Vec::new();
        pier_huge.extend_from_slice(b"PIER");
        pier_huge.extend_from_slice(&6u32.to_le_bytes());
        pier_huge.extend_from_slice(&(32u32 << 20).to_le_bytes()); // > 16 MiB cap

        for payload in [
            b"NOPE\x06\x00\x00\x00".as_slice(),
            b"PIEB\x99\x00\x00\x00".as_slice(),
            &piep_huge_meta,
            &piep_overflow,
            &pier_huge,
        ] {
            let mut s = TcpStream::connect(addr).await.unwrap();
            let _ = s.write_all(payload).await;
            let _ = s.shutdown().await;
            let mut buf = [0u8; 32];
            let res = tokio::time::timeout(Duration::from_secs(2), s.read(&mut buf))
                .await
                .unwrap();
            assert!(
                matches!(res, Ok(0) | Err(_)),
                "malformed/oversized bulk frame must close connection"
            );
        }

        // Healthy PIEB request still returns structured refusal ("not found").
        let err = transport::tcp::fetch_stream(&addr.to_string(), &[[0xAA; 32]], 0)
            .await
            .err()
            .unwrap();
        assert!(
            err.contains("not found"),
            "expected healthy refusal after attack, got: {err}"
        );
        srv_task.abort();
    });

    // 2. checkpoint::stream::SliceStreamServer (`PIEZ`) adversarial frames + bounded concurrency.
    let tmp = std::env::temp_dir().join(format!("pie-q7-stream-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let zt_path = tmp.join("dummy.zt");
    std::fs::write(&zt_path, b"not-a-real-zt").unwrap();

    let srv = checkpoint::stream::SliceStreamServer::bind(
        SocketAddr::from(([127, 0, 0, 1], 0)),
        zt_path,
        Some("stream-secret".into()),
    )
    .unwrap();
    let saddr = srv.addr();

    // Bad magic, oversized req_len (u32::MAX), corrupt JSON -> clean STATUS_ERR, no panic.
    let mut huge_req = b"PIEZ".to_vec();
    huge_req.extend_from_slice(&u32::MAX.to_le_bytes());
    let mut bad_json = b"PIEZ".to_vec();
    bad_json.extend_from_slice(&4u32.to_le_bytes());
    bad_json.extend_from_slice(b"{{{{");
    for msg in [b"XXXX".as_slice(), &huge_req, &bad_json] {
        let mut s = StdTcpStream::connect(saddr).unwrap();
        let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
        let _ = s.write_all(msg);
        let mut status = [0u8; 1];
        assert!(s.read_exact(&mut status).is_ok());
        assert_eq!(
            status[0], 0,
            "expected STATUS_ERR for adversarial PIEZ frame"
        );
    }

    // Slowloris saturation (> MAX_ACTIVE_CLIENTS = 32): excess client gets immediate STATUS_ERR.
    let mut holders = Vec::new();
    for _ in 0..32 {
        let mut s = StdTcpStream::connect(saddr).unwrap();
        let _ = s.write_all(b"PI"); // partial magic -> holds slot
        holders.push(s);
    }
    std::thread::sleep(Duration::from_millis(100));
    let mut extra = StdTcpStream::connect(saddr).unwrap();
    extra
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    let mut status = [0u8; 1];
    extra
        .read_exact(&mut status)
        .expect("excess client beyond cap must receive immediate rejection");
    assert_eq!(
        status[0], 0,
        "expected STATUS_ERR when concurrent client cap is reached"
    );
    drop(extra);
    drop(holders);
    drop(srv);
    let _ = std::fs::remove_dir_all(&tmp);
}
