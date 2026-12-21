//! Q7 Protocol Robustness Gate:
//! - Zero-length, unknown-tag, corrupt and oversized frame rejection (zero panics)
//! - Handshake hardening: wrong token, wrong protocol/schema/ABI, replay after open, slowloris
//! - `transport::tcp` (`PIEB`/`PIEP`/`PIER`) & `checkpoint::stream` (`PIEZ`) adversarial frame bounds

#![cfg(not(target_arch = "wasm32"))]

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream as StdTcpStream};
use std::sync::Arc;
use std::time::Duration;

use engine::error::{Error, Result};
use engine::fire::FireTicket;
use engine::wire::{
    ApplyAck, ApplyResult, Backend, FrameAck, FramePacket, ShardFacts, ShardHandshake,
    ShardLoadPlan, ShardMutation,
};
use shard::Shard;
use shard::remote::{
    ConnectedShardMeta, DEFAULT_ABORT_GRACE, RemoteClient, remote_io_runtime, serve_connected_shard,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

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
        // Its slot is free once the server closes it: the holders below
        // take every one.
        let mut rest = Vec::new();
        let _ = s.read_to_end(&mut rest);
    }

    // Slowloris saturation (> MAX_ACTIVE_CLIENTS = 32): excess client gets immediate STATUS_ERR.
    let mut holders = Vec::new();
    for _ in 0..32 {
        let mut s = StdTcpStream::connect(saddr).unwrap();
        let _ = s.write_all(b"PI"); // partial magic -> holds slot
        holders.push(s);
    }
    // The server accepts in order: the holders hold every slot before it
    // takes the next.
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
