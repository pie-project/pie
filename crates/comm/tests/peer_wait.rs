//! `comm::abort_peer_waits` is process-wide, so its gates run here, in their
//! own test process, apart from the unit tests that connect meshes.

use std::net::{Ipv4Addr, TcpListener};
use std::time::{Duration, Instant};

use comm::{
    CommAuth, CommChannelConfig, CommConfig, CommError, CommGroupKind, CommTopology,
    CommTransportKind, HostBridge, LinkEndpoint, PeerEndpoint,
};
use poem_ir::CommId;

fn free_loopback_addr() -> String {
    let l = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    l.local_addr().unwrap().to_string()
}

/// Rank `rank`'s side of a two-rank pipeline edge whose other rank never
/// comes up.
fn edge(comm: CommId, rank: u32) -> CommConfig {
    let addrs = [free_loopback_addr(), free_loopback_addr()];
    let peer = 1 - rank;
    CommConfig {
        channels: vec![CommChannelConfig {
            id: comm,
            kind: CommGroupKind::PpEdge {
                src_stage: 0,
                dst_stage: 1,
            },
            transport: CommTransportKind::Tcp,
            world_size: 2,
            local_rank: rank,
            peers: vec![PeerEndpoint {
                rank: peer,
                node_id: format!("node-{peer}"),
                address: addrs[peer as usize].clone(),
                device_ordinal: None,
                trunks: vec![LinkEndpoint {
                    address: addrs[peer as usize].clone(),
                    local_bind: None,
                    rdma_device: None,
                    weight: 1,
                }],
            }],
            auth: CommAuth::None,
            topology: CommTopology::FullMesh,
            listen_addr: Some(addrs[rank as usize].clone()),
        }],
        overlay_root: None,
    }
}

/// One test, run in order: the process-wide abort of the second part would
/// otherwise reach the first part's bridge too.
#[test]
fn a_wait_on_a_dead_peer_ends_on_news_of_its_death() {
    a_bridge_abort_ends_its_open_waiting_on_a_peer();
    abort_peer_waits_ends_a_bridge_open_waiting_on_a_dead_peer();
}

/// A rank opening its edges while its peer is dead (never listens, never
/// dials) waits until the process hears of the death: the shard daemon calls
/// `abort_peer_waits` when its coordinator drops it or reports a peer's
/// failed open. Both ends of an edge, dialing and accepting, end with a
/// named error, and no wait hangs.
fn abort_peer_waits_ends_a_bridge_open_waiting_on_a_dead_peer() {
    let started = Instant::now();
    let results: Vec<Result<HostBridge, CommError>> = std::thread::scope(|s| {
        let hs: Vec<_> = [0, 1]
            .into_iter()
            .map(|rank| s.spawn(move || HostBridge::open(&edge(CommId(80 + rank), rank), None)))
            .collect();
        std::thread::sleep(Duration::from_secs(3));
        comm::abort_peer_waits("coordinator 10.0.0.1:9300 disconnected");
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert!(
        started.elapsed() < Duration::from_secs(15),
        "{:?}",
        started.elapsed()
    );
    for res in results {
        match res {
            Err(CommError::Disconnected(why)) => {
                assert!(
                    why.contains("coordinator 10.0.0.1:9300 disconnected"),
                    "{why}"
                );
            }
            Err(other) => panic!("expected Disconnected, got {other}"),
            Ok(_) => panic!("a bridge whose peer is dead must not open"),
        }
    }
}

/// A bridge aborted while it waits (its own rank faulted) ends the wait the
/// same way.
fn a_bridge_abort_ends_its_open_waiting_on_a_peer() {
    let bridge = HostBridge::new(&edge(CommId(90), 0), None);
    let started = Instant::now();
    let res = std::thread::scope(|s| {
        let h = s.spawn(|| bridge.connect_p2p());
        std::thread::sleep(Duration::from_secs(2));
        bridge.abort("shard fire failed");
        h.join().unwrap()
    });
    assert!(
        started.elapsed() < Duration::from_secs(15),
        "{:?}",
        started.elapsed()
    );
    match res {
        Err(CommError::Disconnected(why)) => assert!(why.contains("shard fire failed"), "{why}"),
        other => panic!("expected Disconnected, got {other:?}"),
    }
}
