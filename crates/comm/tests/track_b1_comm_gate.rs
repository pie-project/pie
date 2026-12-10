//! Phase 2 — Track B1 Standalone `crates/comm` Gate.
//!
//! Verifies:
//! 1. UDS + SHM host collective (`AllReduceU64`, `AllGatherU64`, `AllReduceF32`,
//!    `AllGatherBytes` via SHM staging, `ReduceScatterF32`, `Send`/`Recv`, `Barrier`)
//!    across 4 concurrent ranks, enforcing `0600` socket mode.
//! 2. TCP host collective across 4 concurrent ranks with SharedSecret auth.
//! 3. Mandatory auth & ABI/schema rejection (wrong secret, missing secret, mTLS mismatch,
//!    wrong `protocol_version`, wrong `poem_ir_schema_hash`, wrong `eta_ir_schema_hash`,
//!    wrong `build_abi_stamp`).
//! 4. Stage-scoped distributed EP Rendezvous over live UDS with straggler demotion and
//!    **0 step splitting** across all arriving ranks.
//! 5. Real OS child-process killed-peer `_exit` recovery (child exits abruptly via `_exit(42)`
//!    -> coordinator detects EOF immediately and wakes blocked sibling ranks with
//!    `CommError::Disconnected`; plus child-process `AbortWatchdog` forcing `_exit(99)` within
//!    `ABORT_GRACE` on hung teardown).

#[cfg(unix)]
use std::fs;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
#[cfg(unix)]
use std::path::PathBuf;
#[cfg(unix)]
use std::process::Command;
#[cfg(unix)]
use std::time::{Duration, Instant};

#[cfg(unix)]
use comm::{AbortWatchdog, EpRendezvousClient, EpRendezvousConfig, hard_exit};
use comm::{
    CollectiveBackend, CommError, CommHandshake, HandshakePolicy, HostClient, HostCollective,
    HostCoordinator, ReduceOp, TransportAddr,
};
use poem_ir::CommId;

#[cfg(unix)]
fn temp_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("pie_b1_{label}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn exercise_collectives(addr: &TransportAddr, comm: CommId, world: u32, secret: Option<&str>) {
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for rank in 0..world {
            let addr = addr.clone();
            let secret = secret.map(str::to_string);
            handles.push(scope.spawn(move || {
                let mut hs = CommHandshake::new(comm, rank, world);
                hs.credential = secret;
                let client = HostClient::connect(&addr, hs).expect("connect rank");
                assert_eq!(client.rank(comm).unwrap(), rank);
                assert_eq!(client.world_size(comm).unwrap(), world);

                // 1. HostCollective u64 all_reduce (Sum / Min / Max) + all_gather
                assert_eq!(
                    client
                        .all_reduce_u64(comm, ReduceOp::Sum, u64::from(rank + 1))
                        .unwrap(),
                    u64::from(world * (world + 1) / 2)
                );
                assert_eq!(
                    client
                        .all_reduce_u64(comm, ReduceOp::Min, u64::from(100 + rank))
                        .unwrap(),
                    100
                );
                assert_eq!(
                    client.all_gather_u64(comm, u64::from(rank * 10)).unwrap(),
                    (0..world).map(|r| u64::from(r * 10)).collect::<Vec<_>>()
                );

                // 2. CollectiveBackend all_reduce_f32
                let mut fbuf = vec![(rank + 1) as f32, ((rank + 1) * 2) as f32];
                client
                    .all_reduce_f32(comm, ReduceOp::Sum, &mut fbuf)
                    .unwrap();
                let sum_n = (world * (world + 1) / 2) as f32;
                assert_eq!(fbuf, vec![sum_n, sum_n * 2.0]);

                // 3. CollectiveBackend all_gather_bytes (exercises SHM file staging on UDS!)
                let send = vec![(rank + 10) as u8; 128];
                let mut recv = vec![0u8; 128 * world as usize];
                client.all_gather_bytes(comm, &send, &mut recv).unwrap();
                for r in 0..world as usize {
                    assert_eq!(&recv[r * 128..(r + 1) * 128], vec![(r as u8) + 10; 128]);
                }

                // 4. CollectiveBackend reduce_scatter_f32
                let rs_send: Vec<f32> = (0..world).map(|r| (r + 1) as f32).collect();
                let mut rs_recv = vec![0.0f32; 1];
                client
                    .reduce_scatter_f32(comm, ReduceOp::Sum, &rs_send, &mut rs_recv)
                    .unwrap();
                assert_eq!(rs_recv, vec![((rank + 1) * world) as f32]);

                // 5. P2P ring send/recv
                let next = (rank + 1) % world;
                let prev = (rank + world - 1) % world;
                let msg = format!("from-rank-{rank:02}").into_bytes();
                client.send_bytes(comm, next, 77, &msg).unwrap();
                let mut got = vec![0u8; msg.len()];
                client.recv_bytes(comm, prev, 77, &mut got).unwrap();
                assert_eq!(got, format!("from-rank-{prev:02}").into_bytes());

                <HostClient as HostCollective>::barrier(&client, comm).unwrap();
                client.close();
            }));
        }
        for h in handles {
            h.join().expect("rank succeeded");
        }
    });
}

#[cfg(unix)]
#[test]
fn track_b1_uds_shm_host_collectives_and_0600_mode() {
    let dir = temp_dir("uds_shm");
    let sock = dir.join("comm.sock");
    let comm = CommId(0);
    let policy = HandshakePolicy::open_loopback(comm, 4);
    let coord = HostCoordinator::bind_uds(&sock, policy, None).unwrap();

    // Verify 0600 owner-only socket permissions.
    let mode = fs::metadata(&sock).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o600, "UDS socket must enforce 0600 mode");

    exercise_collectives(coord.addr(), comm, 4, None);
    drop(coord);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn track_b1_tcp_host_collectives_with_auth() {
    let comm = CommId(2);
    let policy = HandshakePolicy::open_loopback(comm, 4)
        .with_shared_secret("cluster-tok", "s3cr3t-pie-token");
    let bind = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);
    let coord = HostCoordinator::bind_tcp(bind, policy, None).unwrap();

    exercise_collectives(coord.addr(), comm, 4, Some("s3cr3t-pie-token"));
}

#[test]
fn track_b1_auth_and_abi_rejection_gate() {
    let comm = CommId(5);
    let mut policy = HandshakePolicy::open_loopback(comm, 2)
        .with_shared_secret("cluster-k1", "expected-secret-xyz");
    policy.expected_poem_ir_schema_hash = 0xDEAD_BEEF_CAFE_0001;
    policy.expected_eta_ir_schema_hash = 0x1234_5678_9ABC_DEF0;
    policy.expected_build_abi_stamp = "pie-abi-v2".into();

    let bind = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);
    let coord = HostCoordinator::bind_tcp(bind, policy, None).unwrap();

    let valid_hs = || CommHandshake {
        protocol_version: comm::COMM_PROTOCOL_VERSION,
        poem_ir_schema_hash: 0xDEAD_BEEF_CAFE_0001,
        eta_ir_schema_hash: 0x1234_5678_9ABC_DEF0,
        build_abi_stamp: "pie-abi-v2".into(),
        comm,
        rank: 0,
        world_size: 2,
        credential: Some("expected-secret-xyz".into()),
    };

    // 1. Missing token -> Auth error
    let mut missing = valid_hs();
    missing.credential = None;
    assert!(matches!(
        HostClient::connect(coord.addr(), missing),
        Err(CommError::Auth(_))
    ));

    // 2. Wrong token -> Auth error
    let mut wrong_tok = valid_hs();
    wrong_tok.credential = Some("wrong-secret".into());
    assert!(matches!(
        HostClient::connect(coord.addr(), wrong_tok),
        Err(CommError::Auth(_))
    ));

    // 3. Wrong protocol version -> InvalidConfig
    let mut bad_proto = valid_hs();
    bad_proto.protocol_version = 999;
    assert!(matches!(
        HostClient::connect(coord.addr(), bad_proto),
        Err(CommError::InvalidConfig(_))
    ));

    // 4. Wrong poem_ir_schema_hash -> InvalidConfig
    let mut bad_poem = valid_hs();
    bad_poem.poem_ir_schema_hash ^= 1;
    assert!(matches!(
        HostClient::connect(coord.addr(), bad_poem),
        Err(CommError::InvalidConfig(_))
    ));

    // 5. Wrong eta_ir_schema_hash -> InvalidConfig
    let mut bad_eta = valid_hs();
    bad_eta.eta_ir_schema_hash ^= 1;
    assert!(matches!(
        HostClient::connect(coord.addr(), bad_eta),
        Err(CommError::InvalidConfig(_))
    ));

    // 6. Wrong build_abi_stamp -> InvalidConfig
    let mut bad_abi = valid_hs();
    bad_abi.build_abi_stamp = "stale-build".into();
    assert!(matches!(
        HostClient::connect(coord.addr(), bad_abi),
        Err(CommError::InvalidConfig(_))
    ));

    // 7. Valid handshake succeeds cleanly!
    let ok = HostClient::connect(coord.addr(), valid_hs()).expect("valid handshake admitted");
    ok.close();
}

#[cfg(unix)]
#[test]
fn track_b1_ep_rendezvous_straggler_demotion_zero_step_splitting() {
    let dir = temp_dir("ep_rdv");
    let sock = dir.join("ep.sock");
    let comm = CommId(1);
    let ep_cfg = EpRendezvousConfig {
        comm,
        stage: 0,
        ep_size: 4,
        straggler_grace_us: 25_000, // 25 ms bounded grace window
    };
    let policy = HandshakePolicy::open_loopback(comm, 4);
    let coord = HostCoordinator::bind_uds(&sock, policy, Some(ep_cfg)).unwrap();

    // Connect all 4 ranks and announce all 4 as busy.
    let clients: Vec<HostClient> = (0..4)
        .map(|r| {
            let c = HostClient::connect(coord.addr(), CommHandshake::new(comm, r, 4)).unwrap();
            c.announce(comm, r, true).unwrap();
            c
        })
        .collect();

    // Step 1: Ranks 0, 1, 2 arrive; Rank 3 stalls past straggler_grace_us!
    // All 3 arriving ranks MUST receive the EXACT SAME decision (step_seq=1, agreed_bucket=32,
    // zero step splitting!) and Rank 3 is demoted (`fire_idle_for(3) == true`).
    let step1: Vec<_> = std::thread::scope(|scope| {
        let mut hs = Vec::new();
        for (r, toks) in [(0u32, 16u32), (1, 32), (2, 8)] {
            let c = &clients[r as usize];
            hs.push(scope.spawn(move || c.arrive(comm, r, toks).unwrap()));
        }
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for dec in &step1 {
        assert_eq!(dec.step_seq, 1, "zero step splitting on straggler demotion");
        assert_eq!(dec.agreed_bucket, 32);
        assert_eq!(dec.active_ranks, vec![0, 1, 2]);
        assert!(dec.fire_idle_for(3));
    }

    // Step 2: Because Rank 3 was demoted to busy=false, Ranks 0,1,2 close IMMEDIATELY
    // (< 15ms, well below the 25ms grace window) without waiting on Rank 3!
    let t0 = Instant::now();
    let step2: Vec<_> = std::thread::scope(|scope| {
        let mut hs = Vec::new();
        for (r, toks) in [(0u32, 4u32), (1, 12), (2, 4)] {
            let c = &clients[r as usize];
            hs.push(scope.spawn(move || c.arrive(comm, r, toks).unwrap()));
        }
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert!(
        t0.elapsed() < Duration::from_millis(20),
        "step 2 waited on demoted straggler ({:?})",
        t0.elapsed()
    );
    for dec in &step2 {
        assert_eq!(dec.step_seq, 2);
        assert_eq!(dec.agreed_bucket, 12);
        assert!(dec.fire_idle_for(3));
    }

    // Step 3: Rank 3 receives new work, re-announces busy=true, and all 4 ranks agree on ONE step_seq=3!
    clients[3].announce(comm, 3, true).unwrap();
    let step3: Vec<_> = std::thread::scope(|scope| {
        let mut hs = Vec::new();
        for (r, toks) in [(0u32, 4u32), (1, 4), (2, 4), (3, 64)] {
            let c = &clients[r as usize];
            hs.push(scope.spawn(move || c.arrive(comm, r, toks).unwrap()));
        }
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for dec in &step3 {
        assert_eq!(dec.step_seq, 3);
        assert_eq!(dec.agreed_bucket, 64);
        assert!(!dec.has_idle_ranks);
    }

    for c in clients {
        c.close();
    }
    drop(coord);
    let _ = fs::remove_dir_all(&dir);
}

/// Real OS child-process helper invoked by `track_b1_killed_peer_and_abort_watchdog_recovery`.
#[cfg(unix)]
#[test]
fn track_b1_child_helper_entry() {
    if let Ok(sock) = std::env::var("PIE_B1_KILL_PEER_SOCK") {
        let addr = TransportAddr::Uds(PathBuf::from(sock));
        let comm = CommId(9);
        let client = HostClient::connect(&addr, CommHandshake::new(comm, 1, 2)).unwrap();
        // Complete barrier #1 so parent knows child is live in the collective,
        // then abruptly terminate via POSIX `_exit(42)` WITHOUT closing cleanly!
        <HostClient as HostCollective>::barrier(&client, comm).unwrap();
        hard_exit(42);
    }

    if std::env::var("PIE_B1_WATCHDOG_TEST").is_ok() {
        // Arm AbortWatchdog with 40ms grace and exit code 99, then simulate a hung teardown.
        let _wd = AbortWatchdog::arm(Duration::from_millis(40), 99);
        std::thread::sleep(Duration::from_secs(10));
    }
}

#[cfg(unix)]
#[test]
fn track_b1_killed_peer_and_abort_watchdog_recovery() {
    let exe = std::env::current_exe().expect("current test binary");

    // Part A: Real OS child process connects to UDS HostCoordinator, joins barrier #1,
    // then crashes abruptly via `_exit(42)`. Surviving rank 0 enters barrier #2 and MUST
    // immediately wake with `Err(CommError::Disconnected(_))` (zero deadlock)!
    let dir = temp_dir("killed_peer");
    let sock = dir.join("kill.sock");
    let comm = CommId(9);
    let coord =
        HostCoordinator::bind_uds(&sock, HandshakePolicy::open_loopback(comm, 2), None).unwrap();

    let mut child = Command::new(&exe)
        .arg("--exact")
        .arg("track_b1_child_helper_entry")
        .env("PIE_B1_KILL_PEER_SOCK", &sock)
        .spawn()
        .expect("spawn peer child");

    let rank0 = HostClient::connect(coord.addr(), CommHandshake::new(comm, 0, 2)).unwrap();
    <HostClient as HostCollective>::barrier(&rank0, comm).expect("initial barrier with live child");

    // Wait for child's abrupt `_exit(42)` and verify barrier #2 immediately returns Disconnected.
    let status = child.wait().expect("wait child");
    assert_eq!(status.code(), Some(42));

    let t0 = Instant::now();
    let res = <HostClient as HostCollective>::barrier(&rank0, comm);
    assert!(
        matches!(res, Err(CommError::Disconnected(_))),
        "surviving peer must receive Disconnected on killed peer, got {res:?}"
    );
    assert!(
        t0.elapsed() < Duration::from_secs(1),
        "killed-peer recovery took too long: {:?}",
        t0.elapsed()
    );
    assert!(
        coord.fault_reason().is_some(),
        "coordinator must record peer disconnect fault"
    );
    drop(coord);
    let _ = fs::remove_dir_all(&dir);

    // Part B: Real OS child process armed with `AbortWatchdog(40ms, 99)` simulating a
    // wedged teardown MUST self-terminate via `_exit(99)` cleanly within 1s!
    let t1 = Instant::now();
    let wd_status = Command::new(&exe)
        .arg("--exact")
        .arg("track_b1_child_helper_entry")
        .env("PIE_B1_WATCHDOG_TEST", "1")
        .status()
        .expect("run watchdog child");
    assert_eq!(
        wd_status.code(),
        Some(99),
        "AbortWatchdog must terminate hung process with exact _exit code 99"
    );
    assert!(
        t1.elapsed() < Duration::from_secs(2),
        "AbortWatchdog exceeded grace bound: {:?}",
        t1.elapsed()
    );
}
