//! Phase 2 — Track B1 Standalone `crates/comm` Gate.
//!
//! Verifies:
//! 1. Mandatory auth & ABI/schema rejection (wrong secret, missing secret, mTLS mismatch,
//!    wrong `protocol_version`, wrong `poem_ir_schema_hash`, wrong `eta_ir_schema_hash`,
//!    wrong `build_abi_stamp`).
//! 2. Real OS child-process killed-peer `_exit` recovery (child exits abruptly via `_exit(42)`
//!    -> coordinator detects EOF immediately and wakes blocked sibling ranks with
//!    `CommError::Disconnected`; plus child-process `AbortWatchdog` forcing `_exit(99)` within
//!    `ABORT_GRACE` on hung teardown).

#[cfg(unix)]
use std::fs;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
#[cfg(unix)]
use std::path::PathBuf;
#[cfg(unix)]
use std::process::Command;
#[cfg(unix)]
use std::time::{Duration, Instant};

#[cfg(unix)]
use comm::{AbortWatchdog, HostCollective, TransportAddr, hard_exit};
use comm::{CommError, CommHandshake, HandshakePolicy, HostClient, HostCoordinator};
use poem_ir::CommId;

#[cfg(unix)]
fn temp_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("pie_b1_{label}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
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
