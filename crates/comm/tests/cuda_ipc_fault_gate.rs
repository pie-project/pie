//! Hardware regression gate for `CudaIpc` mid-collective peer death (Windows W5 / AMD R4).
//!
//! Forces the exact race window where rank 1 writes `OFF_READY=1` into rank 0's
//! IPC slab and then hard-exits (`std::process::exit(99)`) before writing
//! `OFF_DONE=1`, leaving rank 0's CUDA stream blocked inside
//! `cuStreamWaitValue32_v2(my_done, 1)`.
//!
//! Verifies over BOTH a TCP coordinator and (on Unix) a UDS coordinator that:
//! 1. `HostCoordinator` immediately detects rank 1's socket EOF and notifies
//!    rank 0's persistent `pie-ipc-watch` thread.
//! 2. `CudaIpcTransport` unblocks rank 0's waiting CUDA stream cleanly via its
//!    dedicated abort stream (no waiter timer abandonment).
//! 3. `GpuComm::abort_reason()` reports `Some(...)` and subsequent collectives
//!    fail immediately with structured `CommError::Disconnected`, within < 5s.

#![cfg(all(feature = "cuda", not(target_arch = "wasm32")))]
#![allow(unsafe_code)]

use std::net::{Ipv4Addr, SocketAddr};
use std::process::Command;
use std::time::{Duration, Instant};

use comm::{
    CommAuth, CommChannelConfig, CommConfig, CommError, CommGroupKind, CommTransportKind, GpuComm,
    HandshakePolicy, HostCoordinator, PeerEndpoint, ReduceOp, format_transport_addr,
};
use cudarc::runtime::sys as rt;
use poem_ir::{CommId, Dtype};

fn run_rank1_child(addr: &str) {
    let ch = CommChannelConfig {
        id: CommId::DEFAULT_TP,
        kind: CommGroupKind::Tp,
        transport: CommTransportKind::CudaIpc,
        world_size: 2,
        local_rank: 1,
        peers: vec![PeerEndpoint {
            rank: 0,
            node_id: "local".into(),
            device_ordinal: Some(0),
            address: addr.to_string(),
        }],
        auth: CommAuth::None,
    };
    let gpu = GpuComm::open(&CommConfig { channels: vec![ch] }, None, 0)
        .expect("rank 1 open GpuComm");
    let mut ptr: *mut core::ffi::c_void = core::ptr::null_mut();
    let mut stream: rt::cudaStream_t = core::ptr::null_mut();
    // SAFETY: allocating a small test device buffer and stream on device 0.
    unsafe {
        assert_eq!(rt::cudaMalloc(&raw mut ptr, 64), rt::cudaError::cudaSuccess);
        assert_eq!(
            rt::cudaStreamCreateWithFlags(&raw mut stream, rt::cudaStreamNonBlocking),
            rt::cudaError::cudaSuccess
        );
    }
    // With PIE_TEST_IPC_FAULT_AFTER_READY_RANK=1 set by the parent, `all_reduce`
    // writes OFF_READY=1 to rank 0's slab, syncs, and calls `std::process::exit(99)`
    // before writing OFF_DONE=1.
    let _ = gpu.all_reduce(
        CommId::DEFAULT_TP,
        ReduceOp::Sum,
        Dtype::F32,
        ptr as usize as u64,
        16,
        stream as usize as u64,
    );
    std::process::exit(100);
}

#[test]
fn cuda_ipc_fault_rank1_child() {
    let Ok(addr) = std::env::var("PIE_CUDA_IPC_FAULT_CHILD_ADDR") else {
        return;
    };
    run_rank1_child(&addr);
}

fn verify_mid_collective_peer_death(coord: HostCoordinator, label: &str) {
    let addr = format_transport_addr(coord.addr());
    let exe = std::env::current_exe().expect("current_exe");
    let mut child = Command::new(exe)
        .args(["--exact", "cuda_ipc_fault_rank1_child", "--nocapture"])
        .env("PIE_CUDA_IPC_FAULT_CHILD_ADDR", &addr)
        .env("PIE_TEST_IPC_FAULT_AFTER_READY_RANK", "1")
        .spawn()
        .expect("spawn rank 1 child");

    let ch = CommChannelConfig {
        id: CommId::DEFAULT_TP,
        kind: CommGroupKind::Tp,
        transport: CommTransportKind::CudaIpc,
        world_size: 2,
        local_rank: 0,
        peers: vec![PeerEndpoint {
            rank: 1,
            node_id: "local".into(),
            device_ordinal: Some(0),
            address: addr.clone(),
        }],
        auth: CommAuth::None,
    };
    let gpu = GpuComm::open(&CommConfig { channels: vec![ch] }, None, 0)
        .expect("rank 0 open GpuComm");

    let mut ptr: *mut core::ffi::c_void = core::ptr::null_mut();
    let mut stream: rt::cudaStream_t = core::ptr::null_mut();
    // SAFETY: allocating a small test device buffer and non-blocking stream on device 0.
    unsafe {
        assert_eq!(rt::cudaMalloc(&raw mut ptr, 64), rt::cudaError::cudaSuccess);
        assert_eq!(
            rt::cudaStreamCreateWithFlags(&raw mut stream, rt::cudaStreamNonBlocking),
            rt::cudaError::cudaSuccess
        );
    }

    let t0 = Instant::now();
    // Enqueue all_reduce: rank 0 advances past OFF_READY (written by rank 1) and
    // blocks in `cuStreamWaitValue32_v2(OFF_DONE, 1)` when rank 1 exits(99).
    let _ = gpu.all_reduce(
        CommId::DEFAULT_TP,
        ReduceOp::Sum,
        Dtype::F32,
        ptr as usize as u64,
        16,
        stream as usize as u64,
    );
    // SAFETY: synchronizing the stream; without the coordinator fault watcher +
    // abort pump, this call hangs forever inside `cuStreamWaitValue32_v2`.
    let sync_rc = unsafe { rt::cudaStreamSynchronize(stream) };
    let elapsed = t0.elapsed();
    assert_eq!(sync_rc, rt::cudaError::cudaSuccess, "[{label}] stream sync failed");
    assert!(
        elapsed < Duration::from_secs(5),
        "[{label}] stream unblock took too long: {elapsed:?}"
    );

    let status = child.wait().expect("wait rank 1 child");
    assert_eq!(
        status.code(),
        Some(99),
        "[{label}] rank 1 did not hit fault-after-ready hook: {status:?}"
    );

    // Wait briefly if abort_reason hasn't flipped yet (in practice already flipped before sync returned).
    let deadline = Instant::now() + Duration::from_secs(2);
    while gpu.abort_reason().is_none() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    let reason = gpu
        .abort_reason()
        .unwrap_or_else(|| panic!("[{label}] expected GpuComm::abort_reason() to be Some after peer exit"));
    eprintln!("[{label}] mid-collective peer exit unblocked in {elapsed:?}; abort_reason={reason}");

    // Any subsequent collective must fail immediately with structured CommError::Disconnected.
    let next_err = gpu.all_reduce(
        CommId::DEFAULT_TP,
        ReduceOp::Sum,
        Dtype::F32,
        ptr as usize as u64,
        16,
        stream as usize as u64,
    );
    assert!(
        matches!(next_err, Err(CommError::Disconnected(_))),
        "[{label}] expected Disconnected after abort, got {next_err:?}"
    );

    // Clean teardown: drop GpuComm (joins pie-ipc-watch before cudaFree) and free test buffer.
    drop(gpu);
    drop(coord);
    // SAFETY: freeing test-owned stream and buffer.
    unsafe {
        let _ = rt::cudaStreamDestroy(stream);
        let _ = rt::cudaFree(ptr);
    }
}

#[test]
fn cuda_ipc_mid_collective_peer_exit_unblocks_over_tcp_and_uds() {
    if std::env::var("PIE_CUDA_IPC_FAULT_CHILD_ADDR").is_ok() {
        return;
    }
    let tcp_coord = HostCoordinator::bind_tcp(
        SocketAddr::from((Ipv4Addr::LOCALHOST, 0)),
        HandshakePolicy::open_loopback(CommId::DEFAULT_TP, 2),
        None,
    )
    .expect("bind TCP coordinator");
    verify_mid_collective_peer_death(tcp_coord, "TCP");

    #[cfg(unix)]
    {
        let sock_dir = std::env::temp_dir().join(format!(
            "pie-cuda-ipc-fault-uds-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&sock_dir);
        let uds_coord = HostCoordinator::bind_uds(
            sock_dir.join("tp.sock"),
            HandshakePolicy::open_loopback(CommId::DEFAULT_TP, 2),
            None,
        )
        .expect("bind UDS coordinator");
        verify_mid_collective_peer_death(uds_coord, "UDS");
    }
}
