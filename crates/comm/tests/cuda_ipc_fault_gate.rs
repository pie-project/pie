//! Hardware regression gate for `CudaIpc` mid-collective peer death (Windows W5 / AMD R4).
//!
//! Covers two race windows over TCP (and on Unix, UDS):
//! 1. Rank 1 writes `OFF_READY=1` into rank 0's IPC slab and hard-exits (`exit(99)`)
//!    before writing `OFF_DONE=1`, leaving rank 0 blocked inside `pie_ipc_wait_flag`.
//! 2. Rank 0 runs captured CUDA graphs (`cudaGraphLaunch`) with a SECOND distinct
//!    graph (`exec2`) already launched/queued behind the stuck first graph (`exec1`)
//!    when rank 1 is hard-killed — the exact Windows WDDM context-lock deadlock
//!    window where any CUDA driver call from `pie-ipc-watch` would block forever.
//!
//! Verifies that:
//! 1. `HostCoordinator` immediately detects rank 1's socket EOF and notifies
//!    rank 0's persistent `pie-ipc-watch` thread.
//! 2. `CudaIpcTransport` flips its host-mapped pinned abort word via a single CPU
//!    atomic store (ZERO CUDA driver calls, zero waiter timers), releasing all
//!    in-flight and queued `pie_ipc_wait_flag` kernels immediately.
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
    let mode = std::env::var("PIE_CUDA_IPC_FAULT_MODE").unwrap_or_else(|_| "after_ready".into());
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
            trunks: Vec::new(),
        }],
        auth: CommAuth::None,
        topology: comm::CommTopology::Star,
        listen_addr: None,
    };
    let gpu = GpuComm::open(
        &CommConfig {
            channels: vec![ch],
            overlay_root: None,
        },
        None,
        0,
    )
    .expect("rank 1 open GpuComm");
    let mut ptr: *mut core::ffi::c_void = core::ptr::null_mut();
    let mut stream: rt::cudaStream_t = core::ptr::null_mut();
    // SAFETY: allocating a small test device buffer and stream on device 0.
    unsafe {
        assert_eq!(rt::cudaMalloc(&raw mut ptr, 64), rt::cudaError::cudaSuccess);
        let init = [2.0f32; 16];
        assert_eq!(
            rt::cudaMemcpy(
                ptr,
                init.as_ptr().cast(),
                64,
                rt::cudaMemcpyKind::cudaMemcpyHostToDevice,
            ),
            rt::cudaError::cudaSuccess
        );
        assert_eq!(
            rt::cudaStreamCreateWithFlags(&raw mut stream, rt::cudaStreamNonBlocking),
            rt::cudaError::cudaSuccess
        );
    }
    if mode == "one_step_then_stall" {
        // Complete step 1 cleanly so rank 0 verifies healthy captured graph math,
        // then park without launching step 2 until the parent kills us while
        // rank 0's next graph launch is already queued behind the stuck graph.
        gpu.all_reduce(
            CommId::DEFAULT_TP,
            ReduceOp::Sum,
            Dtype::F32,
            ptr as usize as u64,
            16,
            stream as usize as u64,
        )
        .expect("rank 1 step 1 all_reduce");
        // SAFETY: draining step 1 before parking.
        unsafe {
            assert_eq!(
                rt::cudaStreamSynchronize(stream),
                rt::cudaError::cudaSuccess
            );
        }
        std::thread::sleep(Duration::from_secs(60));
        std::process::exit(101);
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
            trunks: Vec::new(),
        }],
        auth: CommAuth::None,
        topology: comm::CommTopology::Star,
        listen_addr: None,
    };
    let gpu = GpuComm::open(
        &CommConfig {
            channels: vec![ch],
            overlay_root: None,
        },
        None,
        0,
    )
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
    assert_eq!(
        sync_rc,
        rt::cudaError::cudaSuccess,
        "[{label}] stream sync failed"
    );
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
    let reason = gpu.abort_reason().unwrap_or_else(|| {
        panic!("[{label}] expected GpuComm::abort_reason() to be Some after peer exit")
    });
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
        let sock_dir =
            std::env::temp_dir().join(format!("pie-cuda-ipc-fault-uds-{}", std::process::id()));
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

/// Captures two distinct CUDA graphs containing `CudaIpc::all_reduce`, verifies
/// step 1 executes accurately, then launches `exec1` AND queues `exec2` (the
/// next graph launch) while rank 1 is stalled before being hard-killed.
/// Confirms the CPU-only host-mapped pinned abort store releases BOTH graphs
/// without calling any CUDA driver API from `pie-ipc-watch` (avoiding the
/// Windows WDDM `cuGraphLaunch` context-lock deadlock).
#[test]
fn cuda_ipc_peer_exit_unblocks_captured_graph_with_queued_next_graph_launch() {
    if std::env::var("PIE_CUDA_IPC_FAULT_CHILD_ADDR").is_ok() {
        return;
    }
    let coord = HostCoordinator::bind_tcp(
        SocketAddr::from((Ipv4Addr::LOCALHOST, 0)),
        HandshakePolicy::open_loopback(CommId::DEFAULT_TP, 2),
        None,
    )
    .expect("bind TCP coordinator");
    let addr = format_transport_addr(coord.addr());
    let exe = std::env::current_exe().expect("current_exe");
    let mut child = Command::new(exe)
        .args(["--exact", "cuda_ipc_fault_rank1_child", "--nocapture"])
        .env("PIE_CUDA_IPC_FAULT_CHILD_ADDR", &addr)
        .env("PIE_CUDA_IPC_FAULT_MODE", "one_step_then_stall")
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
            trunks: Vec::new(),
        }],
        auth: CommAuth::None,
        topology: comm::CommTopology::Star,
        listen_addr: None,
    };
    let gpu = GpuComm::open(
        &CommConfig {
            channels: vec![ch],
            overlay_root: None,
        },
        None,
        0,
    )
    .expect("rank 0 open GpuComm");

    let mut ptr: *mut core::ffi::c_void = core::ptr::null_mut();
    let mut stream: rt::cudaStream_t = core::ptr::null_mut();
    let mut graph1: rt::cudaGraph_t = core::ptr::null_mut();
    let mut graph2: rt::cudaGraph_t = core::ptr::null_mut();
    let mut exec1: rt::cudaGraphExec_t = core::ptr::null_mut();
    let mut exec2: rt::cudaGraphExec_t = core::ptr::null_mut();

    // SAFETY: allocating device buffer, non-blocking stream, and capturing two distinct CUDA graphs.
    unsafe {
        assert_eq!(rt::cudaMalloc(&raw mut ptr, 64), rt::cudaError::cudaSuccess);
        let init = [1.5f32; 16];
        assert_eq!(
            rt::cudaMemcpy(
                ptr,
                init.as_ptr().cast(),
                64,
                rt::cudaMemcpyKind::cudaMemcpyHostToDevice,
            ),
            rt::cudaError::cudaSuccess
        );
        assert_eq!(
            rt::cudaStreamCreateWithFlags(&raw mut stream, rt::cudaStreamNonBlocking),
            rt::cudaError::cudaSuccess
        );
        for (g, ge) in [
            (&raw mut graph1, &raw mut exec1),
            (&raw mut graph2, &raw mut exec2),
        ] {
            assert_eq!(
                rt::cudaStreamBeginCapture(
                    stream,
                    rt::cudaStreamCaptureMode::cudaStreamCaptureModeThreadLocal,
                ),
                rt::cudaError::cudaSuccess
            );
            gpu.all_reduce(
                CommId::DEFAULT_TP,
                ReduceOp::Sum,
                Dtype::F32,
                ptr as usize as u64,
                16,
                stream as usize as u64,
            )
            .expect("capture all_reduce");
            assert_eq!(
                rt::cudaStreamEndCapture(stream, g),
                rt::cudaError::cudaSuccess
            );
            assert_eq!(
                rt::cudaGraphInstantiate(ge, *g, 0),
                rt::cudaError::cudaSuccess
            );
        }

        // Step 1 (healthy): launch captured graph 1 and verify exact 1.5 + 2.0 = 3.5 sum.
        assert_eq!(
            rt::cudaGraphLaunch(exec1, stream),
            rt::cudaError::cudaSuccess
        );
        assert_eq!(
            rt::cudaStreamSynchronize(stream),
            rt::cudaError::cudaSuccess
        );
        let mut out = [0.0f32; 16];
        assert_eq!(
            rt::cudaMemcpy(
                out.as_mut_ptr().cast(),
                ptr,
                64,
                rt::cudaMemcpyKind::cudaMemcpyDeviceToHost,
            ),
            rt::cudaError::cudaSuccess
        );
        assert!(
            out.iter().all(|&v| (v - 3.5).abs() < 1e-6),
            "captured graph all_reduce mismatch: {out:?}"
        );
    }

    // Step 2 (fault window): launch graph 1 (stalls on GPU inside pie_ipc_wait_flag
    // because rank 1 is parked) AND immediately queue graph 2 on the fire thread so
    // the second `cudaGraphLaunch` + `cudaStreamSynchronize` is already pending when
    // rank 1 is hard-killed.
    let stream_addr = stream as usize;
    let exec1_addr = exec1 as usize;
    let exec2_addr = exec2 as usize;
    let (launched_tx, launched_rx) = std::sync::mpsc::channel();
    let fire_thread = std::thread::spawn(move || {
        let s = stream_addr as rt::cudaStream_t;
        let e1 = exec1_addr as rt::cudaGraphExec_t;
        let e2 = exec2_addr as rt::cudaGraphExec_t;
        // SAFETY: launching two instantiated graphs onto the live non-blocking stream.
        unsafe {
            assert_eq!(rt::cudaGraphLaunch(e1, s), rt::cudaError::cudaSuccess);
            let _ = launched_tx.send(());
            assert_eq!(rt::cudaGraphLaunch(e2, s), rt::cudaError::cudaSuccess);
            assert_eq!(rt::cudaStreamSynchronize(s), rt::cudaError::cudaSuccess);
        }
    });

    launched_rx.recv().expect("graph 1 launched");
    // Give the fire thread time to enter/queue `cudaGraphLaunch(exec2)` behind stuck `exec1`.
    std::thread::sleep(Duration::from_millis(80));
    let t_kill = Instant::now();
    let _ = child.kill();
    let _ = child.wait();

    fire_thread
        .join()
        .expect("fire thread must unblock without deadlock");
    let elapsed = t_kill.elapsed();
    assert!(
        elapsed < Duration::from_secs(5),
        "queued next graph launch took too long to unblock after peer kill: {elapsed:?}"
    );

    let deadline = Instant::now() + Duration::from_secs(2);
    while gpu.abort_reason().is_none() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    let reason = gpu
        .abort_reason()
        .expect("expected GpuComm::abort_reason() after peer kill");
    eprintln!(
        "[TCP queued-next-graph] unblocked both captured graphs in {elapsed:?}; abort_reason={reason}"
    );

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
        "expected Disconnected after abort, got {next_err:?}"
    );

    drop(gpu);
    drop(coord);
    // SAFETY: freeing captured graphs, stream, and device buffer.
    unsafe {
        let _ = rt::cudaGraphExecDestroy(exec2);
        let _ = rt::cudaGraphExecDestroy(exec1);
        let _ = rt::cudaGraphDestroy(graph2);
        let _ = rt::cudaGraphDestroy(graph1);
        let _ = rt::cudaStreamDestroy(stream);
        let _ = rt::cudaFree(ptr);
    }
}
