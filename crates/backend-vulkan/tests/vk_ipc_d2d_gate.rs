//! Live 2-process Vulkan D2D hardware gate (`VK_KHR_external_memory_fd` +
//! `VK_KHR_external_semaphore_fd` over `comm::fd_ipc::FdExchanger` UDS `SCM_RIGHTS`).
//!
//! Spawns two real OS processes on the local Vulkan GPU (RTX PRO 4500), exports
//! device-local `vk::Buffer` memory FDs and cross-process semaphore FDs, exchanges
//! them via `SCM_RIGHTS`, and verifies bitwise-exact cross-process GPU-to-GPU
//! P2P (`send_d2d`/`recv_d2d`) and `ControlPlan::Overlay` (`broadcast_overlay_d2d`).

#![cfg(all(feature = "vulkan", target_os = "linux"))]

use std::path::PathBuf;
use std::process::Command;

use backend_vulkan::api::DeviceBoot;
use backend_vulkan::comm::vk_ipc::VkIpcGroup;
use backend_vulkan::device::{Buffer, Context, Memory};
use comm::fd_ipc::FdExchanger;
use comm::{CommHandshake, HandshakePolicy};

fn run_worker(rank: u32, sock: &str) {
    let ctx = Context::bind(
        &DeviceBoot {
            device_index: 0,
            validation: false,
            ..DeviceBoot::default()
        },
        engine::Allowance::default(),
    )
    .expect("bind Vulkan context");
    assert!(
        ctx.enabled().external_memory_fd && ctx.enabled().external_semaphore_fd,
        "Vulkan ICD must expose VK_KHR_external_memory_fd + VK_KHR_external_semaphore_fd"
    );

    let mut hs = CommHandshake::new(poem_ir::CommId(91), rank, 2);
    hs.credential = Some("vk-ipc-gate-secret".into());
    let group = VkIpcGroup::open(&ctx, &PathBuf::from(sock), hs, Some(1024 * 1024))
        .expect("open VkIpcGroup");

    // 1. P2P D2D transfer: rank 0 -> rank 1 (4096 u32s = 16 KiB).
    let count = 4096usize;
    let nbytes = (count * 4) as u64;
    let mut buf = Buffer::with(
        &ctx,
        nbytes,
        Memory::Device,
        backend_gpu::books::owners::COLLECTIVE,
    )
    .expect("alloc device buffer");
    let expected_p2p: Vec<u32> = (0..count as u32)
        .map(|i| i.wrapping_mul(2654435761) ^ 0xA5A5_5A5A)
        .collect();
    if rank == 0 {
        let raw: Vec<u8> = expected_p2p.iter().flat_map(|v| v.to_le_bytes()).collect();
        buf.write(0, &raw).expect("upload rank 0 p2p payload");
        group
            .send_d2d(1, buf.vk_buffer(), 0, nbytes)
            .expect("send_d2d");
    } else {
        group
            .recv_d2d(0, buf.vk_buffer(), 0, nbytes)
            .expect("recv_d2d");
        let mut got_raw = vec![0u8; nbytes as usize];
        buf.read(0, &mut got_raw)
            .expect("readback rank 1 p2p payload");
        let got: Vec<u32> = got_raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert_eq!(
            got, expected_p2p,
            "2-process Vulkan VkIpc P2P D2D payload must match bitwise"
        );
    }

    // 2. ControlPlan::Overlay D2D broadcast: root=1 -> rank 0 (128 token IDs).
    let ov_tokens: Vec<u32> = (0..128u32)
        .map(|i| 151644u32.wrapping_sub(i * 13))
        .collect();
    let ov_bytes = (ov_tokens.len() * 4) as u64;
    let mut tok_buf = Buffer::with(
        &ctx,
        ov_bytes,
        Memory::Device,
        backend_gpu::books::owners::COLLECTIVE,
    )
    .expect("alloc overlay token buffer");
    if rank == 1 {
        let raw: Vec<u8> = ov_tokens.iter().flat_map(|v| v.to_le_bytes()).collect();
        tok_buf.write(0, &raw).expect("upload overlay root tokens");
    }
    group
        .broadcast_overlay_d2d(1, tok_buf.vk_buffer(), 0, ov_bytes)
        .expect("broadcast_overlay_d2d");
    if rank == 0 {
        let mut got_raw = vec![0u8; ov_bytes as usize];
        tok_buf
            .read(0, &mut got_raw)
            .expect("readback overlay tokens");
        let got: Vec<u32> = got_raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert_eq!(
            got, ov_tokens,
            "2-process Vulkan VkIpc Overlay broadcast must match bitwise"
        );
    }
}

#[test]
fn vulkan_two_process_vk_ipc_d2d_p2p_and_overlay_hardware_gate() {
    if let (Ok(rank_s), Ok(sock)) = (
        std::env::var("PIE_VK_IPC_TEST_RANK"),
        std::env::var("PIE_VK_IPC_TEST_SOCK"),
    ) {
        let rank: u32 = rank_s.parse().expect("rank u32");
        run_worker(rank, &sock);
        return;
    }

    let dir = std::env::temp_dir().join(format!("pie-vk-ipc-gate-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let sock = dir.join("vk-ipc.sock");
    let policy = HandshakePolicy::open_loopback(poem_ir::CommId(91), 2)
        .with_shared_secret("k", "vk-ipc-gate-secret");
    let _exchanger = FdExchanger::bind(&sock, policy).expect("bind FdExchanger");

    let exe = std::env::current_exe().expect("current_exe");
    let spawn = |rank: u32, exe: PathBuf, sock: PathBuf| {
        Command::new(&exe)
            .arg("--exact")
            .arg("vulkan_two_process_vk_ipc_d2d_p2p_and_overlay_hardware_gate")
            .arg("--nocapture")
            .env("PIE_VK_IPC_TEST_RANK", rank.to_string())
            .env("PIE_VK_IPC_TEST_SOCK", &sock)
            .output()
            .expect("spawn child")
    };
    let (exe0, sock0) = (exe.clone(), sock.clone());
    let h0 = std::thread::spawn(move || spawn(0, exe0, sock0));
    let h1 = std::thread::spawn(move || spawn(1, exe, sock));
    let o0 = h0.join().unwrap();
    let o1 = h1.join().unwrap();
    let _ = std::fs::remove_dir_all(&dir);

    assert!(
        o0.status.success(),
        "rank 0 failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&o0.stdout),
        String::from_utf8_lossy(&o0.stderr)
    );
    assert!(
        o1.status.success(),
        "rank 1 failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&o1.stdout),
        String::from_utf8_lossy(&o1.stderr)
    );
}
