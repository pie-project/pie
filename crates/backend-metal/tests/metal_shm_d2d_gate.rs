//! Live 2-process Apple Silicon Metal zero-copy D2D hardware gate
//! (`shm_open` + `mmap` + `MTLDevice::newBufferWithBytesNoCopy:`).
//!
//! Spawns two real macOS OS processes sharing the Mac Studio Metal GPU and
//! verifies bitwise-exact zero-copy GPU-to-GPU:
//! 1. P2P transfer (`send_d2d` / `recv_d2d`),
//! 2. `ControlPlan::Overlay` token broadcast (`broadcast_overlay_d2d`),
//! 3. `f32` sum AllReduce (`all_reduce_f32_d2d`).

#![cfg(target_vendor = "apple")]

use std::process::Command;

use backend_metal::comm_shm::MetalShmGroup;
use backend_metal::{Buffer, Context};

fn run_worker(rank: u32, shm_name: &str) {
    let ctx = Context::bind().expect("bind Apple Metal context");
    let mut group = MetalShmGroup::open(&ctx, shm_name, rank, 2, Some(1024 * 1024))
        .expect("open MetalShmGroup");

    // 1. Zero-copy P2P D2D transfer: rank 0 -> rank 1 (4096 u32s = 16 KiB).
    let count = 4096usize;
    let nbytes = (count * 4) as u64;
    let mut buf = Buffer::zeroed(&ctx, nbytes).expect("alloc Metal shared buffer");
    let expected_p2p: Vec<u32> = (0..count as u32)
        .map(|i| i.wrapping_mul(2654435761) ^ 0x5A5A_A5A5)
        .collect();
    if rank == 0 {
        let raw: Vec<u8> = expected_p2p.iter().flat_map(|v| v.to_le_bytes()).collect();
        buf.write(0, &raw).expect("upload rank 0 p2p payload");
        group.send_d2d(&ctx, 1, &buf, 0, nbytes).expect("send_d2d");
    } else {
        group.recv_d2d(&ctx, 0, &buf, 0, nbytes).expect("recv_d2d");
        let got: Vec<u32> = buf
            .as_slice(0, nbytes as usize)
            .expect("zero-copy slice")
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert_eq!(
            got, expected_p2p,
            "2-process Apple Metal SHM P2P D2D payload must match bitwise"
        );
    }

    // 2. Zero-copy ControlPlan::Overlay broadcast: root=1 -> rank 0 (128 token IDs).
    let ov_tokens: Vec<u32> = (0..128u32)
        .map(|i| 151644u32.wrapping_sub(i * 17))
        .collect();
    let ov_bytes = (ov_tokens.len() * 4) as u64;
    let mut tok_buf = Buffer::zeroed(&ctx, ov_bytes).expect("alloc overlay token buffer");
    if rank == 1 {
        let raw: Vec<u8> = ov_tokens.iter().flat_map(|v| v.to_le_bytes()).collect();
        tok_buf.write(0, &raw).expect("upload overlay root tokens");
    }
    group
        .broadcast_overlay_d2d(&ctx, 1, &tok_buf, 0, ov_bytes)
        .expect("broadcast_overlay_d2d");
    if rank == 0 {
        let got: Vec<u32> = tok_buf
            .as_slice(0, ov_bytes as usize)
            .expect("zero-copy overlay slice")
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert_eq!(
            got, ov_tokens,
            "2-process Apple Metal SHM Overlay broadcast must match bitwise"
        );
    }

    // 3. Zero-copy AllReduce f32 sum across both processes (1024 floats).
    let ar_count = 1024usize;
    let ar_bytes = (ar_count * 4) as u64;
    let mut ar_buf = Buffer::zeroed(&ctx, ar_bytes).expect("alloc allreduce buffer");
    let local: Vec<f32> = (0..ar_count)
        .map(|i| {
            if rank == 0 {
                (i as f32) * 1.5
            } else {
                (i as f32) * 0.25 + 1.0
            }
        })
        .collect();
    let raw: Vec<u8> = local.iter().flat_map(|v| v.to_le_bytes()).collect();
    ar_buf
        .write(0, &raw)
        .expect("upload local allreduce floats");
    group
        .all_reduce_f32_d2d(&ctx, &mut ar_buf, 0, ar_count)
        .expect("all_reduce_f32_d2d");
    let got_ar: Vec<f32> = ar_buf
        .as_slice(0, ar_bytes as usize)
        .expect("zero-copy ar slice")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    let expected_ar: Vec<f32> = (0..ar_count)
        .map(|i| (i as f32) * 1.5 + ((i as f32) * 0.25 + 1.0))
        .collect();
    assert_eq!(
        got_ar, expected_ar,
        "2-process Apple Metal SHM AllReduce f32 sum must match bitwise"
    );
}

#[test]
fn metal_two_process_shm_nocopy_d2d_p2p_overlay_allreduce_hardware_gate() {
    if let (Ok(rank_s), Ok(shm_name)) = (
        std::env::var("PIE_METAL_SHM_TEST_RANK"),
        std::env::var("PIE_METAL_SHM_TEST_NAME"),
    ) {
        let rank: u32 = rank_s.parse().expect("rank u32");
        run_worker(rank, &shm_name);
        return;
    }

    let shm_name = format!("/pie_ms_{}", std::process::id());
    let exe = std::env::current_exe().expect("current_exe");
    let spawn = |rank: u32, exe: std::path::PathBuf, name: String| {
        Command::new(&exe)
            .arg("--exact")
            .arg("metal_two_process_shm_nocopy_d2d_p2p_overlay_allreduce_hardware_gate")
            .arg("--nocapture")
            .env("PIE_METAL_SHM_TEST_RANK", rank.to_string())
            .env("PIE_METAL_SHM_TEST_NAME", &name)
            .output()
            .expect("spawn Metal SHM child")
    };
    let (exe0, name0) = (exe.clone(), shm_name.clone());
    let h0 = std::thread::spawn(move || spawn(0, exe0, name0));
    let h1 = std::thread::spawn(move || spawn(1, exe, shm_name));
    let o0 = h0.join().unwrap();
    let o1 = h1.join().unwrap();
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
