//! Hardware bring-up probe for `comm::tb_rdma` over a real macOS TB5 link.
//!
//!   server: tb_rdma_probe serve <bind_ip:port> <rdma_dev>
//!   client: tb_rdma_probe dial  <server_ip:port> <rdma_dev> [stream_mib]
//!
//! The client ping-pongs payloads of several sizes (byte-exact echo, RTT),
//! then streams `stream_mib` MiB one way in 4 MiB frames (bandwidth).
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::time::Instant;

use comm::tb_rdma::{DeviceBudgetRegistry, TbRdmaChannel, TbRdmaOptions, platform_driver};

fn pattern(len: usize, seed: u32) -> Vec<u8> {
    (0..len)
        .map(|i| ((i as u32).wrapping_mul(2654435761).wrapping_add(seed) >> 13) as u8)
        .collect()
}

/// `TB_SLOT_KIB` / `TB_SLOTS` override the receive-slot geometry.
fn opts_from_env() -> TbRdmaOptions {
    let mut o = TbRdmaOptions::default();
    if let Some(k) = std::env::var("TB_SLOT_KIB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        o.slot_bytes = k * 1024;
    }
    if let Some(n) = std::env::var("TB_SLOTS")
        .ok()
        .and_then(|v| v.parse::<u8>().ok())
    {
        o.num_slots = n;
    }
    o
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (mode, addr, dev) = (args[1].as_str(), args[2].as_str(), args[3].as_str());
    let stream_mib: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(1024);
    let stream = match mode {
        "serve" => TcpListener::bind(addr).unwrap().accept().unwrap().0,
        _ => TcpStream::connect(addr).unwrap(),
    };
    let driver = platform_driver();
    let budget = Arc::clone(DeviceBudgetRegistry::global());
    let t0 = Instant::now();
    let ch = TbRdmaChannel::connect_over_tcp(
        &driver,
        &budget,
        u32::from(mode != "serve"),
        dev,
        1,
        stream,
        opts_from_env(),
    )
    .expect("tb_rdma bootstrap");
    eprintln!(
        "[{mode}] bootstrap {:.1} ms; local {:?}; slot_bytes {}",
        t0.elapsed().as_secs_f64() * 1e3,
        ch.local_info(),
        ch.slot_bytes()
    );
    let sizes = [64usize, 4096, 65536, 1 << 20, 4 << 20, 16 << 20];
    if mode == "serve" {
        loop {
            let msg = match ch.recv_payload(1) {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("[serve] recv err: {e:?}");
                    break;
                }
            };
            if msg.len() == 1 && msg[0] == 0xff {
                break;
            }
            ch.send_payload(2, &msg).expect("echo");
        }
        let mut got = 0usize;
        let t = Instant::now();
        loop {
            let msg = ch.recv_payload(3).expect("stream recv");
            if msg.is_empty() {
                break;
            }
            got += msg.len();
        }
        let s = t.elapsed().as_secs_f64();
        eprintln!(
            "[serve] streamed {} MiB in {s:.3} s = {:.2} Gb/s",
            got >> 20,
            got as f64 * 8.0 / s / 1e9
        );
        ch.send_payload(4, &(got as u64).to_le_bytes()).unwrap();
        return;
    }
    for (k, &n) in sizes.iter().enumerate() {
        let iters = if n <= 65536 {
            2000
        } else if n <= 1 << 20 {
            200
        } else {
            30
        };
        let data = pattern(n, k as u32);
        let t = Instant::now();
        for it in 0..iters {
            ch.send_payload(1, &data)
                .unwrap_or_else(|e| panic!("send {n} #{it}: {e:?}"));
            let back = ch
                .recv_payload(2)
                .unwrap_or_else(|e| panic!("recv {n} #{it}: {e:?}"));
            assert!(back == data, "echo mismatch at {n} bytes");
        }
        let per = t.elapsed().as_secs_f64() / iters as f64;
        println!(
            "pingpong {n:>9} B: rtt {:8.1} us, {:6.2} Gb/s (2n per rtt), byte-exact",
            per * 1e6,
            2.0 * n as f64 * 8.0 / per / 1e9
        );
    }
    ch.send_payload(1, &[0xff]).unwrap();
    let frame = pattern(4 << 20, 7);
    let frames = stream_mib / 4;
    let t = Instant::now();
    for _ in 0..frames {
        ch.send_payload(3, &frame).expect("stream send");
    }
    ch.send_payload(3, &[]).unwrap();
    let got = u64::from_le_bytes(ch.recv_payload(4).unwrap()[..8].try_into().unwrap());
    let s = t.elapsed().as_secs_f64();
    println!(
        "stream {} MiB one way: {s:.3} s = {:.2} Gb/s (peer got {} MiB)",
        frames * 4,
        ((frames * 4) << 20) as f64 * 8.0 / s / 1e9,
        got >> 20
    );
}
