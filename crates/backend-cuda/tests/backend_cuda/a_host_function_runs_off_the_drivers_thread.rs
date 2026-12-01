#![cfg(feature = "device")]

use std::sync::mpsc;

/// A host function runs to completion in stream order and may allocate and
/// free. On Windows it runs on the Rust-owned `pie-cuda-host-fn` thread, not
/// on the driver's own thread, where the global allocator faults (a 2-process
/// PP fire's settle died reading null+8 inside it).
#[test]
fn a_host_function_runs_off_the_drivers_thread() {
    if !backend_cuda::device::present() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let device = backend_cuda::device::ctx::Context::bind(0, None).expect("the device binds");
    let (tx, rx) = mpsc::channel();
    for round in 0..64u32 {
        let tx = tx.clone();
        device
            .host_fn(Box::new(move || {
                let grown: Vec<u32> = (0..round * 97 + 1).collect();
                let name = std::thread::current().name().map(str::to_string);
                tx.send((round, grown.iter().copied().sum::<u32>(), name))
                    .unwrap();
            }))
            .expect("the host function posts");
    }
    device.synchronize().expect("the stream drains");
    drop(tx);
    let got: Vec<_> = rx.iter().collect();
    assert_eq!(
        got.len(),
        64,
        "every host function ran before the stream drained"
    );
    for (i, (round, sum, name)) in got.into_iter().enumerate() {
        assert_eq!(round, i as u32, "host functions run in stream order");
        let n = round * 97 + 1;
        assert_eq!(sum, n * (n - 1) / 2);
        if cfg!(windows) {
            assert_eq!(name.as_deref(), Some("pie-cuda-host-fn"));
        }
    }
}
