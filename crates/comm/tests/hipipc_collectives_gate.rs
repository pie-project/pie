//! Two-process HipIpc collective gate on one AMD GPU.
//!
//! The parent and a re-executed child each open a `GpuComm` over
//! `CommTransportKind::HipIpc` on `hip:0`, rendezvousing through one UDS
//! `HostCoordinator`, and run every collective the transport implements on
//! rank-specific data: `all_reduce` (f32 sum/max, bf16 sum; one call larger
//! than the 16 MiB staging slab), `all_gather` (flat and row-interleaved),
//! `reduce_scatter`, `broadcast`, and `send`/`recv`. Results are checked
//! exactly. Then an `all_reduce` captured into a HIP graph replays three times
//! with fresh inputs, so the collective issues no host synchronization inside
//! the capture.
#![cfg(all(feature = "rocm", unix))]
#![allow(unsafe_code)]

use core::ffi::{c_int, c_void};
use std::process::Command;
use std::sync::OnceLock;
use std::time::Duration;

use comm::{
    CommAuth, CommChannelConfig, CommConfig, CommGroupKind, CommTransportKind, GpuComm,
    HandshakePolicy, HostCoordinator, PeerEndpoint, ReduceOp,
};
use libloading::Library;
use poem_ir::{CommId, Dtype};

const CHILD_ENV: &str = "PIE_HIPIPC_GATE_CHILD";
const ADDR_ENV: &str = "PIE_HIPIPC_GATE_ADDR";
const COMM: CommId = CommId::DEFAULT_TP;
const WORLD: u32 = 2;
/// Past `STAGE_BYTES` (16 MiB) of f32, so `all_reduce` takes several chunks.
const LARGE: usize = 5 * 1024 * 1024;

type Ptr = *mut c_void;

struct Hip {
    _lib: Library,
    set_device: unsafe extern "C" fn(c_int) -> c_int,
    malloc: unsafe extern "C" fn(*mut Ptr, usize) -> c_int,
    free: unsafe extern "C" fn(Ptr) -> c_int,
    memcpy: unsafe extern "C" fn(Ptr, *const c_void, usize, c_int) -> c_int,
    stream_create: unsafe extern "C" fn(*mut Ptr) -> c_int,
    stream_sync: unsafe extern "C" fn(Ptr) -> c_int,
    begin_capture: unsafe extern "C" fn(Ptr, c_int) -> c_int,
    end_capture: unsafe extern "C" fn(Ptr, *mut Ptr) -> c_int,
    instantiate: unsafe extern "C" fn(*mut Ptr, Ptr, Ptr, Ptr, usize) -> c_int,
    graph_launch: unsafe extern "C" fn(Ptr, Ptr) -> c_int,
}

fn hip() -> &'static Hip {
    static HIP: OnceLock<Hip> = OnceLock::new();
    HIP.get_or_init(|| {
        // SAFETY: loads the HIP runtime; every symbol below matches the C ABI
        // in `hip_runtime_api.h`.
        unsafe {
            let lib = Library::new("libamdhip64.so").expect("load libamdhip64.so");
            macro_rules! sym {
                ($name:literal) => {
                    *lib.get($name).expect(stringify!($name))
                };
            }
            Hip {
                set_device: sym!(b"hipSetDevice\0"),
                malloc: sym!(b"hipMalloc\0"),
                free: sym!(b"hipFree\0"),
                memcpy: sym!(b"hipMemcpy\0"),
                stream_create: sym!(b"hipStreamCreate\0"),
                stream_sync: sym!(b"hipStreamSynchronize\0"),
                begin_capture: sym!(b"hipStreamBeginCapture\0"),
                end_capture: sym!(b"hipStreamEndCapture\0"),
                instantiate: sym!(b"hipGraphInstantiate\0"),
                graph_launch: sym!(b"hipGraphLaunch\0"),
                _lib: lib,
            }
        }
    })
}

fn ok(what: &str, code: c_int) {
    assert_eq!(code, 0, "{what} returned HIP error {code}");
}

/// A device buffer freed on drop.
struct Dev(Ptr, usize);

impl Dev {
    fn new(bytes: usize) -> Self {
        let mut p: Ptr = core::ptr::null_mut();
        // SAFETY: `p` is a valid out-pointer; the allocation is freed in `Drop`.
        ok("hipMalloc", unsafe { (hip().malloc)(&raw mut p, bytes) });
        Dev(p, bytes)
    }
    fn addr(&self) -> u64 {
        self.0 as u64
    }
    fn put<T: Copy>(&self, host: &[T]) {
        let bytes = core::mem::size_of_val(host);
        assert!(bytes <= self.1);
        // SAFETY: host slice and device buffer each span `bytes`; kind 1 is H2D.
        ok("hipMemcpy H2D", unsafe {
            (hip().memcpy)(self.0, host.as_ptr().cast(), bytes, 1)
        });
    }
    fn get<T: Copy + Default>(&self, n: usize) -> Vec<T> {
        let mut out = vec![T::default(); n];
        let bytes = core::mem::size_of_val(out.as_slice());
        assert!(bytes <= self.1);
        // SAFETY: host vector and device buffer each span `bytes`; kind 2 is D2H.
        ok("hipMemcpy D2H", unsafe {
            (hip().memcpy)(out.as_mut_ptr().cast(), self.0, bytes, 2)
        });
        out
    }
}

impl Drop for Dev {
    fn drop(&mut self) {
        // SAFETY: frees an allocation made by `hipMalloc` in `Dev::new`.
        unsafe { (hip().free)(self.0) };
    }
}

fn bf16(v: f32) -> u16 {
    (v.to_bits() >> 16) as u16
}

fn from_bf16(v: u16) -> f32 {
    f32::from_bits(u32::from(v) << 16)
}

fn open(rank: u32, addr: &str) -> GpuComm {
    let cfg = CommConfig {
        channels: vec![CommChannelConfig {
            id: COMM,
            kind: CommGroupKind::Tp,
            transport: CommTransportKind::HipIpc,
            world_size: WORLD,
            local_rank: rank,
            peers: vec![PeerEndpoint {
                rank: 1 - rank,
                node_id: "coord".into(),
                address: addr.to_string(),
                device_ordinal: Some(0),
                trunks: Vec::new(),
            }],
            auth: CommAuth::None,
            topology: comm::CommTopology::Star,
            listen_addr: None,
        }],
        overlay_root: None,
    };
    GpuComm::open(&cfg, None, 0).expect("open HipIpc GpuComm")
}

/// The value rank `r` contributes at element `i` (exact in f32 when summed).
fn val(r: u32, i: usize) -> f32 {
    (r as f32 + 1.0) * 1000.0 + (i % 977) as f32
}

/// Runs every collective as `rank`, checking each result exactly.
fn exercise(rank: u32, addr: &str) {
    let h = hip();
    // SAFETY: binds this thread to device 0.
    ok("hipSetDevice", unsafe { (h.set_device)(0) });
    let gc = open(rank, addr);
    assert_eq!(gc.rank(COMM).unwrap(), rank);
    assert_eq!(gc.world_size(COMM).unwrap(), WORLD);
    let mut stream: Ptr = core::ptr::null_mut();
    // SAFETY: `stream` is a valid out-pointer.
    ok("hipStreamCreate", unsafe {
        (h.stream_create)(&raw mut stream)
    });
    let s = stream as u64;
    let sync = || {
        // SAFETY: `stream` is the live stream created above.
        ok("hipStreamSynchronize", unsafe { (h.stream_sync)(stream) });
    };

    // all_reduce: f32 sum (small and multi-chunk), f32 max, bf16 sum.
    for n in [1000usize, LARGE] {
        let buf = Dev::new(n * 4);
        buf.put(&(0..n).map(|i| val(rank, i)).collect::<Vec<f32>>());
        gc.all_reduce(COMM, ReduceOp::Sum, Dtype::F32, buf.addr(), n, s)
            .expect("all_reduce f32");
        sync();
        let got: Vec<f32> = buf.get(n);
        let bad = (0..n).find(|&i| got[i] != val(0, i) + val(1, i));
        assert!(
            bad.is_none(),
            "rank {rank} all_reduce f32 sum n={n} wrong at {bad:?}"
        );
    }
    {
        let n = 4096;
        let buf = Dev::new(n * 4);
        buf.put(&(0..n).map(|i| val(rank, i)).collect::<Vec<f32>>());
        gc.all_reduce(COMM, ReduceOp::Max, Dtype::F32, buf.addr(), n, s)
            .expect("all_reduce max");
        sync();
        let got: Vec<f32> = buf.get(n);
        assert!(
            (0..n).all(|i| got[i] == val(1, i)),
            "rank {rank} all_reduce f32 max"
        );
    }
    {
        let n = 4096;
        let small = |r: u32, i: usize| (r + 1) as f32 + (i % 7) as f32;
        let buf = Dev::new(n * 2);
        buf.put(&(0..n).map(|i| bf16(small(rank, i))).collect::<Vec<u16>>());
        gc.all_reduce(COMM, ReduceOp::Sum, Dtype::Bf16, buf.addr(), n, s)
            .expect("all_reduce bf16");
        sync();
        let got: Vec<u16> = buf.get(n);
        assert!(
            (0..n).all(|i| from_bf16(got[i]) == small(0, i) + small(1, i)),
            "rank {rank} all_reduce bf16 sum"
        );
    }

    // all_gather: flat, then row-interleaved (`rows` x `width` per rank).
    {
        let n = 3000;
        let send = Dev::new(n * 4);
        let recv = Dev::new(n * 4 * WORLD as usize);
        send.put(&(0..n).map(|i| val(rank, i)).collect::<Vec<f32>>());
        gc.all_gather(COMM, Dtype::F32, send.addr(), recv.addr(), n, 1, 0, s)
            .expect("all_gather");
        sync();
        let got: Vec<f32> = recv.get(n * WORLD as usize);
        for r in 0..WORLD {
            let at = r as usize * n;
            assert!(
                (0..n).all(|i| got[at + i] == val(r, i)),
                "rank {rank} all_gather from {r}"
            );
        }
    }
    {
        let (rows, width) = (4u32, 8u32);
        let n = (rows * width) as usize;
        let send = Dev::new(n * 4);
        let recv = Dev::new(n * 4 * WORLD as usize);
        send.put(&(0..n).map(|i| val(rank, i)).collect::<Vec<f32>>());
        gc.all_gather(
            COMM,
            Dtype::F32,
            send.addr(),
            recv.addr(),
            n,
            rows,
            width,
            s,
        )
        .expect("all_gather rows");
        sync();
        let got: Vec<f32> = recv.get(n * WORLD as usize);
        let w = width as usize;
        for row in 0..rows as usize {
            for r in 0..WORLD as usize {
                for c in 0..w {
                    let want = val(r as u32, row * w + c);
                    let at = row * w * WORLD as usize + r * w + c;
                    assert_eq!(
                        got[at], want,
                        "rank {rank} all_gather rows row={row} from={r} col={c}"
                    );
                }
            }
        }
    }

    // reduce_scatter: rank r receives the sum of everyone's slice r.
    {
        let per = 2048;
        let send = Dev::new(per * WORLD as usize * 4);
        let recv = Dev::new(per * 4);
        send.put(
            &(0..per * WORLD as usize)
                .map(|i| val(rank, i))
                .collect::<Vec<f32>>(),
        );
        gc.reduce_scatter(
            COMM,
            ReduceOp::Sum,
            Dtype::F32,
            send.addr(),
            recv.addr(),
            per,
            s,
        )
        .expect("reduce_scatter");
        sync();
        let got: Vec<f32> = recv.get(per);
        let base = rank as usize * per;
        assert!(
            (0..per).all(|i| got[i] == val(0, base + i) + val(1, base + i)),
            "rank {rank} reduce_scatter"
        );
    }

    // broadcast from rank 1.
    {
        let n = 5000;
        let buf = Dev::new(n * 4);
        buf.put(&(0..n).map(|i| val(rank, i)).collect::<Vec<f32>>());
        gc.broadcast(COMM, 1, buf.addr(), n * 4, s)
            .expect("broadcast");
        sync();
        let got: Vec<f32> = buf.get(n);
        assert!((0..n).all(|i| got[i] == val(1, i)), "rank {rank} broadcast");
    }

    // send/recv: rank 0 sends, rank 1 receives.
    {
        let n = 6000;
        let buf = Dev::new(n * 4);
        if rank == 0 {
            buf.put(&(0..n).map(|i| val(0, i)).collect::<Vec<f32>>());
            gc.send(COMM, 1, 7, buf.addr(), n * 4, s).expect("send");
        } else {
            buf.put(&vec![0f32; n]);
            gc.recv(COMM, 0, 7, buf.addr(), n * 4, s).expect("recv");
        }
        sync();
        if rank == 1 {
            let got: Vec<f32> = buf.get(n);
            assert!((0..n).all(|i| got[i] == val(0, i)), "rank 1 recv");
        }
    }

    // A captured all_reduce replayed with fresh inputs.
    {
        let n = 4096;
        let buf = Dev::new(n * 4);
        buf.put(&vec![0f32; n]);
        let mut graph: Ptr = core::ptr::null_mut();
        let mut exec: Ptr = core::ptr::null_mut();
        // SAFETY: capture on the live stream (mode 2: relaxed); `graph` and
        // `exec` are valid out-pointers.
        unsafe {
            ok("hipStreamBeginCapture", (h.begin_capture)(stream, 2));
            gc.all_reduce(COMM, ReduceOp::Sum, Dtype::F32, buf.addr(), n, s)
                .expect("captured all_reduce");
            ok(
                "hipStreamEndCapture",
                (h.end_capture)(stream, &raw mut graph),
            );
            ok(
                "hipGraphInstantiate",
                (h.instantiate)(
                    &raw mut exec,
                    graph,
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                    0,
                ),
            );
        }
        for k in 0..3u32 {
            buf.put(
                &(0..n)
                    .map(|i| val(rank, i) + k as f32)
                    .collect::<Vec<f32>>(),
            );
            // SAFETY: launches the instantiated graph on the live stream.
            ok("hipGraphLaunch", unsafe { (h.graph_launch)(exec, stream) });
            sync();
            let got: Vec<f32> = buf.get(n);
            assert!(
                (0..n).all(|i| got[i] == val(0, i) + val(1, i) + 2.0 * k as f32),
                "rank {rank} graph replay {k}"
            );
        }
    }
    eprintln!("hipipc rank {rank}: all collectives exact");
}

#[test]
fn hipipc_gate_child() {
    if std::env::var_os(CHILD_ENV).is_none() {
        return;
    }
    let addr = std::env::var(ADDR_ENV).expect("coordinator address");
    exercise(1, &addr);
}

#[test]
fn hipipc_two_process_collectives_are_exact_and_capturable() {
    // SAFETY: probing for the HIP runtime library; nothing is called from it.
    // The handle is leaked on purpose: unloading the HIP runtime and loading
    // it again re-runs comgr's LLVM option registration and crashes.
    let Ok(probe) = (unsafe { Library::new("libamdhip64.so") }) else {
        eprintln!("skipping: no HIP runtime");
        return;
    };
    std::mem::forget(probe);
    let dir = std::env::temp_dir().join(format!("pie-hipipc-gate-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let coord = HostCoordinator::bind_uds(
        dir.join("tp.sock"),
        HandshakePolicy::open_loopback(COMM, WORLD),
        None,
    )
    .expect("bind coordinator");
    let addr = comm::format_transport_addr(coord.addr());

    let exe = std::env::current_exe().expect("current_exe");
    let mut child = Command::new(exe)
        .args([
            "--exact",
            "hipipc_gate_child",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(CHILD_ENV, "1")
        .env(ADDR_ENV, &addr)
        .spawn()
        .expect("spawn rank 1");
    let parent = std::thread::spawn({
        let addr = addr.clone();
        move || exercise(0, &addr)
    });
    let deadline = std::time::Instant::now() + Duration::from_secs(300);
    let status = loop {
        if let Some(status) = child.try_wait().expect("try_wait") {
            break status;
        }
        if std::time::Instant::now() > deadline {
            let _ = child.kill();
            panic!("rank 1 did not finish within 300 s");
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    // A failed rank 1 leaves rank 0 waiting on its flags: fail before joining.
    assert!(status.success(), "rank 1 failed: {status}");
    assert!(parent.join().is_ok(), "rank 0 failed");
    drop(coord);
    let _ = std::fs::remove_dir_all(&dir);
}
