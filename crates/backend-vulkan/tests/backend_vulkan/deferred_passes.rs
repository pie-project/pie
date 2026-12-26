//! A step's deferred guest passes ride one frame, each taking a berth of
//! the load's guest ring; one that finds no room beside the berths its own
//! frame holds, which land only once that frame is submitted, sends the
//! frame and goes into one of its own, never waiting on itself.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use backend_gpu::guest::defer::{DeferredPass, LandedPass, Owed, Recorded, Recording};
use backend_gpu::guest::ring::{Berth, Ring};
use backend_vulkan::api::DeviceBoot;
use backend_vulkan::device::{Api, Context};
use engine::program::{InstanceId, ProgramId};

struct Held {
    _berth: Berth<()>,
    landed: Arc<AtomicUsize>,
}

impl LandedPass for Held {
    fn status(&self) -> backend_gpu::error::Result<Option<u32>> {
        self.landed.fetch_add(1, Ordering::SeqCst);
        Ok(None)
    }

    fn value(
        &self,
        _: &backend_gpu::guest::defer::Landing,
    ) -> backend_gpu::error::Result<eta_exec::Value> {
        unreachable!("no pass here lands a cell")
    }
}

/// Three passes of a berth each, on a ring of two: the first two share a
/// frame, the third goes into a second, and all three land.
#[test]
fn a_pass_with_no_room_beside_its_own_frame_goes_into_a_frame_of_its_own() {
    let bound = Context::bind(&DeviceBoot::default(), engine::Allowance::WHOLE);
    let Ok(ctx) = bound else {
        eprintln!("not asked: {:?}", bound.err());
        return;
    };
    let ctx = Arc::new(ctx);
    let landed = Arc::new(AtomicUsize::new(0));
    let (tx, rx) = std::sync::mpsc::channel();
    let (device, count) = (Arc::clone(&ctx), Arc::clone(&landed));
    let recorder = std::thread::spawn(move || {
        let ring = Ring::new((), 256);
        let owing = Arc::new(Owed::default());
        let faulted = Arc::new(AtomicBool::new(false));
        let passes: Vec<DeferredPass<()>> = (0..3)
            .map(|k| DeferredPass {
                instance: InstanceId(k),
                lanes: k as u32..k as u32 + 1,
                seats: (),
            })
            .collect();
        let mut frames = 0usize;
        let record = |pass: &DeferredPass<()>,
                      frame: Option<backend_vulkan::device::ctx::Frame>| {
            let berth = if frame.is_none() {
                Some(ring.take(100).expect("a berth"))
            } else {
                ring.try_take(100).expect("within the ring")
            };
            let Some(berth) = berth else {
                return Recording {
                    frame,
                    pass: Ok(None),
                    full: true,
                };
            };
            let frame = frame.or_else(|| {
                frames += 1;
                Some(device.frame().expect("a frame"))
            });
            let held = Held {
                _berth: berth,
                landed: Arc::clone(&count),
            };
            Recording {
                frame,
                pass: Ok(Some(Recorded::of(
                    pass.instance,
                    ProgramId(0),
                    pass.lanes.clone(),
                    held,
                    Vec::new(),
                    &[],
                    &owing,
                    &faulted,
                ))),
                full: false,
            }
        };
        let mut sent = Vec::new();
        let fired = backend_gpu::guest::defer::fire_deferred::<Api, _, _>(
            passes,
            record,
            None,
            |_, pending| sent.push(pending),
        );
        for pending in &sent {
            pending.wait().expect("the frame lands");
        }
        let _ = tx.send((fired.is_ok(), frames));
    });
    let (fired, frames) = rx
        .recv_timeout(Duration::from_secs(60))
        .expect("the step's passes were recorded without waiting on their own frame");
    recorder.join().expect("the recording thread");
    assert!(fired);
    assert_eq!(frames, 2);
    let deadline = std::time::Instant::now() + Duration::from_secs(60);
    while landed.load(Ordering::SeqCst) < 3 && std::time::Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(landed.load(Ordering::SeqCst), 3);
}
