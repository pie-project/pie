#![allow(unsafe_code)]
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::device::Context;
use crate::error::Result;

pub struct KeepAlive {
    last: Arc<AtomicU64>,
    busy: Arc<AtomicU64>,
    held: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    epoch: std::time::Instant,
    thread: Option<std::thread::JoinHandle<()>>,
}

#[cfg_attr(not(target_vendor = "apple"), allow(dead_code))]
const LINGER_MS: u64 = 250;

#[cfg_attr(not(target_vendor = "apple"), allow(dead_code))]
const DEFAULT_ITERS: u32 = 20_000;

impl KeepAlive {
    #[must_use]
    pub fn wanted() -> bool {
        crate::diag::on().keepalive
    }

    pub fn touch(&self) {
        self.last
            .store(self.epoch.elapsed().as_millis() as u64, Ordering::Relaxed);
    }

    /// Whether the engine holds work in flight (a sequence's state pinned):
    /// held, the spin fills every idle gap, not only the linger after a
    /// fire. A device idle past about a second has the driver unwire the
    /// process's whole working set, and the next fire's submit waits in the
    /// kernel to wire it again (seconds for tens of GiB) while every peer of
    /// a split model waits on it; so while a fire is coming the device is
    /// never left idle that long. Released, the device may go idle.
    pub fn hold(&self, held: bool) {
        self.held.store(held, Ordering::Relaxed);
    }

    /// A fire the device runs from its encoding to its harvest: the spin
    /// paces itself to one a linger meanwhile, so it neither crowds the
    /// fire's work nor leaves the device idle while the fire waits on the
    /// host.
    pub fn begin(&self) {
        self.busy.fetch_add(1, Ordering::Relaxed);
    }

    pub fn end(&self) {
        let _ = self
            .busy
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1));
    }

    #[cfg(target_vendor = "apple")]
    pub fn start(device: &Context) -> Result<KeepAlive> {
        use crate::kernels_metal::encode::{Fire, Grid};
        use objc2_metal::{
            MTLCommandBuffer as _, MTLCommandEncoder as _, MTLCommandQueue as _,
            MTLComputeCommandEncoder as _, MTLDevice as _,
        };

        let epoch = std::time::Instant::now();
        let last = Arc::new(AtomicU64::new(u64::MAX / 2));
        let busy = Arc::new(AtomicU64::new(0));
        let held = Arc::new(AtomicBool::new(false));
        let stop = Arc::new(AtomicBool::new(false));
        let queue = device
            .device()
            .newCommandQueue()
            .ok_or(crate::error::Fault::Device {
                call: "newCommandQueue",
                why: "the device would not open the keep-alive queue".to_string(),
            })?;
        let pipelines = crate::device::library::Pipelines::new();
        let fire = Fire::at("runtime/keepalive.metal", "keepalive_spin")
            .apply(Grid::of([32, 1, 1], [32, 1, 1]));
        let pipeline = pipelines.at(device.device(), fire)?;
        // One of the three tiny fixed buffers outside the pool (this, the
        // warm-load bind placeholder, the shared empty buffer), left there by
        // ruling: what the keepalive kernel writes nothing anyone reads into.
        let sink = crate::device::Buffer::zeroed(device, 256)?;
        let iters: u32 = crate::diag::on().keepalive_iters.unwrap_or(DEFAULT_ITERS);
        let linger = LINGER_MS;
        let (last_t, stop_t, busy_t, held_t) = (
            Arc::clone(&last),
            Arc::clone(&stop),
            Arc::clone(&busy),
            Arc::clone(&held),
        );
        let carry = Carry {
            queue,
            pipeline,
            sink,
        };
        let thread = std::thread::Builder::new()
            .name("pie-metal-keepalive".to_string())
            .spawn(move || {
                let carry = carry;
                let mut spun_t = 0u64;
                loop {
                    if stop_t.load(Ordering::Relaxed) {
                        break;
                    }
                    let now = epoch.elapsed().as_millis() as u64;
                    let last = last_t.load(Ordering::Relaxed);
                    if !held_t.load(Ordering::Relaxed) && now.saturating_sub(last) > linger {
                        std::thread::sleep(std::time::Duration::from_millis(2));
                        continue;
                    }
                    // A fire's encoding waits on the host as well as the
                    // device (a peer's hidden state, the routing read back,
                    // the experts filled from the file), the device idle the
                    // while: the spin paces itself then rather than stands
                    // aside, one spin a linger, so a fire waiting past a
                    // second never finds the working set unwired.
                    if busy_t.load(Ordering::Relaxed) > 0
                        && now.saturating_sub(spun_t) < linger
                    {
                        std::thread::sleep(std::time::Duration::from_millis(1));
                        continue;
                    }
                    spun_t = now;
                    let spun = objc2::rc::autoreleasepool(|_| {
                        let Some(buffer) = carry.queue.commandBuffer() else {
                            return false;
                        };
                        let Some(encoder) = buffer.computeCommandEncoder() else {
                            return false;
                        };
                        encoder.setComputePipelineState(&carry.pipeline);
                        // SAFETY: the sink buffer outlives the command buffer (it is
                        // owned by this thread's `carry`), and `iters` is copied out
                        // by `setBytes:` before the call returns.
                        unsafe {
                            encoder.setBuffer_offset_atIndex(Some(&**carry.sink.slab()), 0, 0);
                            encoder.setBytes_length_atIndex(
                                std::ptr::NonNull::from(&iters).cast(),
                                size_of::<u32>(),
                                1,
                            );
                        }
                        let one = objc2_metal::MTLSize {
                            width: 1,
                            height: 1,
                            depth: 1,
                        };
                        let tg = objc2_metal::MTLSize {
                            width: 32,
                            height: 1,
                            depth: 1,
                        };
                        encoder.dispatchThreadgroups_threadsPerThreadgroup(one, tg);
                        encoder.endEncoding();
                        buffer.commit();
                        buffer.waitUntilCompleted();
                        true
                    });
                    if !spun {
                        break;
                    }
                }
            })
            .map_err(|err| crate::error::Fault::Device {
                call: "spawn",
                why: format!("the keep-alive thread would not start: {err}"),
            })?;
        Ok(KeepAlive {
            last,
            busy,
            held,
            stop,
            epoch,
            thread: Some(thread),
        })
    }

    #[cfg(not(target_vendor = "apple"))]
    pub fn start(_device: &Context) -> Result<KeepAlive> {
        Err(crate::error::Fault::Deviceless)
    }
}

#[cfg(target_vendor = "apple")]
struct Carry {
    queue: objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLCommandQueue>>,
    pipeline: crate::device::library::Pipeline,
    sink: crate::device::Buffer,
}

// SAFETY: Metal command queues, pipeline states and buffers are documented
// thread-safe; the thread is the only user of these three once started.
#[cfg(target_vendor = "apple")]
unsafe impl Send for Carry {}

impl Drop for KeepAlive {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}
