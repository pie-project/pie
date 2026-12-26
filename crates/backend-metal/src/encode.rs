#![allow(unsafe_code)]

use crate::kernels_metal::{ArgValue, Encode, Error, Fire};

use crate::device::ctx::Frame;
use crate::device::{Context, Handles, Pipelines, handles::NIL};
use crate::error::Fault;

#[cfg(target_vendor = "apple")]
use objc2_metal::{MTLComputeCommandEncoder, MTLSize};

#[cfg_attr(not(target_vendor = "apple"), allow(dead_code))]
pub struct Sink<'a> {
    device: &'a Context,
    frame: &'a Frame,
    pipelines: &'a Pipelines,
    handles: &'a Handles,
    /// The event a `signal` or `wait` fences the frame on; none unless this
    /// load hands work to the Neural Engine.
    #[cfg(target_vendor = "apple")]
    handoff: Option<&'a crate::kernels_metal::ane::Handoff>,
    /// The frame is dropped uncommitted: a hand-off's fences are left out.
    #[cfg(target_vendor = "apple")]
    dry: bool,
    /// Launches left before the borrowed frame commits its head and goes on
    /// in a fresh buffer; zero never.
    flush_in: std::cell::Cell<u32>,
    /// Whether all the launches so far read and write is mapped: the head
    /// is held until it is.
    #[cfg_attr(not(target_vendor = "apple"), allow(dead_code))]
    mapped: Option<&'a dyn Fn() -> bool>,
    /// The tensor-parallel group a live frame's exchanges split through.
    #[cfg(target_vendor = "apple")]
    tp: Option<&'a crate::tp::TpGroup>,
    /// The workgroups the direct dispatches encoded so far launch.
    #[cfg_attr(not(target_vendor = "apple"), allow(dead_code))]
    groups: std::cell::Cell<u64>,
}

impl<'a> Sink<'a> {
    #[must_use]
    pub fn new(
        device: &'a Context,
        frame: &'a Frame,
        pipelines: &'a Pipelines,
        handles: &'a Handles,
    ) -> Sink<'a> {
        Sink {
            device,
            frame,
            pipelines,
            handles,
            #[cfg(target_vendor = "apple")]
            handoff: None,
            #[cfg(target_vendor = "apple")]
            dry: false,
            flush_in: std::cell::Cell::new(0),
            mapped: None,
            #[cfg(target_vendor = "apple")]
            tp: None,
            groups: std::cell::Cell::new(0),
        }
    }

    /// The workgroups the direct dispatches encoded through this sink launch,
    /// together: what a kernel's grid fills the device with (the rates
    /// step's `workgroups_per_core`).
    #[must_use]
    pub fn groups(&self) -> u64 {
        self.groups.get()
    }

    fn refuse(fire: Fire, fault: Fault) -> Error {
        Error::Backend {
            op: fire.entrypoint,
            detail: fault.to_string(),
        }
    }
}

static KERNEL_PROFILE: std::sync::Mutex<std::collections::BTreeMap<String, (u64, u64)>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// The kernel profile switched on by `pie tune --check-estimate` for the
/// fires it dissects, beside the boot's `kernel-profile` diagnostic.
static PROFILE_FORCED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Time each dispatch on the device (its own committed command buffer)
/// while `on`, whatever the diagnostics say.
pub fn profile_kernels(on: bool) {
    PROFILE_FORCED.store(on, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(target_vendor = "apple")]
pub(crate) fn profiling() -> bool {
    crate::diag::on().kernel_profile.on()
        || PROFILE_FORCED.load(std::sync::atomic::Ordering::Relaxed)
}

#[must_use]
pub fn kernel_profile() -> Vec<(String, u64, u64)> {
    let mut rows: Vec<(String, u64, u64)> = KERNEL_PROFILE
        .lock()
        .expect("kernel profile lock poisoned")
        .iter()
        .map(|(name, &(ns, n))| (name.clone(), ns, n))
        .collect();
    rows.sort_by_key(|r| std::cmp::Reverse(r.1));
    rows
}

pub fn reset_kernel_profile() {
    KERNEL_PROFILE
        .lock()
        .expect("kernel profile lock poisoned")
        .clear();
}

#[cfg(target_vendor = "apple")]
fn profile_key(entrypoint: &str, args: &[ArgValue]) -> String {
    if !crate::diag::on().kernel_profile.shaped() {
        return entrypoint.to_string();
    }
    let scalars: Vec<String> = args
        .iter()
        .filter_map(|arg| match arg {
            ArgValue::I32(v) => Some(v.to_string()),
            ArgValue::U32(v) => Some(v.to_string()),
            _ => None,
        })
        .collect();
    format!("{entrypoint} [{}]", scalars.join(","))
}

#[cfg_attr(not(target_vendor = "apple"), allow(dead_code))]
pub(crate) fn record_kernel(name: &str, seconds: f64) {
    let ns = (seconds * 1e9).max(0.0) as u64;
    let mut table = KERNEL_PROFILE.lock().expect("kernel profile lock poisoned");
    let row = table.entry(name.to_string()).or_insert((0, 0));
    row.0 += ns;
    row.1 += 1;
}

thread_local! {
    /// The Metal source files fired on this thread since [`record_fired`]
    /// started recording; `None` while not recording.
    static FIRED: std::cell::RefCell<Option<std::collections::BTreeSet<&'static str>>> =
        const { std::cell::RefCell::new(None) };
}

/// Starts (`true`) or stops (`false`) keeping the source file of every fire
/// a [`Sink`] encodes on this thread, and returns what was kept since the
/// last start: what a measurement fired, its key's kernels
/// ([`crate::stored::by`]).
pub fn record_fired(on: bool) -> Vec<&'static str> {
    FIRED.with(|fired| {
        fired
            .replace(on.then(std::collections::BTreeSet::new))
            .unwrap_or_default()
            .into_iter()
            .collect()
    })
}

impl Encode for Sink<'_> {
    fn fire(&self, fire: Fire, args: &[ArgValue]) -> Result<(), Error> {
        FIRED.with(|fired| {
            if let Some(fired) = fired.borrow_mut().as_mut() {
                fired.insert(fire.file);
            }
        });
        #[cfg(target_vendor = "apple")]
        {
            let pipeline = self
                .pipelines
                .at(self.device.device(), fire)
                .map_err(|fault| Sink::refuse(fire, fault))?;
            if profiling() {
                // Timed in the frame's own order: the frame's work so far is
                // committed ahead of it, its later work after. A buffer of
                // its own, committed at once, would run ahead of what the
                // frame encoded before it and read its inputs unwritten.
                let (fired, seconds) = self
                    .frame
                    .timed(|| {
                        let encoder = self.frame.encoder();
                        encoder.setComputePipelineState(&pipeline);
                        Ok((|| {
                            for (at, arg) in args.iter().enumerate() {
                                self.bind(&encoder, fire, at, *arg)?;
                            }
                            self.dispatch(&encoder, &pipeline, fire)
                        })())
                    })
                    .map_err(|fault| Sink::refuse(fire, fault))?;
                fired?;
                if let Some(seconds) = seconds {
                    record_kernel(&profile_key(fire.entrypoint, args), seconds);
                }
                return Ok(());
            }
            {
                let encoder = self.frame.encoder();
                encoder.setComputePipelineState(&pipeline);
                for (at, arg) in args.iter().enumerate() {
                    self.bind(&encoder, fire, at, *arg)?;
                }
                self.dispatch(&encoder, &pipeline, fire)?;
            }
            let left = self.flush_in.get();
            // The head waits on for the memory mapped for the fire, its
            // backing landing behind the encode: committed now it would
            // hold the encode until it lands, which the launches encoded
            // meanwhile hide (the GPU could not start before it either). And
            // for what the fire maps once it is encoded: a write to memory
            // not mapped yet is lost, silently.
            let ready = || self.frame.settled() && self.mapped.is_none_or(|mapped| mapped());
            if left > 1 || (left == 1 && ready()) {
                self.flush_in.set(left - 1);
                if left == 1 {
                    self.frame
                        .flush()
                        .map_err(|fault| Sink::refuse(fire, fault))?;
                }
            }
            Ok(())
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            let _ = args;
            Err(Sink::refuse(fire, Fault::Deviceless))
        }
    }

    fn absent(&self) -> Result<ArgValue, Error> {
        Ok(ArgValue::Buffer(NIL))
    }

    fn signal(&self, stamp: u64) -> Result<(), Error> {
        self.fence(stamp, true)
    }

    fn wait(&self, stamp: u64) -> Result<(), Error> {
        self.fence(stamp, false)
    }

    #[cfg(target_vendor = "apple")]
    fn on_commit(&self, then: Box<dyn FnOnce() + Send>) -> Result<(), Error> {
        self.frame.on_commit(then);
        Ok(())
    }

    #[cfg(target_vendor = "apple")]
    fn exchange(&self, seq: u64) -> Result<(), Error> {
        let group = self.tp.ok_or(Error::Unsupported {
            op: "collective.exchange",
        })?;
        if self.dry {
            return Err(Error::Unsupported {
                op: "collective.exchange in a dry frame",
            });
        }
        self.frame
            .exchange(group, seq)
            .map_err(|fault| Error::Backend {
                op: "collective.exchange",
                detail: fault.to_string(),
            })
    }

    #[cfg(target_vendor = "apple")]
    fn watch_open(&self) -> Result<Box<dyn Fn() -> bool + Send>, Error> {
        self.frame.watch_open().map_err(|fault| Error::Backend {
            op: "collective.watch_open",
            detail: fault.to_string(),
        })
    }

    fn queue_full(&self) -> bool {
        #[cfg(target_vendor = "apple")]
        if self.dry {
            return false;
        }
        self.frame.queue_full()
    }

    #[cfg(target_vendor = "apple")]
    fn waits_each_fire(&self) -> bool {
        !self.dry && profiling()
    }

    #[cfg(target_vendor = "apple")]
    fn commit_ahead(&self) -> Result<(), Error> {
        if self.dry {
            return Err(Error::Unsupported {
                op: "collective.commit_ahead in a dry frame",
            });
        }
        self.frame.commit_ahead().map_err(|fault| Error::Backend {
            op: "collective.commit_ahead",
            detail: fault.to_string(),
        })
    }

    #[cfg(target_vendor = "apple")]
    fn host_fill_ticket(&self) -> Result<crate::device::ctx::HostRelease, Error> {
        if self.dry {
            return Err(Error::Unsupported {
                op: "collective.host_fill_ticket in a dry frame",
            });
        }
        self.device
            .host_fill_ticket()
            .map_err(|fault| Error::Backend {
                op: "collective.host_fill_ticket",
                detail: fault.to_string(),
            })
    }

    #[cfg(target_vendor = "apple")]
    fn await_host_fills(&self) -> Result<(), Error> {
        if self.dry {
            return Ok(());
        }
        self.frame
            .await_host_fills(self.device)
            .map_err(|fault| Error::Backend {
                op: "collective.await_host_fills",
                detail: fault.to_string(),
            })
    }

    fn sync_for_host(&self) -> Result<(), Error> {
        self.frame.sync_for_host().map_err(|fault| Error::Backend {
            op: "collective.sync_for_host",
            detail: fault.to_string(),
        })
    }

    fn sync_for_host_until(&self, word: std::ptr::NonNull<u32>, value: u32) -> Result<(), Error> {
        self.frame
            .sync_for_host_until(word, value)
            .map_err(|fault| Error::Backend {
                op: "collective.sync_for_host",
                detail: fault.to_string(),
            })
    }
}

impl<'a> Sink<'a> {
    /// Commits the borrowed frame's head once `launches` are encoded and
    /// `mapped` answers for them, so the device starts on them while the
    /// rest of the fire is still encoding.
    #[must_use]
    pub fn flushing_after(mut self, launches: u32, mapped: &'a dyn Fn() -> bool) -> Self {
        self.flush_in.set(launches);
        self.mapped = Some(mapped);
        self
    }

    /// Arms the hand-off `signal` and `wait` fence on.
    #[cfg(target_vendor = "apple")]
    #[must_use]
    pub fn with_handoff(mut self, handoff: Option<&'a crate::kernels_metal::ane::Handoff>) -> Self {
        self.handoff = handoff;
        self
    }

    /// The tensor-parallel group this frame's exchanges split through.
    #[cfg(target_vendor = "apple")]
    #[must_use]
    pub fn with_tp(mut self, tp: Option<&'a crate::tp::TpGroup>) -> Self {
        self.tp = tp;
        self
    }

    /// Leaves a hand-off's fences out, for a frame that is dropped
    /// uncommitted.
    #[cfg(target_vendor = "apple")]
    #[must_use]
    pub fn dry(mut self, dry: bool) -> Self {
        self.dry = dry;
        self
    }

    #[cfg_attr(not(target_vendor = "apple"), allow(unused_variables))]
    fn fence(&self, stamp: u64, signal: bool) -> Result<(), Error> {
        let op = if signal {
            "handoff.signal"
        } else {
            "handoff.wait"
        };
        #[cfg(target_vendor = "apple")]
        {
            if self.dry {
                return Ok(());
            }
            let handoff = self.handoff.ok_or(Error::Backend {
                op,
                detail: "no Neural Engine hand-off is armed for this encode".to_string(),
            })?;
            // The GPU raises `ready` and waits on `done`; each event has one
            // writer, so neither falls.
            let event = if signal {
                handoff.ready_event()
            } else {
                handoff.done_event()
            };
            let event =
                objc2::runtime::ProtocolObject::<dyn objc2_metal::MTLEvent>::from_ref(&**event);
            self.frame
                .fence(event, stamp, signal)
                .map_err(|fault| Error::Backend {
                    op,
                    detail: fault.to_string(),
                })
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            Err(Error::Backend {
                op,
                detail: Fault::Deviceless.to_string(),
            })
        }
    }
}

#[cfg(target_vendor = "apple")]
impl Sink<'_> {
    /// Launches `fire` on `encoder`: the threadgroup counts its indirect
    /// buffer holds, where it names one, else its lanes.
    #[cfg(target_vendor = "apple")]
    fn dispatch(
        &self,
        encoder: &objc2::runtime::ProtocolObject<dyn MTLComputeCommandEncoder>,
        pipeline: &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLComputePipelineState>,
        fire: Fire,
    ) -> Result<(), Error> {
        let group = crate::device::ctx::group_of(pipeline, fire)
            .map_err(|fault| Sink::refuse(fire, fault))?;
        if fire.threadgroup_bytes > 0 {
            // SAFETY: index 0 is the kernel's one `[[threadgroup(0)]]`
            // block; Metal checks the length against the device's limit
            // with the pipeline's own, which the caller sized under.
            unsafe {
                encoder.setThreadgroupMemoryLength_atIndex(fire.threadgroup_bytes as usize, 0)
            };
        }
        if let Some(indirect) = fire.indirect {
            let binding = self.handles.get(indirect.buf).ok_or_else(|| {
                Sink::refuse(
                    fire,
                    Fault::Unbound {
                        what: format!(
                            "handle {}, the fire's grid, which this fire minted no row for",
                            indirect.buf
                        ),
                    },
                )
            })?;
            let offset = usize::try_from(binding.offset() + u64::from(indirect.offset))
                .expect("an offset inside a reservation");
            // SAFETY: the row retains its buffer, and an earlier fire of the
            // frame wrote three threadgroup counts at the offset.
            unsafe {
                encoder.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                    &binding.slab().clone(),
                    offset,
                    group,
                );
            }
            return Ok(());
        }
        let lanes = MTLSize {
            width: fire.lanes[0].max(1) as usize,
            height: fire.lanes[1].max(1) as usize,
            depth: fire.lanes[2].max(1) as usize,
        };
        let launched = [
            (lanes.width, group.width),
            (lanes.height, group.height),
            (lanes.depth, group.depth),
        ]
        .iter()
        .map(|&(n, per)| n.div_ceil(per.max(1)) as u64)
        .product::<u64>();
        self.groups.set(self.groups.get() + launched);
        encoder.dispatchThreads_threadsPerThreadgroup(lanes, group);
        Ok(())
    }

    fn bind(
        &self,
        encoder: &objc2::runtime::ProtocolObject<dyn MTLComputeCommandEncoder>,
        fire: Fire,
        at: usize,
        arg: ArgValue,
    ) -> Result<(), Error> {
        match arg {
            ArgValue::Buffer(handle) | ArgValue::BufferMut(handle) => {
                if handle == NIL {
                    // SAFETY: binds nil at an index the shader doesn't
                    // dereference on this arm (the `absent` contract).
                    unsafe { encoder.setBuffer_offset_atIndex(None, 0, at) };
                    return Ok(());
                }
                let binding = self.handles.get(handle).ok_or_else(|| {
                    Sink::refuse(
                        fire,
                        Fault::Unbound {
                            what: format!(
                                "handle {handle} at argument {at}, which this fire minted no row for"
                            ),
                        },
                    )
                })?;
                // SAFETY: the row retains its buffer; its offset was
                // bounds-checked when the row was minted.
                unsafe {
                    encoder.setBuffer_offset_atIndex(
                        Some(&*binding.slab().clone()),
                        usize::try_from(binding.offset()).expect("an offset inside a reservation"),
                        at,
                    );
                }
                Ok(())
            }
            ArgValue::I32(v) => self.scalar(encoder, &v, at),
            ArgValue::U32(v) => self.scalar(encoder, &v, at),
            ArgValue::F32(v) => self.scalar(encoder, &v, at),
            ArgValue::Usize(v) => self.scalar(encoder, &v, at),
            ArgValue::F32s(table) => {
                // SAFETY: the table is 'static and `setBytes:length:` copies
                // out of it before returning.
                unsafe {
                    encoder.setBytes_length_atIndex(
                        std::ptr::NonNull::from(table).cast(),
                        std::mem::size_of_val(table),
                        at,
                    );
                }
                Ok(())
            }
        }
    }

    fn scalar<T: Copy>(
        &self,
        encoder: &objc2::runtime::ProtocolObject<dyn MTLComputeCommandEncoder>,
        value: &T,
        at: usize,
    ) -> Result<(), Error> {
        // SAFETY: `value` is a live local of the caller's frame and
        // `setBytes:length:` copies out of it before returning.
        unsafe {
            encoder.setBytes_length_atIndex(
                std::ptr::NonNull::from(value).cast(),
                size_of::<T>(),
                at,
            );
        }
        Ok(())
    }
}
