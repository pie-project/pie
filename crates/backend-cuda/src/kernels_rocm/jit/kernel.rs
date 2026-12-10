//! A kernel: one instantiation of one carried unit, made once per process.
//! Its unit and every device's load of it hang off it, so a fire finds them
//! by following a reference rather than by naming them again.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

#[cfg(feature = "rocm")]
use crate::kernels_cuda::jit::Fault;
use crate::kernels_cuda::jit::Root;
#[cfg(feature = "rocm")]
use crate::kernels_cuda::jit::cache::{self, Resolved};

/// The devices one process loads a kernel on, by ordinal.
#[cfg(feature = "rocm")]
const MAX_DEVICES: usize = 16;

pub struct Kernel {
    pub file: &'static str,
    pub name: &'static str,
    /// The unit `file` names; `None` when the crate carries no such unit.
    pub root: Option<Root>,
    #[cfg(feature = "rocm")]
    /// The load's outcome, memoized once it succeeds or its unit does not
    /// compile (the unit's verdict). A device's refusal at module load (no
    /// room for the module, say) is returned to the fire that met it and
    /// not memoized: the next fire that needs the kernel loads it as a
    /// first load does.
    loaded: [OnceLock<Result<Resolved, Fault>>; MAX_DEVICES],
}

/// Every kernel made so far: by unit, then by instantiation.
type Table = HashMap<&'static str, HashMap<Box<str>, &'static Kernel>>;

/// The kernel `name` of the unit `file`: the same reference for every call
/// with the same two.
pub fn kernel(file: &'static str, name: &str) -> &'static Kernel {
    made(file, name, || Root::of(file))
}

/// The kernel `name` of `root`, a generated unit ([`Root::generated`]): the
/// same reference for every call with the same unit and name.
pub(crate) fn generated(root: Root, name: &str) -> &'static Kernel {
    made(root.file, name, || Some(root))
}

fn made(file: &'static str, name: &str, root: impl FnOnce() -> Option<Root>) -> &'static Kernel {
    static KERNELS: OnceLock<Mutex<Table>> = OnceLock::new();
    let mut table = KERNELS
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .expect("kernel table lock poisoned");
    let named = table.entry(file).or_default();
    if let Some(&found) = named.get(name) {
        return found;
    }
    let made: &'static Kernel = Box::leak(Box::new(Kernel {
        file,
        name: Box::leak(name.into()),
        root: root(),
        #[cfg(feature = "rocm")]
        loaded: [const { OnceLock::new() }; MAX_DEVICES],
    }));
    named.insert(name.into(), made);
    made
}

impl Kernel {
    /// Compiles this kernel (or reads it from the disk cache) and loads it
    /// on the current device now, so that no fire of it does: a module load
    /// waits on the device, and mid-fire that is whatever the device runs.
    pub fn load(&'static self) -> Result<(), crate::kernels_cuda::Error> {
        #[cfg(feature = "rocm")]
        {
            self.resolve()
                .map(|_| ())
                .map_err(|fault| fault.at("jit.load"))
        }
        #[cfg(not(feature = "rocm"))]
        {
            Err(crate::kernels_cuda::jit::runtimeless("jit.load"))
        }
    }

    /// Whether [`Kernel::load`] (or a fire) loaded this kernel on the
    /// current device.
    #[must_use]
    pub fn is_loaded(&self) -> bool {
        #[cfg(feature = "rocm")]
        {
            cache::current_device()
                .ok()
                .and_then(|ordinal| usize::try_from(ordinal).ok())
                .and_then(|at| self.loaded.get(at))
                .is_some_and(|slot| matches!(slot.get(), Some(Ok(_))))
        }
        #[cfg(not(feature = "rocm"))]
        {
            false
        }
    }
}

#[cfg(feature = "rocm")]
impl Kernel {
    /// This kernel loaded on the current device: compiled or read from the
    /// disk cache the first time, the same handles after.
    pub(crate) fn resolve(&'static self) -> Result<&'static Resolved, Fault> {
        let Some(root) = self.root else {
            return Err(Fault::Compile {
                unit: self.file,
                log: format!("no carried unit is named `{}`", self.file),
            });
        };
        let ordinal = cache::current_device()?;
        let Some(slot) = usize::try_from(ordinal)
            .ok()
            .and_then(|at| self.loaded.get(at))
        else {
            return Err(Fault::Compile {
                unit: self.file,
                log: format!(
                    "device {ordinal} is past the {MAX_DEVICES} devices a process loads kernels on"
                ),
            });
        };
        if let Some(kept) = slot.get() {
            return kept.as_ref().map_err(Clone::clone);
        }
        match cache::load(&root, self.name, ordinal) {
            Err(fault) if !matches!(fault, Fault::Compile { .. }) => Err(fault),
            outcome => {
                match &outcome {
                    Ok(_) => crate::kernels_cuda::tally::built_named(&format!(
                        "{}::{}",
                        self.file, self.name
                    )),
                    Err(_) => crate::kernels_cuda::tally::refused(),
                }
                // Two threads may load at once; the first kept is every
                // caller's.
                let _ = slot.set(outcome);
                slot.get()
                    .expect("set just above")
                    .as_ref()
                    .map_err(Clone::clone)
            }
        }
    }
}

impl std::fmt::Debug for Kernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}::{}", self.file, self.name)
    }
}

/// One kernel is one reference: two are the same exactly when they are.
impl PartialEq for Kernel {
    fn eq(&self, other: &Kernel) -> bool {
        std::ptr::eq(self, other)
    }
}

impl Eq for Kernel {}

#[cfg(feature = "rocm")]
impl Kernel {
    /// The blocks of `threads` threads and `smem` dynamic LDS bytes of this
    /// kernel one compute unit of the current device holds at once: HIP's
    /// occupancy calculator over the kernel's registers and LDS against the
    /// compute unit's (`hipModuleOccupancyMaxActiveBlocksPerMultiprocessor`),
    /// loading the kernel first.
    #[allow(unsafe_code)]
    pub fn resident_blocks(
        &'static self,
        threads: u32,
        smem: u32,
    ) -> Result<u32, crate::kernels_cuda::Error> {
        const OP: &str = "jit.occupancy";
        let function = self.resolve().map_err(|fault| fault.at(OP))?.function;
        let mut blocks: i32 = 0;
        // SAFETY: `function` is this kernel's live handle on the current
        // device; `blocks` is a local out-pointer.
        let code = unsafe {
            crate::kernels_cuda::hip::rt::hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(
                &raw mut blocks,
                function,
                i32::try_from(threads).unwrap_or(i32::MAX),
                smem as usize,
            )
        };
        if code != crate::kernels_cuda::hip::sys::HIP_SUCCESS {
            return Err(Fault::Device {
                call: "hipModuleOccupancyMaxActiveBlocksPerMultiprocessor",
                code,
            }
            .at(OP));
        }
        u32::try_from(blocks)
            .ok()
            .filter(|&b| b > 0)
            .ok_or_else(|| {
                crate::kernels_cuda::jit::refuse(
                    OP,
                    format!(
                        "`{}` seats {blocks} blocks of {threads} threads a compute unit",
                        self.name
                    ),
                )
            })
    }
}
