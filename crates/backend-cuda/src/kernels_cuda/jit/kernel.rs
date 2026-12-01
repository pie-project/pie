//! A kernel: one instantiation of one unit, carried or generated, made once
//! per process. Its unit and every device's load of it hang off it, so a
//! fire finds them by following a reference rather than by naming them
//! again.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

#[cfg(feature = "cuda")]
use crate::kernels_cuda::jit::Fault;
use crate::kernels_cuda::jit::Root;
#[cfg(feature = "cuda")]
use crate::kernels_cuda::jit::cache::{self, Resolved};

/// The devices one process loads a kernel on, by ordinal.
#[cfg(feature = "cuda")]
const MAX_DEVICES: usize = 16;

pub struct Kernel {
    pub file: &'static str,
    pub name: &'static str,
    /// The unit `file` names; `None` when the crate carries no such unit
    /// and none was generated under that name.
    pub root: Option<Root>,
    #[cfg(feature = "cuda")]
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
        #[cfg(feature = "cuda")]
        loaded: [const { OnceLock::new() }; MAX_DEVICES],
    }));
    named.insert(name.into(), made);
    made
}

impl Kernel {
    /// Compiles this kernel (or reads it from the disk cache) and loads it
    /// on the current device now, so that no fire of it does: a module load
    /// waits on the device, and mid-fire that is whatever the device runs,
    /// an expert-parallel peer's barrier included.
    pub fn load(&'static self) -> Result<(), crate::kernels_cuda::Error> {
        #[cfg(feature = "cuda")]
        {
            self.resolve()
                .map(|_| ())
                .map_err(|fault| fault.at("jit.load"))
        }
        #[cfg(not(feature = "cuda"))]
        {
            Err(crate::kernels_cuda::jit::runtimeless("jit.load"))
        }
    }

    /// Whether [`Kernel::load`] (or a fire) loaded this kernel on the
    /// current device.
    #[must_use]
    pub fn is_loaded(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            cache::current_device()
                .ok()
                .and_then(|ordinal| self.loaded.get(ordinal))
                .is_some_and(|slot| matches!(slot.get(), Some(Ok(_))))
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }

    /// Returns the already-cached resolution on the current device without
    /// triggering a compilation (`None` if not yet compiled/loaded).
    #[cfg(feature = "cuda")]
    pub(crate) fn try_resolved(&self) -> Option<&Result<Resolved, Fault>> {
        let ordinal = cache::current_device().ok()?;
        self.loaded.get(ordinal)?.get()
    }
}

/// Compiles (or reads from disk cache) and loads a batch of kernels on the
/// current device: kernels sharing a `Root` (`KernelFamily`) compile together
/// in a single NVRTC invocation (`N -> 1`), distinct families compile in
/// parallel across CPU cores via `std::thread::scope`, and each resulting
/// batch cubin is loaded into the CUDA driver with one `cuModuleLoadData`.
pub fn load_batch(kernels: &[&'static Kernel]) -> Result<(), crate::kernels_cuda::Error> {
    if kernels.is_empty() {
        return Ok(());
    }
    #[cfg(feature = "cuda")]
    {
        load_batch_cuda(kernels).map_err(|fault| fault.at("jit.load_batch"))
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = kernels;
        Err(crate::kernels_cuda::jit::runtimeless("jit.load_batch"))
    }
}

#[cfg(feature = "cuda")]
fn load_batch_cuda(kernels: &[&'static Kernel]) -> Result<(), Fault> {
    use std::collections::{BTreeMap, HashSet};
    use std::sync::atomic::{AtomicUsize, Ordering};

    cache::bind_context()?;
    let ordinal = cache::current_device()?;

    // Deduplicate and skip already-loaded kernels.
    let mut seen: HashSet<*const Kernel> = HashSet::with_capacity(kernels.len());
    let mut pending: Vec<&'static Kernel> = Vec::with_capacity(kernels.len());
    for &k in kernels {
        if !seen.insert(std::ptr::from_ref(k)) {
            continue;
        }
        let Some(slot) = k.loaded.get(ordinal) else {
            return Err(Fault::Device {
                call: "cudaGetDevice",
                code: i32::try_from(ordinal).unwrap_or(i32::MAX),
            });
        };
        if let Some(existing) = slot.get() {
            match existing {
                Ok(_) => continue,
                Err(fault) => return Err(fault.clone()),
            }
        }
        pending.push(k);
    }
    if pending.is_empty() {
        return Ok(());
    }

    let (plain, tcgen05) = cache::target_arch()?;

    type FamilyItems = (Root, Vec<(usize, &'static str)>);
    type BatchResultSlot = Mutex<Option<Result<Vec<cache::PreparedBatch>, Fault>>>;

    /// Maximum instantiations compiled inside a single NVRTC translation unit.
    /// Keeps header parsing amortized across a chunk while allowing PTXAS
    /// backend codegen for large families (e.g. 18-symbol `linear/hooked` or
    /// 12-symbol `linear/moe/select_sm80`) to run in parallel across CPU cores.
    const MAX_FAMILY_CHUNK: usize = 3;

    // Group pending kernels by Root (`KernelFamily` translation unit).
    let mut by_file: BTreeMap<&'static str, FamilyItems> = BTreeMap::new();
    for (idx, &k) in pending.iter().enumerate() {
        let Some(root) = k.root else {
            return Err(Fault::Compile {
                unit: k.file,
                log: format!("no carried unit is named `{}`", k.file),
            });
        };
        by_file
            .entry(k.file)
            .or_insert_with(|| (root, Vec::new()))
            .1
            .push((idx, k.name));
    }

    // Split large families into deterministic stride-interleaved chunks so
    // heavier instantiations (e.g. higher-M `rows_skeleton`) are balanced
    // evenly across parallel NVRTC/PTXAS worker threads, while preserving
    // per-chunk batch cubin caching and per-symbol disk cache reuse.
    let mut jobs: Vec<FamilyItems> = Vec::with_capacity(by_file.len());
    for (root, items) in by_file.into_values() {
        if items.len() <= MAX_FAMILY_CHUNK {
            jobs.push((root, items));
        } else {
            let num_chunks = items.len().div_ceil(MAX_FAMILY_CHUNK);
            let mut chunks: Vec<Vec<(usize, &'static str)>> = (0..num_chunks)
                .map(|_| Vec::with_capacity(MAX_FAMILY_CHUNK))
                .collect();
            for (i, item) in items.into_iter().enumerate() {
                chunks[i % num_chunks].push(item);
            }
            for chunk in chunks {
                if !chunk.is_empty() {
                    jobs.push((root, chunk));
                }
            }
        }
    }

    let results: Vec<Result<Vec<cache::PreparedBatch>, Fault>> = if jobs.len() <= 1 {
        jobs.iter()
            .map(|(root, items)| cache::prepare_family(*root, items, plain, tcgen05))
            .collect()
    } else {
        let workers = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
            .min(jobs.len());
        let next = AtomicUsize::new(0);
        let slots: Vec<BatchResultSlot> = (0..jobs.len()).map(|_| Mutex::new(None)).collect();
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| {
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= jobs.len() {
                            break;
                        }
                        let (root, ref items) = jobs[i];
                        let res = cache::prepare_family(root, items, plain, tcgen05);
                        *slots[i].lock().expect("batch slot lock poisoned") = Some(res);
                    }
                });
            }
        });
        slots
            .into_iter()
            .map(|m| {
                m.into_inner()
                    .expect("batch slot lock poisoned")
                    .expect("slot filled")
            })
            .collect()
    };

    for family_batches in results {
        for batch in family_batches? {
            for (idx, resolved) in cache::load_prepared(&batch)? {
                let _ = pending[idx].loaded[ordinal].set(Ok(resolved));
            }
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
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
        cache::bind_context()?;
        let ordinal = cache::current_device()?;
        let Some(slot) = self.loaded.get(ordinal) else {
            return Err(Fault::Device {
                call: "cudaGetDevice",
                code: i32::try_from(ordinal).unwrap_or(i32::MAX),
            });
        };
        slot.get_or_init(|| cache::load(&root, self.name))
            .as_ref()
            .map_err(Clone::clone)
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

#[cfg(feature = "cuda")]
impl Kernel {
    /// The blocks of `threads` threads and `smem` dynamic shared bytes of
    /// this kernel one multiprocessor of the current device holds at once:
    /// the driver's occupancy calculator over the kernel's registers and
    /// shared memory against the multiprocessor's
    /// (`cuOccupancyMaxActiveBlocksPerMultiprocessor`), loading the kernel
    /// first.
    #[allow(unsafe_code)]
    pub fn resident_blocks(
        &'static self,
        threads: u32,
        smem: u32,
    ) -> Result<u32, crate::kernels_cuda::Error> {
        use cudarc::driver::sys as dr;
        const OP: &str = "jit.occupancy";
        let function = self.resolve().map_err(|fault| fault.at(OP))?.function;
        let mut blocks: i32 = 0;
        // SAFETY: `function` is this kernel's live handle on the current
        // device; `blocks` is a local out-pointer.
        let code = unsafe {
            dr::cuOccupancyMaxActiveBlocksPerMultiprocessor(
                &raw mut blocks,
                function,
                i32::try_from(threads).unwrap_or(i32::MAX),
                smem as usize,
            )
        };
        if code != dr::CUresult::CUDA_SUCCESS {
            return Err(Fault::Device {
                call: "cuOccupancyMaxActiveBlocksPerMultiprocessor",
                code: code as i32,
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
                        "`{}` seats {blocks} blocks of {threads} threads a multiprocessor",
                        self.name
                    ),
                )
            })
    }
}
