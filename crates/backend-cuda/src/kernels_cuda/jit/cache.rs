#![allow(unsafe_code)]
use std::path::PathBuf;
use std::sync::OnceLock;

use cudarc::driver::sys as dr;
use cudarc::runtime::sys as rt;

use crate::kernels_cuda::jit::{Fault, Root, nvrtc};

pub struct Resolved {
    #[allow(dead_code)]
    module: dr::CUmodule,
    pub function: dr::CUfunction,
    /// Each parameter's size in bytes, as the driver reads the image.
    pub params: Box<[usize]>,
}

// SAFETY: both fields are opaque driver handles that are written once, in
// `load`, and only read after. The driver API is thread-safe and takes these
// handles from any thread; nothing here is tied to the creating thread.
unsafe impl Send for Resolved {}

// SAFETY: as `Send`: `&Resolved` only hands out copies of the handles, and
// the driver serialises whatever it does with them internally.
unsafe impl Sync for Resolved {}

/// `call`'s answer on a machine with no card, asked for before it is made:
/// where the libraries are missing too, the call would panic.
fn carded(call: &'static str) -> Result<(), Fault> {
    if crate::device::ctx::present() {
        return Ok(());
    }
    Err(Fault::Device {
        call,
        code: rt::cudaError::cudaErrorNoDevice as i32,
    })
}

/// The ordinal of the device bound to this thread.
pub(crate) fn current_device() -> Result<usize, Fault> {
    carded("cudaGetDevice")?;
    let mut ordinal: i32 = 0;
    // SAFETY: `ordinal` is a local out-pointer.
    let code = unsafe { rt::cudaGetDevice(&raw mut ordinal) };
    if code != rt::cudaError::cudaSuccess {
        return Err(Fault::Device {
            call: "cudaGetDevice",
            code: code as i32,
        });
    }
    usize::try_from(ordinal).map_err(|_| Fault::Device {
        call: "cudaGetDevice",
        code: ordinal,
    })
}

/// `instantiation` of `root` loaded on the current device: from the disk
/// cache, or compiled and written there.
pub(crate) fn load(root: &Root, instantiation: &str) -> Result<Resolved, Fault> {
    let (plain, tcgen05) = target_arch()?;
    let target = root.target(plain, tcgen05).ok_or_else(|| Fault::Compile {
        unit: root.name,
        log: format!(
            "`{}` compiles for an arch-specific target and {plain} has none: \
             the unit is for another chip",
            root.name
        ),
    })?;
    let arch = target.as_str();
    let key = &root.key(instantiation, arch);
    let started = std::time::Instant::now();
    let (cubin, mangled, compiled) = match read_disk(key) {
        Some(hit) => (hit.0, hit.1, false),
        None => {
            engine::starting::compiling(arch);
            let built = nvrtc::compile_text(&nvrtc::Job {
                name: root.name,
                source: root.text.to_owned(),
                arch,
                options: root.options,
                headers: root.header_set(),
                floor: root.floor,
                wanted: std::slice::from_ref(&instantiation.to_owned()),
            })?;
            if !built.log.trim().is_empty() {
                tracing::info!(
                    root = root.name,
                    instantiation,
                    arch,
                    log = %built.log,
                    "a device instantiation compiled with something to say"
                );
            }
            let mangled = built
                .lowered
                .into_iter()
                .next()
                .ok_or_else(|| Fault::Compile {
                    unit: root.name,
                    log: format!("`{instantiation}` compiled and NVRTC named nothing for it"),
                })?;
            write_disk(key, &built.cubin, &mangled);
            (built.cubin, mangled, true)
        }
    };

    let module = load_image(root.name, &cubin)?;
    let function = entry_by_name(root.name, module, instantiation, &mangled).inspect_err(|_| {
        // SAFETY: `module` was just loaded by `load_image`, nothing has
        // resolved a function out of it, and it is unloaded once here.
        unsafe { dr::cuModuleUnload(module) };
    })?;
    if crate::device::alloc::is_serving() {
        tracing::warn!(
            root = root.name,
            instantiation,
            arch,
            compiled,
            ms = started.elapsed().as_secs_f64() * 1e3,
            "resolved a device instantiation during serving"
        );
    } else {
        tracing::info!(
            root = root.name,
            instantiation,
            arch,
            compiled,
            ms = started.elapsed().as_secs_f64() * 1e3,
            "resolved a device instantiation"
        );
    }
    resolve_function(module, function, root.name, instantiation)
}

/// CPU-prepared cubin image plus every `(caller_index, instantiation, mangled)`
/// entry contained inside it. Safe to produce on worker threads without a CUDA
/// context; loaded into the driver on the calling thread via [`load_prepared`].
pub(crate) struct PreparedBatch {
    pub(crate) root_name: &'static str,
    pub(crate) cubin: Vec<u8>,
    pub(crate) entries: Vec<(usize, &'static str, String)>,
}

/// Queries the current device's compute capability and tcgen05 feature once on
/// the calling thread before fanning out CPU-only NVRTC compiles.
pub(crate) fn target_arch() -> Result<(&'static str, bool), Fault> {
    let plain = arch().ok_or(Fault::Device {
        call: "cuDeviceGet",
        code: -1,
    })?;
    static TCGEN05: OnceLock<bool> = OnceLock::new();
    let tcgen05 = *TCGEN05.get_or_init(|| features().tcgen05);
    Ok((plain, tcgen05))
}

/// Prepares all instantiations of a single `KernelFamily` (`root`) on the CPU:
/// hits are resolved from per-symbol inline or batch-indexed disk cache files
/// (grouping shared `batch_hash` hits so `cuModuleLoadData` runs once), and
/// all misses are compiled together in **one** NVRTC invocation (`N -> 1`) and
/// written to a content-addressed batch cubin with per-symbol index entries so
/// cross-model disk cache reuse stays 100%.
pub(crate) fn prepare_family(
    root: Root,
    items: &[(usize, &'static str)],
    plain: &'static str,
    tcgen05: bool,
) -> Result<Vec<PreparedBatch>, Fault> {
    use std::collections::BTreeMap;

    let target = root.target(plain, tcgen05).ok_or_else(|| Fault::Compile {
        unit: root.name,
        log: format!(
            "`{}` compiles for an arch-specific target and {plain} has none: \
             the unit is for another chip",
            root.name
        ),
    })?;
    let arch = target.as_str();
    let started = std::time::Instant::now();

    let mut prepared: Vec<PreparedBatch> = Vec::new();
    let mut indexed_hits: BTreeMap<u64, Vec<(usize, &'static str, String, String)>> =
        BTreeMap::new();
    let mut misses: Vec<(usize, &'static str, String)> = Vec::new();

    for &(idx, instantiation) in items {
        let key = root.key(instantiation, arch);
        match read_disk_entry(&key) {
            Some(DiskEntry::Inline { cubin, mangled }) => {
                prepared.push(PreparedBatch {
                    root_name: root.name,
                    cubin,
                    entries: vec![(idx, instantiation, mangled)],
                });
            }
            Some(DiskEntry::Indexed {
                batch_hash,
                mangled,
            }) => {
                indexed_hits.entry(batch_hash).or_default().push((
                    idx,
                    instantiation,
                    mangled,
                    key,
                ));
            }
            None => {
                misses.push((idx, instantiation, key));
            }
        }
    }

    for (batch_hash, entries) in indexed_hits {
        if let Some(cubin) = read_batch_cubin(batch_hash) {
            prepared.push(PreparedBatch {
                root_name: root.name,
                cubin,
                entries: entries
                    .into_iter()
                    .map(|(idx, inst, mangled, _)| (idx, inst, mangled))
                    .collect(),
            });
        } else {
            for (idx, inst, _, key) in entries {
                misses.push((idx, inst, key));
            }
        }
    }

    if !misses.is_empty() {
        engine::starting::compiling(arch);
        let wanted: Vec<String> = misses
            .iter()
            .map(|(_, inst, _)| (*inst).to_owned())
            .collect();
        let built = nvrtc::compile_text(&nvrtc::Job {
            name: root.name,
            source: root.text.to_owned(),
            arch,
            options: root.options,
            headers: root.header_set(),
            floor: root.floor,
            wanted: &wanted,
        })?;
        if !built.log.trim().is_empty() {
            tracing::info!(
                root = root.name,
                count = wanted.len(),
                arch,
                log = %built.log,
                "a batched device family compiled with something to say"
            );
        }
        if built.lowered.len() != misses.len() {
            return Err(Fault::Compile {
                unit: root.name,
                log: format!(
                    "batched compile asked for {} instantiations and NVRTC returned {}",
                    misses.len(),
                    built.lowered.len()
                ),
            });
        }
        if misses.len() == 1 {
            let (_, _, ref key) = misses[0];
            write_disk(key, &built.cubin, &built.lowered[0]);
        } else {
            let batch_hash = crate::kernels_cuda::source::fnv1a64(&built.cubin);
            write_batch_cubin(batch_hash, &built.cubin);
            for ((_, _, key), mangled) in misses.iter().zip(&built.lowered) {
                write_index(key, mangled, batch_hash);
            }
        }
        let entries = misses
            .into_iter()
            .zip(built.lowered)
            .map(|((idx, inst, _), mangled)| (idx, inst, mangled))
            .collect();
        tracing::info!(
            root = root.name,
            compiled = wanted.len(),
            total = items.len(),
            arch,
            ms = started.elapsed().as_secs_f64() * 1e3,
            "batched device family compiled"
        );
        prepared.push(PreparedBatch {
            root_name: root.name,
            cubin: built.cubin,
            entries,
        });
    } else if !items.is_empty() {
        tracing::info!(
            root = root.name,
            hits = items.len(),
            arch,
            ms = started.elapsed().as_secs_f64() * 1e3,
            "batched device family cache hit"
        );
    }

    Ok(prepared)
}

/// Loads one [`PreparedBatch`] into the current CUDA context with a single
/// `cuModuleLoadData` call and resolves every function inside it.
pub(crate) fn load_prepared(batch: &PreparedBatch) -> Result<Vec<(usize, Resolved)>, Fault> {
    let module = load_image(batch.root_name, &batch.cubin)?;
    let mut out = Vec::with_capacity(batch.entries.len());
    for &(idx, instantiation, ref mangled) in &batch.entries {
        let function = match entry_by_name(batch.root_name, module, instantiation, mangled) {
            Ok(f) => f,
            Err(err) => {
                if out.is_empty() {
                    // SAFETY: no handle from `module` has been handed out yet.
                    unsafe { dr::cuModuleUnload(module) };
                }
                return Err(err);
            }
        };
        let resolved = resolve_function_shared(
            module,
            function,
            out.is_empty(),
            batch.root_name,
            instantiation,
        )?;
        out.push((idx, resolved));
    }
    Ok(out)
}

fn resolve_function(
    module: dr::CUmodule,
    function: dr::CUfunction,
    root_name: &'static str,
    instantiation: &str,
) -> Result<Resolved, Fault> {
    resolve_function_shared(module, function, true, root_name, instantiation)
}

fn resolve_function_shared(
    module: dr::CUmodule,
    function: dr::CUfunction,
    unload_on_err: bool,
    root_name: &'static str,
    instantiation: &str,
) -> Result<Resolved, Fault> {
    // Loaded now, not at its first launch (lazy loading's), which may come
    // inside a capture.
    // SAFETY: `function` was just resolved from the module loaded above.
    let code = unsafe { dr::cuFuncLoad(function) };
    if code != dr::CUresult::CUDA_SUCCESS {
        if unload_on_err {
            // SAFETY: `module` was just loaded and no handle escaped.
            unsafe { dr::cuModuleUnload(module) };
        }
        return Err(Fault::Device {
            call: "cuFuncLoad",
            code: code as i32,
        });
    }
    let params = param_sizes(function).inspect_err(|_| {
        if unload_on_err {
            // SAFETY: `module` was just loaded and no handle escaped.
            unsafe { dr::cuModuleUnload(module) };
        }
    })?;
    crate::kernels_cuda::tally::built_named(&format!("{root_name}::{instantiation}"));
    Ok(Resolved {
        module,
        function,
        params,
    })
}

/// `function`'s parameter sizes, asked of the driver once at load so a fire
/// can hold its arguments to them.
fn param_sizes(function: dr::CUfunction) -> Result<Box<[usize]>, Fault> {
    let mut sizes = Vec::new();
    loop {
        let (mut offset, mut size) = (0usize, 0usize);
        // SAFETY: `function` was just resolved from a loaded module, and
        // both out-pointers are locals.
        let code = unsafe {
            dr::cuFuncGetParamInfo(function, sizes.len(), &raw mut offset, &raw mut size)
        };
        match code {
            dr::CUresult::CUDA_SUCCESS => sizes.push(size),
            // past the last parameter
            dr::CUresult::CUDA_ERROR_INVALID_VALUE => return Ok(sizes.into_boxed_slice()),
            other => {
                return Err(Fault::Device {
                    call: "cuFuncGetParamInfo",
                    code: other as i32,
                });
            }
        }
    }
}

fn load_image(root: &'static str, image: &[u8]) -> Result<dr::CUmodule, Fault> {
    if image.is_empty() {
        return Err(Fault::Compile {
            unit: root,
            log: "the compile produced an empty image, so there is nothing to load".into(),
        });
    }
    let mut module: dr::CUmodule = std::ptr::null_mut();

    // SAFETY: `module` is a local out-pointer and `image` is a non-empty
    // byte slice that outlives the call; the driver copies the image. The
    // driver reads its length from the cubin's own ELF headers, so the
    // bytes must be a whole image: NVRTC's output, or a cache file whose
    // trailing hash `decode` checked against what `write_disk` stored.
    let code = unsafe { dr::cuModuleLoadData(&raw mut module, image.as_ptr().cast()) };
    if code == dr::CUresult::CUDA_SUCCESS {
        Ok(module)
    } else {
        Err(Fault::Device {
            call: "cuModuleLoadData",
            code: code as i32,
        })
    }
}

fn entry_by_name(
    root: &'static str,
    module: dr::CUmodule,
    instantiation: &str,
    mangled: &str,
) -> Result<dr::CUfunction, Fault> {
    let Ok(c_name) = std::ffi::CString::new(mangled) else {
        return Err(Fault::Compile {
            unit: root,
            log: format!("the lowered name for `{instantiation}` contains a NUL"),
        });
    };
    let mut function: dr::CUfunction = std::ptr::null_mut();

    // SAFETY: `module` is the live module `load_image` returned, `c_name` is
    // a CString that outlives the call, and `function` is a local
    // out-pointer.
    let code = unsafe { dr::cuModuleGetFunction(&raw mut function, module, c_name.as_ptr()) };
    match code {
        dr::CUresult::CUDA_SUCCESS => Ok(function),
        dr::CUresult::CUDA_ERROR_NOT_FOUND => Err(Fault::Compile {
            unit: root,
            log: format!("`{instantiation}` compiled and is not in the image"),
        }),
        other => Err(Fault::Device {
            call: "cuModuleGetFunction",
            code: other as i32,
        }),
    }
}

const BATCH_INDEX_MAGIC: &[u8; 5] = b"PIEB\x01";

#[derive(Debug, PartialEq, Eq)]
enum DiskEntry {
    Inline { cubin: Vec<u8>, mangled: String },
    Indexed { batch_hash: u64, mangled: String },
}

fn disk_path(key: &str) -> Option<PathBuf> {
    let digest = crate::kernels_cuda::source::fnv1a64(key.as_bytes());
    Some(
        crate::kernels_cuda::disk::dir(crate::kernels_cuda::disk::CUBINS)?
            .join(format!("{digest:016x}.cubin")),
    )
}

fn batch_cubin_path(batch_hash: u64) -> Option<PathBuf> {
    Some(
        crate::kernels_cuda::disk::dir(crate::kernels_cuda::disk::CUBINS)?
            .join(format!("b_{batch_hash:016x}.cubin")),
    )
}

fn read_disk_entry(key: &str) -> Option<DiskEntry> {
    decode_entry(key, &std::fs::read(disk_path(key)?).ok()?)
}

fn read_disk(key: &str) -> Option<(Vec<u8>, String)> {
    match read_disk_entry(key)? {
        DiskEntry::Inline { cubin, mangled } => Some((cubin, mangled)),
        DiskEntry::Indexed {
            batch_hash,
            mangled,
        } => Some((read_batch_cubin(batch_hash)?, mangled)),
    }
}

fn read_batch_cubin(batch_hash: u64) -> Option<Vec<u8>> {
    let path = batch_cubin_path(batch_hash)?;
    let bytes = std::fs::read(&path).ok()?;
    let decoded = decode_batch_cubin(&bytes);
    if decoded.is_none() {
        let _ = std::fs::remove_file(&path);
    }
    decoded
}

fn write_atomic(path: &PathBuf, bytes: &[u8]) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let Some(parent) = path.parent() else { return };
    if std::fs::create_dir_all(parent).is_err() {
        return;
    }
    let staging = path.with_extension(format!(
        "cubin.{}.{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    if std::fs::write(&staging, bytes).is_ok() && std::fs::rename(&staging, path).is_err() {
        let _ = std::fs::remove_file(&staging);
    }
}

/// Decodes either a batch index record (`PIEB\x01`) or an inline cache
/// file; any trailing checksum mismatch or key mismatch is treated as a miss.
fn decode_entry(key: &str, bytes: &[u8]) -> Option<DiskEntry> {
    let (body, sum) = bytes.split_at_checked(bytes.len().checked_sub(8)?)?;
    if u64::from_le_bytes(sum.try_into().ok()?) != crate::kernels_cuda::source::fnv1a64(body) {
        return None;
    }
    if let Some(rest) = body.strip_prefix(BATCH_INDEX_MAGIC) {
        let (stored_key, rest) = take_str(rest)?;
        if stored_key != key {
            return None;
        }
        let (mangled, rest) = take_str(rest)?;
        if rest.len() != 8 {
            return None;
        }
        let batch_hash = u64::from_le_bytes(rest.try_into().ok()?);
        return Some(DiskEntry::Indexed {
            batch_hash,
            mangled: mangled.to_owned(),
        });
    }
    let (stored_key, rest) = take_str(body)?;
    if stored_key != key {
        return None;
    }
    let (mangled, cubin) = take_str(rest)?;
    Some(DiskEntry::Inline {
        cubin: cubin.to_vec(),
        mangled: mangled.to_owned(),
    })
}

#[cfg(test)]
fn decode(key: &str, bytes: &[u8]) -> Option<(Vec<u8>, String)> {
    match decode_entry(key, bytes)? {
        DiskEntry::Inline { cubin, mangled } => Some((cubin, mangled)),
        DiskEntry::Indexed { .. } => None,
    }
}

fn encode_index(key: &str, mangled: &str, batch_hash: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(BATCH_INDEX_MAGIC.len() + key.len() + mangled.len() + 24);
    out.extend_from_slice(BATCH_INDEX_MAGIC);
    put_str(&mut out, key);
    put_str(&mut out, mangled);
    out.extend_from_slice(&batch_hash.to_le_bytes());
    let sum = crate::kernels_cuda::source::fnv1a64(&out);
    out.extend_from_slice(&sum.to_le_bytes());
    out
}

fn encode_batch_cubin(cubin: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(cubin.len() + 8);
    out.extend_from_slice(cubin);
    let sum = crate::kernels_cuda::source::fnv1a64(cubin);
    out.extend_from_slice(&sum.to_le_bytes());
    out
}

fn decode_batch_cubin(bytes: &[u8]) -> Option<Vec<u8>> {
    let (body, sum) = bytes.split_at_checked(bytes.len().checked_sub(8)?)?;
    if u64::from_le_bytes(sum.try_into().ok()?) != crate::kernels_cuda::source::fnv1a64(body) {
        return None;
    }
    Some(body.to_vec())
}

fn take_str(bytes: &[u8]) -> Option<(&str, &[u8])> {
    let (len, rest) = bytes.split_at_checked(4)?;
    let len = u32::from_le_bytes(len.try_into().ok()?) as usize;
    let (text, rest) = rest.split_at_checked(len)?;
    Some((std::str::from_utf8(text).ok()?, rest))
}

fn write_disk(key: &str, cubin: &[u8], mangled: &str) {
    let Some(path) = disk_path(key) else { return };
    write_atomic(&path, &encode(key, cubin, mangled));
}

fn write_index(key: &str, mangled: &str, batch_hash: u64) {
    let Some(path) = disk_path(key) else { return };
    write_atomic(&path, &encode_index(key, mangled, batch_hash));
}

fn write_batch_cubin(batch_hash: u64, cubin: &[u8]) {
    let Some(path) = batch_cubin_path(batch_hash) else {
        return;
    };
    write_atomic(&path, &encode_batch_cubin(cubin));
}

/// `key`, `mangled` and `cubin`, then the FNV-1a hash of all three.
fn encode(key: &str, cubin: &[u8], mangled: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(cubin.len() + mangled.len() + key.len() + 16);
    put_str(&mut out, key);
    put_str(&mut out, mangled);
    out.extend_from_slice(cubin);
    let sum = crate::kernels_cuda::source::fnv1a64(&out);
    out.extend_from_slice(&sum.to_le_bytes());
    out
}

fn put_str(out: &mut Vec<u8>, text: &str) {
    let len = u32::try_from(text.len()).unwrap_or(u32::MAX);
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(&text.as_bytes()[..len as usize]);
}

pub(crate) fn bind_context() -> Result<(), Fault> {
    use std::cell::Cell;

    thread_local! {
        static BOUND: Cell<bool> = const { Cell::new(false) };
    }

    if BOUND.with(Cell::get) {
        return Ok(());
    }
    carded("cuInit")?;

    // A context already current (the runtime's, bound by any call that made
    // it, a capture's on the thread that opened one) is the one: a query,
    // which a capture open on this thread allows. A synchronizing call to
    // bind it (`cudaFree(nullptr)`) does not: on a thread's first kernel
    // resolution inside a capture it answered `cudaErrorStreamCaptureUnsupported`
    // and invalidated the capture.
    let driver = |call: &'static str, code: dr::CUresult| {
        if code == dr::CUresult::CUDA_SUCCESS {
            Ok(())
        } else {
            Err(Fault::Device {
                call,
                code: code as i32,
            })
        }
    };
    // The driver first: in a process no runtime call has touched yet, the
    // query answers `CUDA_ERROR_NOT_INITIALIZED`. Once initialized, `cuInit`
    // returns at once and waits on nothing.
    // SAFETY: takes only its flags, which must be 0.
    driver("cuInit", unsafe { dr::cuInit(0) })?;
    let mut current: dr::CUcontext = std::ptr::null_mut();
    // SAFETY: `current` is a local out-pointer.
    driver("cuCtxGetCurrent", unsafe {
        dr::cuCtxGetCurrent(&raw mut current)
    })?;
    if current.is_null() {
        // None yet, so no capture is open on this thread: the device's
        // primary context, retained and made current, as the runtime binds
        // it; the retain is the thread's for the process.
        let ordinal = i32::try_from(current_device()?).unwrap_or(0);
        let mut device: dr::CUdevice = 0;
        let mut primary: dr::CUcontext = std::ptr::null_mut();
        // SAFETY: each out-pointer is a local, `ordinal` the runtime's own
        // device for this thread, and `primary` the context just retained.
        unsafe {
            driver("cuDeviceGet", dr::cuDeviceGet(&raw mut device, ordinal))?;
            driver(
                "cuDevicePrimaryCtxRetain",
                dr::cuDevicePrimaryCtxRetain(&raw mut primary, device),
            )?;
            driver("cuCtxSetCurrent", dr::cuCtxSetCurrent(primary))?;
        }
    }
    BOUND.with(|bound| bound.set(true));
    Ok(())
}

/// The driver initialised; `None` where it does not load on this machine or
/// refuses.
pub(crate) fn driver_up() -> Option<()> {
    // SAFETY: probing for the library only tries to load it; no symbol from
    // it is called. (`init` panics where it does not load.)
    if !unsafe { dr::is_culib_present() } {
        return None;
    }
    cudarc::driver::result::init().ok()
}

#[must_use]
pub fn arch() -> Option<&'static str> {
    use dr::CUdevice_attribute as Attr;

    static ARCH: OnceLock<Option<String>> = OnceLock::new();
    ARCH.get_or_init(|| {
        driver_up()?;
        let mut ordinal: i32 = 0;

        // SAFETY: `ordinal` is a local out-pointer.
        let code = unsafe { rt::cudaGetDevice(&raw mut ordinal) };
        if code != rt::cudaError::cudaSuccess {
            return None;
        }
        let mut device: dr::CUdevice = 0;

        // SAFETY: the driver was initialised just above and `device` is a
        // local out-pointer.
        let code = unsafe { dr::cuDeviceGet(&raw mut device, ordinal) };
        if code != dr::CUresult::CUDA_SUCCESS {
            return None;
        }
        let major = attribute(device, Attr::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
        let minor = attribute(device, Attr::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?;
        Some(format!("sm_{major}{minor}"))
    })
    .as_deref()
}

/// What the current device's arch-specific target admits under the NVRTC
/// this process loaded: all false off a device, or when NVRTC is absent.
#[must_use]
pub fn features() -> crate::kernels_cuda::jit::Features {
    let nvrtc = nvrtc::version().unwrap_or(crate::kernels_cuda::jit::Toolchain::ANY);
    crate::kernels_cuda::jit::Features::of(arch().unwrap_or(""), nvrtc)
}

fn attribute(device: dr::CUdevice, which: dr::CUdevice_attribute) -> Option<i32> {
    let mut value: i32 = 0;

    // SAFETY: `value` is a local out-pointer; a bad `device` or attribute
    // comes back as an error code, not a write.
    let code = unsafe { dr::cuDeviceGetAttribute(&raw mut value, which, device) };
    (code == dr::CUresult::CUDA_SUCCESS).then_some(value)
}

#[cfg(test)]
mod tests {
    use super::{
        DiskEntry, decode, decode_batch_cubin, decode_entry, encode, encode_batch_cubin,
        encode_index,
    };

    #[test]
    fn a_damaged_cache_file_is_a_miss() {
        let file = encode("key", b"\x7fELF image", "_Z6kernel");
        assert_eq!(
            decode("key", &file),
            Some((b"\x7fELF image".to_vec(), "_Z6kernel".to_owned()))
        );
        assert_eq!(decode("other", &file), None);
        for at in 0..file.len() {
            let mut torn = file.clone();
            torn[at] ^= 0x01;
            assert_eq!(decode("key", &torn), None, "a flip at byte {at} was loaded");
        }
        assert_eq!(decode("key", &file[..file.len() - 1]), None);
    }

    #[test]
    fn batch_index_and_cubin_roundtrip_and_reject_corruption() {
        let idx = encode_index("k1", "_Z6kernel_m1", 0xdead_beef_cafe_babe);
        assert_eq!(
            decode_entry("k1", &idx),
            Some(DiskEntry::Indexed {
                batch_hash: 0xdead_beef_cafe_babe,
                mangled: "_Z6kernel_m1".to_owned(),
            })
        );
        assert_eq!(decode_entry("other", &idx), None);
        for at in 0..idx.len() {
            let mut torn = idx.clone();
            torn[at] ^= 0x01;
            assert_eq!(decode_entry("k1", &torn), None, "corrupt index at {at}");
        }

        let blob = encode_batch_cubin(b"\x7fELF batched cubin payload");
        assert_eq!(
            decode_batch_cubin(&blob),
            Some(b"\x7fELF batched cubin payload".to_vec())
        );
        for at in 0..blob.len() {
            let mut torn = blob.clone();
            torn[at] ^= 0x01;
            assert_eq!(decode_batch_cubin(&torn), None, "corrupt blob at {at}");
        }
    }

    #[test]
    fn corrupt_batch_cubin_is_repaired_on_rewrite() {
        let dir = std::env::temp_dir().join(format!("pie-batch-cache-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        crate::kernels_cuda::disk::install(Some(&dir));
        let hash = 0x9988_7766_5544_3322u64 ^ u64::from(std::process::id());
        let path = super::batch_cubin_path(hash).expect("disk cache dir must be installed");
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        std::fs::write(&path, b"corrupt_garbage_payload_not_valid_cubin").expect("write corrupt");
        assert_eq!(
            super::read_batch_cubin(hash),
            None,
            "corrupt batch cubin must be rejected on read"
        );
        let payload = b"\x7fELF repaired batch cubin";
        super::write_batch_cubin(hash, payload);
        let got = super::read_batch_cubin(hash);
        let _ = std::fs::remove_file(&path);
        assert_eq!(
            got.as_deref(),
            Some(payload.as_slice()),
            "write_batch_cubin must repair/overwrite a corrupt batch cubin on disk"
        );
    }
}
