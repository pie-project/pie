//! What this process holds of the device its thread is bound to, as the
//! driver counts it: NVML on CUDA, KFD on ROCm. The runtime reports a card's
//! free bytes only through a context, so a reading of the card already holds
//! the context's own; the driver says whose they are.
#![allow(unsafe_code)]

use crate::error::Result;

/// What this process took of the bound device before a load of its own
/// resolved a ceiling: the context and what binding it puts down, which the
/// card counts held and no other process put there. `latch` keeps the
/// reading for the loads after the first, whose process holds an earlier
/// load's bytes too. `None`, said by name, where the driver does not answer
/// for this process: the card's own figure is the load's bound, every
/// byte held on it counted another's.
#[allow(
    clippy::disallowed_methods,
    reason = "each update of the list is one push, never left half-made by a panic"
)]
pub fn before_loads(latch: bool) -> Result<Option<u64>> {
    static TAKEN: std::sync::Mutex<Vec<(i32, u64)>> = std::sync::Mutex::new(Vec::new());
    let device = bound()?;
    let mut taken = TAKEN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(&(_, bytes)) = taken.iter().find(|(of, _)| *of == device) {
        return Ok(Some(bytes));
    }
    let bytes = match held(device) {
        Ok(bytes) => bytes,
        Err(why) => {
            tracing::info!(
                "what this process holds of device {device} is unknown: {why}; the card's \
                 free figure (cudaMemGetInfo) bounds the load, every byte held on it counted \
                 another's"
            );
            return Ok(None);
        }
    };
    if latch {
        taken.push((device, bytes));
    }
    Ok(Some(bytes))
}

/// What the other processes on a device held, as the driver attributes
/// it, when this process's latest load resolved its ceiling. Frozen there,
/// so a room reading after it ([`in_use`]) takes the card's bytes in use
/// less whatever those processes put down since: on one card shared by
/// several processes (the ranks of a group on one GPU) the room, and the
/// rung set a load states from it, would otherwise turn on which rank got
/// how far first. A process alone on its card reads the card as before.
static OTHERS: std::sync::Mutex<Vec<(i32, u64)>> = std::sync::Mutex::new(Vec::new());

/// Freezes what the bound device's other processes hold. Where the driver
/// does not say, nothing is frozen and readings stay the card's own.
#[allow(
    clippy::disallowed_methods,
    reason = "each update of the list is one replace or push, never left half-made by a panic"
)]
pub fn freeze_others() -> Result<()> {
    let device = bound()?;
    let Ok((_, others)) = usage(device) else {
        return Ok(());
    };
    let mut frozen = OTHERS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    match frozen.iter_mut().find(|(of, _)| *of == device) {
        Some(entry) => entry.1 = others,
        None => frozen.push((device, others)),
    }
    Ok(())
}

/// What this process held of a device past its context when its latest
/// load under a stated budget resolved its ceiling: its earlier loads'
/// bytes, which lie outside this load's budget ([`freeze_charged`]).
static EARLIER: std::sync::Mutex<Vec<(i32, u64)>> = std::sync::Mutex::new(Vec::new());

/// Freezes, for a load under a stated budget, what this process holds of
/// the bound device past `before` (its context and what binding it put
/// down, [`before_loads`]): its earlier loads' bytes, outside the budget.
/// Where the driver does not say what this process holds, nothing is
/// frozen and [`charged`] answers nothing.
#[allow(
    clippy::disallowed_methods,
    reason = "each update of the list is one replace or push, never left half-made by a panic"
)]
pub fn freeze_charged(before: u64) -> Result<()> {
    let device = bound()?;
    let Ok(own) = held(device) else {
        return Ok(());
    };
    let earlier = own.saturating_sub(before);
    let mut frozen = EARLIER
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    match frozen.iter_mut().find(|(of, _)| *of == device) {
        Some(entry) => entry.1 = earlier,
        None => frozen.push((device, earlier)),
    }
    Ok(())
}

/// The bytes of the bound device the latest load under a stated budget has
/// against it: what this process holds now, as the driver attributes it,
/// less its earlier loads' ([`freeze_charged`]); its context is the
/// budget's. `None` where nothing was frozen or the driver does not answer
/// now: the room is then read off the card ([`in_use`]).
#[allow(
    clippy::disallowed_methods,
    reason = "the list is only read here; an update is one replace or push"
)]
#[must_use]
pub fn charged() -> Option<u64> {
    let device = bound().ok()?;
    let earlier = EARLIER
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
        .find(|(of, _)| *of == device)
        .map(|&(_, earlier)| earlier)?;
    let own = held(device).ok()?;
    Some(own.saturating_sub(earlier))
}

/// The bytes of the bound device a room reading counts in use: the card's
/// (`total - free`), less what its other processes put down since the
/// ceiling was resolved ([`counted`], against [`freeze_others`]). The
/// card's own figure where nothing was frozen or the driver does not answer
/// now. A load under a stated budget reads its room by [`charged`] instead,
/// no other process's figure in it.
#[allow(
    clippy::disallowed_methods,
    reason = "the list is only read here; an update is one replace or push"
)]
#[must_use]
pub fn in_use(free: u64, total: u64) -> u64 {
    let card = total.saturating_sub(free);
    let Ok(device) = bound() else {
        return card;
    };
    let frozen = OTHERS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
        .find(|(of, _)| *of == device)
        .map(|&(_, others)| others);
    let (Some(frozen), Ok((_, others))) = (frozen, usage(device)) else {
        return card;
    };
    counted(card, frozen, others)
}

/// Of the `card` bytes in use, what a room reading of the whole card counts:
/// those less what the other processes put down since the ceiling was
/// resolved (they held `frozen` then, and `others` now). What they gave
/// back since is the load's to take.
fn counted(card: u64, frozen: u64, others: u64) -> u64 {
    card.saturating_sub(others.saturating_sub(frozen))
}

/// What this process holds of the bound device as the driver attributes it,
/// for a difference of two readings: what a capture took. Where the driver
/// does not say, the card's bytes in use, which another process sharing the
/// card moves too. Never the card's less the others': read one after the
/// other, what a neighbour puts down between the two is this process's, and
/// on a card five processes shared a speech model's bodies of 4 MiB weighed 23.
#[must_use]
pub fn used_now() -> Option<u64> {
    #[cfg(feature = "device")]
    {
        if let Some(own) = bound().ok().and_then(|device| held(device).ok()) {
            return Some(own);
        }
        let (free, total) = crate::device::card::memory().ok()?;
        Some(total.saturating_sub(free))
    }
    #[cfg(not(feature = "device"))]
    {
        None
    }
}

/// The reader that says what this process holds of a device: the
/// management library on CUDA, the kernel driver's process list on ROCm.
pub const READER: &str = if cfg!(feature = "rocm") {
    "KFD (/sys/class/kfd/kfd/proc)"
} else if cfg!(windows) {
    "NVML (nvml.dll)"
} else {
    "NVML (libnvidia-ml.so.1)"
};

/// Why the driver does not say what this process holds of a device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Unread {
    /// The reader is not there: the library is not installed or does not
    /// start, or the kernel driver exposes no process list.
    Missing(String),
    /// The reader answers, but this process's pid is not among those it
    /// lists: it runs in another pid namespace than the driver's (a
    /// container), whose pids the driver lists.
    NotListed(u32),
    /// The reader lists this process without its usage: under WDDM the
    /// driver keeps it, not the management library.
    NotAvailable,
    /// The reader was asked and failed.
    Failed(String),
    /// This build has no reader.
    NoReader,
}

impl std::fmt::Display for Unread {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Unread::Missing(why) => write!(f, "{READER} is missing: {why}"),
            Unread::NotListed(pid) => write!(
                f,
                "{READER} lists no process {pid}: this process runs in another pid \
                 namespace than the driver's (a container), whose pids it lists"
            ),
            Unread::NotAvailable => write!(
                f,
                "{READER} lists this process without its usage (NVML_VALUE_NOT_AVAILABLE, \
                 as under WDDM)"
            ),
            Unread::Failed(why) => write!(f, "{READER} was asked and failed: {why}"),
            Unread::NoReader => write!(f, "this build reads no driver's process usage"),
        }
    }
}

/// The device this thread is bound to.
fn bound() -> Result<i32> {
    #[cfg(feature = "device")]
    {
        use crate::device::rt;

        let mut device: i32 = 0;
        // SAFETY: a live local; the call only writes it.
        let asked = unsafe { rt::cudaGetDevice(&raw mut device) };
        crate::device::ctx::check("cudaGetDevice", asked)?;
        Ok(device)
    }
    #[cfg(not(feature = "device"))]
    {
        Err(crate::error::Fault::Runtimeless)
    }
}

/// The bytes of `device` the management library counts as this process's.
#[cfg(all(feature = "cuda", any(unix, windows)))]
fn usage(device: i32) -> std::result::Result<(u64, u64), Unread> {
    use crate::device::rt;
    use core::ffi::{c_char, c_int, c_uint, c_void};

    /// `nvmlProcessInfo_t`.
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Process {
        pid: c_uint,
        used: u64,
        gpu_instance: c_uint,
        compute_instance: c_uint,
    }
    type ByBus = unsafe extern "C" fn(*const c_char, *mut *mut c_void) -> c_int;
    type Processes = unsafe extern "C" fn(*mut c_void, *mut c_uint, *mut Process) -> c_int;
    /// `NVML_VALUE_NOT_AVAILABLE`.
    const UNKNOWN: u64 = u64::MAX;

    /// The library's symbol `name`, null where it has none.
    #[cfg(unix)]
    unsafe fn open() -> Option<impl Fn(&core::ffi::CStr) -> Option<*mut c_void>> {
        // SAFETY: the name is NUL-terminated; the library stays loaded for
        // the process's life.
        let library = unsafe { libc::dlopen(c"libnvidia-ml.so.1".as_ptr(), libc::RTLD_NOW) };
        (!library.is_null()).then_some({
            move |name: &core::ffi::CStr| {
                // SAFETY: a live handle and a NUL-terminated name.
                let at = unsafe { libc::dlsym(library, name.as_ptr()) };
                (!at.is_null()).then_some(at)
            }
        })
    }
    #[cfg(windows)]
    unsafe fn open() -> Option<impl Fn(&core::ffi::CStr) -> Option<*mut c_void>> {
        use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryA};
        // SAFETY: the name is NUL-terminated; the library stays loaded for
        // the process's life (the driver puts it in System32).
        let library = unsafe { LoadLibraryA(c"nvml.dll".as_ptr().cast()) };
        (!library.is_null()).then_some({
            move |name: &core::ffi::CStr| {
                // SAFETY: a live module and a NUL-terminated name.
                unsafe { GetProcAddress(library, name.as_ptr().cast()) }.map(|at| at as *mut c_void)
            }
        })
    }

    static LIBRARY: std::sync::OnceLock<std::result::Result<(ByBus, Processes), &'static str>> =
        std::sync::OnceLock::new();
    let library = *LIBRARY.get_or_init(|| {
        // SAFETY: each symbol is null-checked before it is read as the
        // function the library documents under that name.
        unsafe {
            let symbol = open().ok_or("the library does not load")?;
            let init = symbol(c"nvmlInit_v2").ok_or("it has no nvmlInit_v2")?;
            let by_bus = symbol(c"nvmlDeviceGetHandleByPciBusId_v2")
                .ok_or("it has no nvmlDeviceGetHandleByPciBusId_v2")?;
            let processes = symbol(c"nvmlDeviceGetComputeRunningProcesses_v3")
                .ok_or("it has no nvmlDeviceGetComputeRunningProcesses_v3")?;
            let init: unsafe extern "C" fn() -> c_int = core::mem::transmute(init);
            if init() != 0 {
                return Err("nvmlInit_v2 refused");
            }
            Ok((
                core::mem::transmute::<*mut c_void, ByBus>(by_bus),
                core::mem::transmute::<*mut c_void, Processes>(processes),
            ))
        }
    });
    let (by_bus, processes) = library.map_err(|why| Unread::Missing(why.to_string()))?;

    let mut bus = [0 as c_char; 32];
    let mut handle: *mut c_void = core::ptr::null_mut();
    let mut listed = [Process {
        pid: 0,
        used: 0,
        gpu_instance: 0,
        compute_instance: 0,
    }; 256];
    let mut count = listed.len() as c_uint;
    // SAFETY: `bus` is written within its length and NUL-terminated by the
    // runtime; `handle` and `count` are live locals; `listed` holds `count`
    // entries of the library's layout.
    unsafe {
        let asked = rt::cudaDeviceGetPCIBusId(bus.as_mut_ptr(), bus.len() as c_int, device);
        if asked != rt::cudaError::cudaSuccess {
            return Err(Unread::Failed(format!(
                "device {device}'s PCI bus id: {asked:?}"
            )));
        }
        let code = by_bus(bus.as_ptr(), &raw mut handle);
        if code != 0 {
            return Err(Unread::Failed(format!(
                "nvmlDeviceGetHandleByPciBusId_v2 answered {code}"
            )));
        }
        let code = processes(handle, &raw mut count, listed.as_mut_ptr());
        if code != 0 {
            return Err(Unread::Failed(format!(
                "nvmlDeviceGetComputeRunningProcesses_v3 answered {code}"
            )));
        }
    }
    let own = std::process::id();
    let listed = &listed[..(count as usize).min(listed.len())];
    let process = listed
        .iter()
        .find(|process| process.pid == own)
        .ok_or(Unread::NotListed(own))?;
    if process.used == UNKNOWN {
        return Err(Unread::NotAvailable);
    }
    let others = listed
        .iter()
        .filter(|p| p.pid != own && p.used != UNKNOWN)
        .map(|p| p.used)
        .sum();
    Ok((process.used, others))
}

/// The bytes of the bound device KFD counts as this process's: every
/// allocation it holds there, the driver's own for its queues among them
/// ([`crate::kernels_cuda::hip::kfd::process_vram`] reads the device the thread is
/// bound to, which [`bound`] named).
#[cfg(feature = "rocm")]
fn usage(_device: i32) -> std::result::Result<(u64, u64), Unread> {
    use crate::kernels_cuda::hip::kfd;
    if let Some(bytes) = kfd::process_vram() {
        return Ok((bytes, kfd::others_vram().unwrap_or(0)));
    }
    let processes = std::path::Path::new(kfd::PROCESSES);
    let own = std::process::id();
    Err(if !processes.is_dir() {
        Unread::Missing(format!("{} is not there", kfd::PROCESSES))
    } else if !processes.join(own.to_string()).is_dir() {
        Unread::NotListed(own)
    } else {
        Unread::Failed("this process's vram count for the bound device is not readable".to_string())
    })
}

#[cfg(not(any(all(feature = "cuda", any(unix, windows)), feature = "rocm")))]
fn usage(_device: i32) -> std::result::Result<(u64, u64), Unread> {
    Err(Unread::NoReader)
}

/// The bytes of `device` the driver counts as this process's.
fn held(device: i32) -> std::result::Result<u64, Unread> {
    usage(device).map(|(own, _)| own)
}

#[cfg(test)]
mod tests {
    use super::counted;

    const MIB: u64 = 1 << 20;

    #[test]
    fn a_load_of_the_whole_card_takes_what_others_gave_back() {
        let counted = |others| counted(MIB + others, 8 * MIB, others);
        assert_eq!(counted(8 * MIB), 9 * MIB);
        assert_eq!(counted(2 * MIB), 3 * MIB, "given back");
        assert_eq!(counted(12 * MIB), 9 * MIB, "put down since");
    }
}
