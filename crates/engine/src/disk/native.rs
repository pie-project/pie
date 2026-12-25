//! Slot files on the host's filesystem.

use std::fs::{File, OpenOptions};
use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering};

use super::{Room, SlotFile, geometry};

impl SlotFile {
    /// `dir/<name>` (`r<rank>.kv`, `r<rank>.rs`) with as many slots of
    /// `slot_bytes` as `budget` holds; `None` when that is none. The path is unlinked once the file
    /// is open and locked: what it holds means nothing to the next run, and
    /// the space comes back when the process exits, however it exits. The
    /// lock covers the moment before the unlink, so two servers never share
    /// one file.
    pub fn open(dir: &Path, name: &str, slot_bytes: u64, budget: u64) -> io::Result<Option<Self>> {
        let Some((file, stride, slots)) = Self::locked(dir, name, slot_bytes, budget)? else {
            return Ok(None);
        };
        std::fs::remove_file(dir.join(name))?;
        Self::reserve(&file, dir, name, slots, stride)?;
        Ok(Some(Self {
            file,
            stride,
            slots,
        }))
    }

    /// The file at `dir/<name>`, open and locked, with the slots `budget`
    /// holds; `None` when that is none.
    fn locked(
        dir: &Path,
        name: &str,
        slot_bytes: u64,
        budget: u64,
    ) -> io::Result<Option<(File, usize, u32)>> {
        let Some((stride, slots)) = geometry(slot_bytes, budget)? else {
            return Ok(None);
        };
        std::fs::create_dir_all(dir)?;
        let path = dir.join(name);
        let file = open_direct(&path)?;
        file.try_lock().map_err(|_| {
            io::Error::other(format!(
                "{} is in use by another server; give this one its own `[engine.memory] disk_path`",
                path.display()
            ))
        })?;
        Ok(Some((file, stride, slots)))
    }

    /// The file's length set, sparse: its budget is a ceiling, its blocks
    /// written as slots are, never reserved up front (a tier derived to all
    /// the free disk left none for logs or other processes). A write that
    /// finds the disk full fails that copy by name. A filesystem that keeps
    /// no holes lays it whole, so there it must fit what is available.
    fn reserve(file: &File, dir: &Path, name: &str, slots: u32, stride: usize) -> io::Result<()> {
        let bytes = u64::from(slots) * stride as u64;
        // What an older run left in it goes first.
        empty(file)?;
        if keeps_holes(dir)? {
            mark_sparse(file)?;
        } else {
            let available = read_room(dir).map_err(io::Error::other)?.for_us();
            fits_whole(&dir.join(name), bytes, available)?;
        }
        file.set_len(bytes)
    }
}

/// Whether a slot file of `bytes`, laid whole, fits the `available` bytes;
/// refused by name when not.
fn fits_whole(path: &Path, bytes: u64, available: u64) -> io::Result<()> {
    if bytes <= available {
        return Ok(());
    }
    // Not `StorageFull`: no copy found the tier full, the load states more
    // than the volume has.
    Err(io::Error::other(format!(
        "{}: the filesystem keeps no holes, so the slot file is laid whole: {bytes} bytes asked, \
         {available} available; state a smaller `[engine.memory] budget_disk` or another \
         `disk_path`",
        path.display()
    )))
}

/// The length the probe file is set to: past any filesystem's allocation
/// unit, so one that keeps holes takes less of it.
const PROBE_BYTES: u64 = 4 << 20;

/// Whether the filesystem under `dir` keeps holes: a probe file, set long
/// and never written, takes less than its length.
fn keeps_holes(dir: &Path) -> io::Result<bool> {
    static PROBES: AtomicU32 = AtomicU32::new(0);
    let path = dir.join(format!(
        ".pie-holes-{}-{}",
        std::process::id(),
        PROBES.fetch_add(1, Ordering::Relaxed)
    ));
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&path)?;
    std::fs::remove_file(&path)?;
    if mark_sparse(&file).is_err() {
        return Ok(false);
    }
    match file.set_len(PROBE_BYTES) {
        // Laid whole, and not even that fits.
        Err(error) if error.kind() == io::ErrorKind::StorageFull => Ok(false),
        set => {
            set?;
            Ok(allocated(&file)? < PROBE_BYTES)
        }
    }
}

/// Gives back every byte `file` takes.
#[cfg(not(windows))]
fn empty(file: &File) -> io::Result<()> {
    file.set_len(0)
}

/// Gives back every byte `file` takes: NTFS keeps what a shorter length
/// leaves allocated until the file closes, so the allocation is set too.
#[cfg(windows)]
#[allow(unsafe_code)]
fn empty(file: &File) -> io::Result<()> {
    use std::os::windows::io::{AsRawHandle, RawHandle};

    const FILE_ALLOCATION_INFO: i32 = 5;
    unsafe extern "system" {
        fn SetFileInformationByHandle(
            file: RawHandle,
            class: i32,
            info: *const i64,
            bytes: u32,
        ) -> i32;
    }
    file.set_len(0)?;
    let allocation = 0i64;
    // SAFETY: the handle is open for the call, and `FILE_ALLOCATION_INFO`
    // is one 64-bit integer, owned here.
    let ok = unsafe {
        SetFileInformationByHandle(
            file.as_raw_handle(),
            FILE_ALLOCATION_INFO,
            &raw const allocation,
            size_of::<i64>() as u32,
        )
    };
    if ok == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Makes unwritten ranges of `file` holes: NTFS allocates what a length
/// covers unless the file is sparse; other platforms' filesystems decide
/// alone.
#[cfg(not(windows))]
#[allow(clippy::unnecessary_wraps)]
fn mark_sparse(_file: &File) -> io::Result<()> {
    Ok(())
}

#[cfg(windows)]
#[allow(unsafe_code)]
fn mark_sparse(file: &File) -> io::Result<()> {
    use std::os::windows::io::{AsRawHandle, RawHandle};

    const FSCTL_SET_SPARSE: u32 = 0x0009_00C4;
    unsafe extern "system" {
        fn DeviceIoControl(
            device: RawHandle,
            code: u32,
            input: *const u8,
            input_bytes: u32,
            output: *mut u8,
            output_bytes: u32,
            returned: *mut u32,
            overlapped: *mut u8,
        ) -> i32;
    }
    let mut returned = 0u32;
    // SAFETY: the handle is open for the call and not overlapped; no input
    // sets the file sparse, and `returned` is a plain integer owned here.
    let ok = unsafe {
        DeviceIoControl(
            file.as_raw_handle(),
            FSCTL_SET_SPARSE,
            std::ptr::null(),
            0,
            std::ptr::null_mut(),
            0,
            &raw mut returned,
            std::ptr::null_mut(),
        )
    };
    if ok == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// The bytes `file` takes on its disk.
#[cfg(unix)]
fn allocated(file: &File) -> io::Result<u64> {
    use std::os::unix::fs::MetadataExt;
    Ok(file.metadata()?.blocks() * 512)
}

#[cfg(windows)]
#[allow(unsafe_code)]
fn allocated(file: &File) -> io::Result<u64> {
    use std::os::windows::io::{AsRawHandle, RawHandle};

    /// `FILE_STANDARD_INFO`.
    #[repr(C)]
    #[derive(Default)]
    struct Standard {
        allocation: i64,
        end: i64,
        links: u32,
        delete_pending: u8,
        directory: u8,
    }
    const FILE_STANDARD_INFO: i32 = 1;
    unsafe extern "system" {
        fn GetFileInformationByHandleEx(
            file: RawHandle,
            class: i32,
            info: *mut Standard,
            bytes: u32,
        ) -> i32;
    }
    let mut info = Standard::default();
    // SAFETY: the handle is open for the call, and `info` is the class's
    // struct with its own size.
    let ok = unsafe {
        GetFileInformationByHandleEx(
            file.as_raw_handle(),
            FILE_STANDARD_INFO,
            &raw mut info,
            size_of::<Standard>() as u32,
        )
    };
    if ok == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(u64::try_from(info.allocation).unwrap_or(0))
}

#[cfg(not(any(unix, windows)))]
fn allocated(_file: &File) -> io::Result<u64> {
    Err(io::Error::other(
        "this platform states no allocated size of a file",
    ))
}

/// The room under `dir` (its nearest existing ancestor): the free space
/// and the platform's own reserve within it ([`Room`]). Nothing when the
/// filesystem does not say, or keeps no holes ([`Room::laid_whole`]).
#[must_use]
pub fn room(dir: &Path) -> Room {
    let Some(at) = dir.ancestors().find(|path| path.exists()) else {
        return Room::unstated(&format!("no part of {} exists", dir.display()));
    };
    let room = match read_room(at) {
        Ok(room) => room,
        Err(why) => return Room::unstated(&why),
    };
    match keeps_holes(at) {
        Ok(true) => room,
        Ok(false) => Room::laid_whole(room.free),
        Err(error) => Room::unstated(&format!("probing {} for holes: {error}", at.display())),
    }
}

#[cfg(all(unix, not(target_os = "android")))]
fn read_room(at: &Path) -> Result<Room, String> {
    let stat = rustix::fs::statvfs(at).map_err(|error| format!("statvfs: {error}"))?;
    Ok(Room::statvfs(
        stat.f_blocks.saturating_mul(stat.f_frsize),
        stat.f_bfree.saturating_mul(stat.f_frsize),
        stat.f_bavail.saturating_mul(stat.f_frsize),
    ))
}

/// The global settings as the settings provider keeps them; readable only
/// to a process the platform lets read them (a text file before Android
/// 12, binary ABX since), else AOSP's defaults stand.
#[cfg(target_os = "android")]
const ANDROID_GLOBAL_SETTINGS: &str = "/data/system/users/0/settings_global.xml";

#[cfg(target_os = "android")]
fn read_room(at: &Path) -> Result<Room, String> {
    let stat = rustix::fs::statvfs(at).map_err(|error| format!("statvfs: {error}"))?;
    let settings = std::fs::read_to_string(ANDROID_GLOBAL_SETTINGS).ok();
    Ok(Room::android(
        stat.f_blocks.saturating_mul(stat.f_frsize),
        stat.f_bfree.saturating_mul(stat.f_frsize),
        stat.f_bavail.saturating_mul(stat.f_frsize),
        &super::LowStorage::from_settings(settings.as_deref()),
    ))
}

#[cfg(windows)]
#[allow(unsafe_code)]
fn read_room(at: &Path) -> Result<Room, String> {
    use std::os::windows::ffi::OsStrExt;

    unsafe extern "system" {
        fn GetDiskFreeSpaceExW(
            directory: *const u16,
            available_to_caller: *mut u64,
            total: *mut u64,
            total_free: *mut u64,
        ) -> i32;
    }
    let wide: Vec<u16> = at.as_os_str().encode_wide().chain([0]).collect();
    let (mut available, mut total, mut free) = (0u64, 0u64, 0u64);
    // SAFETY: `wide` is a NUL-terminated UTF-16 path that outlives the call;
    // the three out-parameters are plain integers owned here.
    let ok = unsafe {
        GetDiskFreeSpaceExW(
            wide.as_ptr(),
            &raw mut available,
            &raw mut total,
            &raw mut free,
        )
    };
    if ok == 0 {
        return Err(format!(
            "GetDiskFreeSpaceExW: {}",
            io::Error::last_os_error()
        ));
    }
    Ok(Room::windows(total, free, available))
}

#[cfg(not(any(unix, windows)))]
fn read_room(_at: &Path) -> Result<Room, String> {
    Err("this platform states no free space".to_string())
}

#[cfg(target_os = "linux")]
fn open_direct(path: &Path) -> io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;
    let open = |flags| {
        OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .custom_flags(flags)
            .open(path)
    };
    // tmpfs and some overlays refuse O_DIRECT; the page cache then serves.
    match open(rustix::fs::OFlags::DIRECT.bits() as i32) {
        Err(error) if error.raw_os_error() == Some(rustix::io::Errno::INVAL.raw_os_error()) => {
            open(0)
        }
        opened => opened,
    }
}

#[cfg(not(target_os = "linux"))]
fn open_direct(path: &Path) -> io::Result<File> {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)?;
    #[cfg(target_vendor = "apple")]
    rustix::fs::fcntl_nocache(&file, true)?;
    Ok(file)
}

#[cfg(test)]
mod tests {
    use super::super::{Aligned, SlotFile};
    use super::*;

    #[test]
    fn a_slot_reads_back_what_was_written_and_each_server_has_its_own_file() {
        let dir = std::env::temp_dir().join(format!("pie-slot-file-{}", std::process::id()));
        let file = SlotFile::open(&dir, "r0.kv", 5000, 4 * 8192)
            .unwrap()
            .unwrap();
        assert_eq!((file.slots(), file.stride()), (4, 8192));
        let mut stage = Aligned::zeroed(8192);
        stage
            .as_mut_slice()
            .iter_mut()
            .enumerate()
            .for_each(|(i, b)| *b = i as u8);
        file.write(3, stage.as_slice()).unwrap();
        let other = SlotFile::open(&dir, "r0.kv", 5000, 4 * 8192)
            .unwrap()
            .unwrap();
        other.write(3, Aligned::zeroed(8192).as_slice()).unwrap();
        let mut back = Aligned::zeroed(8192);
        file.read(3, back.as_mut_slice()).unwrap();
        assert_eq!(back.as_slice(), stage.as_slice());
        assert!(file.read(4, back.as_mut_slice()).is_err());
        drop(file);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_file_laid_whole_past_the_available_bytes_is_refused_by_name() {
        let path = Path::new("somewhere/r0.kv");
        fits_whole(path, 10, 10).unwrap();
        let refused = fits_whole(path, 11, 10).unwrap_err();
        assert_ne!(refused.kind(), io::ErrorKind::StorageFull);
        let why = refused.to_string();
        for part in ["r0.kv", "11 bytes asked", "10 available"] {
            assert!(why.contains(part), "{why}");
        }
        assert_eq!(Room::laid_whole(50).for_us(), 0);
    }

    #[cfg(unix)]
    #[test]
    fn rewriting_every_slot_keeps_the_file_within_its_budget_and_it_leaves_no_path() {
        use std::os::unix::fs::MetadataExt;
        let dir = std::env::temp_dir().join(format!("pie-slot-budget-{}", std::process::id()));
        let path = dir.join("r0.kv");
        let budget = 64 * 8192;
        let file = SlotFile::open(&dir, "r0.kv", 8192, budget)
            .unwrap()
            .unwrap();
        assert!(!path.exists(), "the slot file outlives its process");
        let used = || file.file.metadata().unwrap().blocks() * 512;
        let stage = Aligned::zeroed(file.stride());
        for _ in 0..3 {
            for slot in 0..file.slots() {
                file.write(slot, stage.as_slice()).unwrap();
            }
            // The filesystem's own block for the file's extents counts too.
            assert!(
                used() <= budget + crate::disk::ALIGN as u64,
                "{} bytes on disk for a budget of {budget}",
                used()
            );
        }
        drop(file);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
