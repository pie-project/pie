#![allow(unsafe_code)]
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::plan::{LoadPlan, SourceExtent, StorageInstr};

pub fn release(file: &std::fs::File, offset: u64, len: u64) {
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        // SAFETY: `fallocate` only changes the allocation of the range it is
        // given on a file descriptor the caller owns; it writes no memory.
        // Within the range, whole blocks are deallocated and partial ones are
        // zeroed, so no byte outside `offset..offset + len` is touched --
        // which is what lets a caller release a range whose neighbours have
        // not been read yet. `KEEP_SIZE` is redundant with `PUNCH_HOLE`, which
        // never moves the end of the file, and is passed because the manual
        // requires the pair.
        unsafe {
            libc::fallocate(
                file.as_raw_fd(),
                libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE,
                offset as libc::off_t,
                len as libc::off_t,
            );
        }
    }
    #[cfg(target_os = "macos")]
    {
        use std::os::fd::AsRawFd;
        let block = match file.metadata() {
            Ok(metadata) => {
                use std::os::unix::fs::MetadataExt;
                let reported = metadata.blksize();
                if reported > 0 { reported } else { 4096 }
            }
            Err(_) => 4096,
        };
        let start = offset.div_ceil(block) * block;
        let end = (offset + len) / block * block;
        if end > start {
            let mut hole = libc::fpunchhole_t {
                fp_flags: 0,
                reserved: 0,
                fp_offset: start as libc::off_t,
                fp_length: (end - start) as libc::off_t,
            };
            // SAFETY: `F_PUNCHHOLE` reads the `fpunchhole_t` this call owns and
            // deallocates the range it names on a descriptor the caller owns;
            // it writes no memory of ours and never moves the file's end. The
            // range is block-aligned and rounded inward, so it lies strictly
            // within `offset..offset + len`.
            unsafe {
                libc::fcntl(file.as_raw_fd(), libc::F_PUNCHHOLE, &raw mut hole);
            }
        }
    }
    #[cfg(windows)]
    {
        release_windows(file, offset, len);
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
    {
        let _ = (file, offset, len);
    }
}

/// NTFS deallocates a zeroed range only in a sparse file, so the file is
/// marked sparse first (idempotent), then the range is zeroed. A handle
/// without write access refuses both, and the range simply stays allocated,
/// as it would on a platform with no release at all.
#[cfg(windows)]
fn release_windows(file: &std::fs::File, offset: u64, len: u64) {
    use std::os::windows::io::{AsRawHandle, RawHandle};

    const FSCTL_SET_SPARSE: u32 = 0x0009_00C4;
    const FSCTL_SET_ZERO_DATA: u32 = 0x0009_80C8;
    #[repr(C)]
    struct ZeroData {
        file_offset: i64,
        beyond_final_zero: i64,
    }
    unsafe extern "system" {
        fn DeviceIoControl(
            device: RawHandle,
            code: u32,
            input: *const core::ffi::c_void,
            input_bytes: u32,
            output: *mut core::ffi::c_void,
            output_bytes: u32,
            returned: *mut u32,
            overlapped: *mut core::ffi::c_void,
        ) -> i32;
    }
    let (Ok(start), Ok(end)) = (i64::try_from(offset), i64::try_from(offset + len)) else {
        return;
    };
    let handle = file.as_raw_handle();
    let mut returned = 0u32;
    // SAFETY: the handle is open for the call and not overlapped; no input
    // sets the file sparse, and `returned` is a plain integer owned here.
    let sparse = unsafe {
        DeviceIoControl(
            handle,
            FSCTL_SET_SPARSE,
            std::ptr::null(),
            0,
            std::ptr::null_mut(),
            0,
            &raw mut returned,
            std::ptr::null_mut(),
        )
    };
    if sparse == 0 {
        return;
    }
    let zero = ZeroData {
        file_offset: start,
        beyond_final_zero: end,
    };
    // SAFETY: `zero` is a live `FILE_ZERO_DATA_INFORMATION` this call owns
    // and reads only; zeroing touches no byte outside `offset..offset + len`
    // and never moves the file's end.
    unsafe {
        DeviceIoControl(
            handle,
            FSCTL_SET_ZERO_DATA,
            (&raw const zero).cast(),
            std::mem::size_of::<ZeroData>() as u32,
            std::ptr::null_mut(),
            0,
            &raw mut returned,
            std::ptr::null_mut(),
        );
    }
}

type Range = (u64, u64);

#[derive(Debug, Default)]
struct FileReads {
    reads: Vec<Range>,
    blocked: Vec<Range>,
    longest: u64,
    longest_blocked: u64,
}

#[derive(Debug, Default)]
pub struct SourceLedger {
    by_file: HashMap<PathBuf, FileReads>,
    sorted: bool,
}

impl SourceLedger {
    #[must_use]
    pub fn of(plan: &LoadPlan, base: &Path) -> Self {
        let mut ledger = Self::default();
        let paths: HashMap<u32, PathBuf> = plan
            .files
            .iter()
            .map(|file| {
                let path = PathBuf::from(&file.path);
                let path = if path.is_absolute() {
                    path
                } else {
                    base.join(path)
                };
                (file.id.0, path)
            })
            .collect();

        let mut runs: HashMap<u32, usize> = HashMap::new();
        for id in &plan.schedule {
            *runs.entry(id.0).or_default() += 1;
        }
        for instr in &plan.instrs {
            let (id, source) = match instr {
                StorageInstr::ExtentWrite { id, source, .. }
                | StorageInstr::BulkExtentWrite { id, source, .. }
                | StorageInstr::GatherWrite { id, source, .. } => (id, Some(source)),
                StorageInstr::TileMap { id, source, .. } => (id, source.as_ref()),
                _ => continue,
            };
            let Some(source) = source else { continue };
            let Some(path) = paths.get(&source.file_id.0) else {
                continue;
            };
            let Some(range) = physical_range(source) else {
                continue;
            };
            let times = runs.get(&id.0).copied().unwrap_or(1).max(1);
            let entry = ledger.file_mut(path);
            for _ in 0..times {
                entry.reads.push(range);
            }
            entry.longest = entry.longest.max(range.1 - range.0);
        }

        for instr in &plan.instrs {
            let StorageInstr::TileMap { transform, .. } = instr else {
                continue;
            };
            let Some(metadata_source) = transform.metadata_source else {
                continue;
            };
            let Some(decl) = plan.sources.iter().find(|decl| decl.id == metadata_source) else {
                continue;
            };
            let Some(path) = paths.get(&decl.file_id.0) else {
                continue;
            };
            let range = (decl.file_offset, decl.file_offset + decl.span_bytes);
            let entry = ledger.file_mut(path);
            entry.blocked.push(range);
            entry.longest_blocked = entry.longest_blocked.max(decl.span_bytes);
        }
        ledger.sort();
        ledger
    }

    pub fn also_read(&mut self, path: &Path, offset: u64, len: u64) {
        if len == 0 {
            return;
        }
        let entry = self.file_mut(path);
        entry.reads.push((offset, offset + len));
        entry.longest = entry.longest.max(len);
        self.sorted = false;
    }

    #[must_use]
    pub fn last_read(&self, path: &Path, offset: u64, len: u64) -> bool {
        if len == 0 {
            return false;
        }
        debug_assert!(self.sorted, "ask `sort` before `last_read`");
        let Some(entry) = self.by_file.get(&canonical(path)) else {
            return false;
        };
        let (start, end) = (offset, offset + len);
        if overlaps(&entry.blocked, entry.longest_blocked, start, end) > 0 {
            return false;
        }
        let mut covering = 0usize;
        let mut touching = 0usize;
        for &(read_start, read_end) in window(&entry.reads, entry.longest, start, end) {
            if read_start < end && read_end > start {
                touching += 1;
                if read_start <= start && read_end >= end {
                    covering += 1;
                }
            }
        }
        touching == 1 && covering == 1
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.by_file.is_empty()
    }

    pub fn sort(&mut self) {
        for entry in self.by_file.values_mut() {
            entry.reads.sort_unstable();
            entry.blocked.sort_unstable();
        }
        self.sorted = true;
    }

    fn file_mut(&mut self, path: &Path) -> &mut FileReads {
        self.by_file.entry(canonical(path)).or_default()
    }
}

pub(crate) fn physical_range(source: &SourceExtent) -> Option<Range> {
    let mut normalized = source.stride.clone();
    let base_offset = normalized.base_offset;
    normalized.base_offset = 0;
    let len = crate::executor::walk::physical_source_bytes(&normalized).ok()?;
    if len == 0 {
        return None;
    }
    let start = source.file_offset.checked_add(base_offset)?;
    Some((start, start.checked_add(len)?))
}

fn window(ranges: &[Range], longest: u64, start: u64, end: u64) -> &[Range] {
    let floor = start.saturating_sub(longest);
    let from = ranges.partition_point(|(range_start, _)| *range_start < floor);
    let rest = &ranges[from..];
    let to = rest.partition_point(|(range_start, _)| *range_start < end);
    &rest[..to]
}

fn overlaps(ranges: &[Range], longest: u64, start: u64, end: u64) -> usize {
    window(ranges, longest, start, end)
        .iter()
        .filter(|(range_start, range_end)| *range_start < end && *range_end > start)
        .count()
}

fn canonical(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

#[cfg(test)]
mod tests {
    use std::io::{Read, Seek, SeekFrom, Write};

    /// A released range reads back as zeros, the bytes around it are kept,
    /// and on Windows the file gives the range's blocks back to the disk.
    #[test]
    fn a_released_range_reads_zero_and_its_neighbours_stay() {
        const MIB: usize = 1 << 20;
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("spool");
        let mut file = std::fs::File::options()
            .create_new(true)
            .read(true)
            .write(true)
            .open(&path)
            .expect("a spool opens");
        file.write_all(&vec![0x5Au8; 8 * MIB])
            .expect("the spool fills");
        file.sync_all().expect("the spool lands");

        super::release(&file, MIB as u64, 6 * MIB as u64);

        let mut back = Vec::new();
        file.seek(SeekFrom::Start(0)).expect("seek");
        file.read_to_end(&mut back).expect("the spool reads");
        assert_eq!(back.len(), 8 * MIB, "a release never moves the end");
        assert!(back[..MIB].iter().all(|b| *b == 0x5A), "the head is kept");
        assert!(
            back[7 * MIB..].iter().all(|b| *b == 0x5A),
            "the tail is kept"
        );
        #[cfg(any(target_os = "linux", windows))]
        assert!(
            back[MIB..7 * MIB].iter().all(|b| *b == 0),
            "the released range reads zero"
        );
        #[cfg(windows)]
        assert!(
            allocated(&path) < 4 * MIB as u64,
            "the released range left the disk: {} bytes still held",
            allocated(&path)
        );
    }

    #[cfg(windows)]
    #[allow(unsafe_code)]
    fn allocated(path: &std::path::Path) -> u64 {
        use std::os::windows::ffi::OsStrExt;
        unsafe extern "system" {
            fn GetCompressedFileSizeW(name: *const u16, high: *mut u32) -> u32;
        }
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        let mut high = 0u32;
        // SAFETY: `wide` is a NUL-terminated path this call reads; `high` is
        // a plain integer owned here.
        let low = unsafe { GetCompressedFileSizeW(wide.as_ptr(), &raw mut high) };
        (u64::from(high) << 32) | u64::from(low)
    }
}
