#![allow(unsafe_code)]
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::error::{Fault, Result};

#[must_use]
pub fn page() -> usize {
    // SAFETY: `sysconf` of a defined name, reading no memory.
    let said = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if said > 0 { said as usize } else { 4096 }
}

pub struct Mapping {
    at: std::ptr::NonNull<u8>,
    span: usize,
    len: u64,
    file: std::fs::File,
    path: PathBuf,
}

// SAFETY: `MAP_SHARED` and `PROT_READ`, with no interior mutability — every
// reference reads bytes nothing in the process can change, which is `Sync`
// as well as `Send`.
unsafe impl Send for Mapping {}
// SAFETY: as `Send` — read-only pages, no interior mutability.
unsafe impl Sync for Mapping {}

impl Mapping {
    pub fn of(path: impl AsRef<Path>) -> Result<Arc<Mapping>> {
        let path = path.as_ref();
        let file = std::fs::File::open(path).map_err(|why| Fault::Mapped {
            step: "open",
            what: path.display().to_string(),
            why: why.to_string(),
        })?;
        Mapping::of_file(file, path.to_path_buf())
    }

    pub fn of_file(file: std::fs::File, named: PathBuf) -> Result<Arc<Mapping>> {
        let what = || named.display().to_string();
        unread_ahead(&file);
        let len = file
            .metadata()
            .map_err(|why| Fault::Mapped {
                step: "stat",
                what: what(),
                why: why.to_string(),
            })?
            .len();
        if len == 0 {
            return Err(Fault::Mapped {
                step: "size",
                what: what(),
                why: "the artifact holds no bytes".into(),
            });
        }
        let page = page();
        let span = usize::try_from(len)
            .ok()
            .and_then(|len| len.checked_next_multiple_of(page))
            .ok_or_else(|| Fault::Mapped {
                step: "size",
                what: what(),
                why: format!("{len} bytes does not fit this process's address space"),
            })?;
        // Shared, not private: a no-copy buffer over a private mapping that
        // a residency set holds is copied into anonymous memory, so every
        // window the GPU reads costs its bytes twice (file-backed and
        // anonymous) and the copy can only be compressed, never dropped.
        // Read-only, the two are otherwise alike: nothing writes through it.
        // SAFETY: a fresh mapping of a file held open, at a page-rounded
        // span POSIX zero-fills past `len`.
        let at = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                span,
                libc::PROT_READ,
                libc::MAP_SHARED,
                std::os::fd::AsRawFd::as_raw_fd(&file),
                0,
            )
        };
        if at == libc::MAP_FAILED {
            return Err(Fault::Mapped {
                step: "map",
                what: what(),
                why: std::io::Error::last_os_error().to_string(),
            });
        }
        let at = std::ptr::NonNull::new(at.cast::<u8>()).ok_or_else(|| Fault::Mapped {
            step: "map",
            what: what(),
            why: "the kernel answered a null mapping".into(),
        })?;
        Ok(Arc::new(Mapping {
            at,
            span,
            len,
            file,
            path: named,
        }))
    }

    #[must_use]
    pub fn file(&self) -> &std::fs::File {
        &self.file
    }

    #[must_use]
    pub fn len(&self) -> u64 {
        self.len
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[must_use]
    pub fn span(&self) -> usize {
        self.span
    }

    pub(crate) fn base(&self) -> std::ptr::NonNull<u8> {
        self.at
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    #[must_use]
    pub fn backing(&self) -> Option<u64> {
        self.file.metadata().ok().map(|it| it.len())
    }

    #[must_use]
    pub fn links(&self) -> Option<u64> {
        use std::os::unix::fs::MetadataExt;
        self.file.metadata().ok().map(|it| it.nlink())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cut {
    base: usize,
    span: usize,
    bytes: u64,
}

impl Cut {
    #[must_use]
    pub fn whole(map: &Mapping) -> Cut {
        Cut {
            base: 0,
            span: map.span(),
            bytes: map.len(),
        }
    }

    /// The whole pages of `map` around its `length` bytes at `offset`.
    #[must_use]
    pub fn around(map: &Mapping, offset: u64, length: u64) -> Cut {
        let page = page();
        let lo = usize::try_from(offset).unwrap_or(usize::MAX) / page * page;
        let end = usize::try_from(offset.saturating_add(length)).unwrap_or(usize::MAX);
        let hi = end.next_multiple_of(page).min(map.span()).max(lo);
        Cut {
            base: lo,
            span: hi - lo,
            bytes: (map.len().saturating_sub(lo as u64)).min((hi - lo) as u64),
        }
    }

    #[must_use]
    pub fn base(&self) -> usize {
        self.base
    }

    #[must_use]
    pub fn span(&self) -> usize {
        self.span
    }

    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    #[must_use]
    pub fn holds(&self, offset: u64, length: u64) -> bool {
        let base = self.base as u64;
        offset >= base && offset.saturating_add(length) <= base.saturating_add(self.bytes)
    }

    #[must_use]
    pub fn view(&self, offset: u64) -> Option<u64> {
        offset.checked_sub(self.base as u64)
    }
}

const SLACK: u64 = 8 << 20;

/// What a load may leave unread of an artifact and still read it through
/// one whole window (its header, padding, a plane no trace binds).
const WHOLE_SLACK: u64 = 1 << 30;

#[must_use]
pub fn ceiling(device: u64) -> u64 {
    crate::diag::on()
        .window_ceiling
        .map_or(device, |stated| stated.min(device))
}

/// The windows `bound`'s planes are read through: the whole mapping where
/// it fits one buffer and no plane is kept `apart`, else windows around the
/// planes. A window spans no byte of an `apart` span (`(offset, length)`):
/// those are read only through windows of their own.
pub fn cut(
    map: &Mapping,
    ceiling: u64,
    bound: &[(&str, u64, u64)],
    apart: &[(u64, u64)],
) -> Result<Vec<Cut>> {
    let page = page();
    let what = || map.path().display().to_string();
    let refuse = |why: String| Fault::Mapped {
        step: "cut",
        what: what(),
        why,
    };
    let ceiling = usize::try_from(ceiling).unwrap_or(usize::MAX) / page * page;
    if ceiling == 0 {
        return Err(refuse(format!(
            "the device reserves fewer than one {page}-byte page in a buffer"
        )));
    }
    let span = map.span();
    let len = map.len();
    // The whole mapping is one window only where this load reads (nearly)
    // all of it. A pipeline stage binds its own layers' planes, a fraction
    // of the artifact: a whole-file window would make the device hold every
    // stage's weights resident (the IOGPU mapping thread wiring tens of GiB
    // of file pages mid-serve), so it is cut around its planes instead.
    let bound_bytes: u64 = bound.iter().map(|&(_, _, length)| length).sum();
    let reads_whole = bound_bytes.saturating_add(WHOLE_SLACK) >= len;
    if span <= ceiling && apart.is_empty() && reads_whole {
        // A mapping that fits whole is read ahead as a cut one is.
        if crate::diag::on().prefault {
            let mut planes: Vec<(&str, u64, u64)> = bound.to_vec();
            planes.sort_by_key(|(_, offset, length)| (*offset, *length));
            prefault(map, &planes);
        }
        return Ok(vec![Cut::whole(map)]);
    }
    if bound.is_empty() {
        return Err(refuse(format!(
            "it holds {len} bytes against a {ceiling}-byte reservation and this load \
             binds no plane of it, so there is nothing to cut a window around"
        )));
    }

    let mut sorted: Vec<(&str, u64, u64)> = bound.to_vec();
    sorted.sort_by_key(|(_, offset, length)| (*offset, *length));
    if crate::diag::on().prefault {
        prefault(map, &sorted);
    }

    let chunk = |base: usize, end: usize| Cut {
        base,
        span: end - base,
        bytes: (len - base as u64).min((end - base) as u64),
    };
    let mut cuts: Vec<Cut> = Vec::new();
    let mut open: Option<(usize, usize)> = None;
    for (name, offset, length) in sorted {
        let end = offset
            .checked_add(length)
            .filter(|end| *end <= len)
            .ok_or_else(|| {
                refuse(format!(
                    "`{name}` claims [{offset}, {}) of an artifact that holds {len} bytes",
                    offset.saturating_add(length),
                ))
            })?;
        let lo = (offset as usize) / page * page;
        let hi = (end as usize).next_multiple_of(page).min(span);
        if hi - lo > ceiling {
            return Err(refuse(format!(
                "`{name}` spans [{offset}, {end}) — {length} bytes — and a reservation on \
                 this device holds {ceiling}, so it can be a view of no buffer this \
                 device mints"
            )));
        }
        // Whether `[from, to)` holds a byte of an apart span.
        let parts = |from: usize, to: usize| {
            apart.iter().any(|&(offset, length)| {
                let (a, b) = (offset as usize, (offset + length) as usize);
                a < to && b > from
            })
        };
        match open {
            Some((base, cover))
                if lo.saturating_sub(cover) as u64 <= SLACK
                    && hi - base <= ceiling
                    && !parts(cover.min(lo), lo.max(cover)) =>
            {
                open = Some((base, cover.max(hi)));
            }
            Some((base, cover)) => {
                cuts.push(chunk(base, cover));
                open = Some((lo, hi));
            }
            None => open = Some((lo, hi)),
        }
    }
    if let Some((base, cover)) = open {
        cuts.push(chunk(base, cover));
    }
    Ok(cuts)
}

impl std::ops::Deref for Mapping {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        // SAFETY: `len` readable bytes inside a mapping of `span >= len`
        // bytes this type owns for its whole life, and which nothing may
        // write through.
        unsafe {
            std::slice::from_raw_parts(
                self.at.as_ptr(),
                usize::try_from(self.len).expect("a length inside a live mapping"),
            )
        }
    }
}

impl std::fmt::Debug for Mapping {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Mapping")
            .field("path", &self.path)
            .field("bytes", &self.len)
            .field("span", &self.span)
            .finish()
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: unmapping this type's own mapping; every `MTLBuffer`
        // minted over it holds an `Arc` to this, so the last was released first.
        unsafe {
            libc::munmap(self.at.as_ptr().cast(), self.span);
        }
    }
}

fn prefault(map: &Mapping, planes: &[(&str, u64, u64)]) {
    let page = page() as u64;
    let base = map.base().as_ptr() as usize as u64;
    let len = map.len();
    let started = std::time::Instant::now();
    let mut ranges: Vec<(u64, u64)> = planes
        .iter()
        .map(|&(_, offset, length)| {
            let lo = offset / page * page;
            let hi = (offset + length).min(len).div_ceil(page) * page;
            (lo, hi.min(map.span() as u64))
        })
        .filter(|(lo, hi)| hi > lo)
        .collect();
    ranges.sort_unstable();
    let total: u64 = ranges.iter().map(|(lo, hi)| hi - lo).sum();
    // A thread a performance core: one reads ~1.8 GB/s of a mapping into
    // the page cache on the M1 Max (14.2 GiB in 7.7-8.5 s), two 3.5 s, four
    // 2.4 s, eight 1.8-2.5 s, so the read-ahead runs as wide as the cores
    // that fault fastest, never on the efficiency cores past them.
    let threads = usize::try_from(crate::chip::perf_cores())
        .unwrap_or(1)
        .max(1);
    let shares: Vec<Vec<(u64, u64)>> = (0..threads)
        .map(|t| ranges.iter().copied().skip(t).step_by(threads).collect())
        .collect();
    std::thread::scope(|scope| {
        for share in &shares {
            scope.spawn(move || {
                let mut sink = 0u64;
                for &(lo, hi) in share {
                    // SAFETY: `[lo, hi)` lies inside the live PROT_READ mapping.
                    unsafe {
                        libc::madvise(
                            (base + lo) as *mut libc::c_void,
                            (hi - lo) as usize,
                            libc::MADV_WILLNEED,
                        );
                        let mut at = lo;
                        while at < hi {
                            sink = sink.wrapping_add(u64::from(std::ptr::read_volatile(
                                (base + at) as *const u8,
                            )));
                            at += page;
                        }
                    }
                }
                std::hint::black_box(sink);
            });
        }
    });
    if crate::diag::on().tier_trace {
        eprintln!(
            "load: prefaulted {:.2} GiB of resident planes in {:.2} s",
            total as f64 / (1u64 << 30) as f64,
            started.elapsed().as_secs_f64()
        );
    }
}

/// The file is read apart from its pages only by the fills a cache seats
/// (`FileFills::read`), each for exactly the bytes it seats, scattered
/// across the file: the kernel is told to read nothing ahead of them and to
/// keep none of them, so no speculative read queues ahead of the next fill
/// on the device and the pages the fill copied out do not crowd memory.
/// Advice only: where the kernel refuses it, reads stay correct.
fn unread_ahead(file: &std::fs::File) {
    #[cfg(target_os = "macos")]
    {
        use std::os::fd::AsRawFd;
        let fd = file.as_raw_fd();
        // SAFETY: `fcntl` on a descriptor the file owns, with integer
        // arguments; it reads and writes no memory of ours.
        #[allow(unsafe_code)]
        unsafe {
            libc::fcntl(fd, libc::F_RDAHEAD, 0);
            libc::fcntl(fd, libc::F_NOCACHE, 1);
        }
    }
    #[cfg(not(target_os = "macos"))]
    let _ = file;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn scratch(name: &str, bytes: usize) -> PathBuf {
        let path = std::env::temp_dir().join(format!("pie-map-{}-{name}", std::process::id()));
        let mut file = std::fs::File::create(&path).expect("a scratch artifact");
        let pattern: Vec<u8> = (0..bytes).map(|at| (at % 251) as u8).collect();
        file.write_all(&pattern).expect("the pattern lands");
        path
    }

    #[test]
    fn mapping_every_case() {
        an_empty_artifact_is_refused_by_name();
        a_blob_larger_than_one_buffer_is_refused_by_its_own_name();
        an_oversized_artifact_with_no_bound_plane_is_refused();
        a_ceiling_under_one_page_is_refused_before_the_manifest();
        a_blob_that_leaves_the_artifact_is_refused_by_name();
    }

    fn an_empty_artifact_is_refused_by_name() {
        let path = scratch("empty", 0);
        let fault = Mapping::of(&path).expect_err("a zero-byte artifact does not map");
        let _ = std::fs::remove_file(&path);
        let said = fault.to_string();
        assert!(
            said.contains("holds no bytes"),
            "the refusal says why: {said}"
        );
    }

    fn sparse(name: &str, bytes: u64) -> PathBuf {
        let path = std::env::temp_dir().join(format!("pie-cut-{}-{name}", std::process::id()));
        let file = std::fs::File::create(&path).expect("a scratch artifact");
        file.set_len(bytes).expect("the artifact sizes");
        path
    }

    fn borrow(of: &[(String, u64, u64)]) -> Vec<(&str, u64, u64)> {
        of.iter()
            .map(|(name, offset, length)| (name.as_str(), *offset, *length))
            .collect()
    }

    fn a_blob_larger_than_one_buffer_is_refused_by_its_own_name() {
        let page = page();
        let path = sparse("huge-plane", 64 * page as u64);
        let map = Mapping::of(&path).expect("the sparse artifact maps");
        let _ = std::fs::remove_file(&path);

        let held = vec![
            ("small".to_string(), 0u64, 4 * page as u64),
            ("the-whale".to_string(), 8 * page as u64, 10 * page as u64),
        ];
        let fault = cut(&map, 8 * page as u64, &borrow(&held), &[])
            .expect_err("a plane past the ceiling is not a view of anything");
        let said = fault.to_string();
        assert!(
            said.contains("the-whale"),
            "the refusal names the plane that cannot be served: {said}"
        );
        assert!(
            said.contains("view of no buffer"),
            "and says what it is that cannot be done: {said}"
        );
    }

    fn an_oversized_artifact_with_no_bound_plane_is_refused() {
        let page = page();
        let path = sparse("nothing-bound", 64 * page as u64);
        let map = Mapping::of(&path).expect("the sparse artifact maps");
        let _ = std::fs::remove_file(&path);
        let fault = cut(&map, 8 * page as u64, &[], &[]).expect_err("no plane, no window");
        assert!(
            fault.to_string().contains("binds no plane"),
            "the refusal says what is missing: {fault}"
        );
    }

    fn a_ceiling_under_one_page_is_refused_before_the_manifest() {
        let path = scratch("tiny-ceiling", 5000);
        let map = Mapping::of(&path).expect("the artifact maps");
        let _ = std::fs::remove_file(&path);
        let fault = cut(&map, 8, &[], &[]).expect_err("a sub-page ceiling binds nothing");
        assert!(
            fault.to_string().contains("fewer than one"),
            "the refusal names the device's own number: {fault}"
        );
    }

    fn a_blob_that_leaves_the_artifact_is_refused_by_name() {
        let page = page();
        let path = sparse("overrun", 64 * page as u64);
        let map = Mapping::of(&path).expect("the sparse artifact maps");
        let _ = std::fs::remove_file(&path);
        let held = vec![(
            "past-the-end".to_string(),
            60 * page as u64,
            16 * page as u64,
        )];
        let fault = cut(&map, 8 * page as u64, &borrow(&held), &[])
            .expect_err("a blob past the end does not cut");
        let said = fault.to_string();
        assert!(
            said.contains("past-the-end"),
            "the refusal names it: {said}"
        );
    }
}
