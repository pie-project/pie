#![allow(unsafe_code)]
use crate::error::{Fault, Result};

#[cfg(target_vendor = "apple")]
use objc2::rc::Retained;
#[cfg(target_vendor = "apple")]
use objc2::runtime::ProtocolObject;
#[cfg(target_vendor = "apple")]
use objc2_metal::MTLBuffer;

#[cfg(target_vendor = "apple")]
pub(crate) type Slab = Retained<ProtocolObject<dyn MTLBuffer>>;
#[cfg(not(target_vendor = "apple"))]
pub(crate) type Slab = ();

#[cfg(target_vendor = "apple")]
pub(crate) fn slab_id(slab: &Slab) -> u64 {
    let object: &objc2::runtime::ProtocolObject<dyn MTLBuffer> = slab;
    std::ptr::from_ref(object).cast::<u8>() as u64
}

#[cfg(not(target_vendor = "apple"))]
pub(crate) fn slab_id(slab: &Slab) -> u64 {
    let _ = slab;
    0
}

#[cfg(target_vendor = "apple")]
pub(crate) fn slab_address(slab: &Slab) -> u64 {
    slab.gpuAddress()
}

#[cfg(not(target_vendor = "apple"))]
pub(crate) fn slab_address(slab: &Slab) -> u64 {
    let _ = slab;
    0
}

#[derive(Clone)]
pub struct Buffer {
    slab: Slab,
    bytes: u64,
    keep: Option<std::sync::Arc<crate::mapping::Mapping>>,
    /// `false` for a placement sparse buffer: it is a page table over
    /// heaps, and `contents()` names nothing. Host access to those bytes
    /// goes through the heaps (`device::elastic::Elastic`), not this view.
    host: bool,
}

impl std::fmt::Debug for Buffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Buffer")
            .field("bytes", &self.bytes)
            .field("mapped", &self.keep.is_some())
            .field("host", &self.host)
            .finish()
    }
}

// SAFETY: `MTLBuffer` is thread-safe for retain/release, `contents`, and
// encoder binding; `Send` only permits the one-time move onto the firing thread.
unsafe impl Send for Buffer {}

impl Buffer {
    pub fn zeroed(device: &super::Context, bytes: u64) -> Result<Buffer> {
        #[cfg(target_vendor = "apple")]
        {
            if bytes == 0 {
                return Ok(Buffer {
                    slab: device.empty(),
                    bytes: 0,
                    keep: None,
                    host: true,
                });
            }
            let slab = device.reserve(bytes)?;
            let mut buffer = Buffer {
                slab,
                bytes,
                keep: None,
                host: true,
            };
            buffer.zero_span(0, bytes)?;
            Ok(buffer)
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            let _ = (device, bytes);
            Err(Fault::Deviceless)
        }
    }

    pub fn mapped(
        device: &super::Context,
        map: std::sync::Arc<crate::mapping::Mapping>,
    ) -> Result<Buffer> {
        let whole = crate::mapping::Cut::whole(&map);
        Buffer::window(device, map, whole)
    }

    pub fn window(
        device: &super::Context,
        map: std::sync::Arc<crate::mapping::Mapping>,
        cut: crate::mapping::Cut,
    ) -> Result<Buffer> {
        #[cfg(target_vendor = "apple")]
        {
            let end = cut.base().checked_add(cut.span());
            if end.is_none_or(|end| end > map.span()) {
                return Err(Fault::Mapped {
                    step: "bind",
                    what: map.path().display().to_string(),
                    why: format!(
                        "a window of [{}, {}) leaves a mapping of {} bytes",
                        cut.base(),
                        cut.base().saturating_add(cut.span()),
                        map.span(),
                    ),
                });
            }
            // SAFETY: the window checked above lies inside the live mapping,
            // so `cut.base()` stays within its `span()` bytes.
            let at = unsafe { map.base().add(cut.base()) };
            if crate::diag::on().copy_resident {
                let started = std::time::Instant::now();
                let mut owned = Buffer::zeroed(device, cut.span() as u64)?;
                let threads = std::thread::available_parallelism()
                    .map_or(4, |n| n.get())
                    .min(8);
                let chunk = (cut.span() / threads)
                    .next_multiple_of(1 << 20)
                    .max(1 << 20);
                let dst = owned.slab.contents().as_ptr().cast::<u8>() as usize;
                let src = at.as_ptr() as usize;
                std::thread::scope(|scope| {
                    for t in 0..threads {
                        let lo = t * chunk;
                        if lo >= cut.span() {
                            break;
                        }
                        let len = (cut.span() - lo).min(chunk);
                        scope.spawn(move || {
                            // SAFETY: disjoint `[lo, lo + len)` windows of two
                            // live allocations of at least `span` bytes.
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    (src + lo) as *const u8,
                                    (dst + lo) as *mut u8,
                                    len,
                                );
                            }
                        });
                    }
                });
                if crate::diag::on().tier_trace {
                    eprintln!(
                        "load: copied a {:.2} GiB resident window in {:.2} s",
                        cut.span() as f64 / (1u64 << 30) as f64,
                        started.elapsed().as_secs_f64()
                    );
                }
                owned.bytes = cut.bytes();
                return Ok(owned);
            }
            Buffer::window_in_place(device, map, cut)
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            let _ = (device, map, cut);
            Err(Fault::Deviceless)
        }
    }

    /// A window over `map`'s `cut` the GPU reads in place, never copied into
    /// a buffer of the load's own whatever `copy-resident` says: for a
    /// weight a fire reads a few rows of (a token-id table), whose pages
    /// fault in as they are touched.
    pub fn window_in_place(
        device: &super::Context,
        map: std::sync::Arc<crate::mapping::Mapping>,
        cut: crate::mapping::Cut,
    ) -> Result<Buffer> {
        #[cfg(target_vendor = "apple")]
        {
            let end = cut.base().checked_add(cut.span());
            if end.is_none_or(|end| end > map.span()) {
                return Err(Fault::Mapped {
                    step: "bind",
                    what: map.path().display().to_string(),
                    why: format!(
                        "a window of [{}, {}) leaves a mapping of {} bytes",
                        cut.base(),
                        cut.base().saturating_add(cut.span()),
                        map.span(),
                    ),
                });
            }
            // SAFETY: the window checked above lies inside the live mapping,
            // so `cut.base()` stays within its `span()` bytes.
            let at = unsafe { map.base().add(cut.base()) };
            // SAFETY: `cut` builds windows on page boundaries of a page-rounded
            // `mmap`, so `at` and `span` are page-aligned and inside it; the
            // buffer keeps the `Arc<Mapping>` in `keep`, so the pages outlive it.
            let slab = unsafe { device.no_copy(at, cut.span()) }.map_err(|why| Fault::Mapped {
                step: "bind",
                what: map.path().display().to_string(),
                why: why.to_string(),
            })?;
            Ok(Buffer {
                slab,
                bytes: cut.bytes(),
                keep: Some(map),
                host: true,
            })
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            let _ = (device, map, cut);
            Err(Fault::Deviceless)
        }
    }

    /// A buffer over memory someone else allocated, such as a Neural Engine
    /// surface, so the GPU reads and writes it in place.
    ///
    /// # Safety
    /// `at` is a page-aligned, host-visible allocation of `bytes` bytes that
    /// outlives every use of the buffer.
    #[cfg(target_vendor = "apple")]
    pub(crate) unsafe fn foreign(
        device: &super::Context,
        at: std::ptr::NonNull<u8>,
        bytes: u64,
    ) -> Result<Buffer> {
        // SAFETY: this function's own contract is `no_copy`'s, passed through.
        let slab = unsafe { device.no_copy(at, bytes as usize) }?;
        Ok(Buffer {
            slab,
            bytes,
            keep: None,
            host: true,
        })
    }

    /// A binding view over a placement sparse buffer of `bytes` (its
    /// un-rounded length). Encoders bind and blit it like any other buffer;
    /// `read`, `write` and `zero_span` refuse it, because the sparse buffer
    /// has no host contents of its own.
    #[cfg(target_vendor = "apple")]
    pub(crate) fn sparse_view(slab: Slab, bytes: u64) -> Buffer {
        Buffer {
            slab,
            bytes,
            keep: None,
            host: false,
        }
    }

    #[must_use]
    pub fn is_mapped(&self) -> bool {
        self.keep.is_some()
    }

    /// Whether `contents()` names these bytes on the host.
    #[must_use]
    pub fn is_host(&self) -> bool {
        self.host
    }

    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    pub(crate) fn slab(&self) -> &Slab {
        &self.slab
    }

    #[cfg(target_vendor = "apple")]
    pub(crate) fn raw(&self) -> &objc2::runtime::ProtocolObject<dyn MTLBuffer> {
        &self.slab
    }

    #[must_use]
    pub fn address_at(&self, offset: u64) -> Option<u64> {
        self.span(offset, 0).ok()?;
        #[cfg(target_vendor = "apple")]
        {
            slab_address(&self.slab).checked_add(offset)
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            None
        }
    }

    fn writable(&self, step: &'static str) -> Result<()> {
        self.hosted(step)?;
        match &self.keep {
            None => Ok(()),
            Some(map) => Err(Fault::Mapped {
                step,
                what: map.path().display().to_string(),
                why: "a reservation served from an artifact's own mapped pages is read-only".into(),
            }),
        }
    }

    fn hosted(&self, step: &'static str) -> Result<()> {
        if self.host {
            return Ok(());
        }
        Err(Fault::Device {
            call: step,
            why: "a placement sparse buffer has no host contents; its bytes live in the \
                  heaps mapped under it"
                .to_string(),
        })
    }

    pub fn write_from_file(
        &mut self,
        file: &std::fs::File,
        jobs: &[(u64, u64, u64)],
        threads: usize,
    ) -> Result<()> {
        let writer = self.file_writer(jobs)?;
        writer.pread(file, jobs, threads)
    }

    pub fn file_writer(&mut self, jobs: &[(u64, u64, u64)]) -> Result<FileWriter> {
        self.writable("write_from_file")?;
        for &(into, _, len) in jobs {
            self.span(into, len)?;
        }
        #[cfg(target_vendor = "apple")]
        {
            Ok(FileWriter {
                base: self.slab.contents().as_ptr() as usize,
                _keep: self.slab.clone(),
            })
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            Err(Fault::Deviceless)
        }
    }
}

pub struct FileWriter {
    #[cfg(target_vendor = "apple")]
    base: usize,
    #[cfg(target_vendor = "apple")]
    _keep: Slab,
}

// SAFETY: `_keep` retains the mapping for the handle's life; the only
// access offered is a checked `pread` under the one-seat-one-band contract.
unsafe impl Send for FileWriter {}

impl FileWriter {
    pub fn pread(
        &self,
        file: &std::fs::File,
        jobs: &[(u64, u64, u64)],
        threads: usize,
    ) -> Result<()> {
        if jobs.is_empty() {
            return Ok(());
        }
        #[cfg(target_vendor = "apple")]
        {
            use std::os::fd::AsRawFd;
            let base = self.base;
            let fd = file.as_raw_fd();
            let threads = threads.clamp(1, jobs.len());
            let per = jobs.len().div_ceil(threads);
            let failed: std::sync::Mutex<Option<Fault>> = std::sync::Mutex::new(None);
            std::thread::scope(|scope| {
                for chunk in jobs.chunks(per) {
                    let failed = &failed;
                    scope.spawn(move || {
                        for &(into, from, len) in chunk {
                            let dst = (base
                                + usize::try_from(into).expect("an offset inside a live mapping"))
                                as *mut u8;
                            // SAFETY: destinations are disjoint and inside the
                            // live mapping, per `file_writer`.
                            if let Err(why) = unsafe { pread_all(fd, dst, from, len) } {
                                *failed.lock().expect("failed lock poisoned") = Some(why);
                                return;
                            }
                        }
                    });
                }
            });
            match failed.into_inner().expect("failed lock poisoned") {
                Some(why) => Err(why),
                None => Ok(()),
            }
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            let _ = (file, threads);
            Err(Fault::Deviceless)
        }
    }
}

impl Buffer {
    pub fn write(&mut self, offset: u64, bytes: &[u8]) -> Result<()> {
        self.writable("write")?;
        self.span(offset, bytes.len() as u64)?;
        #[cfg(target_vendor = "apple")]
        {
            // SAFETY: `contents` is a live mapping of the whole reservation;
            // `span` proved the copy's span lies inside it, non-overlapping.
            unsafe {
                let base = self.slab.contents().as_ptr().cast::<u8>();
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    base.add(usize::try_from(offset).expect("an offset inside a live mapping")),
                    bytes.len(),
                );
            }
            Ok(())
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            let _ = offset;
            Err(Fault::Deviceless)
        }
    }

    pub fn zero_span(&mut self, offset: u64, len: u64) -> Result<()> {
        self.writable("zero_span")?;
        self.span(offset, len)?;
        #[cfg(target_vendor = "apple")]
        {
            if len == 0 {
                return Ok(());
            }
            // SAFETY: as `write` — a live mapping and a span proved inside it.
            unsafe {
                let base = self.slab.contents().as_ptr().cast::<u8>();
                std::ptr::write_bytes(
                    base.add(usize::try_from(offset).expect("an offset inside a live mapping")),
                    0,
                    usize::try_from(len).expect("a length inside a live mapping"),
                );
            }
            Ok(())
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            let _ = offset;
            Err(Fault::Deviceless)
        }
    }

    /// The host address of the `len` bytes at `offset`, valid while the
    /// buffer lives; the caller writes through it only where no frame in
    /// flight reads those bytes.
    pub fn host_span(&self, offset: u64, len: u64) -> Result<std::ptr::NonNull<u8>> {
        self.hosted("host span")?;
        self.span(offset, len)?;
        #[cfg(target_vendor = "apple")]
        {
            // SAFETY: inside the buffer's own bytes (checked above).
            let at = unsafe {
                self.slab
                    .contents()
                    .as_ptr()
                    .cast::<u8>()
                    .add(usize::try_from(offset).expect("an offset inside a live mapping"))
            };
            std::ptr::NonNull::new(at).ok_or(Fault::Deviceless)
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            let _ = offset;
            Err(Fault::Deviceless)
        }
    }

    pub fn read(&self, offset: u64, into: &mut [u8]) -> Result<()> {
        self.hosted("read")?;
        self.span(offset, into.len() as u64)?;
        #[cfg(target_vendor = "apple")]
        {
            // SAFETY: as `write`, with the direction reversed.
            unsafe {
                let base = self.slab.contents().as_ptr().cast::<u8>();
                std::ptr::copy_nonoverlapping(
                    base.add(usize::try_from(offset).expect("an offset inside a live mapping")),
                    into.as_mut_ptr(),
                    into.len(),
                );
            }
            Ok(())
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            let _ = offset;
            Err(Fault::Deviceless)
        }
    }

    /// Zero-copy read-only borrow of unified-memory (`StorageModeShared`) bytes.
    pub fn as_slice(&self, offset: u64, len: usize) -> Result<&[u8]> {
        self.hosted("as_slice")?;
        self.span(offset, len as u64)?;
        #[cfg(target_vendor = "apple")]
        {
            if len == 0 {
                return Ok(&[]);
            }
            let ptr = self.host_span(offset, len as u64)?;
            // SAFETY: `host_span` validated `[offset, offset + len)` lies within
            // the live `StorageModeShared` buffer, and `&self` prevents aliasing
            // mutable host access.
            Ok(unsafe { std::slice::from_raw_parts(ptr.as_ptr(), len) })
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            let _ = (offset, len);
            Err(Fault::Deviceless)
        }
    }

    /// Zero-copy mutable borrow of unified-memory (`StorageModeShared`) bytes.
    pub fn as_mut_slice(&mut self, offset: u64, len: usize) -> Result<&mut [u8]> {
        self.writable("as_mut_slice")?;
        self.span(offset, len as u64)?;
        #[cfg(target_vendor = "apple")]
        {
            if len == 0 {
                return Ok(&mut []);
            }
            let ptr = self.host_span(offset, len as u64)?;
            // SAFETY: `host_span` validated `[offset, offset + len)` lies within
            // the live writable `StorageModeShared` buffer, and `&mut self`
            // guarantees exclusive host access.
            Ok(unsafe { std::slice::from_raw_parts_mut(ptr.as_ptr(), len) })
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            let _ = (offset, len);
            Err(Fault::Deviceless)
        }
    }

    pub fn span(&self, offset: u64, len: u64) -> Result<()> {
        let end = offset.checked_add(len).ok_or(Fault::Ceiling {
            what: "bytes of a device reservation",
            need: u64::MAX,
            have: self.bytes,
        })?;
        if end > self.bytes {
            return Err(Fault::Ceiling {
                what: "bytes of a device reservation",
                need: end,
                have: self.bytes,
            });
        }
        Ok(())
    }
}

#[cfg(target_vendor = "apple")]
unsafe fn pread_all(fd: std::os::fd::RawFd, dst: *mut u8, from: u64, len: u64) -> Result<()> {
    let mut done: u64 = 0;
    while done < len {
        let want = usize::try_from(len - done)
            .unwrap_or(usize::MAX)
            .min(1 << 30);
        let at = i64::try_from(from + done).map_err(|_| {
            Fault::Residency(format!(
                "a seat source offset {} does not fit `off_t`",
                from + done
            ))
        })?;
        // SAFETY: the caller's contract on `dst`; `want` bytes from `dst +
        // done` stay inside it.
        let got = unsafe { libc::pread(fd, dst.add(done as usize).cast(), want, at) };
        if got < 0 {
            return Err(Fault::Residency(format!(
                "a seat source read of {want} bytes at {} failed: {}",
                from + done,
                std::io::Error::last_os_error()
            )));
        }
        if got == 0 {
            return Err(Fault::Residency(format!(
                "a seat source read at {} met the end of the file {} bytes short",
                from + done,
                len - done
            )));
        }
        done += got as u64;
    }
    Ok(())
}
