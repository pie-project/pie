//! Apple Silicon zero-copy cross-process Metal IPC (`shm_open` + `mmap` +
//! `MTLDevice::newBufferWithBytesNoCopy:`).
//!
//! On Apple Silicon unified memory, wrapping a page-aligned `MAP_SHARED` POSIX
//! shared-memory region with `newBufferWithBytesNoCopy:` (`StorageModeShared`)
//! gives sibling OS processes direct GPU access to the exact same physical
//! pages with zero host-copy serialization.

#![allow(unsafe_code)]

#[cfg(not(target_vendor = "apple"))]
use crate::device::{Buffer, Context};
#[cfg(not(target_vendor = "apple"))]
use crate::error::{Fault, Result};

/// Maximum number of ranks supported by a single same-node `MetalShmGroup`.
pub const MAX_RANKS: usize = 8;

/// Default per-rank zero-copy D2D slab capacity (4 MiB).
pub const DEFAULT_SLAB_BYTES: u64 = 4 * 1024 * 1024;

#[cfg(target_vendor = "apple")]
mod imp {
    use std::ffi::CString;
    use std::ptr::NonNull;
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
    use std::time::{Duration, Instant};

    use super::{DEFAULT_SLAB_BYTES, MAX_RANKS};
    use crate::device::{Buffer, Context};
    use crate::error::{Fault, Result};

    const MAGIC: u64 = 0x5049_454D_5348_4D31; // "PIEMSHM1"
    const WAIT_TIMEOUT: Duration = Duration::from_secs(30);

    #[repr(C)]
    struct ShmHeader {
        magic: AtomicU64,
        world: AtomicU32,
        ready: AtomicU32,
        overlay_seq: AtomicU64,
        overlay_bytes: AtomicU64,
        overlay_acks: AtomicU32,
        _pad: u32,
        p2p_seq: [AtomicU64; MAX_RANKS * MAX_RANKS],
        p2p_ack: [AtomicU64; MAX_RANKS * MAX_RANKS],
        p2p_bytes: [AtomicU64; MAX_RANKS * MAX_RANKS],
        ar_seq: [AtomicU64; MAX_RANKS],
        ar_done: [AtomicU64; MAX_RANKS],
    }

    /// Cross-process zero-copy Metal D2D group backed by POSIX shared memory
    /// wrapped via `MTLDevice::newBufferWithBytesNoCopy:`.
    pub struct MetalShmGroup {
        rank: u32,
        world: u32,
        slot_stride: u64,
        /// Metal buffer over `[mmap_ptr + header_bytes, total_len)` — MUST be
        /// dropped BEFORE `munmap` in `Drop`.
        shm_buf: Option<Buffer>,
        mmap_ptr: NonNull<u8>,
        mmap_len: usize,
        header_bytes: usize,
        shm_name: CString,
        p2p_epochs: [[u64; MAX_RANKS]; MAX_RANKS],
        overlay_epoch: u64,
        ar_epoch: u64,
    }

    // SAFETY: `MetalShmGroup` owns its `mmap` handle and Metal `Buffer` and
    // synchronizes cross-process accesses via atomic acquire/release counters.
    unsafe impl Send for MetalShmGroup {}

    fn page_size() -> usize {
        // SAFETY: POSIX `sysconf(_SC_PAGESIZE)` has no preconditions.
        let ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        usize::try_from(ps)
            .ok()
            .filter(|&v| v >= 4096)
            .unwrap_or(16384)
    }

    fn round_up(val: u64, align: u64) -> u64 {
        let rem = val % align;
        if rem == 0 { val } else { val + (align - rem) }
    }

    impl MetalShmGroup {
        /// Opens or creates a cross-process zero-copy Metal IPC group on this
        /// Mac. Rank 0 creates and initializes the POSIX SHM object (`0600`);
        /// non-zero ranks attach and wait for rank 0's magic header.
        pub fn open(
            ctx: &Context,
            shm_name: &str,
            rank: u32,
            world: u32,
            slab_bytes: Option<u64>,
        ) -> Result<Self> {
            if world < 2 || world as usize > MAX_RANKS || rank >= world {
                return Err(Fault::Device {
                    call: "MetalShmGroup::open",
                    why: format!("invalid rank={rank} world={world} (max {MAX_RANKS})"),
                });
            }
            if !shm_name.starts_with('/') || shm_name.len() > 30 {
                return Err(Fault::Device {
                    call: "MetalShmGroup::open",
                    why: format!(
                        "macOS shm_name `{shm_name}` must start with '/' and be <= 30 bytes"
                    ),
                });
            }
            let c_name = CString::new(shm_name).map_err(|e| Fault::Device {
                call: "MetalShmGroup::open",
                why: format!("invalid shm_name: {e}"),
            })?;

            let ps = page_size();
            assert!(
                std::mem::size_of::<ShmHeader>() <= ps,
                "ShmHeader exceeds OS page size"
            );
            let header_bytes = ps;
            let slot_stride = round_up(
                slab_bytes.unwrap_or(DEFAULT_SLAB_BYTES).max(ps as u64),
                ps as u64,
            );
            let data_bytes = slot_stride * (u64::from(world) + 1);
            let total_len = header_bytes
                + usize::try_from(data_bytes).map_err(|_| Fault::Device {
                    call: "MetalShmGroup::open",
                    why: "SHM size overflows usize".into(),
                })?;

            let fd = if rank == 0 {
                // SAFETY: unlink stale segment if left by a crashed process.
                unsafe {
                    libc::shm_unlink(c_name.as_ptr());
                }
                // SAFETY: create new 0600 POSIX SHM segment.
                let fd = unsafe {
                    libc::shm_open(
                        c_name.as_ptr(),
                        libc::O_CREAT | libc::O_EXCL | libc::O_RDWR,
                        0o600 as libc::c_uint,
                    )
                };
                if fd < 0 {
                    return Err(Fault::Device {
                        call: "shm_open(rank0)",
                        why: std::io::Error::last_os_error().to_string(),
                    });
                }
                // SAFETY: size newly created SHM descriptor.
                if unsafe { libc::ftruncate(fd, total_len as libc::off_t) } != 0 {
                    let err = std::io::Error::last_os_error();
                    // SAFETY: close fd on error.
                    unsafe {
                        libc::close(fd);
                    }
                    return Err(Fault::Device {
                        call: "ftruncate(MetalShm)",
                        why: err.to_string(),
                    });
                }
                fd
            } else {
                let deadline = Instant::now() + WAIT_TIMEOUT;
                loop {
                    // SAFETY: open existing SHM created by rank 0.
                    let fd = unsafe { libc::shm_open(c_name.as_ptr(), libc::O_RDWR, 0) };
                    if fd >= 0 {
                        // Wait until ftruncate has grown the segment to `total_len`.
                        // SAFETY: `libc::stat` is a C POD struct valid when zero-initialized.
                        let mut st: libc::stat = unsafe { std::mem::zeroed() };
                        // SAFETY: fstat on valid open fd.
                        if unsafe { libc::fstat(fd, &mut st) } == 0
                            && st.st_size as usize >= total_len
                        {
                            break fd;
                        }
                        // SAFETY: close fd before retrying.
                        unsafe {
                            libc::close(fd);
                        }
                    }
                    if Instant::now() >= deadline {
                        return Err(Fault::Device {
                            call: "shm_open(peer)",
                            why: format!("timed out waiting for rank 0 to create `{shm_name}`"),
                        });
                    }
                    std::thread::sleep(Duration::from_millis(2));
                }
            };

            // SAFETY: map the full SHM segment shared RW.
            let raw = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    total_len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED,
                    fd,
                    0,
                )
            };
            // SAFETY: fd is no longer needed once mapped.
            unsafe {
                libc::close(fd);
            }
            if raw == libc::MAP_FAILED || raw.is_null() {
                return Err(Fault::Device {
                    call: "mmap(MetalShm)",
                    why: std::io::Error::last_os_error().to_string(),
                });
            }
            let mmap_ptr = NonNull::new(raw.cast::<u8>()).expect("checked non-null");

            // SAFETY: `mmap_ptr` is page-aligned and holds `header_bytes` >= size_of::<ShmHeader>().
            let hdr = unsafe { &*mmap_ptr.as_ptr().cast::<ShmHeader>() };
            if rank == 0 {
                // SAFETY: rank 0 owns initialization before publishing `MAGIC`.
                unsafe {
                    std::ptr::write_bytes(mmap_ptr.as_ptr(), 0, header_bytes);
                }
                hdr.world.store(world, Ordering::Relaxed);
                hdr.ready.store(1, Ordering::Relaxed);
                hdr.magic.store(MAGIC, Ordering::Release);
            } else {
                let deadline = Instant::now() + WAIT_TIMEOUT;
                while hdr.magic.load(Ordering::Acquire) != MAGIC {
                    if Instant::now() >= deadline {
                        // SAFETY: clean up mapping on timeout.
                        unsafe {
                            libc::munmap(mmap_ptr.as_ptr().cast(), total_len);
                        }
                        return Err(Fault::Device {
                            call: "MetalShmGroup::open",
                            why: "timed out waiting for SHM header magic".into(),
                        });
                    }
                    std::thread::yield_now();
                }
                hdr.ready.fetch_add(1, Ordering::AcqRel);
            }

            // Wait for all ranks to attach before returning.
            let deadline = Instant::now() + WAIT_TIMEOUT;
            while hdr.ready.load(Ordering::Acquire) < world {
                if Instant::now() >= deadline {
                    // SAFETY: clean up mapping on timeout.
                    unsafe {
                        libc::munmap(mmap_ptr.as_ptr().cast(), total_len);
                    }
                    return Err(Fault::Device {
                        call: "MetalShmGroup::open",
                        why: format!("timed out waiting for all {world} Metal SHM ranks"),
                    });
                }
                std::thread::yield_now();
            }

            // Wrap the page-aligned data region in a zero-copy Metal `Buffer`.
            let data_ptr = NonNull::new(
                // SAFETY: `header_bytes` lies within `[0, total_len)` of `mmap_ptr`.
                unsafe { mmap_ptr.as_ptr().add(header_bytes) },
            )
            .expect("non-null offset");
            // SAFETY: `data_ptr` is page-aligned, `data_bytes` is page-rounded,
            // and `Drop` drops `shm_buf` before calling `munmap`.
            let shm_buf = unsafe { Buffer::foreign(ctx, data_ptr, data_bytes) }?;

            Ok(Self {
                rank,
                world,
                slot_stride,
                shm_buf: Some(shm_buf),
                mmap_ptr,
                mmap_len: total_len,
                header_bytes,
                shm_name: c_name,
                p2p_epochs: [[0; MAX_RANKS]; MAX_RANKS],
                overlay_epoch: 0,
                ar_epoch: 0,
            })
        }

        fn hdr(&self) -> &ShmHeader {
            // SAFETY: `mmap_ptr` stays valid until `Drop` unmaps it.
            unsafe { &*self.mmap_ptr.as_ptr().cast::<ShmHeader>() }
        }

        fn shm_buf(&self) -> &Buffer {
            self.shm_buf.as_ref().expect("shm_buf live until Drop")
        }

        fn slot_offset(&self, slot_idx: u32) -> u64 {
            u64::from(slot_idx) * self.slot_stride
        }

        fn overlay_offset(&self) -> u64 {
            u64::from(self.world) * self.slot_stride
        }

        #[must_use]
        pub fn rank(&self) -> u32 {
            self.rank
        }

        #[must_use]
        pub fn world(&self) -> u32 {
            self.world
        }

        /// Zero-copy GPU-to-GPU P2P send: blits `buf[off..off+bytes]` into this
        /// rank's shared `newBufferWithBytesNoCopy:` slot and signals `peer`.
        pub fn send_d2d(
            &mut self,
            ctx: &Context,
            peer: u32,
            buf: &Buffer,
            off: u64,
            bytes: u64,
        ) -> Result<()> {
            if peer >= self.world || peer == self.rank {
                return Err(Fault::Device {
                    call: "MetalShm::send_d2d",
                    why: format!(
                        "invalid peer {peer} for rank {} world {}",
                        self.rank, self.world
                    ),
                });
            }
            if bytes > self.slot_stride {
                return Err(Fault::Device {
                    call: "MetalShm::send_d2d",
                    why: format!("payload {bytes} exceeds SHM slot {}", self.slot_stride),
                });
            }
            let idx = (self.rank as usize) * MAX_RANKS + (peer as usize);
            let next_epoch = self.p2p_epochs[self.rank as usize][peer as usize] + 1;
            self.p2p_epochs[self.rank as usize][peer as usize] = next_epoch;

            let dst_off = self.slot_offset(self.rank);
            if bytes > 0 {
                let mut frame = ctx.frame()?;
                frame.copy(buf.slab(), off, self.shm_buf().slab(), dst_off, bytes)?;
                frame.commit()?;
            }
            let hdr = self.hdr();
            hdr.p2p_bytes[idx].store(bytes, Ordering::Relaxed);
            hdr.p2p_seq[idx].store(next_epoch, Ordering::Release);

            // Wait for peer to finish reading before we can reuse our slot.
            let deadline = Instant::now() + WAIT_TIMEOUT;
            while hdr.p2p_ack[idx].load(Ordering::Acquire) < next_epoch {
                if Instant::now() >= deadline {
                    return Err(Fault::Device {
                        call: "MetalShm::send_d2d",
                        why: format!("timed out waiting for peer {peer} ack"),
                    });
                }
                std::thread::yield_now();
            }
            Ok(())
        }

        /// Zero-copy GPU-to-GPU P2P recv: waits for `peer` to publish into its
        /// shared `newBufferWithBytesNoCopy:` slot, then GPU-blits into `buf`.
        pub fn recv_d2d(
            &mut self,
            ctx: &Context,
            peer: u32,
            buf: &Buffer,
            off: u64,
            bytes: u64,
        ) -> Result<()> {
            if peer >= self.world || peer == self.rank {
                return Err(Fault::Device {
                    call: "MetalShm::recv_d2d",
                    why: format!(
                        "invalid peer {peer} for rank {} world {}",
                        self.rank, self.world
                    ),
                });
            }
            let idx = (peer as usize) * MAX_RANKS + (self.rank as usize);
            let next_epoch = self.p2p_epochs[peer as usize][self.rank as usize] + 1;
            self.p2p_epochs[peer as usize][self.rank as usize] = next_epoch;

            let hdr = self.hdr();
            let deadline = Instant::now() + WAIT_TIMEOUT;
            while hdr.p2p_seq[idx].load(Ordering::Acquire) < next_epoch {
                if Instant::now() >= deadline {
                    return Err(Fault::Device {
                        call: "MetalShm::recv_d2d",
                        why: format!("timed out waiting for peer {peer} send"),
                    });
                }
                std::thread::yield_now();
            }
            let got_bytes = hdr.p2p_bytes[idx].load(Ordering::Relaxed);
            if got_bytes != bytes {
                return Err(Fault::Device {
                    call: "MetalShm::recv_d2d",
                    why: format!("P2P byte mismatch: expected {bytes}, got {got_bytes}"),
                });
            }
            let src_off = self.slot_offset(peer);
            if bytes > 0 {
                let mut frame = ctx.frame()?;
                frame.copy(self.shm_buf().slab(), src_off, buf.slab(), off, bytes)?;
                frame.commit()?;
            }
            hdr.p2p_ack[idx].store(next_epoch, Ordering::Release);
            Ok(())
        }

        /// Zero-copy `ControlPlan::Overlay` token broadcast from `root` to all
        /// ranks via the shared `newBufferWithBytesNoCopy:` overlay slot.
        pub fn broadcast_overlay_d2d(
            &mut self,
            ctx: &Context,
            root: u32,
            tok_buf: &Buffer,
            off: u64,
            bytes: u64,
        ) -> Result<()> {
            if root >= self.world {
                return Err(Fault::Device {
                    call: "MetalShm::broadcast_overlay_d2d",
                    why: format!("overlay root {root} >= world {}", self.world),
                });
            }
            if bytes > self.slot_stride {
                return Err(Fault::Device {
                    call: "MetalShm::broadcast_overlay_d2d",
                    why: format!("overlay {bytes} exceeds SHM slot {}", self.slot_stride),
                });
            }
            self.overlay_epoch += 1;
            let epoch = self.overlay_epoch;
            let ov_off = self.overlay_offset();
            let hdr = self.hdr();
            if self.rank == root {
                if bytes > 0 {
                    let mut frame = ctx.frame()?;
                    frame.copy(tok_buf.slab(), off, self.shm_buf().slab(), ov_off, bytes)?;
                    frame.commit()?;
                }
                hdr.overlay_acks.store(0, Ordering::Relaxed);
                hdr.overlay_bytes.store(bytes, Ordering::Relaxed);
                hdr.overlay_seq.store(epoch, Ordering::Release);
                let need = self.world - 1;
                let deadline = Instant::now() + WAIT_TIMEOUT;
                while hdr.overlay_acks.load(Ordering::Acquire) < need {
                    if Instant::now() >= deadline {
                        return Err(Fault::Device {
                            call: "MetalShm::broadcast_overlay_d2d",
                            why: "timed out waiting for overlay follower acks".into(),
                        });
                    }
                    std::thread::yield_now();
                }
            } else {
                let deadline = Instant::now() + WAIT_TIMEOUT;
                while hdr.overlay_seq.load(Ordering::Acquire) < epoch {
                    if Instant::now() >= deadline {
                        return Err(Fault::Device {
                            call: "MetalShm::broadcast_overlay_d2d",
                            why: "timed out waiting for overlay root publish".into(),
                        });
                    }
                    std::thread::yield_now();
                }
                let got_bytes = hdr.overlay_bytes.load(Ordering::Relaxed);
                if got_bytes != bytes {
                    return Err(Fault::Device {
                        call: "MetalShm::broadcast_overlay_d2d",
                        why: format!("overlay byte mismatch: expected {bytes}, got {got_bytes}"),
                    });
                }
                if bytes > 0 {
                    let mut frame = ctx.frame()?;
                    frame.copy(self.shm_buf().slab(), ov_off, tok_buf.slab(), off, bytes)?;
                    frame.commit()?;
                }
                hdr.overlay_acks.fetch_add(1, Ordering::AcqRel);
            }
            Ok(())
        }

        /// Zero-copy cross-process `f32` sum AllReduce over unified shared
        /// memory: each rank GPU-blits its slice into its zero-copy SHM slot,
        /// sums all ranks directly in place in unified memory, and syncs.
        pub fn all_reduce_f32_d2d(
            &mut self,
            ctx: &Context,
            buf: &mut Buffer,
            off: u64,
            count: usize,
        ) -> Result<()> {
            let bytes = (count as u64) * 4;
            if bytes > self.slot_stride {
                return Err(Fault::Device {
                    call: "MetalShm::all_reduce_f32_d2d",
                    why: format!("all_reduce {bytes} exceeds SHM slot {}", self.slot_stride),
                });
            }
            self.ar_epoch += 1;
            let epoch = self.ar_epoch;
            let my_off = self.slot_offset(self.rank);
            if bytes > 0 {
                let mut frame = ctx.frame()?;
                frame.copy(buf.slab(), off, self.shm_buf().slab(), my_off, bytes)?;
                frame.commit()?;
            }
            let hdr = self.hdr();
            hdr.ar_seq[self.rank as usize].store(epoch, Ordering::Release);
            let deadline = Instant::now() + WAIT_TIMEOUT;
            for (r, seq) in hdr.ar_seq.iter().enumerate().take(self.world as usize) {
                while seq.load(Ordering::Acquire) < epoch {
                    if Instant::now() >= deadline {
                        return Err(Fault::Device {
                            call: "MetalShm::all_reduce_f32_d2d",
                            why: format!("timed out waiting for rank {r} publish"),
                        });
                    }
                    std::thread::yield_now();
                }
            }
            if count > 0 {
                let mut acc = vec![0.0f32; count];
                for r in 0..self.world {
                    let r_off = self.slot_offset(r);
                    let raw = self.shm_buf().as_slice(r_off, bytes as usize)?;
                    for (dst, chunk) in acc.iter_mut().zip(raw.as_chunks::<4>().0) {
                        *dst += f32::from_le_bytes(*chunk);
                    }
                }
                let out_slice = buf.as_mut_slice(off, bytes as usize)?;
                for (dst, &val) in out_slice.as_chunks_mut::<4>().0.iter_mut().zip(&acc) {
                    *dst = val.to_le_bytes();
                }
            }
            hdr.ar_done[self.rank as usize].store(epoch, Ordering::Release);
            for (r, done) in hdr.ar_done.iter().enumerate().take(self.world as usize) {
                while done.load(Ordering::Acquire) < epoch {
                    if Instant::now() >= deadline {
                        return Err(Fault::Device {
                            call: "MetalShm::all_reduce_f32_d2d",
                            why: format!("timed out waiting for rank {r} reduce completion"),
                        });
                    }
                    std::thread::yield_now();
                }
            }
            Ok(())
        }
    }

    impl Drop for MetalShmGroup {
        fn drop(&mut self) {
            // Drop the `newBufferWithBytesNoCopy:` Metal buffer FIRST so no
            // GPU reference outlives the `mmap` mapping.
            self.shm_buf = None;
            let _ = self.header_bytes;
            // SAFETY: `mmap_ptr` and `mmap_len` were returned by `mmap`.
            unsafe {
                libc::munmap(self.mmap_ptr.as_ptr().cast(), self.mmap_len);
            }
            if self.rank == 0 {
                // SAFETY: rank 0 unlinks the named POSIX SHM segment on exit.
                unsafe {
                    libc::shm_unlink(self.shm_name.as_ptr());
                }
            }
        }
    }
}

#[cfg(target_vendor = "apple")]
pub use imp::MetalShmGroup;

#[cfg(not(target_vendor = "apple"))]
pub struct MetalShmGroup;

#[cfg(not(target_vendor = "apple"))]
impl MetalShmGroup {
    pub fn open(
        _ctx: &Context,
        _shm_name: &str,
        _rank: u32,
        _world: u32,
        _slab_bytes: Option<u64>,
    ) -> Result<Self> {
        Err(Fault::Deviceless)
    }

    pub fn send_d2d(
        &mut self,
        _ctx: &Context,
        _peer: u32,
        _buf: &Buffer,
        _off: u64,
        _bytes: u64,
    ) -> Result<()> {
        Err(Fault::Deviceless)
    }

    pub fn recv_d2d(
        &mut self,
        _ctx: &Context,
        _peer: u32,
        _buf: &Buffer,
        _off: u64,
        _bytes: u64,
    ) -> Result<()> {
        Err(Fault::Deviceless)
    }

    pub fn broadcast_overlay_d2d(
        &mut self,
        _ctx: &Context,
        _root: u32,
        _tok_buf: &Buffer,
        _off: u64,
        _bytes: u64,
    ) -> Result<()> {
        Err(Fault::Deviceless)
    }

    pub fn all_reduce_f32_d2d(
        &mut self,
        _ctx: &Context,
        _buf: &mut Buffer,
        _off: u64,
        _count: usize,
    ) -> Result<()> {
        Err(Fault::Deviceless)
    }
}
