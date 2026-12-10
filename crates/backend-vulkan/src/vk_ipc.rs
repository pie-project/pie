//! Cross-process same-node Vulkan D2D IPC (`VkIpcGroup`) built on
//! `VK_KHR_external_memory_fd` + `VK_KHR_external_semaphore_fd` over
//! `comm::fd_ipc::FdExchanger` (UDS `SCM_RIGHTS`).
//!
//! Each rank exports a device-local `vk::Buffer` slab (shared via opaque POSIX
//! FD) and per-peer `vk::Semaphore`s (shared via opaque POSIX FD) so sibling
//! OS processes execute GPU-to-GPU copies (`vkCmdCopyBuffer`) and semaphore
//! waits/signals directly on the Vulkan compute queue with zero host payload
//! bounce between processes.

#![allow(unsafe_code)]

use std::os::fd::{IntoRawFd, OwnedFd};
use std::path::Path;
use std::sync::Arc;

use ash::vk;
use backend_gpu::error::{Fault, Result};
use comm::CommHandshake;
use comm::fd_ipc::exchange_all_fds;

use crate::device::Context;

const DEFAULT_SLAB_BYTES: u64 = 16 * 1024 * 1024;
const OVERLAY_BYTES: u64 = 64 * 1024;

struct ExportedBuffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: u64,
}

/// Cross-process Vulkan external-memory/semaphore IPC communicator.
pub struct VkIpcGroup {
    core: Arc<crate::device::ctx::Core>,
    rank: u32,
    world: u32,
    slab_bytes: u64,
    /// One device-local buffer per rank (`peer_buffers[rank]` is local; others are imported FDs).
    peer_buffers: Vec<ExportedBuffer>,
    /// Per-edge semaphores: `ready_sems[src][dst]` signaled by `src` when its slab is ready for `dst`.
    ready_sems: Vec<Vec<Option<vk::Semaphore>>>,
    /// Per-edge semaphores: `done_sems[src][dst]` signaled by `dst` after reading `src`'s slab.
    done_sems: Vec<Vec<Option<vk::Semaphore>>>,
}

// SAFETY: Vulkan handles belong to the Arc<Core> device and are driven serially by the shard.
unsafe impl Send for VkIpcGroup {}
// SAFETY: see above.
unsafe impl Sync for VkIpcGroup {}

impl Drop for VkIpcGroup {
    fn drop(&mut self) {
        // SAFETY: wait idle on the device queue before destroying shared IPC resources.
        unsafe {
            if let Ok(q) = self.core.queue.lock() {
                let _ = self.core.device.queue_wait_idle(*q);
            }
            for row in &self.ready_sems {
                for sem in row.iter().flatten() {
                    self.core.device.destroy_semaphore(*sem, None);
                }
            }
            for row in &self.done_sems {
                for sem in row.iter().flatten() {
                    self.core.device.destroy_semaphore(*sem, None);
                }
            }
            for b in &self.peer_buffers {
                self.core.device.destroy_buffer(b.buffer, None);
                self.core.device.free_memory(b.memory, None);
            }
        }
    }
}

fn find_memory_type(
    props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    required: vk::MemoryPropertyFlags,
) -> Option<u32> {
    (0..props.memory_type_count).find(|&i| {
        (type_bits & (1u32 << i)) != 0
            && props.memory_types[i as usize]
                .property_flags
                .contains(required)
    })
}

fn create_exported_device_buffer(
    core: &crate::device::ctx::Core,
    ext_mem_fd: &ash::khr::external_memory_fd::Device,
    size: u64,
) -> Result<(ExportedBuffer, OwnedFd)> {
    let mut ext_buf = vk::ExternalMemoryBufferCreateInfo::default()
        .handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
    let buf_info = vk::BufferCreateInfo::default()
        .size(size)
        .usage(
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST,
        )
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .push_next(&mut ext_buf);
    // SAFETY: valid device and create info.
    let buffer = unsafe { core.device.create_buffer(&buf_info, None) }
        .map_err(|e| core.fault("vkCreateBuffer(VkIpc)", e))?;
    // SAFETY: valid buffer on `core.device`.
    let req = unsafe { core.device.get_buffer_memory_requirements(buffer) };
    let mem_type = find_memory_type(
        &core.memory,
        req.memory_type_bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )
    .ok_or_else(|| Fault::Device {
        call: "VkIpc::find_memory_type",
        why: "no DEVICE_LOCAL memory type for external memory buffer".into(),
    })?;
    let mut export_info = vk::ExportMemoryAllocateInfo::default()
        .handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
    let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);
    let alloc_info = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(mem_type)
        .push_next(&mut export_info)
        .push_next(&mut dedicated);
    // SAFETY: valid allocation info on `core.device`.
    let memory = unsafe { core.device.allocate_memory(&alloc_info, None) }.map_err(|e| {
        // SAFETY: cleaning up `buffer` created above before returning error.
        unsafe {
            core.device.destroy_buffer(buffer, None);
        }
        core.fault("vkAllocateMemory(VkIpc)", e)
    })?;
    // SAFETY: binding `memory` to `buffer` at offset 0.
    unsafe { core.device.bind_buffer_memory(buffer, memory, 0) }.map_err(|e| {
        // SAFETY: cleaning up `buffer` and `memory` created above before returning error.
        unsafe {
            core.device.destroy_buffer(buffer, None);
            core.device.free_memory(memory, None);
        }
        core.fault("vkBindBufferMemory(VkIpc)", e)
    })?;
    let fd_info = vk::MemoryGetFdInfoKHR::default()
        .memory(memory)
        .handle_type(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
    // SAFETY: `memory` was allocated with `OPAQUE_FD` export flag.
    let raw_fd = unsafe { ext_mem_fd.get_memory_fd(&fd_info) }.map_err(|e| {
        // SAFETY: cleaning up `buffer` and `memory` created above before returning error.
        unsafe {
            core.device.destroy_buffer(buffer, None);
            core.device.free_memory(memory, None);
        }
        core.fault("vkGetMemoryFdKHR(VkIpc)", e)
    })?;
    // SAFETY: Vulkan transfers ownership of the fresh POSIX FD to us.
    let owned = unsafe { <OwnedFd as std::os::fd::FromRawFd>::from_raw_fd(raw_fd) };
    Ok((
        ExportedBuffer {
            buffer,
            memory,
            size: req.size,
        },
        owned,
    ))
}

fn import_peer_device_buffer(
    core: &crate::device::ctx::Core,
    size: u64,
    alloc_size: u64,
    fd: OwnedFd,
) -> Result<ExportedBuffer> {
    let mut ext_buf = vk::ExternalMemoryBufferCreateInfo::default()
        .handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
    let buf_info = vk::BufferCreateInfo::default()
        .size(size)
        .usage(
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST,
        )
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .push_next(&mut ext_buf);
    // SAFETY: valid create info on `core.device`.
    let buffer = unsafe { core.device.create_buffer(&buf_info, None) }
        .map_err(|e| core.fault("vkCreateBuffer(VkIpc import)", e))?;
    // SAFETY: valid buffer.
    let req = unsafe { core.device.get_buffer_memory_requirements(buffer) };
    let mem_type = find_memory_type(
        &core.memory,
        req.memory_type_bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )
    .ok_or_else(|| Fault::Device {
        call: "VkIpc::import_find_memory_type",
        why: "no DEVICE_LOCAL memory type for imported peer buffer".into(),
    })?;
    let raw_fd = fd.into_raw_fd();
    let mut import_info = vk::ImportMemoryFdInfoKHR::default()
        .handle_type(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD)
        .fd(raw_fd);
    let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);
    let alloc_info = vk::MemoryAllocateInfo::default()
        .allocation_size(alloc_size.max(req.size))
        .memory_type_index(mem_type)
        .push_next(&mut import_info)
        .push_next(&mut dedicated);
    // SAFETY: `vkAllocateMemory` takes ownership of `raw_fd` on success.
    let memory = unsafe { core.device.allocate_memory(&alloc_info, None) }.map_err(|e| {
        // SAFETY: `allocate_memory` failed, so we still own `raw_fd` and `buffer`.
        unsafe {
            let _ = libc::close(raw_fd);
            core.device.destroy_buffer(buffer, None);
        }
        core.fault("vkAllocateMemory(VkIpc import)", e)
    })?;
    // SAFETY: binding imported peer device memory to `buffer`.
    unsafe { core.device.bind_buffer_memory(buffer, memory, 0) }.map_err(|e| {
        // SAFETY: cleaning up `buffer` and `memory` created above before returning error.
        unsafe {
            core.device.destroy_buffer(buffer, None);
            core.device.free_memory(memory, None);
        }
        core.fault("vkBindBufferMemory(VkIpc import)", e)
    })?;
    Ok(ExportedBuffer {
        buffer,
        memory,
        size: alloc_size.max(req.size),
    })
}

fn create_exported_semaphore(
    core: &crate::device::ctx::Core,
    ext_sem_fd: &ash::khr::external_semaphore_fd::Device,
) -> Result<(vk::Semaphore, OwnedFd)> {
    let mut export = vk::ExportSemaphoreCreateInfo::default()
        .handle_types(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD);
    let info = vk::SemaphoreCreateInfo::default().push_next(&mut export);
    // SAFETY: valid device and export create info.
    let sem = unsafe { core.device.create_semaphore(&info, None) }
        .map_err(|e| core.fault("vkCreateSemaphore(VkIpc)", e))?;
    let fd_info = vk::SemaphoreGetFdInfoKHR::default()
        .semaphore(sem)
        .handle_type(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD);
    // SAFETY: semaphore was created with `OPAQUE_FD` export flag.
    let raw_fd = unsafe { ext_sem_fd.get_semaphore_fd(&fd_info) }.map_err(|e| {
        // SAFETY: cleaning up `sem` created above before returning error.
        unsafe {
            core.device.destroy_semaphore(sem, None);
        }
        core.fault("vkGetSemaphoreFdKHR(VkIpc)", e)
    })?;
    // SAFETY: Vulkan hands ownership of `raw_fd` to us.
    let owned = unsafe { <OwnedFd as std::os::fd::FromRawFd>::from_raw_fd(raw_fd) };
    Ok((sem, owned))
}

fn import_peer_semaphore(
    core: &crate::device::ctx::Core,
    ext_sem_fd: &ash::khr::external_semaphore_fd::Device,
    fd: OwnedFd,
) -> Result<vk::Semaphore> {
    let info = vk::SemaphoreCreateInfo::default();
    // SAFETY: creating empty semaphore handle for FD import.
    let sem = unsafe { core.device.create_semaphore(&info, None) }
        .map_err(|e| core.fault("vkCreateSemaphore(VkIpc import)", e))?;
    let raw_fd = fd.into_raw_fd();
    let import = vk::ImportSemaphoreFdInfoKHR::default()
        .semaphore(sem)
        .handle_type(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD)
        .fd(raw_fd);
    // SAFETY: `import_semaphore_fd` takes ownership of `raw_fd` on success.
    unsafe { ext_sem_fd.import_semaphore_fd(&import) }.map_err(|e| {
        // SAFETY: import failed, so we still own `raw_fd` and `sem`.
        unsafe {
            let _ = libc::close(raw_fd);
            core.device.destroy_semaphore(sem, None);
        }
        core.fault("vkImportSemaphoreFdKHR(VkIpc)", e)
    })?;
    Ok(sem)
}

impl VkIpcGroup {
    /// Opens a cross-process Vulkan D2D IPC group across `world` processes using
    /// `VK_KHR_external_memory_fd` + `VK_KHR_external_semaphore_fd` exchanged
    /// through `exchanger_sock` (`comm::fd_ipc::FdExchanger`).
    pub fn open(
        ctx: &Context,
        exchanger_sock: &Path,
        handshake: CommHandshake,
        slab_bytes: Option<u64>,
    ) -> Result<Self> {
        let enabled = ctx.enabled();
        if !enabled.external_memory_fd || !enabled.external_semaphore_fd {
            return Err(Fault::Device {
                call: "VkIpcGroup::open",
                why:
                    "Vulkan device lacks VK_KHR_external_memory_fd or VK_KHR_external_semaphore_fd"
                        .into(),
            });
        }
        let rank = handshake.rank;
        let world = handshake.world_size;
        if world == 0 || rank >= world {
            return Err(Fault::Ceiling {
                what: "VkIpc rank",
                need: u64::from(rank),
                have: u64::from(world),
            });
        }
        let slab = slab_bytes.unwrap_or(DEFAULT_SLAB_BYTES).max(OVERLAY_BYTES);
        let core = Arc::clone(ctx.core());
        let ext_mem_fd = ash::khr::external_memory_fd::Device::new(&core.instance, &core.device);
        let ext_sem_fd = ash::khr::external_semaphore_fd::Device::new(&core.instance, &core.device);

        // 1. Export our device-local slab + 2 semaphores per peer (`ready[rank->p]` & `done[p->rank]`).
        let (local_buf, local_mem_fd) = create_exported_device_buffer(&core, &ext_mem_fd, slab)?;
        let local_alloc_size = local_buf.size;

        let mut ready_sems: Vec<Vec<Option<vk::Semaphore>>> = (0..world)
            .map(|_| (0..world).map(|_| None).collect())
            .collect();
        let mut done_sems: Vec<Vec<Option<vk::Semaphore>>> = (0..world)
            .map(|_| (0..world).map(|_| None).collect())
            .collect();

        let mut owned_fds: Vec<OwnedFd> = Vec::with_capacity(1 + 2 * (world as usize - 1));
        owned_fds.push(local_mem_fd);
        for p in 0..world {
            if p == rank {
                continue;
            }
            let (rs, rfd) = create_exported_semaphore(&core, &ext_sem_fd)?;
            let (ds, dfd) = create_exported_semaphore(&core, &ext_sem_fd)?;
            ready_sems[rank as usize][p as usize] = Some(rs);
            done_sems[p as usize][rank as usize] = Some(ds);
            owned_fds.push(rfd);
            owned_fds.push(dfd);
        }

        // 2. Exchange FDs with all sibling processes over UDS `SCM_RIGHTS`.
        use std::os::fd::AsRawFd;
        let raw_fds: Vec<i32> = owned_fds.iter().map(AsRawFd::as_raw_fd).collect();
        let meta = local_alloc_size.to_le_bytes();
        let fds_per_rank = 1 + 2 * (world as usize - 1);
        let exchanged = exchange_all_fds(exchanger_sock, handshake, &meta, &raw_fds, fds_per_rank)
            .map_err(|e| Fault::Device {
                call: "VkIpcGroup::exchange_all_fds",
                why: e.to_string(),
            })?;
        drop(owned_fds);

        // 3. Import peer memory & semaphore FDs into this Vulkan device.
        let mut peer_buffers = Vec::with_capacity(world as usize);
        let mut local_slot = Some(local_buf);
        for (r, (rmeta, rfds)) in exchanged.into_iter().enumerate() {
            if r as u32 == rank {
                peer_buffers.push(local_slot.take().unwrap());
                continue;
            }
            let peer_alloc = if rmeta.len() >= 8 {
                u64::from_le_bytes(rmeta[..8].try_into().unwrap())
            } else {
                slab
            };
            let mut it = rfds.into_iter();
            let mem_fd = it.next().ok_or_else(|| Fault::Device {
                call: "VkIpcGroup::open",
                why: format!("peer {r} sent no external memory FD"),
            })?;
            peer_buffers.push(import_peer_device_buffer(&core, slab, peer_alloc, mem_fd)?);
            // Peer `r` exported `(ready[r->p], done[p->r])` for every `p != r` in ascending order.
            for p in 0..world {
                if p == r as u32 {
                    continue;
                }
                let rfd = it.next().ok_or_else(|| Fault::Device {
                    call: "VkIpcGroup::open",
                    why: format!("peer {r} missing ready semaphore FD"),
                })?;
                let dfd = it.next().ok_or_else(|| Fault::Device {
                    call: "VkIpcGroup::open",
                    why: format!("peer {r} missing done semaphore FD"),
                })?;
                if p == rank {
                    ready_sems[r][rank as usize] =
                        Some(import_peer_semaphore(&core, &ext_sem_fd, rfd)?);
                    done_sems[rank as usize][r] =
                        Some(import_peer_semaphore(&core, &ext_sem_fd, dfd)?);
                }
            }
        }

        Ok(Self {
            core,
            rank,
            world,
            slab_bytes: slab,
            peer_buffers,
            ready_sems,
            done_sems,
        })
    }

    #[must_use]
    pub fn rank(&self) -> u32 {
        self.rank
    }

    #[must_use]
    pub fn world(&self) -> u32 {
        self.world
    }

    #[must_use]
    pub fn slab_bytes(&self) -> u64 {
        self.slab_bytes
    }

    #[allow(clippy::too_many_arguments)]
    fn submit_copy_with_sems(
        &self,
        src: vk::Buffer,
        src_off: u64,
        dst: vk::Buffer,
        dst_off: u64,
        bytes: u64,
        wait_sems: &[vk::Semaphore],
        signal_sems: &[vk::Semaphore],
    ) -> Result<()> {
        let pool = self.core.thread_pool()?;
        let cmd = self.core.alloc_cmd(pool)?;
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: recording single D2D copy command buffer on `core.device`.
        unsafe {
            self.core
                .device
                .begin_command_buffer(cmd, &begin)
                .map_err(|e| self.core.fault("vkBeginCommandBuffer(VkIpc)", e))?;
            if bytes > 0 {
                let region = [vk::BufferCopy {
                    src_offset: src_off,
                    dst_offset: dst_off,
                    size: bytes,
                }];
                self.core.device.cmd_copy_buffer(cmd, src, dst, &region);
            }
            self.core
                .device
                .end_command_buffer(cmd)
                .map_err(|e| self.core.fault("vkEndCommandBuffer(VkIpc)", e))?;
        }

        let wait_stages: Vec<vk::PipelineStageFlags> =
            vec![vk::PipelineStageFlags::TRANSFER; wait_sems.len()];
        let cmds = [cmd];
        let submit = [vk::SubmitInfo::default()
            .wait_semaphores(wait_sems)
            .wait_dst_stage_mask(&wait_stages)
            .command_buffers(&cmds)
            .signal_semaphores(signal_sems)];
        // SAFETY: create fence, submit on device queue, wait, and free one-shot command buffer.
        let fence = unsafe {
            self.core
                .device
                .create_fence(&vk::FenceCreateInfo::default(), None)
        }
        .map_err(|e| self.core.fault("vkCreateFence(VkIpc)", e))?;
        let submit_res = {
            let queue = self.core.queue.lock().unwrap();
            // SAFETY: serialized queue submission.
            unsafe { self.core.device.queue_submit(*queue, &submit, fence) }
                .map_err(|e| self.core.fault("vkQueueSubmit(VkIpc)", e))
        };
        let wait_res = if submit_res.is_ok() {
            // SAFETY: waiting for our submission's fence.
            unsafe { self.core.device.wait_for_fences(&[fence], true, u64::MAX) }
                .map_err(|e| self.core.fault("vkWaitForFences(VkIpc)", e))
        } else {
            Ok(())
        };
        // SAFETY: cleanup fence and one-shot command buffer.
        unsafe {
            self.core.device.destroy_fence(fence, None);
            self.core.device.free_command_buffers(pool, &cmds);
        }
        submit_res?;
        wait_res
    }

    /// Direct GPU-to-GPU P2P send from `local_src` (`vk::Buffer` on this rank)
    /// into this rank's exported IPC slab, signaling `dst_rank` via `VK_KHR_external_semaphore_fd`
    /// and waiting for `dst_rank`'s `done` semaphore.
    pub fn send_d2d(
        &self,
        dst_rank: u32,
        local_src: vk::Buffer,
        src_off: u64,
        bytes: u64,
    ) -> Result<()> {
        if dst_rank >= self.world || dst_rank == self.rank || bytes == 0 {
            return Ok(());
        }
        let ready = self.ready_sems[self.rank as usize][dst_rank as usize].unwrap();
        let done = self.done_sems[self.rank as usize][dst_rank as usize].unwrap();
        let my_slab = self.peer_buffers[self.rank as usize].buffer;
        let mut off = 0u64;
        while off < bytes {
            let chunk = (bytes - off).min(self.slab_bytes);
            self.submit_copy_with_sems(local_src, src_off + off, my_slab, 0, chunk, &[], &[ready])?;
            self.submit_copy_with_sems(my_slab, 0, my_slab, 0, 0, &[done], &[])?;
            off += chunk;
        }
        Ok(())
    }

    /// Direct GPU-to-GPU P2P recv from `src_rank`'s imported IPC slab directly into
    /// `local_dst` (`vk::Buffer` on this rank) via `vkCmdCopyBuffer` + external semaphores.
    pub fn recv_d2d(
        &self,
        src_rank: u32,
        local_dst: vk::Buffer,
        dst_off: u64,
        bytes: u64,
    ) -> Result<()> {
        if src_rank >= self.world || src_rank == self.rank || bytes == 0 {
            return Ok(());
        }
        let ready = self.ready_sems[src_rank as usize][self.rank as usize].unwrap();
        let done = self.done_sems[src_rank as usize][self.rank as usize].unwrap();
        let peer_slab = self.peer_buffers[src_rank as usize].buffer;
        let mut off = 0u64;
        while off < bytes {
            let chunk = (bytes - off).min(self.slab_bytes);
            self.submit_copy_with_sems(
                peer_slab,
                0,
                local_dst,
                dst_off + off,
                chunk,
                &[ready],
                &[done],
            )?;
            off += chunk;
        }
        Ok(())
    }

    /// Cross-process GPU-to-GPU overlay broadcast (`root -> all peers`) over
    /// `VK_KHR_external_memory_fd` + `VK_KHR_external_semaphore_fd`.
    pub fn broadcast_overlay_d2d(
        &self,
        root: u32,
        token_buf: vk::Buffer,
        offset: u64,
        bytes: u64,
    ) -> Result<()> {
        if self.world <= 1 || bytes == 0 {
            return Ok(());
        }
        if self.rank == root {
            let my_slab = self.peer_buffers[root as usize].buffer;
            let ready_all: Vec<vk::Semaphore> = (0..self.world)
                .filter(|&p| p != root)
                .map(|p| self.ready_sems[root as usize][p as usize].unwrap())
                .collect();
            let done_all: Vec<vk::Semaphore> = (0..self.world)
                .filter(|&p| p != root)
                .map(|p| self.done_sems[root as usize][p as usize].unwrap())
                .collect();
            self.submit_copy_with_sems(token_buf, offset, my_slab, 0, bytes, &[], &ready_all)?;
            self.submit_copy_with_sems(my_slab, 0, my_slab, 0, 0, &done_all, &[])
        } else {
            let ready = self.ready_sems[root as usize][self.rank as usize].unwrap();
            let done = self.done_sems[root as usize][self.rank as usize].unwrap();
            let root_slab = self.peer_buffers[root as usize].buffer;
            self.submit_copy_with_sems(root_slab, 0, token_buf, offset, bytes, &[ready], &[done])
        }
    }
}
