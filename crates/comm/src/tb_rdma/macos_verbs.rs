//! Safe Rust bridge over `macos_verbs_shim.c` (`#cfg(target_os = "macos")`).

#![allow(unsafe_code, clippy::undocumented_unsafe_blocks)]

use std::ffi::{CString, c_char, c_void};
use std::sync::Mutex;

use super::{ExternalStaging, LocalEndpointInfo, VerbsDriver, VerbsEndpoint, WcEntry, WcOpcode};
use crate::{CommError, CommResult};

#[repr(C)]
#[derive(Default)]
struct PieRdmaEndpointInfo {
    lid: u16,
    active_mtu: u16,
    qpn: u32,
    psn: u32,
    send_rkey: u32,
    recv_rkey: u32,
    send_addr: u64,
    recv_addr: u64,
    send_len: u64,
    recv_len: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct PieRdmaWc {
    wr_id: u64,
    status: i32,
    opcode: u32,
    byte_len: u32,
    imm_data: u32,
}

unsafe extern "C" {
    fn pie_rdma_available() -> i32;
    fn pie_rdma_list_active_devices(out_buf: *mut c_char, cap: usize) -> i32;
    fn pie_rdma_open_endpoint(
        dev_name: *const c_char,
        port_num: u32,
        cq_depth: u32,
        max_send_wr: u32,
        max_recv_wr: u32,
        send_bytes: u64,
        recv_bytes: u64,
        ext_send_ptr: *mut c_void,
        ext_send_bytes: u64,
        ext_recv_ptr: *mut c_void,
        ext_recv_bytes: u64,
        local_psn: u32,
        out_info: *mut PieRdmaEndpointInfo,
        out_handle: *mut *mut c_void,
    ) -> i32;
    fn pie_rdma_connect_uc(
        handle: *mut c_void,
        remote_lid: u16,
        remote_qpn: u32,
        remote_psn: u32,
        port_num: u32,
    ) -> i32;
    fn pie_rdma_post_recv(handle: *mut c_void, wr_id: u64, offset: u64, len: u32) -> i32;
    fn pie_rdma_post_send(handle: *mut c_void, wr_id: u64, offset: u64, len: u32) -> i32;
    fn pie_rdma_read_send_buf(handle: *mut c_void, offset: u64, dst: *mut u8, len: u64) -> i32;
    fn pie_rdma_poll_cq(handle: *mut c_void, out_wc: *mut PieRdmaWc, max_wc: u32) -> i32;
    fn pie_rdma_write_send_buf(handle: *mut c_void, offset: u64, src: *const u8, len: u64) -> i32;
    fn pie_rdma_read_recv_buf(handle: *mut c_void, offset: u64, dst: *mut u8, len: u64) -> i32;
    fn pie_rdma_close_endpoint(handle: *mut c_void);
}

fn map_err(op: &str, code: i32) -> CommError {
    match code {
        -1 => CommError::Unsupported(format!(
            "tb_rdma {op}: /usr/lib/librdma.dylib or <infiniband/verbs.h> unavailable on this macOS host"
        )),
        -2 => CommError::Transport(format!(
            "tb_rdma {op}: RDMA device not found or open failed"
        )),
        -3 => CommError::Transport(format!("tb_rdma {op}: ibv_query_port failed")),
        -4 => CommError::Transport(format!(
            "tb_rdma {op}: PD/CQ/QP/MR allocation failed (check max_qp=3 and 16 KiB MR cap)"
        )),
        -5 => CommError::Transport(format!(
            "tb_rdma {op}: ibv_modify_qp UC state transition failed"
        )),
        -6 => CommError::Transport(format!("tb_rdma {op}: verbs post/poll failed")),
        -7 => CommError::Transport(format!("tb_rdma {op}: staging buffer offset out of bounds")),
        other => CommError::Transport(format!("tb_rdma {op}: error code {other}")),
    }
}

/// Real macOS `/usr/lib/librdma.dylib` UC verbs driver.
#[derive(Default)]
pub struct MacosVerbsDriver;

impl MacosVerbsDriver {
    #[must_use]
    pub fn is_available() -> bool {
        unsafe { pie_rdma_available() != 0 }
    }

    #[must_use]
    pub fn active_devices() -> Vec<String> {
        let mut buf = vec![0u8; 1024];
        let count = unsafe { pie_rdma_list_active_devices(buf.as_mut_ptr().cast(), buf.len()) };
        if count <= 0 {
            return Vec::new();
        }
        let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        String::from_utf8_lossy(&buf[..end])
            .lines()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect()
    }
}

struct SendPtr(*mut c_void);
unsafe impl Send for SendPtr {}

pub struct MacosVerbsEndpoint {
    handle: Mutex<SendPtr>,
    info: LocalEndpointInfo,
}

impl Drop for MacosVerbsEndpoint {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.handle.lock()
            && !guard.0.is_null()
        {
            unsafe { pie_rdma_close_endpoint(guard.0) };
            guard.0 = std::ptr::null_mut();
        }
    }
}

impl VerbsDriver for MacosVerbsDriver {
    fn open_endpoint(
        &self,
        rdma_device: &str,
        port_num: u32,
        cq_depth: u32,
        max_send_wr: u32,
        max_recv_wr: u32,
        send_bytes: usize,
        recv_bytes: usize,
        external: Option<ExternalStaging>,
        local_psn: u32,
    ) -> CommResult<Box<dyn VerbsEndpoint>> {
        let c_dev = CString::new(rdma_device).map_err(|_| {
            CommError::InvalidConfig(format!("invalid rdma_device `{rdma_device}`"))
        })?;
        let (ext_s_ptr, ext_s_len, ext_r_ptr, ext_r_len) = match external {
            Some(ext) => (
                ext.send_ptr as *mut c_void,
                ext.send_len as u64,
                ext.recv_ptr as *mut c_void,
                ext.recv_len as u64,
            ),
            None => (std::ptr::null_mut(), 0, std::ptr::null_mut(), 0),
        };
        let mut raw_info = PieRdmaEndpointInfo::default();
        let mut raw_handle: *mut c_void = std::ptr::null_mut();
        let rc = unsafe {
            pie_rdma_open_endpoint(
                c_dev.as_ptr(),
                port_num,
                cq_depth,
                max_send_wr,
                max_recv_wr,
                send_bytes as u64,
                recv_bytes as u64,
                ext_s_ptr,
                ext_s_len,
                ext_r_ptr,
                ext_r_len,
                local_psn,
                &raw mut raw_info,
                &raw mut raw_handle,
            )
        };
        if rc != 0 {
            return Err(map_err("open_endpoint", rc));
        }
        Ok(Box::new(MacosVerbsEndpoint {
            handle: Mutex::new(SendPtr(raw_handle)),
            info: LocalEndpointInfo {
                rdma_device: rdma_device.to_string(),
                lid: raw_info.lid,
                qpn: raw_info.qpn,
                psn: raw_info.psn,
                recv_rkey: raw_info.recv_rkey,
                recv_addr: raw_info.recv_addr,
                recv_len: raw_info.recv_len,
                send_len: raw_info.send_len,
            },
        }))
    }
}

impl VerbsEndpoint for MacosVerbsEndpoint {
    fn info(&self) -> &LocalEndpointInfo {
        &self.info
    }

    fn connect_uc(
        &self,
        remote_lid: u16,
        remote_qpn: u32,
        remote_psn: u32,
        port_num: u32,
    ) -> CommResult<()> {
        let guard = self.handle.lock().unwrap();
        let rc =
            unsafe { pie_rdma_connect_uc(guard.0, remote_lid, remote_qpn, remote_psn, port_num) };
        if rc != 0 {
            return Err(map_err("connect_uc", rc));
        }
        Ok(())
    }

    fn post_recv(&self, wr_id: u64, offset: usize, len: usize) -> CommResult<()> {
        let len = u32::try_from(len)
            .map_err(|_| CommError::Transport("tb_rdma recv len exceeds u32".into()))?;
        let guard = self.handle.lock().unwrap();
        let rc = unsafe { pie_rdma_post_recv(guard.0, wr_id, offset as u64, len) };
        if rc != 0 {
            return Err(map_err("post_recv", rc));
        }
        Ok(())
    }

    fn post_send(&self, wr_id: u64, offset: usize, len: usize) -> CommResult<()> {
        let len = u32::try_from(len)
            .map_err(|_| CommError::Transport("tb_rdma send len exceeds u32".into()))?;
        let guard = self.handle.lock().unwrap();
        let rc = unsafe { pie_rdma_post_send(guard.0, wr_id, offset as u64, len) };
        if rc != 0 {
            return Err(map_err("post_send", rc));
        }
        Ok(())
    }

    fn poll_cq(&self, out: &mut Vec<WcEntry>) -> CommResult<usize> {
        let mut raw = [PieRdmaWc::default(); 32];
        let guard = self.handle.lock().unwrap();
        let n = unsafe { pie_rdma_poll_cq(guard.0, raw.as_mut_ptr(), raw.len() as u32) };
        if n < 0 {
            return Err(map_err("poll_cq", n));
        }
        for wc in &raw[..n as usize] {
            out.push(WcEntry {
                wr_id: wc.wr_id,
                status: wc.status,
                opcode: match wc.opcode {
                    1 => WcOpcode::Send,
                    2 => WcOpcode::Recv,
                    _ => WcOpcode::Other,
                },
                byte_len: wc.byte_len,
                imm_data: wc.imm_data,
            });
        }
        Ok(n as usize)
    }

    fn write_send_buf(&self, offset: usize, src: &[u8]) -> CommResult<()> {
        let guard = self.handle.lock().unwrap();
        let rc = unsafe {
            pie_rdma_write_send_buf(guard.0, offset as u64, src.as_ptr(), src.len() as u64)
        };
        if rc != 0 {
            return Err(map_err("write_send_buf", rc));
        }
        Ok(())
    }

    fn read_recv_buf(&self, offset: usize, dst: &mut [u8]) -> CommResult<()> {
        let guard = self.handle.lock().unwrap();
        let rc = unsafe {
            pie_rdma_read_recv_buf(guard.0, offset as u64, dst.as_mut_ptr(), dst.len() as u64)
        };
        if rc != 0 {
            return Err(map_err("read_recv_buf", rc));
        }
        Ok(())
    }

    fn read_send_buf(&self, offset: usize, dst: &mut [u8]) -> CommResult<()> {
        let guard = self.handle.lock().unwrap();
        let rc = unsafe {
            pie_rdma_read_send_buf(guard.0, offset as u64, dst.as_mut_ptr(), dst.len() as u64)
        };
        if rc != 0 {
            return Err(map_err("read_send_buf", rc));
        }
        Ok(())
    }
}
