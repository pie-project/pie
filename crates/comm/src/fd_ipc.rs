//! Unix domain socket `SCM_RIGHTS` file-descriptor passing and authenticated
//! peer FD exchange (`FdExchanger`) for same-node cross-process GPU IPC
//! (`VK_KHR_external_memory_fd`, `VK_KHR_external_semaphore_fd`, POSIX SHM FDs).

#![allow(unsafe_code)]

use std::io;
use std::net::TcpStream;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};

/// Enables OS-level `SO_KEEPALIVE` on a long-lived control-plane TCP socket so
/// abrupt peer host/process loss surfaces as EOF/ECONNRESET without relying on
/// application-level wall-clock wait timeouts.
pub(crate) fn enable_tcp_keepalive(stream: &TcpStream) {
    let fd = stream.as_raw_fd();
    let one: libc::c_int = 1;
    // SAFETY: `fd` is a live TCP socket owned by `stream`, and `one` is a valid
    // stack `c_int` matching `sizeof(c_int)` for `SOL_SOCKET`/`SO_KEEPALIVE`.
    unsafe {
        let _ = libc::setsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_KEEPALIVE,
            (&raw const one).cast::<libc::c_void>(),
            std::mem::size_of::<libc::c_int>() as libc::socklen_t,
        );
    }
}
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use crate::{CommError, CommHandshake, CommResult, HandshakePolicy, verify_handshake};

const MAX_PASS_FDS: usize = 16;

/// Sends `payload` (must be non-empty on Unix `SCM_RIGHTS`) alongside `fds`
/// over a connected `UnixStream`.
pub fn send_fds(stream: &UnixStream, payload: &[u8], fds: &[RawFd]) -> CommResult<()> {
    if payload.is_empty() {
        return Err(CommError::InvalidConfig(
            "SCM_RIGHTS send_fds requires a non-empty payload".into(),
        ));
    }
    if fds.len() > MAX_PASS_FDS {
        return Err(CommError::InvalidConfig(format!(
            "SCM_RIGHTS send_fds exceeded max {MAX_PASS_FDS} fds (got {})",
            fds.len()
        )));
    }
    let mut iov = libc::iovec {
        iov_base: payload.as_ptr().cast_mut().cast(),
        iov_len: payload.len(),
    };
    let fd_bytes = core::mem::size_of_val(fds);
    let cmsg_space = if fds.is_empty() {
        0
    } else {
        // SAFETY: `CMSG_SPACE` is pure size arithmetic.
        unsafe { libc::CMSG_SPACE(fd_bytes as u32) as usize }
    };
    let mut cbuf = vec![0u8; cmsg_space.max(1)];

    // SAFETY: zero-initialized `msghdr` populated with valid `iov` and optional `SCM_RIGHTS`.
    let mut msg: libc::msghdr = unsafe { core::mem::zeroed() };
    msg.msg_iov = &raw mut iov;
    msg.msg_iovlen = 1;
    if !fds.is_empty() {
        msg.msg_control = cbuf.as_mut_ptr().cast();
        msg.msg_controllen = cmsg_space as _;
        // SAFETY: `cbuf` is sized to `CMSG_SPACE(fd_bytes)`.
        unsafe {
            let cmsg = libc::CMSG_FIRSTHDR(&raw const msg);
            (*cmsg).cmsg_level = libc::SOL_SOCKET;
            (*cmsg).cmsg_type = libc::SCM_RIGHTS;
            (*cmsg).cmsg_len = libc::CMSG_LEN(fd_bytes as u32) as _;
            core::ptr::copy_nonoverlapping(
                fds.as_ptr().cast::<u8>(),
                libc::CMSG_DATA(cmsg),
                fd_bytes,
            );
        }
    }

    loop {
        // SAFETY: `stream` is open and `msg` borrows live buffers.
        let n = unsafe { libc::sendmsg(stream.as_raw_fd(), &raw const msg, 0) };
        if n < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(CommError::Transport(format!(
                "sendmsg(SCM_RIGHTS) failed: {err}"
            )));
        }
        return Ok(());
    }
}

/// Receives a payload chunk and up to `max_fds` file descriptors via `SCM_RIGHTS`.
pub fn recv_fds(
    stream: &UnixStream,
    buf: &mut [u8],
    max_fds: usize,
) -> CommResult<(usize, Vec<OwnedFd>)> {
    if buf.is_empty() {
        return Err(CommError::InvalidConfig(
            "SCM_RIGHTS recv_fds requires a non-empty buffer".into(),
        ));
    }
    let cap_fds = max_fds.min(MAX_PASS_FDS);
    let fd_bytes = cap_fds * core::mem::size_of::<RawFd>();
    let cmsg_space = if cap_fds == 0 {
        0
    } else {
        // SAFETY: `CMSG_SPACE` is pure size arithmetic.
        unsafe { libc::CMSG_SPACE(fd_bytes as u32) as usize }
    };
    let mut cbuf = vec![0u8; cmsg_space.max(1)];
    let mut iov = libc::iovec {
        iov_base: buf.as_mut_ptr().cast(),
        iov_len: buf.len(),
    };

    // SAFETY: zero-initialized `msghdr` pointing to live `iov` and `cbuf`.
    let mut msg: libc::msghdr = unsafe { core::mem::zeroed() };
    msg.msg_iov = &raw mut iov;
    msg.msg_iovlen = 1;
    if cap_fds > 0 {
        msg.msg_control = cbuf.as_mut_ptr().cast();
        msg.msg_controllen = cmsg_space as _;
    }

    #[cfg(target_os = "linux")]
    let flags = libc::MSG_CMSG_CLOEXEC;
    #[cfg(not(target_os = "linux"))]
    let flags = 0;

    let n = loop {
        // SAFETY: `stream` is open and `msg` borrows live buffers.
        let r = unsafe { libc::recvmsg(stream.as_raw_fd(), &raw mut msg, flags) };
        if r < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(CommError::Transport(format!(
                "recvmsg(SCM_RIGHTS) failed: {err}"
            )));
        }
        break r as usize;
    };
    if n == 0 {
        return Err(CommError::Transport(
            "recvmsg(SCM_RIGHTS): peer closed socket".into(),
        ));
    }

    let mut out_fds = Vec::new();
    // SAFETY: iterating valid control headers written by kernel into `cbuf`.
    unsafe {
        let mut cmsg = libc::CMSG_FIRSTHDR(&raw const msg);
        while !cmsg.is_null() {
            if (*cmsg).cmsg_level == libc::SOL_SOCKET && (*cmsg).cmsg_type == libc::SCM_RIGHTS {
                let data_ptr = libc::CMSG_DATA(cmsg);
                let hdr_offset = data_ptr as usize - cmsg as usize;
                let payload_len = ((*cmsg).cmsg_len as usize).saturating_sub(hdr_offset);
                let count = payload_len / core::mem::size_of::<RawFd>();
                for i in 0..count {
                    let mut raw: RawFd = -1;
                    core::ptr::copy_nonoverlapping(
                        data_ptr.add(i * core::mem::size_of::<RawFd>()),
                        (&raw mut raw).cast::<u8>(),
                        core::mem::size_of::<RawFd>(),
                    );
                    if raw >= 0 {
                        out_fds.push(OwnedFd::from_raw_fd(raw));
                    }
                }
            }
            cmsg = libc::CMSG_NXTHDR(&raw const msg, cmsg);
        }
    }
    Ok((n, out_fds))
}

struct ExchangerState {
    /// Per-rank `(metadata_bytes, owned_fds)` deposited by each rank.
    deposited: Vec<Option<(Vec<u8>, Vec<OwnedFd>)>>,
    aborted: Option<String>,
}

/// Authenticated UDS `SCM_RIGHTS` all-gather rendezvous server allowing
/// `world_size` same-node OS processes to exchange Vulkan/SHM file descriptors.
pub struct FdExchanger {
    path: PathBuf,
    stop: Arc<AtomicBool>,
    state: Arc<(Mutex<ExchangerState>, Condvar)>,
    thread: Option<JoinHandle<()>>,
}

impl FdExchanger {
    pub fn bind(path: &Path, policy: HandshakePolicy) -> CommResult<Self> {
        let _ = std::fs::remove_file(path);
        let listener = UnixListener::bind(path).map_err(|e| {
            CommError::Transport(format!("bind fd exchanger {}: {e}", path.display()))
        })?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
        }
        listener
            .set_nonblocking(true)
            .map_err(|e| CommError::Transport(format!("set_nonblocking fd exchanger: {e}")))?;
        let world = policy.expected_world_size as usize;
        let state = Arc::new((
            Mutex::new(ExchangerState {
                deposited: (0..world).map(|_| None).collect(),
                aborted: None,
            }),
            Condvar::new(),
        ));
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let state_bg = Arc::clone(&state);
        let thread = std::thread::Builder::new()
            .name("pie-fd-exchanger".into())
            .spawn(move || {
                while !stop_bg.load(Ordering::Acquire) {
                    match listener.accept() {
                        Ok((stream, _)) => {
                            let st = Arc::clone(&state_bg);
                            let pol = policy.clone();
                            let _ = std::thread::Builder::new()
                                .name("pie-fd-peer".into())
                                .spawn(move || handle_peer(stream, &pol, &st));
                        }
                        Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(5));
                        }
                        Err(_) => break,
                    }
                }
            })
            .map_err(|e| CommError::Transport(format!("spawn fd exchanger: {e}")))?;

        Ok(Self {
            path: path.to_path_buf(),
            stop,
            state,
            thread: Some(thread),
        })
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for FdExchanger {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        {
            let (mu, cv) = &*self.state;
            let mut g = mu.lock().unwrap();
            if g.aborted.is_none() {
                g.aborted = Some("fd exchanger shut down".into());
            }
            cv.notify_all();
        }
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
        let _ = std::fs::remove_file(&self.path);
    }
}

fn handle_peer(
    stream: UnixStream,
    policy: &HandshakePolicy,
    state: &(Mutex<ExchangerState>, Condvar),
) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));

    let mut buf = vec![0u8; 64 * 1024];
    let Ok((n, fds)) = recv_fds(&stream, &mut buf, MAX_PASS_FDS) else {
        return;
    };
    let Ok((hs, meta)) = rmp_serde::from_slice::<(CommHandshake, Vec<u8>)>(&buf[..n]) else {
        return;
    };
    if verify_handshake(policy, &hs).is_err() {
        return;
    }
    let rank = hs.rank as usize;
    let world = policy.expected_world_size as usize;

    let (mu, cv) = state;
    let mut g = mu.lock().unwrap();
    if rank >= world {
        return;
    }
    g.deposited[rank] = Some((meta, fds));
    cv.notify_all();
    while g.aborted.is_none() && g.deposited.iter().any(Option::is_none) {
        g = cv.wait(g).unwrap();
    }
    if g.aborted.is_some() {
        return;
    }
    // Send each rank's `(rank, meta, fds)` back to this client in rank order.
    for (r, entry) in g.deposited.iter().enumerate() {
        let Some((rmeta, rfds)) = entry else {
            return;
        };
        let Ok(encoded) = rmp_serde::to_vec(&(r as u32, rmeta)) else {
            return;
        };
        let raw_fds: Vec<RawFd> = rfds.iter().map(AsRawFd::as_raw_fd).collect();
        if send_fds(&stream, &encoded, &raw_fds).is_err() {
            return;
        }
    }
}

/// Client call: deposits this rank's `(meta, fds)` at `exchanger_path` and
/// receives all `world_size` ranks' `(meta, Vec<OwnedFd>)` in rank order `0..world`.
pub fn exchange_all_fds(
    exchanger_path: &Path,
    handshake: CommHandshake,
    meta: &[u8],
    fds: &[RawFd],
    fds_per_rank: usize,
) -> CommResult<Vec<(Vec<u8>, Vec<OwnedFd>)>> {
    let stream = UnixStream::connect(exchanger_path).map_err(|e| {
        CommError::Transport(format!(
            "connect fd exchanger {}: {e}",
            exchanger_path.display()
        ))
    })?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));

    let world = handshake.world_size as usize;
    let payload = rmp_serde::to_vec(&(handshake, meta.to_vec()))
        .map_err(|e| CommError::Transport(format!("encode fd exchange request: {e}")))?;
    send_fds(&stream, &payload, fds)?;

    let mut out = Vec::with_capacity(world);
    let mut buf = vec![0u8; 64 * 1024];
    for expected_rank in 0..world {
        let (n, rfds) = recv_fds(&stream, &mut buf, fds_per_rank)?;
        let (rank, rmeta): (u32, Vec<u8>) = rmp_serde::from_slice(&buf[..n])
            .map_err(|e| CommError::Transport(format!("decode fd exchange reply: {e}")))?;
        if rank as usize != expected_rank {
            return Err(CommError::Transport(format!(
                "fd exchange rank order mismatch: expected {expected_rank}, got {rank}"
            )));
        }
        out.push((rmeta, rfds));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};

    #[test]
    fn uds_scm_rights_exchanges_real_fds_between_ranks() {
        let dir = std::env::temp_dir().join(format!("pie-fd-ipc-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let sock = dir.join("ex.sock");
        let comm_id = poem_ir::CommId(77);
        let policy = HandshakePolicy::open_loopback(comm_id, 2).with_shared_secret("k", "secret");
        let _ex = FdExchanger::bind(&sock, policy).unwrap();

        let make_tmp_fd = |msg: &[u8]| -> std::fs::File {
            let p = dir.join(format!("f-{}.bin", msg[0]));
            let mut f = std::fs::OpenOptions::new()
                .create(true)
                .truncate(true)
                .read(true)
                .write(true)
                .open(&p)
                .unwrap();
            f.write_all(msg).unwrap();
            f
        };

        let f0 = make_tmp_fd(b"rank0-gpu-slab");
        let f1 = make_tmp_fd(b"rank1-gpu-slab");
        let sock0 = sock.clone();
        let sock1 = sock.clone();

        let t0 = std::thread::spawn(move || {
            let mut hs = CommHandshake::new(comm_id, 0, 2);
            hs.credential = Some("secret".into());
            exchange_all_fds(&sock0, hs, b"meta0", &[f0.as_raw_fd()], 1).unwrap()
        });
        let t1 = std::thread::spawn(move || {
            let mut hs = CommHandshake::new(comm_id, 1, 2);
            hs.credential = Some("secret".into());
            exchange_all_fds(&sock1, hs, b"meta1", &[f1.as_raw_fd()], 1).unwrap()
        });

        let mut r0 = t0.join().unwrap();
        let r1 = t1.join().unwrap();
        assert_eq!(r0[0].0, b"meta0");
        assert_eq!(r0[1].0, b"meta1");
        assert_eq!(r1[0].0, b"meta0");
        assert_eq!(r1[1].0, b"meta1");

        // Read rank 1's file through the OwnedFd passed to rank 0 via SCM_RIGHTS!
        let peer_fd = r0.remove(1).1.into_iter().next().unwrap();
        let mut peer_file = std::fs::File::from(peer_fd);
        let mut got = String::new();
        use std::io::Seek;
        peer_file.seek(io::SeekFrom::Start(0)).unwrap();
        peer_file.read_to_string(&mut got).unwrap();
        assert_eq!(got, "rank1-gpu-slab");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
