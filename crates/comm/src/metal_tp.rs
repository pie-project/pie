//! Bootstrap of a same-node Metal tensor-parallel group
//! ([`CommTransportKind::MetalShm`]): every rank learns the group's
//! shared-memory name, its peers' pids, and a socket that turns readable the
//! moment a peer dies, over the channel's UDS coordinator.
//!
//! The segment itself is not touched here: its slot size follows the loaded
//! model, so `backend_metal::tp` creates-or-attaches it after load.
//! Peer death is the coordinator's fault watcher (socket EOF, or a fault frame
//! on any sibling's EOF or an abort); nothing after the barrier is timed.

use std::os::fd::AsRawFd;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::bridge::parse_transport_addr;
use crate::host::{FaultWatcherCloser, FaultWatcherReader, HostClient};
use crate::{
    CollectiveBackend, CommAuth, CommChannelConfig, CommError, CommHandshake, CommResult,
    CommTransportKind, HostCollective,
};

/// The longest name `shm_open` takes on macOS (`PSHMNAMLEN`), with its `/`.
pub const SHM_NAME_MAX: usize = 30;
const NAME_SLOT: usize = 32;

/// What a Metal TP rank opens its group with.
pub struct MetalTpBootstrap {
    /// `/pie-tp-<16 hex>`: unique to this group, one name for every rank.
    pub shm_name: String,
    pub rank: u32,
    pub world: u32,
    /// Every other rank's pid, in rank order.
    pub peer_pids: Vec<i32>,
    /// The fault watcher (`None` for a group of one); its fd is
    /// [`Self::death_fds`].
    pub watcher: Option<FaultWatcherReader>,
    /// Closes the watcher on teardown so a clean exit poisons no peer.
    pub closer: Option<FaultWatcherCloser>,
}

impl MetalTpBootstrap {
    /// The fds whose readability (or EOF) means a peer died.
    #[must_use]
    pub fn death_fds(&self) -> Vec<i32> {
        self.watcher.iter().map(AsRawFd::as_raw_fd).collect()
    }
}

/// A group name no other live group shares: the minting process, the time,
/// and the channel.
fn mint_name(comm: u32) -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos()) as u64;
    let key = u64::from(std::process::id()) ^ nanos ^ (u64::from(comm) << 48);
    format!("/pie-tp-{key:016x}")
}

fn check_name(name: &str) -> CommResult<()> {
    if name.starts_with('/')
        && name.len() <= SHM_NAME_MAX
        && name
            .bytes()
            .skip(1)
            .all(|b| b.is_ascii_alphanumeric() || b == b'-')
    {
        Ok(())
    } else {
        Err(CommError::Transport(format!(
            "metal TP group name `{name}` is not a shm name of at most {SHM_NAME_MAX} bytes"
        )))
    }
}

/// Connects rank `ch.local_rank` of `ch.world_size` to the channel's
/// coordinator, agrees the group's name (rank 0's mint) and pids, waits for
/// every rank, and keeps the connection as the group's fault watcher.
pub fn bootstrap(ch: &CommChannelConfig, auth_token: Option<&str>) -> CommResult<MetalTpBootstrap> {
    if ch.transport != CommTransportKind::MetalShm {
        return Err(CommError::InvalidConfig(format!(
            "channel {:?} is {:?}, not MetalShm",
            ch.id, ch.transport
        )));
    }
    let (rank, world) = (ch.local_rank, ch.world_size);
    if world == 0 || rank >= world {
        return Err(CommError::InvalidConfig(format!(
            "metal TP rank {rank} of world {world}"
        )));
    }
    if world == 1 {
        let shm_name = mint_name(ch.id.0);
        check_name(&shm_name)?;
        return Ok(MetalTpBootstrap {
            shm_name,
            rank,
            world,
            peer_pids: Vec::new(),
            watcher: None,
            closer: None,
        });
    }

    let peer = ch.peers.first().ok_or_else(|| {
        CommError::InvalidConfig(format!(
            "metal TP channel {:?} has no coordinator endpoint",
            ch.id
        ))
    })?;
    let addr = parse_transport_addr(CommTransportKind::Shm, &peer.address)?;
    let mut hs = CommHandshake::new(ch.id, rank, world);
    if let CommAuth::SharedSecret { token_id } = &ch.auth {
        let secret = auth_token.ok_or_else(|| {
            CommError::Auth(format!(
                "metal TP channel {:?} requires shared secret `{token_id}`",
                ch.id
            ))
        })?;
        hs.credential = Some(secret.to_string());
    }
    let client = HostClient::connect(&addr, hs)?;

    let mut slot = [0u8; NAME_SLOT];
    if rank == 0 {
        let name = mint_name(ch.id.0);
        slot[..name.len()].copy_from_slice(name.as_bytes());
    }
    let mut names = vec![0u8; NAME_SLOT * world as usize];
    client.all_gather_bytes(ch.id, &slot, &mut names)?;
    let minted = &names[..NAME_SLOT];
    let shm_name = String::from_utf8(
        minted[..minted.iter().position(|&b| b == 0).unwrap_or(NAME_SLOT)].to_vec(),
    )
    .map_err(|e| CommError::Transport(format!("metal TP group name: {e}")))?;
    check_name(&shm_name)?;

    let pids = client.all_gather_u64(ch.id, u64::from(std::process::id()))?;
    let peer_pids = pids
        .iter()
        .enumerate()
        .filter(|&(r, _)| r != rank as usize)
        .map(|(_, &pid)| {
            i32::try_from(pid).map_err(|_| CommError::Transport(format!("peer pid {pid}")))
        })
        .collect::<CommResult<Vec<_>>>()?;

    HostCollective::barrier(&client, ch.id)?;
    let (watcher, closer) = client.into_fault_watcher()?;
    Ok(MetalTpBootstrap {
        shm_name,
        rank,
        world,
        peer_pids,
        watcher: Some(watcher),
        closer: Some(closer),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::HostCoordinator;
    use crate::{CommGroupKind, HandshakePolicy, PeerEndpoint, format_transport_addr};

    fn channel(addr: &str, rank: u32, world: u32) -> CommChannelConfig {
        CommChannelConfig {
            id: poem_ir::CommId(41),
            kind: CommGroupKind::Tp,
            transport: CommTransportKind::MetalShm,
            world_size: world,
            local_rank: rank,
            peers: vec![PeerEndpoint {
                rank: 0,
                node_id: "local".into(),
                address: addr.into(),
                device_ordinal: None,
                trunks: Vec::new(),
            }],
            auth: CommAuth::SharedSecret {
                token_id: "shard-auth".into(),
            },
            topology: crate::CommTopology::Star,
            listen_addr: None,
        }
    }

    /// Two ranks agree one shm name of at most 30 bytes and each other's pid,
    /// and a rank's death turns the survivor's death fd readable at once (no
    /// timer: the read below blocks until the coordinator reports it).
    #[test]
    #[allow(unsafe_code)]
    fn two_ranks_agree_a_group_and_a_peer_death_wakes_the_survivor() {
        let dir = std::env::temp_dir().join(format!("pie-metal-tp-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let policy = HandshakePolicy::open_loopback(poem_ir::CommId(41), 2)
            .with_shared_secret("shard-auth", "secret");
        let coord = HostCoordinator::bind_uds(dir.join("tp.sock"), policy, None).unwrap();
        let addr = format_transport_addr(coord.addr());

        let other = {
            let addr = addr.clone();
            std::thread::spawn(move || bootstrap(&channel(&addr, 1, 2), Some("secret")).unwrap())
        };
        let zero = bootstrap(&channel(&addr, 0, 2), Some("secret")).unwrap();
        let one = other.join().unwrap();

        assert_eq!(zero.shm_name, one.shm_name);
        assert!(
            zero.shm_name.starts_with("/pie-tp-") && zero.shm_name.len() <= SHM_NAME_MAX,
            "{}",
            zero.shm_name
        );
        let me = i32::try_from(std::process::id()).unwrap();
        assert_eq!(
            (zero.peer_pids.clone(), one.peer_pids.clone()),
            (vec![me], vec![me])
        );
        assert_eq!((zero.rank, one.rank, zero.world), (0, 1, 2));
        let death = zero.death_fds();
        assert_eq!(death.len(), 1);

        // Rank 1 dies: its coordinator connection closes without a Close.
        drop(one);
        let mut pfd = libc::pollfd {
            fd: death[0],
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: one live pollfd; -1 waits with no timer for the coordinator's report.
        let ready = unsafe { libc::poll(&raw mut pfd, 1, -1) };
        assert_eq!(
            ready,
            1,
            "poll on the death fd: {}",
            std::io::Error::last_os_error()
        );
        assert!(
            pfd.revents & (libc::POLLIN | libc::POLLHUP) != 0,
            "revents {:#x}",
            pfd.revents
        );
        let mut zero = zero;
        let reason = zero.watcher.take().unwrap().wait_for_fault();
        assert!(!reason.is_empty(), "a fault reason");
    }

    #[test]
    fn a_group_of_one_needs_no_coordinator() {
        let solo = bootstrap(&channel("unused", 0, 1), None).unwrap();
        assert!(solo.peer_pids.is_empty() && solo.death_fds().is_empty());
        check_name(&solo.shm_name).unwrap();
    }
}
