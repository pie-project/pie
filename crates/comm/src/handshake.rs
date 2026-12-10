//! Mandatory ABI, schema-hash, and token/mTLS authentication handshake for
//! cross-process `comm` links (Rev 7 §3.4).

use poem_ir::CommId;
use serde::{Deserialize, Serialize};

use crate::{CommAuth, CommError, CommResult};

/// Current wire protocol version verified by [`verify_handshake`].
pub const COMM_PROTOCOL_VERSION: u32 = 1;

/// Handshake envelope sent as the very first frame on every `comm` UDS/TCP link.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommHandshake {
    pub protocol_version: u32,
    pub poem_ir_schema_hash: u64,
    pub eta_ir_schema_hash: u64,
    pub build_abi_stamp: String,
    pub comm: CommId,
    pub rank: u32,
    pub world_size: u32,
    /// Pre-shared secret presented when `CommAuth::SharedSecret` is enabled, or
    /// peer certificate fingerprint when `CommAuth::Mtls` is enabled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub credential: Option<String>,
}

impl CommHandshake {
    #[must_use]
    pub fn new(comm: CommId, rank: u32, world_size: u32) -> Self {
        Self {
            protocol_version: COMM_PROTOCOL_VERSION,
            poem_ir_schema_hash: 0,
            eta_ir_schema_hash: 0,
            build_abi_stamp: env!("CARGO_PKG_VERSION").to_string(),
            comm,
            rank,
            world_size,
            credential: None,
        }
    }
}

/// Server-side verification policy enforced before admitting any peer rank.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HandshakePolicy {
    pub expected_protocol_version: u32,
    pub expected_poem_ir_schema_hash: u64,
    pub expected_eta_ir_schema_hash: u64,
    pub expected_build_abi_stamp: String,
    pub expected_comm: CommId,
    pub expected_world_size: u32,
    pub auth: CommAuth,
    /// Expected secret material for `CommAuth::SharedSecret` (loaded from `--auth-token-file`).
    pub expected_secret: Option<String>,
}

impl HandshakePolicy {
    #[must_use]
    pub fn open_loopback(comm: CommId, world_size: u32) -> Self {
        Self {
            expected_protocol_version: COMM_PROTOCOL_VERSION,
            expected_poem_ir_schema_hash: 0,
            expected_eta_ir_schema_hash: 0,
            expected_build_abi_stamp: env!("CARGO_PKG_VERSION").to_string(),
            expected_comm: comm,
            expected_world_size: world_size,
            auth: CommAuth::None,
            expected_secret: None,
        }
    }

    #[must_use]
    pub fn with_shared_secret(
        mut self,
        token_id: impl Into<String>,
        secret: impl Into<String>,
    ) -> Self {
        self.auth = CommAuth::SharedSecret {
            token_id: token_id.into(),
        };
        self.expected_secret = Some(secret.into());
        self
    }

    #[must_use]
    pub fn with_mtls(mut self, cert_fingerprint: impl Into<String>) -> Self {
        self.auth = CommAuth::Mtls {
            cert_fingerprint: cert_fingerprint.into(),
        };
        self
    }
}

/// Constant-time byte comparison for shared secrets and certificate fingerprints.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Verifies a peer's [`CommHandshake`] against `policy` before admitting it to a collective.
pub fn verify_handshake(policy: &HandshakePolicy, peer: &CommHandshake) -> CommResult<()> {
    if peer.protocol_version != policy.expected_protocol_version {
        return Err(CommError::InvalidConfig(format!(
            "comm protocol_version mismatch: expected {}, got {}",
            policy.expected_protocol_version, peer.protocol_version
        )));
    }
    if peer.poem_ir_schema_hash != policy.expected_poem_ir_schema_hash {
        return Err(CommError::InvalidConfig(format!(
            "poem_ir_schema_hash mismatch: expected {:#x}, got {:#x}",
            policy.expected_poem_ir_schema_hash, peer.poem_ir_schema_hash
        )));
    }
    if peer.eta_ir_schema_hash != policy.expected_eta_ir_schema_hash {
        return Err(CommError::InvalidConfig(format!(
            "eta_ir_schema_hash mismatch: expected {:#x}, got {:#x}",
            policy.expected_eta_ir_schema_hash, peer.eta_ir_schema_hash
        )));
    }
    if peer.build_abi_stamp != policy.expected_build_abi_stamp {
        return Err(CommError::InvalidConfig(format!(
            "build_abi_stamp mismatch: expected {:?}, got {:?}",
            policy.expected_build_abi_stamp, peer.build_abi_stamp
        )));
    }
    if peer.comm != policy.expected_comm {
        return Err(CommError::UnknownChannel(peer.comm));
    }
    if peer.world_size != policy.expected_world_size {
        return Err(CommError::InvalidConfig(format!(
            "world_size mismatch: expected {}, got {}",
            policy.expected_world_size, peer.world_size
        )));
    }
    if peer.rank >= policy.expected_world_size {
        return Err(CommError::RankOutOfRange {
            rank: peer.rank,
            world: policy.expected_world_size,
        });
    }

    match &policy.auth {
        CommAuth::None => Ok(()),
        CommAuth::SharedSecret { token_id } => {
            let expected = policy.expected_secret.as_deref().ok_or_else(|| {
                CommError::Auth(format!(
                    "server policy requires SharedSecret `{token_id}` but no secret was configured"
                ))
            })?;
            let presented = peer.credential.as_deref().ok_or_else(|| {
                CommError::Auth(format!(
                    "peer rank {} omitted required SharedSecret `{token_id}`",
                    peer.rank
                ))
            })?;
            if !constant_time_eq(expected.as_bytes(), presented.as_bytes()) {
                return Err(CommError::Auth(format!(
                    "peer rank {} presented invalid SharedSecret for `{token_id}`",
                    peer.rank
                )));
            }
            Ok(())
        }
        CommAuth::Mtls { cert_fingerprint } => {
            let presented = peer.credential.as_deref().ok_or_else(|| {
                CommError::Auth(format!(
                    "peer rank {} omitted required mTLS certificate fingerprint",
                    peer.rank
                ))
            })?;
            if !constant_time_eq(cert_fingerprint.as_bytes(), presented.as_bytes()) {
                return Err(CommError::Auth(format!(
                    "peer rank {} mTLS certificate fingerprint mismatch",
                    peer.rank
                )));
            }
            Ok(())
        }
    }
}
