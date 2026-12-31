//! The walk a chunked gated-delta fire takes, by what of its device and its
//! shape decide it: one function the CUDA kernels walk by and the voxel
//! fit's ledger prices by, so the ledger counts the planes of the walk the
//! device takes, not of every walk.

/// The value columns one block of the chunked scan carries: half a head,
/// so a lone long request still spreads over twice its heads' blocks. A
/// captured fire states its bucket's lanes, not the live ones, so the width
/// cannot follow the batch.
pub(crate) const SCAN_BV: u32 = 64;

/// A quarter head a block, where a block cannot hold half a head's scan
/// (99 KiB: an RTX 30/40/50, an A40, an L4, a DGX Spark).
pub(crate) const SCAN_BV_NARROW: u32 = 32;

/// The shared memory one block of the chunked scan holds at key width
/// `k_dim` and `bv` value columns: its prep is smaller.
pub(crate) const fn scan_smem_at(k_dim: u32, bv: u32) -> u32 {
    const CH: u32 = 64;
    const LD: u32 = 136;
    const LDC: u32 = 72;
    const FLOAT: u32 = 4;
    let ldv = bv + 8;
    (3 * CH * LD + CH * ldv + CH * LDC + k_dim * ldv + 2 * CH * ldv) * 2 + 2 * CH * FLOAT
}

/// The widths of a gated-delta recurrence: its key and value heads (a
/// whole number of key heads to each value head), each head's key and
/// value width. Its `qkv` row is the queries' and keys' and the values'
/// together, so whole 16s of each head's widths load it 8 wide.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GdnShape {
    pub k_heads: u32,
    pub v_heads: u32,
    pub k_dim: u32,
    pub v_dim: u32,
}

impl GdnShape {
    /// Whether a step (a fire of a row a lane) walks fused, landing its
    /// rows from `qkv` itself, no plane staged: a value width of whole 16s,
    /// a key width of whole 16s up to 128.
    #[must_use]
    pub const fn steps_fused(self) -> bool {
        self.v_dim.is_multiple_of(16) && self.k_dim.is_multiple_of(16) && self.k_dim <= 128
    }

    /// Whether a staged walk repeats its keys a value head: a key width
    /// past the warp-tiled scan's 256 under grouped heads.
    #[must_use]
    pub const fn repeats_keys(self) -> bool {
        self.v_heads != self.k_heads && self.k_dim > 256
    }
}

/// What of a device decides the walk a chunked gated-delta fire takes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GdnDevice {
    /// Whether it runs the tcgen05 walk: a part with tcgen05 whose tuning
    /// takes it.
    pub tc5: bool,
    /// Whether its tuning takes the two-launch scan.
    pub fused: bool,
    /// The shared memory a block opts into.
    pub smem_optin: Option<u32>,
    /// The most rows a fire scans in order.
    pub scan_until: u32,
    /// Whether the fire's rows are f32, which the staged walks alone read.
    pub wide: bool,
}

/// The walk a chunked gated-delta fire takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GdnWalk {
    /// The tcgen05 walk: no plane, its output landed by TMA.
    Tc5,
    /// The two-launch scan at its value columns a block: its prep's planes
    /// over the rows and a chunk, its `p` a chunk slot.
    Fused(u32),
    /// The three wmma launches over staged planes: every card runs it.
    Split,
    /// A scan over staged planes in order: a short fire's, a verify's, a
    /// shape no wide walk takes.
    Staged,
}

impl GdnDevice {
    /// The value columns a 128-wide prefill's two-launch scan takes a block,
    /// where the profile turns the scan on and this device's blocks can opt
    /// into its shared memory at half a head, else a quarter.
    #[must_use]
    pub fn fused_scan(self, k_dim: u32) -> Option<u32> {
        if !self.fused {
            return None;
        }
        let cap = self.smem_optin?;
        [SCAN_BV, SCAN_BV_NARROW]
            .into_iter()
            .find(|&bv| cap >= scan_smem_at(k_dim, bv))
    }

    /// The walk a chunked fire of `rows` rows takes at `shape` on this
    /// device: a fire scanning in order (`scanned`: a verify's tail, a
    /// serial walk), or of no more rows than the device scans in order,
    /// of f32 rows, or of widths no wide walk takes, staged; else the tcgen05 walk where
    /// the device runs it and the fire lands no snapshot (`snapshots`), the
    /// two-launch scan where its blocks hold it, the three launches where
    /// they do not.
    #[must_use]
    pub fn walk(self, rows: u32, shape: GdnShape, scanned: bool, snapshots: bool) -> GdnWalk {
        let full = shape.k_dim == 128 && shape.v_dim == 128;
        if self.wide || !full || scanned || rows <= self.scan_until {
            return GdnWalk::Staged;
        }
        if self.tc5 && !snapshots {
            return GdnWalk::Tc5;
        }
        self.fused_scan(shape.k_dim)
            .map_or(GdnWalk::Split, GdnWalk::Fused)
    }
}

#[cfg(test)]
mod tests {
    use super::{GdnDevice, GdnShape, GdnWalk, SCAN_BV, SCAN_BV_NARROW, scan_smem_at};

    /// A B200 or H100 block opts into 227 KiB, an A100 into 163 KiB; an
    /// RTX 30/40/50 or a DGX Spark into 99 KiB, short of the scan.
    #[test]
    fn the_scan_fits_a_datacenter_block_and_not_a_99_kib_one() {
        assert!(scan_smem_at(128, SCAN_BV) <= 232_448);
        assert!(scan_smem_at(128, SCAN_BV) <= 166_912);
        assert!(scan_smem_at(128, SCAN_BV) > 101_376);
        assert!(scan_smem_at(128, SCAN_BV_NARROW) <= 101_376);
    }

    /// A 128-wide recurrence of 16 key heads, 32 value heads (haru's).
    const WIDE: GdnShape = GdnShape {
        k_heads: 16,
        v_heads: 32,
        k_dim: 128,
        v_dim: 128,
    };

    /// A fire takes one walk on a device, by its rows and what the device
    /// runs: an L40S the two-launch scan a quarter head a block, an H100 at
    /// half a head, a part with tcgen05 its walk where the fire lands no
    /// snapshot, a device whose tuning declines the scan the three
    /// launches; a short fire, a verify's or a narrow recurrence's, staged.
    #[test]
    fn a_fire_takes_the_walk_its_device_and_rows_decide() {
        let l40s = GdnDevice {
            tc5: false,
            fused: true,
            smem_optin: Some(99 * 1024),
            scan_until: 32,
            wide: false,
        };
        let h100 = GdnDevice {
            smem_optin: Some(227 * 1024),
            ..l40s
        };
        let b200 = GdnDevice { tc5: true, ..h100 };
        let declined = GdnDevice {
            fused: false,
            ..l40s
        };
        assert_eq!(l40s.walk(77_936, WIDE, false, false), GdnWalk::Fused(32));
        assert_eq!(h100.walk(77_936, WIDE, false, false), GdnWalk::Fused(64));
        assert_eq!(b200.walk(77_936, WIDE, false, false), GdnWalk::Tc5);
        assert_eq!(b200.walk(77_936, WIDE, false, true), GdnWalk::Fused(64));
        assert_eq!(declined.walk(77_936, WIDE, false, false), GdnWalk::Split);
        assert_eq!(l40s.walk(32, WIDE, false, false), GdnWalk::Staged);
        assert_eq!(l40s.walk(33, WIDE, true, false), GdnWalk::Staged);
        let narrow = GdnShape { k_dim: 64, ..WIDE };
        assert_eq!(h100.walk(77_936, narrow, false, false), GdnWalk::Staged);
        let f32s = GdnDevice { wide: true, ..b200 };
        assert_eq!(f32s.walk(77_936, WIDE, false, false), GdnWalk::Staged);
    }
}
