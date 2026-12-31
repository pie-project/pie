//! The readout widen a guest pass reads bf16 rows through: its WGSL and
//! config.

use crate::error::{Fault, Result};

pub const WG: u32 = 256;

/// The workgroups a widen of `lanes` values launches: a value an invocation,
/// up to the most an axis takes on every device. Past them an invocation
/// steps on over what was launched, value by value, to its row's end, so a
/// row of any length widens in one launch.
#[must_use]
pub fn groups(lanes: u32) -> u32 {
    lanes.div_ceil(WG).clamp(1, crate::run::GROUPS_AN_AXIS)
}

/// The widen's WGSL with binding 2 (its config) in address space `$cfg`.
macro_rules! widen_source {
    ($cfg:literal) => {
        concat!(
            r#"
@group(0) @binding(0) var<storage, read>       src : array<u32>;
@group(0) @binding(1) var<storage, read_write> dst : array<u32>;

struct Cfg {
  src_half : u32,
  dst_word : u32,
  lanes    : u32,
  pad      : u32,
};
@group(0) @binding(2) "#,
            $cfg,
            r#" cfg : Cfg;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid : vec3<u32>,
        @builtin(num_workgroups) launched : vec3<u32>) {
  for (var i = gid.x; i < cfg.lanes; i += launched.x * 256u) {
    let e = cfg.src_half + i;
    let w = src[e >> 1u];
    var half : u32 = w & 0xffffu;
    if ((e & 1u) == 1u) { half = w >> 16u; }
    dst[cfg.dst_word + i] = half << 16u;
  }
}
"#
        )
    };
}

/// The widen with its config in a storage buffer: Vulkan binds binding 2
/// as one.
pub const STORAGE_SOURCE: &str = widen_source!("var<storage, read>");

/// The widen with its config in a uniform buffer: WebGPU binds binding 2
/// as one.
pub const UNIFORM_SOURCE: &str = widen_source!("var<uniform>");

/// The widen over a table of configs, one row of a pass's outputs each
/// (`gid.y`): every row read from one source into one destination widens in
/// one dispatch, the table at the dispatch's offset into its buffer.
pub const TABLE_SOURCE: &str = r#"
@group(0) @binding(0) var<storage, read>       src : array<u32>;
@group(0) @binding(1) var<storage, read_write> dst : array<u32>;

struct Cfg {
  src_half : u32,
  dst_word : u32,
  lanes    : u32,
  pad      : u32,
};
@group(0) @binding(2) var<storage, read> table : array<Cfg>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid : vec3<u32>,
        @builtin(num_workgroups) launched : vec3<u32>) {
  let cfg = table[gid.y];
  for (var i = gid.x; i < cfg.lanes; i += launched.x * 256u) {
    let e = cfg.src_half + i;
    let w = src[e >> 1u];
    var half : u32 = w & 0xffffu;
    if ((e & 1u) == 1u) { half = w >> 16u; }
    dst[cfg.dst_word + i] = half << 16u;
  }
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Cfg {
    /// The source's first bf16, in halves: a row of an odd width starts
    /// mid-word.
    pub src_half: u32,
    pub dst_word: u32,
    pub lanes: u32,
    pub pad: u32,
}

/// Byte offset `at` into a buffer as the bf16 half the widen's source
/// names, a u32; an offset off a half, or past what a u32 names, is refused.
pub fn half(at: u64) -> Result<u32> {
    if !at.is_multiple_of(2) {
        return Err(Fault::Program {
            at: "guest::widen",
            why: format!("a widen reads whole bf16 values, and was offered byte offset {at}"),
        });
    }
    u32::try_from(at / 2).map_err(|_| Fault::Ceiling {
        what: "bf16 values into a buffer (a readout widen's source offset is u32 halves)",
        need: at / 2,
        have: u64::from(u32::MAX),
    })
}

/// Byte offset `at` into a buffer as the word the widen's config names, a
/// u32: an offset past it is refused, where a clamp would point the widen at
/// the last word a u32 names.
pub fn word(at: u64) -> Result<u32> {
    u32::try_from(at / 4).map_err(|_| Fault::Ceiling {
        what: "words into a buffer (a readout widen's offsets are u32 words)",
        need: at / 4,
        have: u64::from(u32::MAX),
    })
}

#[must_use]
pub fn config_bytes(cfg: Cfg) -> [u8; size_of::<Cfg>()] {
    let mut out = [0u8; size_of::<Cfg>()];
    out[0..4].copy_from_slice(&cfg.src_half.to_le_bytes());
    out[4..8].copy_from_slice(&cfg.dst_word.to_le_bytes());
    out[8..12].copy_from_slice(&cfg.lanes.to_le_bytes());
    out[12..16].copy_from_slice(&cfg.pad.to_le_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::word;
    use crate::error::Fault;

    /// An offset the config's u32 word cannot name is refused by name.
    #[test]
    fn a_widen_offset_past_u32_words_is_refused() {
        assert_eq!(word(0).ok(), Some(0));
        assert_eq!(word(4 * u64::from(u32::MAX)).ok(), Some(u32::MAX));
        let refused = word(4 << 32).expect_err("past u32 words");
        assert!(
            matches!(
                refused,
                Fault::Ceiling { need, have, .. } if need == 1 << 32 && have == u64::from(u32::MAX)
            ),
            "{refused}"
        );
    }
}
