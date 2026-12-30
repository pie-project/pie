//! The compiled instantiations, by key: an entry's name at the baseline,
//! `name.tier` above it.

use crate::kernels_slang::encode::{Element, Target, Tier, refuse};
use crate::kernels_slang::error::Error;

mod generated {
    include!(concat!(env!("OUT_DIR"), "/census.rs"));
    include!(concat!(env!("OUT_DIR"), "/spirv.rs"));
    include!(concat!(env!("OUT_DIR"), "/wgsl.rs"));
}

pub use generated::{CENSUS, POOL_OWN_MAX, SPIRV, WGSL};

/// The key `name` is built under at `tier`, if it is instantiated there:
/// looked up in an index of the census built once (every dispatch an
/// encode lays asks, the arm walk's millions of them too).
#[must_use]
pub fn key(name: &str, tier: Tier) -> Option<&'static str> {
    type Index = rustc_hash::FxHashMap<&'static str, Vec<(&'static str, &'static str)>>;
    static INDEX: std::sync::OnceLock<Index> = std::sync::OnceLock::new();
    let tier = tier.name();
    INDEX
        .get_or_init(|| {
            let mut index = Index::with_capacity_and_hasher(CENSUS.len(), Default::default());
            for &(key, name, tier, _) in CENSUS {
                index.entry(name).or_default().push((tier, key));
            }
            index
        })
        .get(name)?
        .iter()
        .find(|(at, _)| *at == tier)
        .map(|&(_, key)| key)
}

/// The storage bindings of the kernel built under `key` for `target`, by
/// number: each its name in the kernel's source and the element the module
/// reads there. A build without `target`'s modules launches none of them and
/// states no binding; a key one with them does not carry is refused.
pub fn elements(
    target: Target,
    key: &'static str,
) -> Result<&'static [(&'static str, Element)], Error> {
    type Index = rustc_hash::FxHashMap<&'static str, &'static [(&'static str, Element)]>;
    static INDEX: [std::sync::OnceLock<Index>; 2] = [const { std::sync::OnceLock::new() }; 2];
    let (index, table) = match target {
        Target::Spirv => (&INDEX[0], generated::SPIRV_ELEMENTS),
        Target::Wgsl => (&INDEX[1], generated::WGSL_ELEMENTS),
    };
    let index = index.get_or_init(|| table.iter().copied().collect());
    match index.get(key) {
        Some(elements) => Ok(elements),
        None if table.is_empty() => Ok(&[]),
        None => Err(refuse(
            key,
            format!("this build's {target:?} modules state no bindings for it"),
        )),
    }
}

/// Refuses the kernel built under `key` for `target` on a device whose
/// narrowest subgroup holds `held` lanes, where its folds count on more
/// (`[Lanes]` in its own source): it would fold a part of a row, and say
/// nothing.
pub fn holds_lanes(target: Target, key: &'static str, held: u32) -> Result<(), Error> {
    let table = match target {
        Target::Spirv => generated::SPIRV_LANES,
        Target::Wgsl => generated::WGSL_LANES,
    };
    match table.iter().find(|(at, _)| *at == key) {
        Some(&(_, least)) if held < least => Err(refuse(
            key,
            format!("it folds over {least} lanes of a subgroup, and this device's hold {held}"),
        )),
        _ => Ok(()),
    }
}

/// The SPIR-V module built under `key`, if this build carries it.
#[must_use]
pub fn spirv(key: &str) -> Option<&'static [u8]> {
    SPIRV
        .iter()
        .find(|(k, _, _)| *k == key)
        .map(|(_, _, words)| *words)
}

/// The WGSL module built under `key`, if this build carries it.
#[must_use]
pub fn wgsl(key: &str) -> Option<&'static str> {
    WGSL.iter()
        .find(|(k, _, _)| *k == key)
        .map(|(_, _, text)| *text)
}

/// The one-segment WGSL form of `key` (`<key>.s1`, `kernels/prim/pool.slang`'s
/// `PIE_POOL_SEG_COUNT=1`), where `key` binds the pool and this build
/// carries it.
#[must_use]
pub fn wgsl_one_segment(key: &str) -> Option<&'static str> {
    let one = format!("{key}.s1");
    WGSL.iter()
        .find(|(k, _, _)| *k == one)
        .map(|(_, _, text)| *text)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every pool form a WGSL build carries has its one-segment form beside
    /// it, which binds one segment (its others name it) and the kernel's own
    /// buffers as before.
    #[test]
    fn a_pool_form_has_its_one_segment_form() {
        for (key, _, text) in WGSL.iter().filter(|(k, _, _)| !k.ends_with(".s1")) {
            if !text.contains("pie_seg1") {
                continue;
            }
            let one = wgsl_one_segment(key).unwrap_or_else(|| panic!("{key} has no `.s1` form"));
            assert!(!one.contains("pie_seg1"), "{key}.s1 binds a second segment");
            assert_eq!(
                one.matches("var<storage").count() + 3,
                text.matches("var<storage").count(),
                "{key}.s1 binds three segments fewer"
            );
        }
    }
}
