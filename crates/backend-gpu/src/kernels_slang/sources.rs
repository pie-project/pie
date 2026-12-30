//! The compiled instantiations, by key: an entry's name at the baseline,
//! `name.tier` above it.

use std::sync::OnceLock;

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
    static INDEX: OnceLock<Index> = OnceLock::new();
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
    static INDEX: [OnceLock<Index>; 2] = [const { OnceLock::new() }; 2];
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

/// A target's units (`build.rs`), each unpacked the first time a module of
/// its is asked for, and held.
struct Units {
    packed: &'static [(&'static [u8], usize)],
    places: &'static [(&'static str, usize, std::ops::Range<usize>)],
    held: OnceLock<Box<[OnceLock<Vec<u8>>]>>,
}

impl Units {
    const fn new(
        packed: &'static [(&'static [u8], usize)],
        places: &'static [(&'static str, usize, std::ops::Range<usize>)],
    ) -> Self {
        let held = OnceLock::new();
        Self {
            packed,
            places,
            held,
        }
    }

    fn module(&'static self, key: &str) -> Option<&'static [u8]> {
        let (_, unit, place) = self.places.iter().find(|(k, ..)| *k == key)?;
        let held =
            (self.held).get_or_init(|| self.packed.iter().map(|_| OnceLock::new()).collect());
        let modules = held[*unit].get_or_init(|| {
            let (frame, bytes) = self.packed[*unit];
            let mut modules = Vec::with_capacity(bytes);
            ruzstd::decoding::FrameDecoder::new()
                .decode_all_to_vec(frame, &mut modules)
                .expect("a frame build.rs packed");
            modules
        });
        Some(&modules[place.clone()])
    }
}

/// The SPIR-V module built under `key`, if this build carries it.
#[must_use]
pub fn spirv(key: &str) -> Option<&'static [u8]> {
    static UNITS: Units = Units::new(generated::SPIRV_UNITS, SPIRV);
    UNITS.module(key)
}

/// The WGSL module built under `key`, if this build carries it.
#[must_use]
pub fn wgsl(key: &str) -> Option<&'static str> {
    static UNITS: Units = Units::new(generated::WGSL_UNITS, WGSL);
    UNITS
        .module(key)
        .map(|text| std::str::from_utf8(text).expect("slangc writes UTF-8"))
}

/// The one-segment WGSL form of `key` (`<key>.s1`, `kernels/prim/pool.slang`'s
/// `PIE_POOL_SEG_COUNT=1`), where `key` binds the pool and this build
/// carries it.
#[must_use]
pub fn wgsl_one_segment(key: &str) -> Option<&'static str> {
    wgsl(&format!("{key}.s1"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every pool form a WGSL build carries has its one-segment form beside
    /// it, which binds one segment (its others name it) and the kernel's own
    /// buffers as before.
    #[test]
    fn a_pool_form_has_its_one_segment_form() {
        for (key, ..) in WGSL.iter().filter(|(k, ..)| !k.ends_with(".s1")) {
            let text = wgsl(key).expect("a key of the table");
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
