//! What a release's quantized leg is, as its format states it: the scheme
//! its codes are stored in, the dtype they make, and the planes beside them
//! that scale them, each by its name (`told(w, name)` returning
//! `layout(...)`). An import reads a release's quantized leg by these alone:
//! no plane is found by a name spelled beside its codes.

use std::cell::RefCell;
use std::collections::BTreeMap;

use crate::Dtype;

use super::Error;

/// How a release stores a quantized leg's codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Scheme {
    /// MLX's affine words beside bf16 scales and biases, a group each.
    Affine,
    /// e4m3 codes beside f32 or bf16 factors: a 128-square block, a row, or
    /// the whole tensor, each.
    Fp8,
    /// e4m3 codes beside e8m0 exponents, a block each.
    Mxfp8,
    /// e2m1 pairs beside e8m0 exponents, one a 32.
    Mxfp4,
    /// e2m1 pairs beside e4m3 scales, a tensor scale, and an input scale.
    Nvfp4,
    /// AWQ's or GPTQ's packed int4 words beside fp16 scales and packed
    /// zeros, a group each, and GPTQ's group of each input channel.
    Int4,
    /// Signed bytes beside float scales, one a row.
    Int8,
}

impl Scheme {
    /// The scheme a format names.
    pub fn named(name: &str) -> Option<Scheme> {
        Some(match name {
            "affine" => Scheme::Affine,
            "fp8" => Scheme::Fp8,
            "mxfp8" => Scheme::Mxfp8,
            "mxfp4" => Scheme::Mxfp4,
            "nvfp4" => Scheme::Nvfp4,
            "int4" => Scheme::Int4,
            "int8" => Scheme::Int8,
            _ => return None,
        })
    }
}

/// A plane a quantized leg's codes are read with.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Plane {
    /// Affine or NVFP4 scales, a group each; FP8's one a row, or one for
    /// the whole tensor.
    Scales,
    /// Affine biases, a group each.
    Biases,
    /// FP8 block factors (f32, bf16 or e8m0 exponents), one a block: what
    /// a cast straight from the codes reads them through.
    Factors,
    /// MX exponents, a block each.
    Exponents,
    /// NVFP4's tensor scale.
    Global,
    /// NVFP4's input scale.
    Input,
    /// What NVFP4's tensor scale is the reciprocal of.
    GlobalDivisor,
    /// What NVFP4's input scale is the reciprocal of.
    InputDivisor,
    /// The codes themselves, where they are stored under another name than
    /// the leg's (AWQ's and GPTQ's `qweight`).
    Codes,
    /// Packed zero points, a group each.
    Zeros,
    /// Each input channel's group (GPTQ's `g_idx`).
    Order,
}

impl Plane {
    /// The plane a format names.
    pub fn named(name: &str) -> Option<Plane> {
        Some(match name {
            "scales" => Plane::Scales,
            "biases" => Plane::Biases,
            "factors" => Plane::Factors,
            "exponents" => Plane::Exponents,
            "global_scale" => Plane::Global,
            "input_scale" => Plane::Input,
            "global_divisor" => Plane::GlobalDivisor,
            "input_divisor" => Plane::InputDivisor,
            "codes" => Plane::Codes,
            "zeros" => Plane::Zeros,
            "order" => Plane::Order,
            _ => return None,
        })
    }

    /// The name a format spells it by.
    pub fn spelled(self) -> &'static str {
        match self {
            Plane::Scales => "scales",
            Plane::Biases => "biases",
            Plane::Factors => "factors",
            Plane::Exponents => "exponents",
            Plane::Global => "global_scale",
            Plane::Input => "input_scale",
            Plane::GlobalDivisor => "global_divisor",
            Plane::InputDivisor => "input_divisor",
            Plane::Codes => "codes",
            Plane::Zeros => "zeros",
            Plane::Order => "order",
        }
    }
}

/// A quantized leg as its format states it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    pub scheme: Scheme,
    /// The dtype the codes make, served as stored.
    pub dtype: Dtype,
    /// The planes beside the codes, by what each is.
    pub planes: BTreeMap<Plane, String>,
}

thread_local! {
    /// The layouts the format being read states, by each leg's name.
    static STATED: RefCell<BTreeMap<String, Layout>> = const { RefCell::new(BTreeMap::new()) };
    /// The block factors the format's casts state their FP8 codes are
    /// scaled by (`.cast(..., factors = ...)`), by the codes' name.
    static SCALED: RefCell<BTreeMap<String, String>> = const { RefCell::new(BTreeMap::new()) };
}

/// Notes that a cast of the FP8 codes `codes` reads them scaled by the
/// block factors `factors`, as the format states.
pub fn scaled(codes: &str, factors: &str) {
    SCALED.with(|s| {
        s.borrow_mut()
            .insert(codes.to_string(), factors.to_string())
    });
}

/// Runs `f` with `layouts` stated, each by its leg's name, beside the
/// factors the format's casts stated (`scaled`) while it was read; both are
/// let go after.
pub fn stating<R>(layouts: BTreeMap<String, Layout>, f: impl FnOnce() -> R) -> R {
    struct Cleared(BTreeMap<String, Layout>);
    impl Drop for Cleared {
        fn drop(&mut self) {
            let was = std::mem::take(&mut self.0);
            STATED.with(|s| *s.borrow_mut() = was);
            forget_scaled();
        }
    }
    let was = STATED.with(|s| std::mem::replace(&mut *s.borrow_mut(), layouts));
    let _cleared = Cleared(was);
    f()
}

/// Lets go the factors casts stated: a format is read afresh.
pub fn forget_scaled() {
    SCALED.with(|s| s.borrow_mut().clear());
}

/// The layout stated of the leg `name`, where its format states one.
pub fn of(name: &str) -> Option<Layout> {
    STATED.with(|s| s.borrow().get(name).cloned())
}

/// Whether the leg `name` is stated stored in `scheme`.
pub fn is(name: &str, scheme: Scheme) -> bool {
    of(name).is_some_and(|l| l.scheme == scheme)
}

/// The plane `plane` of the leg `name` read into `w`, as its format states
/// it; refused, both named, where it states none.
pub fn plane(w: &str, name: &str, plane: Plane) -> Result<String, Error> {
    let layout = of(name).ok_or_else(|| Error::Illegible {
        name: w.to_string(),
        detail: format!(
            "`{name}` is read as quantized codes and its format states no layout of it \
             (`told(w, name)` returning `layout(...)`)"
        ),
    })?;
    layout
        .planes
        .get(&plane)
        .cloned()
        .ok_or_else(|| Error::Illegible {
            name: w.to_string(),
            detail: format!(
                "`{name}` is stated {:?} and its layout names no `{}` plane",
                layout.scheme,
                plane.spelled()
            ),
        })
}

/// The block factors (f32, bf16 or e8m0, one a block) of the e4m3 codes
/// `name`, as stated: what a cast straight from them reads them through.
pub fn fp8_factors(name: &str) -> Option<String> {
    SCALED
        .with(|s| s.borrow().get(name).cloned())
        .or_else(|| of(name)?.planes.get(&Plane::Factors).cloned())
}

/// The FP8 factors every stated leg is scaled by, by its codes' name: what
/// a contract states a cast of them is read under.
pub fn stated_factors() -> BTreeMap<String, String> {
    let mut factors: BTreeMap<String, String> = STATED.with(|s| {
        s.borrow()
            .iter()
            .filter_map(|(name, layout)| {
                Some((name.clone(), layout.planes.get(&Plane::Factors)?.clone()))
            })
            .collect()
    });
    SCALED.with(|s| factors.extend(s.borrow().clone()));
    factors
}

/// Runs `f` with each leg of `legs` (`{stem}.weight`) stated stored in
/// `scheme` beside the planes a release spells beside it: what a test that
/// reads a release's fixture straight through the Builder states, where an
/// import's format would. `order` states GPTQ's `g_idx`.
#[cfg(test)]
pub(crate) fn as_released<R>(
    legs: &[&str],
    scheme: Scheme,
    order: bool,
    f: impl FnOnce() -> R,
) -> R {
    let stated = legs
        .iter()
        .map(|leg| {
            let stem = leg.strip_suffix(".weight").unwrap_or(leg);
            let at = |plane: &str| format!("{stem}.{plane}");
            let (dtype, planes) = match scheme {
                Scheme::Affine => (
                    Dtype::U4g64,
                    vec![(Plane::Scales, at("scales")), (Plane::Biases, at("biases"))],
                ),
                Scheme::Fp8 => (
                    Dtype::Fp8b128,
                    vec![
                        (Plane::Exponents, at("scale")),
                        (Plane::Factors, at("scale")),
                    ],
                ),
                Scheme::Nvfp4 => (
                    Dtype::Nvfp4,
                    vec![
                        (Plane::Scales, at("weight_scale")),
                        (Plane::Global, at("weight_scale_2")),
                        (Plane::Input, at("input_scale")),
                    ],
                ),
                Scheme::Int4 => {
                    let mut planes = vec![
                        (Plane::Codes, at("qweight")),
                        (Plane::Zeros, at("qzeros")),
                        (Plane::Scales, at("scales")),
                    ];
                    if order {
                        planes.push((Plane::Order, at("g_idx")));
                    }
                    (Dtype::U4g64, planes)
                }
                Scheme::Mxfp8 => (Dtype::Mxfp8, vec![(Plane::Exponents, at("weight_scale"))]),
                Scheme::Mxfp4 => (Dtype::Mxfp4, vec![(Plane::Exponents, at("scales"))]),
                Scheme::Int8 => (Dtype::Bf16, vec![(Plane::Scales, at("weight_scale"))]),
            };
            (
                (*leg).to_string(),
                Layout {
                    scheme,
                    dtype,
                    planes: planes.into_iter().collect(),
                },
            )
        })
        .collect();
    stating(stated, f)
}
