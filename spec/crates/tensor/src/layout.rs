//! A destination describes where the requested values go. It carries no file offsets.
use crate::{Invalid, TensorType, elements};
use alloc::{string::String, vec, vec::Vec};
use dtype::{DType, Factor, Group, Offset, RowUnit, Scalar};
use spec_macros::{sketch, spec};

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
#[spec(
    "A half-open box in the full tensor. Both vectors match the rank. An empty interval may start at the axis end."
)]
pub struct Slice {
    pub origin: Vec<u64>,
    pub extent: Vec<u64>,
}

impl Slice {
    #[spec(
        "Reject a rank mismatch or any endpoint beyond its parent, even on an otherwise empty slice."
    )]
    pub fn check(&self, shape: &[u64]) -> Result<(), Invalid> {
        if self.origin.len() != shape.len() || self.extent.len() != shape.len() {
            return Err(Invalid::Slice);
        }
        for ((&start, &size), &bound) in self.origin.iter().zip(&self.extent).zip(shape) {
            if start > bound || size > bound - start {
                return Err(Invalid::Slice);
            }
        }
        Ok(())
    }

    #[spec("Project a valid box to the factors it touches, in the original coordinate system.")]
    #[ensures(
        "An empty proper slice has no factors. A full view keeps even the factors of an empty tensor."
    )]
    pub fn project(&self, shape: &[u64], group: Group) -> Result<Option<Slice>, Invalid> {
        self.check(shape)?;
        elements(shape)?;
        let factors = group.factor_shape(shape)?;
        elements(&factors)?;
        if self.extent == shape {
            return Ok(Some(Slice {
                origin: vec![0; factors.len()],
                extent: factors,
            }));
        }
        if self.extent.contains(&0) {
            return Ok(None);
        }
        let mut selected = self.clone();
        selected.origin.truncate(factors.len());
        selected.extent.truncate(factors.len());
        let mut divide = |axis: usize, group: u64| {
            let start = self.origin[axis];
            let end = start + self.extent[axis];
            selected.origin[axis] = start / group;
            selected.extent[axis] = end.div_ceil(group) - start / group;
        };
        match group {
            Group::Consecutive(n) => divide(shape.len() - 1, n),
            Group::Tile(r, c) => {
                divide(shape.len() - 2, r);
                divide(shape.len() - 1, c);
            }
            Group::Row | Group::Tensor => {}
        }
        Ok(Some(selected))
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
#[spec(
    "A scalar array in the type tree. Its position is fixed by visiting codes, gain and then any offset recursively.",
    "Keep the full shape and original coordinates. A cut through a group includes its factors without restarting group numbering."
)]
pub struct Plane {
    /// The empty path denotes the original codes. Paths distinguish equally shaped factors.
    pub path: Vec<Factor>,
    pub scalar: Scalar,
    pub shape: Vec<u64>,
    pub selected: Slice,
}

impl TensorType {
    #[spec("Project a slice of a concrete tensor to the ordered planes required for its values.")]
    #[ensures(
        "For each nonempty grouped interval [a,b), select factors [floor(a/n),ceil(b/n)). Recurse in the parent's factor space."
    )]
    #[ensures(
        "A full view retains every declared plane including scalar gains. A proper empty slice needs no data."
    )]
    pub fn planes(&self, slice: &Slice) -> Result<Vec<Plane>, Invalid> {
        let shape = self.shape.as_slice();
        slice.check(shape)?;
        self.validate()?;
        if slice.extent.contains(&0) && slice.extent != shape {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        project(&self.element, shape, slice, &mut Vec::new(), &mut out)?;
        Ok(out)
    }
}

fn project(
    element: &DType,
    shape: &[u64],
    slice: &Slice,
    path: &mut Vec<Factor>,
    out: &mut Vec<Plane>,
) -> Result<(), Invalid> {
    out.push(Plane {
        path: path.clone(),
        scalar: element.code(),
        shape: shape.to_vec(),
        selected: slice.clone(),
    });
    if let DType::Grouped {
        group,
        gain,
        offset,
        ..
    } = element
    {
        let shape_of_factors = group.factor_shape(shape)?;
        let Some(selected) = slice.project(shape, *group)? else {
            return Ok(());
        };
        let mut visit = |role: Factor, value: &DType| {
            path.push(role);
            let result = project(value, &shape_of_factors, &selected, path, out);
            path.pop();
            result
        };
        visit(Factor::Gain, gain)?;
        match offset {
            Offset::None => {}
            Offset::Bias(t) => visit(Factor::Bias, t)?,
            Offset::ZeroPoint(t) => visit(Factor::ZeroPoint, t)?,
        }
    }
    Ok(())
}

impl Plane {
    #[spec(
        "For fixed-width fields round once per compact plane. Other values require an explicit packing rule. File format defaults belong to the file reader."
    )]
    pub fn dense_bytes(&self) -> Result<u64, Invalid> {
        self.selected.check(&self.shape)?;
        let bits = u128::from(elements(&self.selected.extent)?) * u128::from(self.scalar.bits()?);
        u64::try_from(bits.div_ceil(8)).map_err(|_| Invalid::Overflow)
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum Packing {
    /// Last stored axis varies fastest. No padding between rows.
    Dense,
    /// Strides in logical axis order, in bits.
    Strided(Vec<u64>),
    /// Pad each matrix to complete tiles. Padding contributes no logical rows.
    Tiled { rows: u64, columns: u64 },
    /// A named packing rule must be understood by both the planner and the reader.
    Named(String),
}

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct PlaneLayout {
    pub path: Vec<Factor>,
    pub offset_bytes: u64,
    pub axis_order: Vec<usize>,
    pub packing: Packing,
}

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum Storage {
    /// Match each projected path exactly once.
    Planes(Vec<PlaneLayout>),
    /// One record interleaves codes and factors. Never count their planes again.
    Records(Records),
}

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
#[spec(
    "One contiguous record covers a fixed number of consecutive values and their factors. Its byte count includes all padding.",
    "The producer and consumer must agree on the exact packing, dtype and geometry before use. A size calculation alone never establishes support."
)]
pub struct Records {
    pub packing: String,
    pub elements: u64,
    pub bytes: u64,
}

impl Records {
    fn validate(&self) -> Result<(), Invalid> {
        if self.packing.is_empty() || self.elements == 0 || self.bytes == 0 {
            return Err(Invalid::Layout);
        }
        Ok(())
    }

    #[spec(
        "A nonempty row holds whole records. Reject a slice that would restart a record at a different original coordinate."
    )]
    pub fn row_bytes(&self, origin: u64, width: u64) -> Result<u64, Invalid> {
        self.validate()?;
        if width == 0
            || !width.is_multiple_of(self.elements)
            || !origin.is_multiple_of(self.elements)
        {
            return Err(Invalid::Slice);
        }
        (width / self.elements)
            .checked_mul(self.bytes)
            .ok_or(Invalid::Overflow)
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
#[spec(
    "For separate planes each axis order is a permutation from outermost to innermost. Base alignment is a positive power of two.",
    "A lossless repack preserves logical codes, factor values and their associations. It cannot introduce a cast, quantization or new parameter version."
)]
pub struct Layout {
    pub alignment_bytes: u64,
    pub storage: Storage,
}

impl Layout {
    #[spec(
        "Return the smallest destination span for an agreed mapping including internal gaps. Base alignment constrains the address and adds no trailing bytes."
    )]
    #[ensures(
        "Reject missing or overlapping fields, invalid permutations and unrepresentable byte endpoints. Count partial bytes once."
    )]
    pub fn span(&self, value: &TensorType, slice: &Slice) -> Result<u64, Invalid> {
        if !self.alignment_bytes.is_power_of_two() {
            return Err(Invalid::Layout);
        }
        let planes = value.planes(slice)?;
        match &self.storage {
            Storage::Records(record) => {
                let (&width, outer) = slice.extent.split_last().ok_or(Invalid::Shape)?;
                record.validate()?;
                let repeat = match value.element.row_unit()? {
                    RowUnit::Elements(n) => n,
                    RowUnit::WholeRow => *value.shape.last().ok_or(Invalid::Shape)?,
                };
                if repeat != 0 && !record.elements.is_multiple_of(repeat) {
                    return Err(Invalid::Layout);
                }
                if slice.extent.contains(&0) {
                    return Ok(0);
                }
                let bytes = record.row_bytes(slice.origin[outer.len()], width)?;
                elements(outer)?.checked_mul(bytes).ok_or(Invalid::Overflow)
            }
            Storage::Planes(placements) => planar_span(&planes, placements),
        }
    }
}

#[spec(
    "Match by factor path. For tiled matrices round both final extents up to positive tile sizes before counting bits. Reject rank below two. Include bit strides and every gap. Reject unknown packing even if its declared size fits."
)]
#[ensures(
    "Only a layout with an exact supported address mapping can be used. A slice retains its parent coordinates even when destination storage starts at zero."
)]
fn planar_span(planes: &[Plane], placements: &[PlaneLayout]) -> Result<u64, Invalid> {
    sketch!(
        "Check every placement against its logical plane. Round bit ends up to bytes before narrowing. Take the furthest occupied end, or zero."
    )
}

#[spec(
    "Report no size if this exact request cannot be represented. Use planes and span for the specific failure."
)]
pub fn storage_bytes(value: &TensorType, slice: &Slice, layout: &Layout) -> Option<u64> {
    layout.span(value, slice).ok()
}
