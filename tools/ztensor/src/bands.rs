//! What an import computes, a band of rows at a time: a weight cast, scaled or
//! coded row by row needs no more of its source at once than the rows it is
//! writing, however long its table is. One whose rows are read from across it
//! (turned, repacked, fit as a whole) is computed whole.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use checkpoint::contract::{BiasBy, Expr, ModelContract, ScaleFactor, TensorContract};
use checkpoint::types::{Axis, Encoding, QuantScheme};

/// The most bytes of f32 values a band holds.
pub const BAND: u64 = 256 << 20;

/// A band starts and ends at a whole number of the rows any block of codes
/// spans.
const ROWS: i64 = 128;

/// Takes out of `contract` each weight larger than `limit` bytes of f32 that a
/// band of its rows can be computed of alone, with the planes beside it: the
/// contracts that compute it, a band each, in order. `shape_of` is the shape a
/// source tensor is stored at, or a public one lands at. A weight with a band
/// that `lowers` does not hold of stays, to be computed whole.
pub fn cut(
    contract: &mut ModelContract,
    limit: u64,
    shape_of: impl Fn(&str) -> Option<Vec<i64>>,
    lowers: impl Fn(&ModelContract) -> bool,
) -> Vec<Vec<ModelContract>> {
    let mut banded = Vec::new();
    let mut taken: BTreeSet<String> = BTreeSet::new();
    let of = Contract {
        held: (contract.tensors.iter())
            .map(|t| (t.name.as_str(), t))
            .collect(),
        whole: contract,
        shape_of: &shape_of,
    };
    for weight in &contract.tensors {
        let own = weight.scales.is_none() && weight.zero_points.is_none();
        let large = || of.f32s(weight).is_some_and(|bytes| bytes > limit);
        if !weight.visibility.is_public() || !own || !large() {
            continue;
        }
        let members: Vec<&TensorContract> = (contract.tensors.iter())
            .filter(|t| t.name == weight.name || beside(t, &weight.name))
            .collect();
        let bands = bands_of(&of, weight, &members, limit);
        if let Some(bands) = bands.filter(|bands| bands.iter().all(&lowers)) {
            taken.extend(members.iter().map(|t| t.name.clone()));
            banded.push(bands);
        }
    }
    if banded.is_empty() {
        return banded;
    }
    contract.tensors.retain(|t| !taken.contains(&t.name));
    // An internal tensor only a banded one read is computed in its bands.
    loop {
        let read: BTreeSet<String> = (contract.tensors.iter())
            .flat_map(|t| t.expr.outputs())
            .map(ToString::to_string)
            .collect();
        let held = contract.tensors.len();
        (contract.tensors).retain(|t| t.visibility.is_public() || read.contains(&t.name));
        if contract.tensors.len() == held {
            return banded;
        }
    }
}

/// Whether `plane` holds the scales or the zero points of the weight `of`.
fn beside(plane: &TensorContract, of: &str) -> bool {
    plane.scales.as_ref().is_some_and(|scales| scales.of == of)
        || plane.zero_points.as_deref() == Some(of)
}

/// What a contract states, looked up by name.
struct Contract<'a, F: Fn(&str) -> Option<Vec<i64>>> {
    whole: &'a ModelContract,
    held: HashMap<&'a str, &'a TensorContract>,
    shape_of: &'a F,
}

impl<F: Fn(&str) -> Option<Vec<i64>>> Contract<'_, F> {
    fn shape(&self, tensor: &TensorContract) -> Option<Vec<i64>> {
        (tensor.shape.clone()).or_else(|| (self.shape_of)(&tensor.name))
    }

    /// The bytes `tensor`'s values take as f32.
    fn f32s(&self, tensor: &TensorContract) -> Option<u64> {
        let values: i64 = self.shape(tensor)?.iter().product();
        u64::try_from(values).ok()?.checked_mul(4)
    }
}

fn bands_of(
    contract: &Contract<'_, impl Fn(&str) -> Option<Vec<i64>>>,
    weight: &TensorContract,
    members: &[&TensorContract],
    limit: u64,
) -> Option<Vec<ModelContract>> {
    let shape = contract.shape(weight)?;
    let (&rows, rest) = shape.split_first()?;
    let row = u64::try_from(rest.iter().product::<i64>()).ok()? * 4;
    if rest.is_empty() {
        return None;
    }
    // A bank's slab is whole in itself; a matrix is cut between blocks.
    let step = if rest.len() > 1 { 1 } else { ROWS };
    let band = i64::try_from(limit / row.max(1)).ok()?;
    let band = (band / step * step).max(step);
    if band >= rows {
        return None;
    }
    let mut bands = Vec::new();
    let mut start = 0;
    while start < rows {
        let mut cutting = Cutting {
            contract,
            made: BTreeMap::new(),
            order: Vec::new(),
        };
        let part = Part {
            start,
            len: band.min(rows - start),
            of: rows,
        };
        let mut tensors = Vec::with_capacity(members.len());
        for member in members {
            // (one of no rows of its own, as an input scale, is the first's)
            match contract.shape(member)?.first().copied() {
                Some(own) if own > 1 => tensors.push(cutting.tensor(member, part.of(own)?)?),
                _ if start == 0 => tensors.push(cutting.whole(member)?),
                _ => {}
            }
        }
        let mut all = cutting.order;
        all.extend(tensors);
        bands.push(ModelContract {
            alignment: contract.whole.alignment,
            tensors: all,
            groups: Vec::new(),
            factors: contract.whole.factors.clone(),
        });
        start += part.len;
    }
    Some(bands)
}

/// `len` of the `of` rows of a tensor, from `start`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Part {
    start: i64,
    len: i64,
    of: i64,
}

impl Part {
    /// The same part of a tensor of `rows` rows, where it is whole rows of it;
    /// the last of a tensor's rows that fill no whole block count as one.
    fn of(self, rows: i64) -> Option<Part> {
        if rows == self.of {
            return Some(self);
        }
        let at = |n: i64| {
            let all = n.checked_mul(rows)?;
            if all % self.of == 0 {
                return Some(all / self.of);
            }
            // Rows of blocks: `rows` of `block` each, the last short.
            let block = self.of.checked_add(rows - 1)? / rows;
            match n == self.of {
                true => Some(rows),
                false => (n % block == 0 && n / block < rows).then_some(n / block),
            }
        };
        let (start, end) = (at(self.start)?, at(self.start + self.len)?);
        (end > start).then_some(Part {
            start,
            len: end - start,
            of: rows,
        })
    }

    fn whole(self) -> bool {
        self.len == self.of
    }
}

struct Cutting<'a, F: Fn(&str) -> Option<Vec<i64>>> {
    contract: &'a Contract<'a, F>,
    /// The internal tensors this band reads, each part under its own name.
    made: BTreeMap<(String, Option<Part>), String>,
    order: Vec<TensorContract>,
}

impl<F: Fn(&str) -> Option<Vec<i64>>> Cutting<'_, F> {
    fn held(&self, name: &str) -> Option<&TensorContract> {
        self.contract.held.get(name).copied()
    }

    /// The leading extent of `expr`.
    fn rows(&self, expr: &Expr) -> Option<i64> {
        Some(match expr {
            Expr::Src(name) => *(self.contract.shape_of)(name)?.first()?,
            Expr::Out(name) => {
                let held = self.held(name)?;
                match &held.shape {
                    Some(shape) => *shape.first()?,
                    None => self.rows(&held.expr)?,
                }
            }
            Expr::Fill { ty, .. } | Expr::Const { ty, .. } | Expr::Transmute { to: ty, .. } => {
                *ty.shape.first()?
            }
            Expr::Slice {
                axis: Axis(0), len, ..
            }
            | Expr::Stride {
                axis: Axis(0), len, ..
            } => *len,
            Expr::Concat {
                axis: Axis(0),
                parts,
            } => parts.iter().map(|p| self.rows(p)).sum::<Option<i64>>()?,
            Expr::Concat { parts, .. } => self.rows(parts.first()?)?,
            Expr::Slice { src, .. }
            | Expr::Stride { src, .. }
            | Expr::Cast { src, .. }
            | Expr::Scale { src, .. }
            | Expr::Bias { src, .. }
            | Expr::Unary { src, .. } => self.rows(src)?,
            Expr::Gather { src, axis, .. } if axis.0 != 0 => self.rows(src)?,
            Expr::Sum { src, axes } if !axes.contains(&0) => self.rows(src)?,
            _ => return None,
        })
    }

    /// `tensor` of the rows `part`.
    fn tensor(&mut self, tensor: &TensorContract, part: Part) -> Option<TensorContract> {
        let mut shape = tensor.shape.clone();
        if let Some(rows) = shape.as_mut().and_then(|shape| shape.first_mut()) {
            *rows = part.len;
        }
        Some(TensorContract {
            expr: self.expr(&tensor.expr, part)?,
            shape,
            ..tensor.clone()
        })
    }

    /// `tensor` as it is, and the internal tensors it reads.
    fn whole(&mut self, tensor: &TensorContract) -> Option<TensorContract> {
        let expr = self.outs(tensor.expr.clone())?;
        Some(TensorContract {
            expr,
            ..tensor.clone()
        })
    }

    fn outs(&mut self, expr: Expr) -> Option<Expr> {
        if let Expr::Out(name) = &expr {
            return self.out(name, None);
        }
        let mut whole = true;
        let expr = expr.map_children(|child| {
            Ok(self.outs(child).unwrap_or_else(|| {
                whole = false;
                Expr::src("")
            }))
        });
        expr.ok().filter(|_| whole)
    }

    /// The internal tensor `name`, of the rows `part` or whole.
    fn out(&mut self, name: &str, part: Option<Part>) -> Option<Expr> {
        let key = (name.to_string(), part);
        if let Some(made) = self.made.get(&key) {
            return Some(Expr::out(made.clone()));
        }
        let held = self.held(name)?.clone();
        if held.visibility.is_public() {
            return None;
        }
        let tensor = match part {
            Some(part) => self.tensor(&held, part)?,
            None => self.whole(&held)?,
        };
        // Two parts of one are two tensors.
        let again = self.made.keys().any(|(made, _)| made == name);
        let own = match (again, part) {
            (true, Some(part)) => format!("{name}.rows{}", part.start),
            (true, None) => format!("{name}.rows"),
            (false, _) => name.to_string(),
        };
        self.made.insert(key, own.clone());
        self.order.push(TensorContract {
            name: own.clone(),
            ..tensor
        });
        Some(Expr::out(own))
    }

    /// The rows `part` of `expr`, computed of no other row of what it reads:
    /// none where one is.
    fn expr(&mut self, expr: &Expr, part: Part) -> Option<Expr> {
        if self.rows(expr)? != part.of {
            return None;
        }
        if part.whole() {
            return self.outs(expr.clone());
        }
        let boxed = |expr: Expr| Some(Box::new(expr));
        Some(match expr {
            Expr::Src(name) => {
                // (its codes are scaled a block of rows at a time)
                if self.contract.whole.factors.contains_key(name) {
                    return None;
                }
                expr.clone().slice(0, part.start, part.len)
            }
            Expr::Out(name) => self.out(name, Some(part))?,
            Expr::Fill { value, ty } => {
                let mut ty = ty.clone();
                *ty.shape.first_mut()? = part.len;
                Expr::Fill { value: *value, ty }
            }
            Expr::Slice {
                src,
                axis: Axis(0),
                start,
                ..
            } => {
                let of = self.rows(src)?;
                let start = start + part.start;
                self.expr(
                    src,
                    Part {
                        start,
                        len: part.len,
                        of,
                    },
                )?
            }
            Expr::Concat {
                axis: Axis(0),
                parts,
            } => {
                let (mut at, end) = (0, part.start + part.len);
                let mut kept = Vec::new();
                for piece in parts {
                    let of = self.rows(piece)?;
                    let from = part.start.clamp(at, at + of);
                    let to = end.clamp(at, at + of);
                    if to > from {
                        let within = Part {
                            start: from - at,
                            len: to - from,
                            of,
                        };
                        kept.push(self.expr(piece, within)?);
                    }
                    at += of;
                }
                match kept.len() {
                    1 => kept.pop()?,
                    _ => Expr::concat(0, kept),
                }
            }
            Expr::Concat { axis, parts } => Expr::Concat {
                axis: *axis,
                parts: (parts.iter())
                    .map(|piece| self.expr(piece, part))
                    .collect::<Option<_>>()?,
            },
            Expr::Transmute { src, to } => {
                // A stored tensor is renamed whole, its elements of another
                // width or not, and its rows cut of that.
                if let Expr::Src(name) = &**src {
                    let factored = self.contract.whole.factors.contains_key(name);
                    return (!factored).then(|| expr.clone().slice(0, part.start, part.len));
                }
                let mut to = to.clone();
                *to.shape.first_mut()? = part.len;
                let of = self.rows(src)?;
                Expr::Transmute {
                    src: boxed(self.expr(src, part.of(of)?)?)?,
                    to,
                }
            }
            Expr::Cast { src, to, chunks: 0 } => {
                if matches!(to, Encoding::Quant(spec) if spec.scheme == QuantScheme::Fp8E4M3Tensor)
                {
                    return None;
                }
                Expr::Cast {
                    src: boxed(self.expr(src, part)?)?,
                    to: to.clone(),
                    chunks: 0,
                }
            }
            Expr::Scale { src, factor } => Expr::Scale {
                src: boxed(self.expr(src, part)?)?,
                factor: match factor {
                    ScaleFactor::PerBlock { by } => ScaleFactor::PerBlock {
                        by: boxed(self.beside(by, part)?)?,
                    },
                    uniform => uniform.clone(),
                },
            },
            Expr::Bias { src, by } => Expr::Bias {
                src: boxed(self.expr(src, part)?)?,
                by: match by {
                    BiasBy::PerBlock { by } => BiasBy::PerBlock {
                        by: boxed(self.beside(by, part)?)?,
                    },
                    uniform => uniform.clone(),
                },
            },
            Expr::Unary { src, op } => Expr::Unary {
                src: boxed(self.expr(src, part)?)?,
                op: *op,
            },
            Expr::Slice { src, .. }
            | Expr::Stride { src, .. }
            | Expr::Gather { src, .. }
            | Expr::Sum { src, .. } => {
                let along = match expr {
                    Expr::Stride { axis, .. } | Expr::Gather { axis, .. } => axis.0 != 0,
                    Expr::Sum { axes, .. } => !axes.contains(&0),
                    _ => true,
                };
                let of_rows = along.then(|| self.expr(src, part)).flatten()?;
                expr.clone().map_children(|_| Ok(of_rows.clone())).ok()?
            }
            _ => return None,
        })
    }

    /// The factors `by` of the rows `part`: its own rows of them, or the one
    /// row all share.
    fn beside(&mut self, by: &Expr, part: Part) -> Option<Expr> {
        match self.rows(by)? {
            1 if part.of != 1 => self.outs(by.clone()),
            rows => self.expr(by, part.of(rows)?),
        }
    }
}

#[cfg(test)]
mod tests {
    use checkpoint::contract::TensorType;
    use checkpoint::executor::Execution;
    use checkpoint::executor::sink::TensorSink;
    use checkpoint::file::read::parse_metadata;
    use checkpoint::types::{DType, QuantSpec};

    use super::*;

    /// Every tensor's bytes, those of its bands one after another.
    #[derive(Default, PartialEq, Debug)]
    struct Joined(BTreeMap<String, Vec<u8>>);

    impl TensorSink for Joined {
        fn publish(&mut self, name: &str, bytes: &[u8]) -> Result<(), checkpoint::error::Error> {
            let held = self.0.entry(name.to_string()).or_default();
            held.extend_from_slice(bytes);
            Ok(())
        }
    }

    /// A table of two shards coded to 4 bits under scales of its own, one
    /// scaled by a factor a row, one gathered of a table's columns, and a bank
    /// stored in codes, renamed two a byte and byte for byte: the same bytes,
    /// whole or by bands.
    #[test]
    fn a_table_coded_by_bands_lands_as_it_does_whole() {
        const ROWS: i64 = 1024;
        const COLS: i64 = 256;
        let dir = tempfile::tempdir().unwrap();
        let mut entries = Vec::new();
        let mut data: Vec<u8> = Vec::new();
        for (name, shape) in [
            ("a", [600, COLS]),
            ("b", [ROWS - 600, COLS]),
            ("gain", [ROWS, 1]),
        ] {
            let from = data.len();
            for at in 0..shape[0] * shape[1] {
                let value = ((at * 7919 + from as i64) % 1000) as f32 / 321.0 - 1.4;
                data.extend(value.to_le_bytes());
            }
            entries.push(format!(
                r#""{name}":{{"dtype":"F32","shape":{shape:?},"data_offsets":[{from},{}]}}"#,
                data.len()
            ));
        }
        let from = data.len();
        data.extend((0..4 * 512 * 256).map(|at: u32| (at * 7919 % 251) as u8));
        entries.push(format!(
            r#""codes":{{"dtype":"U8","shape":[4,512,256],"data_offsets":[{from},{}]}}"#,
            data.len()
        ));
        let header = format!("{{{}}}", entries.join(","));
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend(header.as_bytes());
        file.extend(data);
        std::fs::write(dir.path().join("model.safetensors"), file).unwrap();
        let metadata = parse_metadata(dir.path()).unwrap();

        let f32s = Encoding::Raw(DType::F32);
        let bf16 = Encoding::Raw(DType::Bf16);
        let coded = |along: u8| {
            Encoding::Quant(
                QuantSpec {
                    scheme: QuantScheme::MlxAffineU4,
                    logical_dtype: DType::Bf16,
                    bits_per_element: 4,
                    group_size: 64,
                    channel_axis: Some(Axis(along)),
                }
                .normalized(),
            )
        };
        let (u4, pairs) = (coded(1), coded(2));
        let bytes = Encoding::Raw(DType::U8);
        let shards = || Expr::concat(0, vec![Expr::src("a"), Expr::src("b")]);
        let named = |name: &str, expr, encoding: &Encoding| {
            let shape = vec![ROWS, COLS];
            TensorContract::new(name.to_string(), expr, shape, encoding.clone())
        };
        let contract = ModelContract {
            alignment: 256,
            tensors: vec![
                named("table.bf16", shards().cast(bf16.clone()), &bf16).internal(),
                named("table", Expr::out("table.bf16").cast(u4.clone()), &u4),
                named("rows.f32", shards(), &f32s).internal(),
                TensorContract::new("gains", Expr::src("gain"), vec![ROWS, 1], f32s.clone())
                    .internal(),
                named(
                    "rows",
                    Expr::out("rows.f32").scale_per_block(Expr::out("gains")),
                    &f32s,
                ),
                named(
                    "spread",
                    Expr::src("gain").gather(1, vec![0; COLS as usize]),
                    &f32s,
                ),
                // A bank's codes, stored two a byte.
                TensorContract::new(
                    "bank",
                    Expr::src("codes").transmute(TensorType::new(vec![4, 512, 512], pairs.clone())),
                    vec![4, 512, 512],
                    pairs,
                ),
                // Its bytes in other rows, of the width they are stored in.
                TensorContract::new(
                    "wide",
                    Expr::src("codes").transmute(TensorType::new(vec![4, 256, 512], bytes.clone())),
                    vec![4, 256, 512],
                    bytes,
                ),
                // Turned, it reads every row at once.
                TensorContract::new(
                    "turned",
                    shards().repack(
                        checkpoint::types::RepackLayout::Transposed,
                        TensorType::new(vec![COLS, ROWS], f32s.clone()),
                    ),
                    vec![COLS, ROWS],
                    f32s.clone(),
                ),
            ],
            groups: Vec::new(),
            factors: BTreeMap::new(),
        };
        let run = |contract: &ModelContract, into: &mut Joined| {
            let plan = crate::import::compile_decode(&metadata, contract).unwrap();
            (Execution::new(&plan, dir.path())
                .streaming()
                .sink(into)
                .run())
            .unwrap();
        };
        let mut whole = Joined::default();
        run(&contract, &mut whole);

        let mut left = contract.clone();
        let shape_of = |name: &str| {
            let raw = metadata.tensor_by_name(name)?;
            Some(raw.shape.clone())
        };
        let limit = 4 * 256 * COLS as u64;
        assert!(cut(&mut left, limit, shape_of, |_| false).is_empty());
        assert_eq!(left, contract, "what no band lowers stays whole");
        let bands = cut(&mut left, limit, shape_of, |_| true);
        assert_eq!(bands.iter().map(Vec::len).collect::<Vec<_>>(), [4; 5]);
        assert_eq!(left.tensors.len(), 1, "what is turned stays whole");
        let mut by_bands = Joined::default();
        run(&left, &mut by_bands);
        for band in bands.iter().flatten() {
            run(band, &mut by_bands);
        }
        assert_eq!(by_bands, whole);
    }
}
