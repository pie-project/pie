use crate::error::{Error, OrOverflow};
use crate::types::{
    Axis, DType, Encoding, QuantScheme, RepackLayout, RepackSpec, TILED_BAND, TILED_STEP,
};

use super::compile;
use super::{
    AxisLeg, BiasBy, Expr, Partition, ScaleFactor, TensorType, UnaryOp, local_range,
    resolve_extents,
};

pub trait CheckpointTypes {
    fn tensor_type(&self, name: &str) -> Option<TensorType>;
}

#[derive(Clone, Debug, Default)]
pub struct Checked {
    pub sources: std::collections::HashMap<String, TensorType>,
    pub outputs: std::collections::HashMap<String, TensorType>,
}

impl Checked {
    pub fn source(&self, name: &str) -> Option<&TensorType> {
        self.sources.get(name)
    }

    pub fn output(&self, name: &str) -> Option<&TensorType> {
        self.outputs.get(name)
    }

    pub fn type_of(&self, leaf: &compile::Leaf) -> Option<&TensorType> {
        match leaf {
            compile::Leaf::Checkpoint(name) => self.source(name),
            compile::Leaf::Contract(name) => self.output(name),
        }
    }
}

struct Scope<'a> {
    checkpoint: &'a dyn CheckpointTypes,
    resolved: Checked,
    partition: Partition,
    /// The expert-parallel rank whose slots an [`Expr::Experts`] reads.
    expert_rank: u32,
    instance: Option<u32>,
    what: String,
}

impl Scope<'_> {
    fn instance(&self, node: &str) -> Result<i64, Error> {
        self.instance.map(i64::from).ok_or_else(|| {
            Error::Contract(format!(
                "{node} names a group instance, but '{}' is not declared inside \
                 a group",
                self.what
            ))
        })
    }
}

pub fn substitute_index(template: &str, index: u32) -> Result<String, Error> {
    let braces = template.matches('{').count();
    if braces != 1 || template.matches('}').count() != 1 || !template.contains("{}") {
        return Err(Error::Contract(format!(
            "indexed source template '{template}' must contain exactly one '{{}}' \
             and no other brace"
        )));
    }
    Ok(template.replace("{}", &index.to_string()))
}

pub struct Resolver<'a> {
    scope: Scope<'a>,
}

impl<'a> Resolver<'a> {
    pub fn new(checkpoint: &'a dyn CheckpointTypes, partition: Partition) -> Self {
        Self {
            scope: Scope {
                checkpoint,
                resolved: Checked::default(),
                partition,
                expert_rank: 0,
                instance: None,
                what: String::new(),
            },
        }
    }

    /// The resolver reading an expert-parallel rank `rank`'s slots of a bank.
    #[must_use]
    pub fn for_expert_rank(mut self, rank: u32) -> Self {
        self.scope.expert_rank = rank;
        self
    }

    pub fn for_instance(mut self, instance: u32) -> Self {
        self.scope.instance = Some(instance);
        self
    }

    pub fn infer(&mut self, expr: &Expr, what: &str) -> Result<TensorType, Error> {
        self.scope.what.clear();
        self.scope.what.push_str(what);
        infer(expr, &mut self.scope)
    }

    pub fn infer_whole(&mut self, expr: &Expr, what: &str) -> Result<TensorType, Error> {
        let partition = std::mem::replace(&mut self.scope.partition, Partition::WHOLE);
        let ty = self.infer(expr, what);
        self.scope.partition = partition;
        ty
    }

    pub fn infer_composite_legs(
        &mut self,
        expr: &Expr,
        axis: Axis,
        what: &str,
    ) -> Result<Vec<AxisLeg>, Error> {
        match expr {
            Expr::Concat {
                axis: concat_axis,
                parts,
            } if *concat_axis == axis => {
                let mut legs = Vec::with_capacity(parts.len());
                for part in parts {
                    legs.extend(self.infer_composite_legs(part, axis, what)?);
                }
                Ok(legs)
            }
            Expr::Shard {
                src,
                axis: shard_axis,
                replicas,
            } if *shard_axis == axis => {
                let ty = self.infer_whole(src, what)?;
                let idx = axis_index(axis, ty.rank(), what)?;
                Ok(vec![AxisLeg::new(ty.shape[idx], *replicas)])
            }
            other => {
                let ty = self.infer_whole(other, what)?;
                let idx = axis_index(axis, ty.rank(), what)?;
                Ok(vec![AxisLeg::new(
                    ty.shape[idx],
                    self.scope.partition.world.max(1),
                )])
            }
        }
    }

    pub fn specialize(&mut self, expr: Expr, what: &str) -> Result<Expr, Error> {
        self.scope.what.clear();
        self.scope.what.push_str(what);
        specialize(expr, &mut self.scope)
    }

    pub fn publish(&mut self, name: &str, ty: TensorType) {
        self.scope.resolved.outputs.insert(name.to_string(), ty);
    }

    pub fn checked(&self) -> &Checked {
        &self.scope.resolved
    }
}

/// The planes a [`Expr::Coded`] reads, in its code's order, as `infer`
/// types them.
pub(crate) fn operand_types(
    src: &Expr,
    by: &[Expr],
    mut infer: impl FnMut(&Expr) -> Result<TensorType, Error>,
) -> Result<Vec<TensorType>, Error> {
    if by.iter().any(|e| !matches!(e, Expr::Out(_))) {
        return Err(Error::Contract(
            "a coded weight's other planes must be declared tensors; declare \
             them first and read them by those names"
                .to_string(),
        ));
    }
    std::iter::once(src).chain(by).map(&mut infer).collect()
}

fn infer(expr: &Expr, scope: &mut Scope<'_>) -> Result<TensorType, Error> {
    match expr {
        Expr::Src(name) => {
            let ty = scope.checkpoint.tensor_type(name).ok_or_else(|| {
                Error::Checkpoint(format!("checkpoint has no tensor named '{name}'"))
            })?;
            scope.resolved.sources.insert(name.clone(), ty.clone());
            Ok(ty)
        }
        Expr::Out(name) => scope.resolved.outputs.get(name).cloned().ok_or_else(|| {
            Error::Contract(format!(
                "no contract named '{name}' is declared before this one"
            ))
        }),
        Expr::SrcIndexed(template) => {
            let index = scope.instance("SrcIndexed")?;
            let name = substitute_index(template, index as u32)?;
            let ty = scope.checkpoint.tensor_type(&name).ok_or_else(|| {
                Error::Checkpoint(format!(
                    "checkpoint has no tensor named '{name}' (instance {index} of \
                     template '{template}')"
                ))
            })?;
            scope.resolved.sources.insert(name, ty.clone());
            Ok(ty)
        }
        Expr::Select {
            src,
            axis,
            stride,
            len,
        } => {
            let ty = infer(src, scope)?;
            let _ = stride;
            infer_slice(&ty, *axis, 0, *len)
        }
        Expr::Fill { value, ty } => infer_fill(*value, ty),
        Expr::Const { ty, bytes } => infer_const(ty, bytes),
        Expr::Slice {
            src,
            axis,
            start,
            len,
        } => {
            let ty = infer(src, scope)?;
            infer_slice(&ty, *axis, *start, *len)
        }
        Expr::Stride {
            src,
            axis,
            start,
            len,
            step,
        } => {
            let ty = infer(src, scope)?;
            infer_stride(&ty, *axis, *start, *len, *step)
        }
        Expr::Gather { src, axis, indices } => {
            let ty = infer(src, scope)?;
            infer_gather(&ty, *axis, indices)
        }
        Expr::Concat { axis, parts } => {
            let mut types = Vec::with_capacity(parts.len());
            for part in parts {
                types.push(infer(part, scope)?);
            }
            infer_concat(*axis, &types)
        }
        Expr::Transmute { src, to } => {
            let ty = infer(src, scope)?;
            infer_transmute(&ty, to, src)
        }
        Expr::Repack { src, layout, to } => {
            let ty = infer(src, scope)?;
            repack_spec(&ty, *layout, to)?;
            Ok(to.clone())
        }
        Expr::Cast { src, to, chunks } => {
            let ty = infer(src, scope)?;
            infer_cast(&ty, to, *chunks)
        }
        Expr::Unary { src, op } => {
            let ty = infer(src, scope)?;
            infer_unary(ty, *op)
        }
        Expr::Sum { src, axes } => {
            let ty = infer(src, scope)?;
            infer_sum(ty, axes)
        }
        Expr::Coded { src, by, code, to } => {
            code.infer(&operand_types(src, by, |e| infer(e, scope))?, to)
        }
        Expr::Bias { src, by } => {
            let ty = infer(src, scope)?;
            match by {
                BiasBy::Uniform(bits) => infer_bias(ty, *bits),
                BiasBy::PerBlock { by } => {
                    if !matches!(by.as_ref(), Expr::Out(_)) {
                        return Err(Error::Contract(
                            "Bias addends must be a declared tensor; declare \
                             them first and bias by that name"
                                .to_string(),
                        ));
                    }
                    let by_ty = infer(by, scope)?;
                    infer_bias_per_block(ty, by_ty)
                }
            }
        }
        Expr::Scale { src, factor } => {
            let ty = infer(src, scope)?;
            match factor {
                ScaleFactor::Uniform(bits) => infer_scale(ty, *bits),
                ScaleFactor::PerBlock { by } => {
                    if !matches!(by.as_ref(), Expr::Out(_)) {
                        return Err(Error::Contract(
                            "Scale factors must be a declared tensor; declare \
                             them first and scale by that name"
                                .to_string(),
                        ));
                    }
                    let by = infer(by, scope)?;
                    infer_scale_per_block(ty, by)
                }
            }
        }
        Expr::Experts {
            src,
            experts,
            slots,
        } => {
            let ty = infer(src, scope)?;
            let held = ty.shape.first().copied();
            if held != Some(*experts) || *slots < 1 {
                return Err(Error::Contract(format!(
                    "{}: a bank of {experts} experts read as {:?}, {slots} slots a rank",
                    scope.what, ty.shape
                )));
            }
            let mut shape = ty.shape.clone();
            shape[0] = *slots;
            Ok(TensorType::new(shape, ty.encoding.clone()))
        }
        Expr::Shard {
            src,
            axis,
            replicas,
        } => {
            if let Expr::Concat {
                axis: concat_axis,
                parts,
            } = src.as_ref()
                && concat_axis == axis
            {
                let mut part_extents = Vec::with_capacity(parts.len());
                let mut any_sharded = false;
                for part in parts {
                    any_sharded |= part.is_sharded();
                    // A leg that reads nothing pads the axis; it is no leg of its own.
                    if part.sources().is_empty() && part.outputs().is_empty() {
                        continue;
                    }
                    let p_ty = infer(part, scope)?;
                    let idx = axis_index(*axis, p_ty.rank(), &scope.what)?;
                    part_extents.push(p_ty.shape[idx]);
                }
                let heterogeneous = part_extents
                    .first()
                    .is_some_and(|&first| part_extents.iter().any(|&ext| ext != first));
                if any_sharded || heterogeneous {
                    return Err(Error::Contract(format!(
                        "'{}': flat Shard along axis {} cannot slice across composite Concat legs {:?}; \
                         shard each leg with its own replication factor prior to Concat",
                        scope.what, axis.0, part_extents
                    )));
                }
            }
            let ty = infer(src, scope)?;
            let partition = scope.partition.grouped(*replicas)?;
            let (start, len) = shard_range(&ty, *axis, partition, &scope.what)?;
            if partition.world <= 1 {
                return Ok(ty);
            }
            infer_slice(&ty, *axis, start, len)
        }
    }
}

fn shard_range(
    ty: &TensorType,
    axis: Axis,
    partition: Partition,
    what: &str,
) -> Result<(i64, i64), Error> {
    let index = axis_index(axis, ty.rank(), what)?;
    local_range(
        ty.shape[index],
        partition.world,
        partition.rank,
        &format!("'{what}' along axis {index}"),
    )
}

/// What `expr`, one of [`changes_nothing`]'s, reads.
fn operand_of(expr: Expr) -> Expr {
    match expr {
        Expr::Slice { src, .. } | Expr::Cast { src, .. } | Expr::Scale { src, .. } => *src,
        Expr::Concat { mut parts, .. } => parts.remove(0),
        expr => expr,
    }
}

/// Whether `expr` is the tensor it reads: a slice over a whole axis, a cast to
/// the encoding it has, a concat of one part, a scale by one. An importer
/// writes one where a release stores what its program holds, as another does
/// not. (A reshape to the shape a tensor has: [`specialize`].)
fn changes_nothing(expr: &Expr, scope: &mut Scope<'_>) -> Result<bool, Error> {
    let one = 1.0f32.to_bits();
    Ok(match expr {
        Expr::Slice { src, .. } | Expr::Cast { src, .. } => {
            let ty = infer(src, scope)?;
            infer(expr, scope)? == ty
        }
        Expr::Concat { parts, .. } if parts.len() == 1 => infer(expr, scope).map(|_| true)?,
        Expr::Scale {
            factor: ScaleFactor::Uniform(bits),
            ..
        } if *bits == one => infer(expr, scope).map(|_| true)?,
        _ => false,
    })
}

fn specialize(expr: Expr, scope: &mut Scope<'_>) -> Result<Expr, Error> {
    if let Expr::Transmute { src, to } = expr {
        let src = specialize(*src, scope)?;
        let ty = infer(&src, scope)?;
        let to = infer_transmute(&ty, &to, &src)?;
        return Ok(if to == ty { src } else { src.transmute(to) });
    }
    if let Expr::SrcIndexed(template) = &expr {
        let index = scope.instance("SrcIndexed")?;
        return Ok(Expr::Src(substitute_index(template, index as u32)?));
    }
    if let Expr::Select {
        src,
        axis,
        stride,
        len,
    } = expr
    {
        let index = scope.instance("Select")?;
        let src = specialize(*src, scope)?;
        let start = index
            .checked_mul(stride)
            .or_overflow("a Select's start offset")?;
        let ty = infer(&src, scope)?;
        infer_slice(&ty, axis, start, len)?;
        return Ok(src.slice(axis.0, start, len));
    }
    if let Expr::Experts {
        src,
        experts,
        slots,
    } = expr
    {
        let src = specialize(*src, scope)?;
        let first = i64::from(scope.expert_rank)
            .checked_mul(slots)
            .or_overflow("an expert rank's first slot")?;
        // The rank's slots, as runs of experts in a row (the placement
        // wraps past the last expert to the first).
        let mut parts = Vec::new();
        let mut p = first;
        while p < first + slots {
            let start = p % experts;
            let len = (experts - start).min(first + slots - p);
            parts.push(src.clone().slice(0, start, len));
            p += len;
        }
        return Ok(if parts.len() == 1 {
            parts.remove(0)
        } else {
            Expr::concat(0, parts)
        });
    }
    let Expr::Shard {
        src,
        axis,
        replicas,
    } = expr
    else {
        let expr = expr.map_children(|src| specialize(src, scope))?;
        return if changes_nothing(&expr, scope)? {
            Ok(operand_of(expr))
        } else {
            Ok(expr)
        };
    };
    let src = specialize(*src, scope)?;
    let partition = scope.partition.grouped(replicas)?;
    if partition.world <= 1 {
        return Ok(src);
    }
    let ty = infer(&src, scope)?;
    let (start, len) = shard_range(&ty, axis, partition, &scope.what)?;
    Ok(src.slice(axis.0, start, len))
}

fn axis_index(axis: Axis, rank: usize, what: &str) -> Result<usize, Error> {
    let index = usize::from(axis.0);
    if index >= rank {
        return Err(Error::Contract(format!(
            "{what} names axis {index} of a rank-{rank} tensor"
        )));
    }
    Ok(index)
}

fn blocked_axis(ty: &TensorType) -> Option<(usize, i64)> {
    let Encoding::Quant(spec) = &ty.encoding else {
        return None;
    };
    if let Some((elems, _)) = spec.block_layout() {
        let last = ty.rank().checked_sub(1)?;
        let group = i64::try_from(elems).ok()?;
        return (group > 1).then_some((last, group));
    }
    let channel = usize::from(spec.channel_axis?.0);
    let group = i64::from(spec.normalized_group_size());
    (group > 1).then_some((channel, group))
}

fn block_granularity(ty: &TensorType, axis: usize) -> Option<i64> {
    blocked_axis(ty)
        .filter(|&(index, _)| index == axis)
        .map(|(_, group)| group)
}

fn selected_axis(
    ty: &TensorType,
    axis: Axis,
    start: i64,
    len: i64,
    step: i64,
    what: &str,
) -> Result<usize, Error> {
    let index = axis_index(axis, ty.rank(), what)?;
    if len < 1 {
        return Err(Error::Contract(format!(
            "{what} len must be >= 1, got {len}"
        )));
    }
    if start < 0 {
        return Err(Error::Contract(format!(
            "{what} start must be >= 0, got {start}"
        )));
    }
    let extent = ty.shape[index];
    let last = start
        .checked_add(
            len.checked_sub(1)
                .and_then(|n| n.checked_mul(step))
                .or_overflow("selection overflows i64")?,
        )
        .or_overflow("selection overflows i64")?;
    if last >= extent {
        return Err(Error::Contract(format!(
            "{what} reads index {last} of axis {index}, which has extent {extent}"
        )));
    }
    Ok(index)
}

fn narrowed(ty: &TensorType, index: usize, len: i64) -> TensorType {
    let mut shape = ty.shape.clone();
    shape[index] = len;
    TensorType {
        shape,
        encoding: ty.encoding.clone(),
    }
}

fn infer_slice(ty: &TensorType, axis: Axis, start: i64, len: i64) -> Result<TensorType, Error> {
    let index = selected_axis(ty, axis, start, len, 1, "Slice")?;
    if start == 0 && len == ty.shape[index] {
        return Ok(ty.clone());
    }
    if let Some(group) = block_granularity(ty, index)
        && (start % group != 0 || len % group != 0)
    {
        return Err(Error::Contract(format!(
            "Slice [{start}, {len}) on quantized axis {index} is not aligned to its {group}-element groups"
        )));
    }
    Ok(narrowed(ty, index, len))
}

fn infer_stride(
    ty: &TensorType,
    axis: Axis,
    start: i64,
    len: i64,
    step: i64,
) -> Result<TensorType, Error> {
    if step < 2 {
        return Err(Error::Contract(format!(
            "Stride step must be >= 2, got {step}; a contiguous run is a Slice"
        )));
    }
    if len == 1 {
        return Err(Error::Contract(format!(
            "Stride of one position from {start} is a Slice, which costs less to \
             lower; say that instead"
        )));
    }
    let index = selected_axis(ty, axis, start, len, step, "Stride")?;
    if let Some(group) = block_granularity(ty, index) {
        return Err(Error::Contract(format!(
            "Stride with step {step} on quantized axis {index} would split its {group}-element groups"
        )));
    }
    Ok(narrowed(ty, index, len))
}

fn infer_gather(ty: &TensorType, axis: Axis, indices: &[i64]) -> Result<TensorType, Error> {
    let index = axis_index(axis, ty.rank(), "Gather")?;
    let extent = ty.shape[index];
    let Some((&first, rest)) = indices.split_first() else {
        return Err(Error::Contract(
            "Gather needs at least one index".to_string(),
        ));
    };
    for &i in indices {
        if i < 0 || i >= extent {
            return Err(Error::Contract(format!(
                "Gather reads index {i} of axis {index}, which has extent {extent}"
            )));
        }
    }
    if let Some(group) = block_granularity(ty, index) {
        return Err(Error::Contract(format!(
            "Gather on quantized axis {index} would split its {group}-element groups"
        )));
    }
    let step = rest.first().map_or(1, |second| second - first);
    if step >= 1
        && rest
            .iter()
            .zip(indices)
            .all(|(next, prev)| next - prev == step)
    {
        let name = if step == 1 { "Slice" } else { "Stride" };
        return Err(Error::Contract(format!(
            "Gather of {} indices from {first} in steps of {step} is a {name}, \
             which costs less to lower; say that instead",
            indices.len()
        )));
    }
    Ok(narrowed(ty, index, indices.len() as i64))
}

fn infer_concat(axis: Axis, parts: &[TensorType]) -> Result<TensorType, Error> {
    let Some((head, tail)) = parts.split_first() else {
        return Err(Error::Contract(
            "Concat needs at least one part".to_string(),
        ));
    };
    let index = axis_index(axis, head.rank(), "Concat")?;
    if tail.is_empty() {
        return Ok(head.clone());
    }
    let mut total = head.shape[index];
    for (offset, part) in tail.iter().enumerate() {
        if part.rank() != head.rank() {
            return Err(Error::Contract(format!(
                "Concat part {} has rank {} but part 0 has rank {}",
                offset + 1,
                part.rank(),
                head.rank()
            )));
        }
        for (other, (lhs, rhs)) in head.shape.iter().zip(part.shape.iter()).enumerate() {
            if other != index && lhs != rhs {
                return Err(Error::Contract(format!(
                    "Concat on axis {index}: part {} has shape {:?}, incompatible with part 0's {:?}",
                    offset + 1,
                    part.shape,
                    head.shape
                )));
            }
        }
        if crate::types::normalize_encoding(&part.encoding)
            != crate::types::normalize_encoding(&head.encoding)
        {
            return Err(Error::Contract(format!(
                "Concat part {} is encoded as {:?}, incompatible with part 0's {:?}",
                offset + 1,
                part.encoding,
                head.encoding
            )));
        }
        total = total
            .checked_add(part.shape[index])
            .or_overflow("Concat extent overflows i64")?;
    }
    if let Some(group) = block_granularity(head, index) {
        for (offset, part) in parts.iter().enumerate() {
            if part.shape[index] % group != 0 {
                return Err(Error::Contract(format!(
                    "Concat part {offset} contributes {} elements to quantized axis {index}, which is not a multiple of its {group}-element groups",
                    part.shape[index]
                )));
            }
        }
    }
    let mut shape = head.shape.clone();
    shape[index] = total;
    Ok(TensorType {
        shape,
        encoding: head.encoding.clone(),
    })
}

fn element_bits(encoding: &Encoding) -> Option<u64> {
    match encoding {
        Encoding::Raw(dtype) => dtype.bytes_ceil().checked_mul(8),
        Encoding::Quant(spec) => Some(u64::from(spec.clone().normalized().normalized_bits())),
    }
}

fn blocked_suffix(ty: &TensorType) -> Option<&[i64]> {
    let (channel, _) = blocked_axis(ty)?;
    ty.shape.get(channel..)
}

fn elements_in(bytes: u64, encoding: &Encoding) -> Result<i64, Error> {
    if let Encoding::Quant(spec) = encoding
        && let Some((elems, block)) = spec.block_layout()
    {
        if block == 0 || !bytes.is_multiple_of(block) {
            return Err(Error::Contract(format!(
                "Transmute of {bytes} bytes is not a whole number of {block}-byte blocks"
            )));
        }
        return i64::try_from(bytes / block * elems).or_overflow("Transmute element count");
    }
    let bits = element_bits(encoding).ok_or_else(|| {
        Error::Contract(format!("Transmute to {encoding:?} has no element width"))
    })?;
    let total_bits = bytes.checked_mul(8).or_overflow("Transmute byte size")?;
    if !total_bits.is_multiple_of(bits) {
        return Err(Error::Contract(format!(
            "Transmute of {bytes} bytes does not divide into {bits}-bit elements"
        )));
    }
    i64::try_from(total_bits / bits).or_overflow("Transmute element count")
}

fn infer_transmute(ty: &TensorType, to: &TensorType, src: &Expr) -> Result<TensorType, Error> {
    let from_bytes = ty.byte_size()?;
    let total = elements_in(from_bytes, &to.encoding)?;
    let resolved = TensorType {
        shape: resolve_extents(&to.shape, total)?,
        encoding: to.encoding.clone(),
    };

    let to_bytes = resolved.byte_size()?;
    if from_bytes != to_bytes {
        return Err(Error::Contract(format!(
            "Transmute changes the byte size, {from_bytes} -> {to_bytes}"
        )));
    }
    if resolved == *ty {
        return Ok(resolved);
    }
    if element_bits(&ty.encoding) != element_bits(&to.encoding)
        && !matches!(src, Expr::Src(_) | Expr::Out(_))
    {
        return Err(Error::Contract(
            "Transmute changes the element width, so it may only rename a whole \
             tensor; publish the expression first and transmute that name"
                .to_string(),
        ));
    }
    if let (Some(from), Some(to)) = (blocked_suffix(ty), blocked_suffix(&resolved))
        && from != to
    {
        return Err(Error::Contract(format!(
            "Transmute regroups a quantized tensor from {from:?} to {to:?} at and \
             below its blocked axis; only leading axes may regroup"
        )));
    }
    Ok(resolved)
}

fn infer_fill(value: u32, ty: &TensorType) -> Result<TensorType, Error> {
    if ty.shape.is_empty() {
        return Err(Error::Contract(
            "Fill has no extents; a zeroed FFI node reads as a rank-0 fill of \
             zero, so the rank is what tells one apart from a forgotten field"
                .to_string(),
        ));
    }
    if let Some(bad) = ty.shape.iter().find(|extent| **extent < 1) {
        return Err(Error::Contract(format!(
            "Fill shape {:?} has a non-positive extent {bad}; a fill has no \
             operand to solve a wildcard against, so every extent must be given",
            ty.shape
        )));
    }
    let dtype = match &ty.encoding {
        Encoding::Raw(dtype) => *dtype,
        // An MXFP4 code of zero bytes is zero under any block scale.
        Encoding::Quant(spec) if spec.scheme == QuantScheme::Mxfp4E2M1E8M0 => DType::U8,
        Encoding::Quant(_) => {
            return Err(Error::Contract(format!(
                "Fill into {:?} is not a constant: a quantized code word means \
                 nothing without the block scale beside it, and which code reads as \
                 zero is scheme-specific",
                ty.encoding
            )));
        }
    };
    if value != 0.0_f32.to_bits() || dtype == DType::E8m0 {
        return Err(Error::Contract(format!(
            "Fill of {} as {dtype:?} is not a run of zero bytes, which is all \
             the zeroing can write",
            f32::from_bits(value)
        )));
    }
    Ok(ty.clone())
}

pub(crate) fn infer_const(ty: &TensorType, bytes: &[u8]) -> Result<TensorType, Error> {
    if let Some(bad) = ty.shape.iter().find(|extent| **extent < 1) {
        return Err(Error::Contract(format!(
            "Const shape {:?} has a non-positive extent {bad}; a constant states \
             every extent of the bytes it carries",
            ty.shape
        )));
    }
    let want = ty.byte_size()?;
    if bytes.len() as u64 != want {
        return Err(Error::Contract(format!(
            "Const of shape {:?} as {:?} is {want} bytes and carries {}",
            ty.shape,
            ty.encoding,
            bytes.len()
        )));
    }
    Ok(ty.clone())
}

pub(crate) fn repack_spec(
    ty: &TensorType,
    layout: RepackLayout,
    to: &TensorType,
) -> Result<RepackSpec, Error> {
    if ty.rank() == 2
        && let Some((rows, cols)) = layout.transposes(ty.shape[0], ty.shape[1])
    {
        return transposed_spec(ty, layout, to, rows, cols);
    }
    if let RepackLayout::Bicubic { from, antialias } = layout {
        return bicubic_spec(ty, from, antialias, to);
    }
    let to_rank: usize = match layout {
        RepackLayout::MarlinMxfp4Weight | RepackLayout::MarlinMxfp4Scale => 3,
        RepackLayout::TiledAffineU4Weight | RepackLayout::TiledAffineFactor => 2,
        RepackLayout::AwqU4Codes
        | RepackLayout::AwqU4Zeros
        | RepackLayout::GptqU4Codes
        | RepackLayout::GptqU4Zeros
        | RepackLayout::Transposed
        | RepackLayout::Bicubic { .. } => {
            return Err(Error::Contract(format!(
                "{layout:?} Repack operand must be [rows, cols], got {:?}",
                ty.shape
            )));
        }
    };
    let (want_rank, cols) = match layout {
        RepackLayout::MarlinMxfp4Weight => {
            if ty.rank() != 4 || ty.shape[3] != 16 {
                return Err(Error::Contract(format!(
                    "MarlinMxfp4Weight Repack operand must be [B, R, K/32, 16], got {:?}",
                    ty.shape
                )));
            }
            (4, ty.shape[2].checked_mul(32).unwrap_or(i64::MAX))
        }
        RepackLayout::MarlinMxfp4Scale => {
            if ty.rank() != 3 {
                return Err(Error::Contract(format!(
                    "MarlinMxfp4Scale Repack operand must be [B, R, groups], got {:?}",
                    ty.shape
                )));
            }
            (3, ty.shape[2])
        }
        RepackLayout::TiledAffineU4Weight => {
            if ty.rank() != 2 {
                return Err(Error::Contract(format!(
                    "TiledAffineU4Weight Repack operand must be [rows, k], got {:?}",
                    ty.shape
                )));
            }
            if ty.shape[1] % i64::from(TILED_STEP) != 0 {
                return Err(Error::Contract(format!(
                    "TiledAffineU4Weight Repack reads a {}-wide row, which is not a whole \
                     number of {TILED_STEP}-wide contraction steps",
                    ty.shape[1]
                )));
            }
            (2, ty.shape[1])
        }
        RepackLayout::TiledAffineFactor => {
            if ty.rank() != 2 {
                return Err(Error::Contract(format!(
                    "TiledAffineFactor Repack operand must be [rows, groups], got {:?}",
                    ty.shape
                )));
            }
            (2, ty.shape[1])
        }
        RepackLayout::AwqU4Codes
        | RepackLayout::AwqU4Zeros
        | RepackLayout::GptqU4Codes
        | RepackLayout::GptqU4Zeros
        | RepackLayout::Transposed
        | RepackLayout::Bicubic { .. } => {
            unreachable!("a transposing or resizing layout returned above")
        }
    };
    debug_assert_eq!(ty.rank(), want_rank);
    if to.rank() != to_rank {
        return Err(Error::Contract(format!(
            "Repack declares {:?}; a {layout:?} repack produces {}",
            to.shape,
            if to_rank == 3 {
                "[batch, rows, cols]"
            } else {
                "[rows, cols]"
            }
        )));
    }
    let (batch, rows) = if to_rank == 3 {
        (ty.shape[0], ty.shape[1])
    } else {
        (1, ty.shape[0])
    };
    if to_rank == 3 && to.shape[0] != batch {
        return Err(Error::Contract(format!(
            "Repack operand has batch {batch} but declares {:?}",
            to.shape
        )));
    }
    let (to_rows, to_cols) = (to.shape[to_rank - 2], to.shape[to_rank - 1]);
    if to_rank == 2 {
        let banded = rows
            .checked_add(i64::from(TILED_BAND) - 1)
            .map_or(rows, |up| {
                up / i64::from(TILED_BAND) * i64::from(TILED_BAND)
            });
        if to_rows != banded {
            return Err(Error::Contract(format!(
                "{layout:?} Repack of {rows} rows lands {banded} -- the next whole \
                 {TILED_BAND}-column band -- and declares {to_rows}"
            )));
        }
    }
    if to_rows < rows || to_cols < cols {
        return Err(Error::Contract(format!(
            "Repack declares {:?}, smaller than the [{batch}, {rows}, {cols}] it \
             reads; narrow the operand instead",
            to.shape
        )));
    }
    let source_bits = row_bits(&ty.shape[to_rank - 1..], &ty.encoding, "Repack operand")?;
    let target_bits = element_bits(&to.encoding).ok_or_else(|| {
        Error::Contract(format!(
            "Repack declares {:?}, which has no fixed element width",
            to.encoding
        ))
    })?;
    let cols_u64 = u64::try_from(cols).unwrap_or(u64::MAX);
    if source_bits != target_bits.saturating_mul(cols_u64) {
        return Err(Error::Contract(format!(
            "Repack reads {cols} columns of {:?} as {source_bits} bits and \
             writes them as {target_bits}-bit {:?}; a repack moves bytes, it \
             does not reinterpret them",
            ty.encoding, to.encoding
        )));
    }
    Ok(RepackSpec {
        layout,
        batch: dim_u32(batch, "Repack batch")?,
        source_rows: dim_u32(rows, "Repack source rows")?,
        target_rows: dim_u32(to_rows, "Repack target rows")?,
        source_cols: dim_u32(cols, "Repack source columns")?,
        target_cols: dim_u32(to_cols, "Repack target columns")?,
    })
}

fn row_bits(trailing: &[i64], encoding: &Encoding, what: &str) -> Result<u64, Error> {
    let bits = element_bits(encoding)
        .ok_or_else(|| Error::Contract(format!("{what} has no fixed element width")))?;
    let mut total = bits;
    for extent in trailing {
        let extent = u64::try_from(*extent)
            .map_err(|_| Error::Contract(format!("{what} has a negative extent {extent}")))?;
        total = total
            .checked_mul(extent)
            .ok_or_else(|| Error::Contract(format!("{what} row size overflow")))?;
    }
    Ok(total)
}

/// A layout that lands its `[rows, cols]` operand (codes counted one by one)
/// as `[cols, rows]`: int4 words unpacked, or elements moved whole.
fn transposed_spec(
    ty: &TensorType,
    layout: RepackLayout,
    to: &TensorType,
    rows: i64,
    cols: i64,
) -> Result<RepackSpec, Error> {
    if to.shape != [cols, rows] {
        return Err(Error::Contract(format!(
            "{layout:?} Repack of {:?} lands [{cols}, {rows}] and declares {:?}",
            ty.shape, to.shape
        )));
    }
    let (from, into) = (element_bits(&ty.encoding), element_bits(&to.encoding));
    let fits = match layout {
        RepackLayout::AwqU4Codes | RepackLayout::GptqU4Codes => from == Some(32) && into == Some(4),
        RepackLayout::AwqU4Zeros | RepackLayout::GptqU4Zeros => {
            from == Some(32) && to.encoding == Encoding::Raw(DType::U8)
        }
        _ => from == into && from.is_some_and(|bits| bits % 8 == 0),
    };
    if !fits {
        return Err(Error::Contract(format!(
            "{layout:?} Repack reads {:?} and declares {:?}; it unpacks 32-bit words of \
             4-bit codes (to 4-bit codes, or zeros to bytes), or moves whole elements as \
             they are",
            ty.encoding, to.encoding
        )));
    }
    Ok(RepackSpec {
        layout,
        batch: 1,
        source_rows: dim_u32(rows, "Repack source rows")?,
        target_rows: dim_u32(cols, "Repack target rows")?,
        source_cols: dim_u32(cols, "Repack source columns")?,
        target_cols: dim_u32(rows, "Repack target columns")?,
    })
}

/// A bicubic resize: `[batch, rows, cols]` planes of `from` (f32, bf16 or
/// f16) landed as `[batch, to_rows, to_cols]` f32, no axis empty.
fn bicubic_spec(
    ty: &TensorType,
    from: DType,
    antialias: bool,
    to: &TensorType,
) -> Result<RepackSpec, Error> {
    let floats = matches!(from, DType::F32 | DType::Bf16 | DType::F16);
    if !floats
        || ty.rank() != 3
        || to.rank() != 3
        || ty.encoding != Encoding::Raw(from)
        || to.encoding != Encoding::Raw(DType::F32)
    {
        return Err(Error::Contract(format!(
            "a Bicubic Repack resizes [batch, rows, cols] planes of {from:?} (f32, bf16 or f16) \
             to f32, and reads {:?} of {:?} as {:?} of {:?}",
            ty.shape, ty.encoding, to.shape, to.encoding
        )));
    }
    if to.shape[0] != ty.shape[0] || ty.shape.iter().chain(&to.shape).any(|&n| n <= 0) {
        return Err(Error::Contract(format!(
            "a Bicubic Repack keeps its batch and resizes no axis from or to nothing: {:?} \
             as {:?}",
            ty.shape, to.shape
        )));
    }
    Ok(RepackSpec {
        layout: RepackLayout::Bicubic { from, antialias },
        batch: dim_u32(ty.shape[0], "Repack batch")?,
        source_rows: dim_u32(ty.shape[1], "Repack source rows")?,
        target_rows: dim_u32(to.shape[1], "Repack target rows")?,
        source_cols: dim_u32(ty.shape[2], "Repack source columns")?,
        target_cols: dim_u32(to.shape[2], "Repack target columns")?,
    })
}

fn dim_u32(value: i64, what: &str) -> Result<u32, Error> {
    u32::try_from(value).map_err(|_| Error::Contract(format!("{what} {value} does not fit in u32")))
}

fn infer_cast(ty: &TensorType, to: &Encoding, chunks: u32) -> Result<TensorType, Error> {
    if *to == ty.encoding {
        // (codes kept as they are are read under no factors: stating how those
        // lie is a mistake)
        if chunks != 0 {
            return Err(Error::Contract(format!(
                "Cast reads the factors of {chunks} chunks and leaves its operand the {to:?} it \
                 already is, unscaled"
            )));
        }
        return Ok(ty.clone());
    }
    match (&ty.encoding, to) {
        (Encoding::Quant(from), Encoding::Quant(into))
            if from.scheme.transcodes_to(into.scheme) =>
        {
            let (Some((from_block, _)), Some((into_block, _))) =
                (from.scheme.block_layout(), into.scheme.block_layout())
            else {
                return Err(Error::Contract(format!(
                    "Cast transcodes {:?} as {:?}, and one of them states no block",
                    from.scheme, into.scheme
                )));
            };
            let width = ty.shape.last().copied().unwrap_or(0);
            let block = i64::try_from(from_block.max(into_block)).unwrap_or(i64::MAX);
            if width % block != 0 {
                return Err(Error::Contract(format!(
                    "Cast transcodes {:?} as {:?} along rows of {width}, which is not a \
                     whole number of {block}-weight blocks",
                    from.scheme, into.scheme
                )));
            }
        }
        (Encoding::Quant(from), Encoding::Quant(into))
            if from.splits_to(into) || from.widens_to(into) =>
        {
            let group = i64::from(into.normalized_group_size());
            let width = ty.shape.last().copied().unwrap_or(0);
            if group <= 0 || width % group != 0 {
                return Err(Error::Contract(format!(
                    "Cast lands {:?} as {:?} along rows of {width}, which is not a \
                     whole number of {group}-weight blocks",
                    from.scheme, into.scheme
                )));
            }
        }
        (Encoding::Quant(from), Encoding::Quant(into)) => {
            return Err(Error::Contract(format!(
                "Cast re-encodes {:?} as {:?}; no kernel does that in one step, \
                 so cast to a raw type first and cast that",
                from.scheme, into.scheme
            )));
        }
        (_, Encoding::Quant(spec)) => {
            if let Some(channel) = spec.channel_axis {
                let index = axis_index(channel, ty.rank(), "Cast channel_axis")?;
                let group = i64::from(spec.normalized_group_size());
                if group > 1 && ty.shape[index] % group != 0 {
                    return Err(Error::Contract(format!(
                        "Cast groups axis {index} by {group}, but its extent is {}",
                        ty.shape[index]
                    )));
                }
            }
        }
        _ => {}
    }
    Ok(TensorType {
        shape: ty.shape.clone(),
        encoding: match to {
            Encoding::Quant(spec) => Encoding::Quant(spec.clone().normalized()),
            raw => raw.clone(),
        },
    })
}
fn infer_scale(ty: TensorType, factor_bits: u32) -> Result<TensorType, Error> {
    let dtype = match ty.encoding {
        Encoding::Raw(dtype) => dtype,
        Encoding::Quant(_) => {
            return Err(Error::Contract(format!(
                "Scale of a quantized tensor ({:?}) is not supported",
                ty.encoding
            )));
        }
    };
    if !matches!(dtype, DType::F32 | DType::F16 | DType::Bf16) {
        return Err(Error::Contract(format!(
            "Scale requires F32, F16 or BF16 elements, got {dtype:?}"
        )));
    }
    let factor = f32::from_bits(factor_bits);
    if !factor.is_finite() {
        return Err(Error::Contract(format!(
            "Scale factor must be finite, got {factor}"
        )));
    }
    if factor == 0.0 {
        return Err(Error::Contract(
            "Scale factor is zero, which is also what an unset factor field \
             reads as; state the constant the contract meant"
                .to_string(),
        ));
    }
    Ok(ty)
}

fn infer_unary(ty: TensorType, op: UnaryOp) -> Result<TensorType, Error> {
    let dtype = match ty.encoding {
        Encoding::Raw(dtype) => dtype,
        Encoding::Quant(_) => {
            return Err(Error::Contract(format!(
                "{op:?} of a quantized tensor ({:?}) is not supported; a code \
                 word means nothing to apply a function to until its scales \
                 are named",
                ty.encoding
            )));
        }
    };
    let integer = matches!(
        dtype,
        DType::I64
            | DType::I32
            | DType::I16
            | DType::I8
            | DType::U64
            | DType::U32
            | DType::U16
            | DType::U8
    );
    if matches!(op, UnaryOp::Rem(_)) && integer {
        return Ok(ty);
    }
    if !matches!(dtype, DType::F32 | DType::F16 | DType::Bf16) {
        return Err(Error::Contract(format!(
            "{op:?} requires F32, F16 or BF16 elements, got {dtype:?}"
        )));
    }
    Ok(ty)
}

/// The operand summed over `axes`: each kept at extent 1, the sum f32.
fn infer_sum(ty: TensorType, axes: &[u32]) -> Result<TensorType, Error> {
    let dtype = match ty.encoding {
        Encoding::Raw(dtype) => dtype,
        Encoding::Quant(_) => {
            return Err(Error::Contract(format!(
                "Sum of a quantized tensor ({:?}) is not supported; a code word \
                 means nothing to add until its scales are named",
                ty.encoding
            )));
        }
    };
    if !matches!(dtype, DType::F32 | DType::F16 | DType::Bf16) {
        return Err(Error::Contract(format!(
            "Sum requires F32, F16 or BF16 elements, got {dtype:?}"
        )));
    }
    if axes.is_empty() {
        return Err(Error::Contract(
            "Sum names no axis; a sum over none denotes its operand".to_string(),
        ));
    }
    let mut shape = ty.shape;
    let rank = shape.len();
    for (i, &axis) in axes.iter().enumerate() {
        let at = axis as usize;
        if at >= rank {
            return Err(Error::Contract(format!(
                "Sum over axis {axis} of a rank-{rank} tensor {shape:?}; its axes are \
                 0..{rank}"
            )));
        }
        if axes[..i].contains(&axis) {
            return Err(Error::Contract(format!(
                "Sum names axis {axis} twice in {axes:?}"
            )));
        }
        shape[at] = 1;
    }
    Ok(TensorType::raw(shape, DType::F32))
}

fn infer_bias(ty: TensorType, by_bits: u32) -> Result<TensorType, Error> {
    let dtype = match ty.encoding {
        Encoding::Raw(dtype) => dtype,
        Encoding::Quant(_) => {
            return Err(Error::Contract(format!(
                "Bias of a quantized tensor ({:?}) is not supported; a code \
                 word means nothing to add to until its scales are named",
                ty.encoding
            )));
        }
    };
    if !matches!(dtype, DType::F32 | DType::F16 | DType::Bf16) {
        return Err(Error::Contract(format!(
            "Bias requires F32, F16 or BF16 elements, got {dtype:?}"
        )));
    }
    let by = f32::from_bits(by_bits);
    if !by.is_finite() {
        return Err(Error::Contract(format!("Bias must be finite, got {by}")));
    }
    if by == 0.0 {
        return Err(Error::Contract(
            "Bias is zero, which is also what an unset constant field reads \
             as; state the constant the contract meant"
                .to_string(),
        ));
    }
    Ok(ty)
}

fn infer_bias_per_block(ty: TensorType, by: TensorType) -> Result<TensorType, Error> {
    let dtype = match &ty.encoding {
        Encoding::Raw(dtype) => *dtype,
        Encoding::Quant(_) => {
            return Err(Error::Contract(format!(
                "Bias of a quantized tensor ({:?}) is not supported; scale it \
                 per block first -- the scale is what turns codes into numbers \
                 an addend can reach",
                ty.encoding
            )));
        }
    };
    if !matches!(dtype, DType::F32 | DType::F16 | DType::Bf16) {
        return Err(Error::Contract(format!(
            "Bias requires F32, F16 or BF16 elements, got {dtype:?}"
        )));
    }
    match &by.encoding {
        Encoding::Raw(DType::F32 | DType::F16 | DType::Bf16) => {}
        other => {
            return Err(Error::Contract(format!(
                "Bias addends must be raw F32, F16 or BF16 elements, got {other:?}"
            )));
        }
    }
    if by.shape.len() != ty.shape.len() {
        return Err(Error::Contract(format!(
            "Bias addends have shape {:?}, which is not a blocking of {:?} \
             -- an addend tensor states its block size by having the same rank \
             and dividing each axis",
            by.shape, ty.shape
        )));
    }
    let mut blocked = false;
    for (axis, (&extent, &addends)) in ty.shape.iter().zip(by.shape.iter()).enumerate() {
        if addends <= 0 {
            return Err(Error::Contract(format!(
                "Bias addends have extent {addends} on axis {axis}, so no \
                 block size divides it"
            )));
        }
        if extent % addends != 0 {
            return Err(Error::Contract(format!(
                "Bias addends have shape {:?}, but axis {axis} of {:?} is not \
                 a whole number of blocks of {}",
                by.shape,
                ty.shape,
                extent / addends
            )));
        }
        if addends != extent {
            blocked = true;
        }
    }
    if !blocked && !ty.shape.is_empty() {
        return Err(Error::Contract(format!(
            "Bias addends have the operand's own shape {:?}, so they group \
             nothing; an addend per element is an elementwise sum, not a \
             block bias",
            ty.shape
        )));
    }
    Ok(ty)
}

fn infer_scale_per_block(ty: TensorType, by: TensorType) -> Result<TensorType, Error> {
    let out_dtype = match &ty.encoding {
        Encoding::Raw(dtype) => *dtype,
        Encoding::Quant(spec) => spec.logical_dtype,
    };
    if !matches!(out_dtype, DType::F32 | DType::F16 | DType::Bf16) {
        return Err(Error::Contract(format!(
            "Scale requires F32, F16 or BF16 elements, got {out_dtype:?}"
        )));
    }
    match &by.encoding {
        Encoding::Raw(DType::F32 | DType::F16 | DType::Bf16 | DType::E8m0) => {}
        other => {
            return Err(Error::Contract(format!(
                "Scale factors must be raw F32, F16, BF16 or E8M0 elements, got {other:?}"
            )));
        }
    }
    if by.shape.len() != ty.shape.len() {
        return Err(Error::Contract(format!(
            "Scale factors have shape {:?}, which is not a blocking of {:?} \
             -- a factor tensor states its block size by having the same rank \
             and dividing each axis",
            by.shape, ty.shape
        )));
    }
    let mut blocked = false;
    for (axis, (&extent, &factors)) in ty.shape.iter().zip(by.shape.iter()).enumerate() {
        if factors <= 0 {
            return Err(Error::Contract(format!(
                "Scale factors have extent {factors} on axis {axis}, so no \
                 block size divides it"
            )));
        }
        if extent % factors != 0 {
            return Err(Error::Contract(format!(
                "Scale factors have shape {:?}, but axis {axis} of {:?} is not \
                 a whole number of blocks of {}",
                by.shape,
                ty.shape,
                extent / factors
            )));
        }
        if factors != extent {
            blocked = true;
        }
    }
    if !blocked && !ty.shape.is_empty() {
        return Err(Error::Contract(format!(
            "Scale factors have the operand's own shape {:?}, so they group \
             nothing; a factor per element is an elementwise product, not a \
             block scale",
            ty.shape
        )));
    }
    Ok(TensorType {
        shape: ty.shape,
        encoding: Encoding::Raw(out_dtype),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct OneTensor;

    impl CheckpointTypes for OneTensor {
        fn tensor_type(&self, name: &str) -> Option<TensorType> {
            (name == "k").then(|| TensorType {
                shape: vec![512, 64],
                encoding: Encoding::Raw(DType::Bf16),
            })
        }
    }

    fn share(replicas: u32, rank: u32, world: u32) -> Result<Expr, Error> {
        Resolver::new(&OneTensor, Partition::new(rank, world))
            .specialize(Expr::src("k").shard_among(0, replicas), "k")
    }

    /// Two heads over four ranks: ranks 0 and 1 read the first head, ranks
    /// 2 and 3 the second, each the whole of it.
    #[test]
    fn a_group_of_ranks_reads_one_share() {
        for rank in 0..4 {
            assert_eq!(
                share(2, rank, 4).unwrap(),
                Expr::src("k").slice(0, i64::from(rank / 2) * 256, 256),
                "rank {rank}",
            );
        }
    }

    /// One replica per rank is the plain cut.
    #[test]
    fn a_lone_replica_is_the_plain_cut() {
        for rank in 0..4 {
            assert_eq!(
                share(1, rank, 4).unwrap(),
                Expr::src("k").slice(0, i64::from(rank) * 128, 128),
            );
        }
    }

    /// What leaves a tensor as it is is that tensor, alone and within a read; an
    /// importer need not know which release stores it so.
    #[test]
    fn what_changes_nothing_is_the_tensor() {
        let read = |expr| Resolver::new(&OneTensor, Partition::WHOLE).specialize(expr, "k");
        let k = || Expr::src("k");
        let bf16 = || Encoding::Raw(DType::Bf16);
        let to = |shape| TensorType::new(shape, bf16());
        for (same, other) in [
            (
                k().transmute(to(vec![512, 64])),
                k().transmute(to(vec![64, 512])),
            ),
            (
                k().transmute(to(vec![-1, 64])),
                k().transmute(to(vec![128, 256])),
            ),
            (k().slice(1, 0, 64), k().slice(1, 0, 32)),
            (k().cast(bf16()), k().cast(Encoding::Raw(DType::F32))),
            (Expr::concat(0, vec![k()]), Expr::concat(0, vec![k(), k()])),
            (k().scale(1.0), k().scale(0.5)),
        ] {
            assert_eq!(read(same.clone()).unwrap(), k(), "{same:?}");
            let part = read(same.clone().slice(0, 0, 8)).unwrap();
            assert_eq!(part, k().slice(0, 0, 8), "{same:?}");
            assert_eq!(read(other.clone()).unwrap(), other);
        }
        // What only looks so is a mistake still: another size, an axis it has
        // not, the zero an unset factor is, factors the codes never meet.
        let chunked = Expr::Cast {
            src: Box::new(k()),
            to: bf16(),
            chunks: 2,
        };
        for wrong in [
            k().transmute(to(vec![512, 65])),
            Expr::concat(2, vec![k()]),
            k().scale(0.0),
            chunked,
        ] {
            let read = Resolver::new(&OneTensor, Partition::WHOLE).infer(&wrong, "k");
            assert!(read.is_err(), "{wrong:?}");
        }
    }

    fn slots(rank: u32, experts: i64, slots: i64) -> (Expr, TensorType) {
        let mut r = Resolver::new(&OneTensor, Partition::WHOLE).for_expert_rank(rank);
        let read = Expr::src("k").experts(experts, slots);
        let ty = r.infer(&read, "k").unwrap();
        (r.specialize(read, "k").unwrap(), ty)
    }

    /// A rank of a group holding every expert once reads its run of them;
    /// past the last expert the placement wraps to the first.
    #[test]
    fn an_expert_rank_reads_its_slots_of_a_bank() {
        let (read, ty) = slots(1, 512, 128);
        assert_eq!(read, Expr::src("k").slice(0, 128, 128));
        assert_eq!(ty.shape, [128, 64]);
        let (read, _) = slots(3, 512, 160);
        assert_eq!(
            read,
            Expr::concat(
                0,
                vec![
                    Expr::src("k").slice(0, 480, 32),
                    Expr::src("k").slice(0, 0, 128)
                ]
            )
        );
        assert!(
            Resolver::new(&OneTensor, Partition::WHOLE)
                .infer(&Expr::src("k").experts(8, 2), "k")
                .is_err(),
            "a bank of other than its experts is refused"
        );
    }

    #[test]
    fn replicas_that_do_not_group_the_ranks_are_refused() {
        assert!(matches!(share(3, 0, 4), Err(Error::Shard(_))));
    }
}
