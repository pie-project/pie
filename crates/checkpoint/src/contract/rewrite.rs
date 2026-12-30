use std::collections::HashMap;

use crate::contract::infer::Resolver;
use crate::contract::{
    Expr, ModelContract, Partition, ScaleFactor, TensorContract, TensorType, local_range,
};
use crate::error::{Error, OrOverflow};
use crate::file::{Metadata, RawTensor};
use crate::plan::StorageTarget;
use crate::types::{Axis, DType, Encoding};

pub fn coalesce_direct_row_shards(
    contract: &ModelContract,
    metadata: &Metadata,
    target: &StorageTarget,
) -> Result<ModelContract, Error> {
    if target.tp_size <= 1 {
        return Ok(contract.clone());
    }

    const MIN_GROUP_TENSORS: usize = 16;
    const DEFAULT_MAX_BANK_BYTES: u64 = 4 * 1024 * 1024 * 1024;
    let max_bank_bytes = DEFAULT_MAX_BANK_BYTES;

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct GroupKey {
        shape: Vec<i64>,
        encoding: Encoding,
    }

    let mut buckets: Vec<(GroupKey, Vec<usize>)> = Vec::new();
    let mut local_bytes_by_index = vec![0_u64; contract.tensors.len()];
    for (index, tensor) in contract.tensors.iter().enumerate() {
        let Expr::Shard {
            src,
            axis: Axis(0),
            replicas: 1,
        } = &tensor.expr
        else {
            continue;
        };
        let Expr::Src(name) = src.as_ref() else {
            continue;
        };
        let Some(raw) = metadata.tensor_by_name(name) else {
            continue;
        };
        if raw.shape.len() != 2 || raw.shape[0] <= 0 || raw.shape[1] <= 0 {
            continue;
        }
        if raw.encoding != tensor.encoding {
            continue;
        }
        let elem = match dense_element_bytes(raw, "direct row shard coalescing") {
            Ok(elem) => elem,
            Err(_) => continue,
        };
        let (_, local_rows) = local_range(
            raw.shape[0],
            target.tp_size,
            target.tp_rank,
            &format!("the row count of '{}'", tensor.name),
        )?;
        if tensor.shape.as_deref() != Some(&raw.shape[..]) {
            continue;
        }
        let row_bytes =
            checked_mul_i64(raw.shape[1], elem, "direct row shard coalescing row bytes")?;
        local_bytes_by_index[index] = checked_mul_i64(
            local_rows,
            row_bytes,
            "direct row shard coalescing local bytes",
        )?;
        let key = GroupKey {
            shape: raw.shape.clone(),
            encoding: tensor.encoding.clone(),
        };
        if let Some((_, indices)) = buckets.iter_mut().find(|(candidate, _)| *candidate == key) {
            indices.push(index);
        } else {
            buckets.push((key, vec![index]));
        }
    }

    let mut group_for = vec![None; contract.tensors.len()];
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for (_, indices) in &buckets {
        let mut chunk = Vec::new();
        let mut chunk_bytes = 0_u64;
        for &index in indices {
            let tensor_bytes = local_bytes_by_index[index];
            if !chunk.is_empty()
                && chunk_bytes.saturating_add(tensor_bytes) > max_bank_bytes
                && chunk.len() >= MIN_GROUP_TENSORS
            {
                let group_id = groups.len();
                for &member in &chunk {
                    group_for[member] = Some(group_id);
                }
                groups.push(std::mem::take(&mut chunk));
                chunk_bytes = 0;
            }
            chunk.push(index);
            chunk_bytes = chunk_bytes.saturating_add(tensor_bytes);
        }
        if chunk.len() >= MIN_GROUP_TENSORS {
            let group_id = groups.len();
            for &member in &chunk {
                group_for[member] = Some(group_id);
            }
            groups.push(chunk);
        }
    }

    if groups.is_empty() {
        return Ok(contract.clone());
    }

    let mut emitted_groups = vec![false; groups.len()];
    let mut new_tensors = Vec::with_capacity(contract.tensors.len() + groups.len());

    for (tensor, group) in contract.tensors.iter().zip(&group_for) {
        if let Some(group_id) = *group {
            if emitted_groups[group_id] {
                continue;
            }
            emitted_groups[group_id] = true;
            emit_row_shard_bank(
                contract,
                metadata,
                target,
                group_id,
                &groups[group_id],
                &mut new_tensors,
            )?;
            continue;
        }

        new_tensors.push(tensor.clone());
    }

    Ok(ModelContract {
        tensors: new_tensors,
        ..contract.clone()
    })
}

fn emit_row_shard_bank(
    contract: &ModelContract,
    metadata: &Metadata,
    target: &StorageTarget,
    group_id: usize,
    indices: &[usize],
    new_tensors: &mut Vec<TensorContract>,
) -> Result<(), Error> {
    let first = &contract.tensors[indices[0]];
    let first_raw = direct_raw(metadata, first)?;
    let rows = first_raw.shape[0];
    let cols = first_raw.shape[1];
    dense_element_bytes(first_raw, "direct row shard coalescing")?;
    let (local_start, local_rows) = local_range(
        rows,
        target.tp_size,
        target.tp_rank,
        &format!("the row count of '{}'", first.name),
    )?;

    let mut parts = Vec::with_capacity(indices.len());
    for &old_index in indices {
        let raw = direct_raw(metadata, &contract.tensors[old_index])?;
        parts.push(Expr::src(raw.name.clone()).slice(0, local_start, local_rows));
    }

    // The bank is the compiler's own staging buffer: no plan names it, so it
    // must never be published (an engine's sink refuses a name it does not
    // index — "the load contract publishes `__pie.row_shard_bank.0`, which
    // this plan does not name"). The members keep everything the author
    // declared besides their expression and shape: a scale plane that loses
    // its `scaling(...)` binds no quantized weight any more.
    let bank_name = format!("__pie.row_shard_bank.{group_id}");
    new_tensors.push(
        TensorContract::new(
            bank_name.clone(),
            Expr::concat(0, parts),
            vec![local_rows * indices.len() as i64, cols],
            first.encoding.clone(),
        )
        .internal(),
    );

    for (slot, &old_index) in indices.iter().enumerate() {
        let original = &contract.tensors[old_index];
        new_tensors.push(TensorContract {
            expr: Expr::out(bank_name.clone()).slice(0, slot as i64 * local_rows, local_rows),
            shape: Some(vec![local_rows, cols]),
            ..original.clone()
        });
    }
    Ok(())
}

fn direct_raw<'a>(
    metadata: &'a Metadata,
    contract: &TensorContract,
) -> Result<&'a RawTensor, Error> {
    let Some(name) = direct_src(&contract.expr) else {
        return Err(Error::Contract(format!(
            "runtime tensor '{}' is not a direct tensor",
            contract.name
        )));
    };
    metadata.tensor_by_name(name).ok_or_else(|| {
        Error::Contract(format!(
            "runtime tensor '{}' references missing source tensor '{name}'",
            contract.name
        ))
    })
}

fn direct_src(expr: &Expr) -> Option<&str> {
    match expr {
        Expr::Src(name) => Some(name.as_str()),
        Expr::Shard { src, .. } => direct_src(src),
        _ => None,
    }
}

fn dense_element_bytes(raw: &RawTensor, context: &str) -> Result<u64, Error> {
    match &raw.encoding {
        Encoding::Raw(dtype) => Ok(dtype.bytes_ceil()),
        Encoding::Quant(spec) => spec.dense_element_bytes().ok_or_else(|| {
            Error::Contract(format!(
                "{context} '{}' has non-affine packed encoding",
                raw.name
            ))
        }),
    }
}

fn checked_mul_i64(lhs: i64, rhs: u64, context: &str) -> Result<u64, Error> {
    let lhs =
        u64::try_from(lhs).map_err(|_| Error::Contract(format!("{context}: negative value")))?;
    lhs.checked_mul(rhs)
        .or_overflow(format!("{context}: byte overflow"))
}

/// A block-scaled FP8 plane is read out through the factors beside it only
/// when its Cast reads it straight from the checkpoint; a Cast over a Concat
/// of such planes (a gate and up leg fused) would read the joined codes with
/// no factors at all. Each leg is cast on its own, into a tensor of its own,
/// and the legs are joined after; a Cast this cannot split is refused.
///
/// So with codes gathered, or taken some rows in several: the plane is cast
/// whole, into a tensor of its own, and its values are laid as the codes were
/// to be, through the tensors of codes between.
pub fn cast_block_scaled_fp8_legs_apart(
    contract: &ModelContract,
    metadata: &Metadata,
) -> Result<ModelContract, Error> {
    let sources = crate::file::Sources::new(metadata).stating(&contract.factors);
    let scaled = |expr: &Expr| {
        expr.sources().into_iter().any(|name| {
            sources
                .by_name(name)
                .is_some_and(|raw| sources.fp8_block_scale(raw).is_some())
        })
    };
    if !contract.tensors.iter().any(|tensor| scaled(&tensor.expr)) {
        return Ok(contract.clone());
    }
    let mut tensors = Vec::with_capacity(contract.tensors.len());
    // The tensors laid of scaled codes alone, as a cast of one reads them.
    let mut codes: std::collections::BTreeMap<&str, Expr> = Default::default();
    for tensor in &contract.tensors {
        let mut legs = Vec::new();
        let expr = through_codes(tensor.expr.clone(), &codes)?;
        let expr = gathered_values(expr, &tensor.name, &scaled, &mut legs)?;
        let expr = split_casts(expr, &tensor.name, &scaled, &mut legs)?;
        if tensor.encoding == Encoding::Raw(DType::E4m3) && lays(&expr) && scaled(&expr) {
            codes.insert(&tensor.name, expr.clone());
        }
        tensors.extend(legs);
        tensors.push(TensorContract {
            expr,
            ..tensor.clone()
        });
    }
    Ok(ModelContract {
        tensors,
        ..contract.clone()
    })
}

/// Whether `expr` only lays out what it reads.
fn lays(expr: &Expr) -> bool {
    let mut lays = true;
    expr.visit(&mut |inner| {
        lays &= matches!(
            inner,
            Expr::Src(_)
                | Expr::Slice { .. }
                | Expr::Stride { .. }
                | Expr::Gather { .. }
                | Expr::Concat { .. }
                | Expr::Transmute { .. }
                | Expr::Shard { .. }
                | Expr::Select { .. }
        );
    });
    lays
}

/// `expr` with a cast of a tensor of `codes` read through it to the planes it
/// is laid of.
fn through_codes(
    expr: Expr,
    codes: &std::collections::BTreeMap<&str, Expr>,
) -> Result<Expr, Error> {
    fn laid(expr: Expr, codes: &std::collections::BTreeMap<&str, Expr>) -> Result<Expr, Error> {
        match &expr {
            Expr::Out(name) if codes.contains_key(name.as_str()) => {
                Ok(codes[name.as_str()].clone())
            }
            _ => expr.map_children(|child| laid(child, codes)),
        }
    }
    match expr {
        Expr::Cast { src, to, chunks } => Ok(Expr::Cast {
            src: Box::new(laid(*src, codes)?),
            to,
            chunks,
        }),
        expr => Ok(expr),
    }
}

/// `expr`, where it casts scaled codes a gather or a stride lays out, as that
/// layout of the planes' values: each plane cast whole in one of `legs`.
fn gathered_values(
    expr: Expr,
    name: &str,
    scaled: &impl Fn(&Expr) -> bool,
    legs: &mut Vec<TensorContract>,
) -> Result<Expr, Error> {
    let Expr::Cast { src, to, chunks } = expr else {
        return Ok(expr);
    };
    let mut gathers = false;
    src.visit(&mut |inner| {
        gathers |= matches!(inner, Expr::Gather { .. } | Expr::Stride { .. }) && scaled(inner);
    });
    let every = src
        .sources()
        .into_iter()
        .all(|plane| scaled(&Expr::src(plane)));
    if !(gathers && lays(&src) && every) {
        return Ok(Expr::Cast { src, to, chunks });
    }
    // an encode reads a plane at its logical float, as a joined leg's does
    let read = match &to {
        Encoding::Quant(spec) => Encoding::Raw(spec.logical_dtype),
        raw => raw.clone(),
    };
    let values = values_of(*src, name, &read, chunks, legs)?;
    Ok(if read == to { values } else { values.cast(to) })
}

/// The layout `expr` of FP8 codes, of their values at `read`.
fn values_of(
    expr: Expr,
    name: &str,
    read: &Encoding,
    chunks: u32,
    legs: &mut Vec<TensorContract>,
) -> Result<Expr, Error> {
    match expr {
        Expr::Src(plane) => {
            let values = Expr::src(&plane).cast_chunked(read.clone(), chunks);
            if let Some(held) = legs.iter().find(|leg| leg.expr == values) {
                return Ok(Expr::Out(held.name.clone()));
            }
            let leg = format!("{name}.fp8_leg{}", legs.len());
            legs.push(TensorContract::inferred(leg.clone(), values, read.clone()).internal());
            Ok(Expr::Out(leg))
        }
        Expr::Transmute { src, to } => Ok(values_of(*src, name, read, chunks, legs)?.transmute(
            TensorType {
                encoding: read.clone(),
                ..to
            },
        )),
        expr => expr.map_children(|child| values_of(child, name, read, chunks, legs)),
    }
}

fn split_casts(
    expr: Expr,
    name: &str,
    scaled: &impl Fn(&Expr) -> bool,
    legs: &mut Vec<TensorContract>,
) -> Result<Expr, Error> {
    let expr = expr.map_children(|child| split_casts(child, name, scaled, legs))?;
    let Expr::Cast { src, to, chunks } = expr else {
        return Ok(expr);
    };
    let mut joined_inside = false;
    src.visit(&mut |inner| {
        if let Expr::Concat { parts, .. } = inner {
            joined_inside |= parts.iter().any(scaled);
        }
    });
    if !joined_inside {
        return Ok(Expr::Cast { src, to, chunks });
    }
    let Expr::Concat { axis, parts } = *src else {
        return Err(Error::Contract(format!(
            "'{name}' casts block-scaled FP8 planes joined under another \
             operation, which would read their codes with no factors"
        )));
    };
    if chunks != 0 {
        return Err(Error::Contract(format!(
            "'{name}' casts block-scaled FP8 planes joined and cut into {chunks} \
             shards at once; state the cut on each plane"
        )));
    }
    // an encode reads the joined plane at its logical float, each leg read
    // out to that float first
    let leg_to = match &to {
        Encoding::Quant(spec) => Encoding::Raw(spec.logical_dtype),
        raw => raw.clone(),
    };
    let mut joined = Vec::with_capacity(parts.len());
    for part in parts {
        let own = scaled(&part);
        let cast = Expr::Cast {
            src: Box::new(part),
            to: leg_to.clone(),
            chunks: 0,
        };
        if !own {
            joined.push(cast);
            continue;
        }
        let leg = format!("{name}.fp8_leg{}", legs.len());
        legs.push(TensorContract::inferred(leg.clone(), cast, leg_to.clone()).internal());
        joined.push(Expr::Out(leg));
    }
    let joined = Expr::Concat {
        axis,
        parts: joined,
    };
    Ok(if leg_to == to {
        joined
    } else {
        Expr::Cast {
            src: Box::new(joined),
            to,
            chunks: 0,
        }
    })
}

/// Pushes outer affine operators (`Slice`, `Shard`, `Stride`, `Gather`) inward
/// through `Expr::Scale` via scale equivariance:
/// `A(Scale_G(e_q, e_s)) -> Scale_G(A(e_q), A_{/G}(e_s))`
/// whenever `A` is congruent with the scale block grid `G`.
pub fn push_affine_into_scale(
    contract: &ModelContract,
    metadata: &Metadata,
    target: &StorageTarget,
) -> Result<ModelContract, Error> {
    if !contract
        .tensors
        .iter()
        .any(|t| needs_scale_rewrite(&t.expr))
    {
        return Ok(contract.clone());
    }
    let sources = crate::file::Sources::new(metadata);
    let mut resolver = Resolver::new(&sources, Partition::WHOLE);
    let mut declared: HashMap<String, TensorContract> = HashMap::new();
    let mut tensors = Vec::with_capacity(contract.tensors.len());

    for tensor in &contract.tensors {
        let mut legs = Vec::new();
        let expr = rewrite_scale_expr(
            tensor.expr.clone(),
            &tensor.name,
            target,
            &mut resolver,
            &mut declared,
            &mut legs,
        )?;
        tensors.extend(legs);
        let updated = TensorContract {
            expr,
            ..tensor.clone()
        };
        if let Ok(ty) = resolver.infer_whole(&updated.expr, &updated.name) {
            resolver.publish(&updated.name, ty);
        }
        declared.insert(updated.name.clone(), updated.clone());
        tensors.push(updated);
    }
    Ok(ModelContract {
        tensors,
        ..contract.clone()
    })
}

fn needs_scale_rewrite(expr: &Expr) -> bool {
    match expr {
        Expr::Scale { src, factor } => {
            contains_scale(src)
                || matches!(
                    factor,
                    ScaleFactor::PerBlock { by } if !matches!(by.as_ref(), Expr::Out(_))
                )
        }
        other => contains_scale(other),
    }
}

fn contains_scale(expr: &Expr) -> bool {
    let mut found = false;
    expr.visit(&mut |node| {
        if matches!(node, Expr::Scale { .. }) {
            found = true;
        }
    });
    found
}

fn rewrite_scale_expr(
    expr: Expr,
    name: &str,
    target: &StorageTarget,
    resolver: &mut Resolver<'_>,
    declared: &mut HashMap<String, TensorContract>,
    legs: &mut Vec<TensorContract>,
) -> Result<Expr, Error> {
    let expr = expr
        .map_children(|child| rewrite_scale_expr(child, name, target, resolver, declared, legs))?;

    if let Expr::Scale {
        src,
        factor: ScaleFactor::PerBlock { by },
    } = expr
    {
        if !matches!(by.as_ref(), Expr::Out(_)) {
            let by_ty = resolver.infer_whole(&by, name)?;
            let leg_name = format!("{name}.scale_factor{}", legs.len());
            let leg =
                TensorContract::inferred(leg_name.clone(), *by, by_ty.encoding.clone()).internal();
            resolver.publish(&leg_name, by_ty);
            declared.insert(leg_name.clone(), leg.clone());
            legs.push(leg);
            return Ok(Expr::Scale {
                src,
                factor: ScaleFactor::PerBlock {
                    by: Box::new(Expr::Out(leg_name)),
                },
            });
        }
        return Ok(Expr::Scale {
            src,
            factor: ScaleFactor::PerBlock { by },
        });
    }

    match expr {
        Expr::Slice {
            src,
            axis,
            start,
            len,
        } if matches!(src.as_ref(), Expr::Scale { .. }) => {
            let Expr::Scale { src: q_src, factor } = *src else {
                unreachable!()
            };
            push_one_affine(
                *q_src,
                factor,
                axis,
                AffineStep::Slice { start, len },
                name,
                target,
                resolver,
                declared,
                legs,
            )
        }
        Expr::Shard {
            src,
            axis,
            replicas,
        } if matches!(src.as_ref(), Expr::Scale { .. }) => {
            let Expr::Scale { src: q_src, factor } = *src else {
                unreachable!()
            };
            push_one_affine(
                *q_src,
                factor,
                axis,
                AffineStep::Shard { replicas },
                name,
                target,
                resolver,
                declared,
                legs,
            )
        }
        Expr::Stride {
            src,
            axis,
            start,
            len,
            step,
        } if matches!(src.as_ref(), Expr::Scale { .. }) => {
            let Expr::Scale { src: q_src, factor } = *src else {
                unreachable!()
            };
            push_one_affine(
                *q_src,
                factor,
                axis,
                AffineStep::Stride { start, len, step },
                name,
                target,
                resolver,
                declared,
                legs,
            )
        }
        Expr::Gather { src, axis, indices } if matches!(src.as_ref(), Expr::Scale { .. }) => {
            let Expr::Scale { src: q_src, factor } = *src else {
                unreachable!()
            };
            push_one_affine(
                *q_src,
                factor,
                axis,
                AffineStep::Gather { indices },
                name,
                target,
                resolver,
                declared,
                legs,
            )
        }
        other => Ok(other),
    }
}

enum AffineStep {
    Slice { start: i64, len: i64 },
    Shard { replicas: u32 },
    Stride { start: i64, len: i64, step: i64 },
    Gather { indices: Vec<i64> },
}

#[allow(clippy::too_many_arguments)]
fn push_one_affine(
    q_src: Expr,
    factor: ScaleFactor,
    axis: Axis,
    step: AffineStep,
    name: &str,
    target: &StorageTarget,
    resolver: &mut Resolver<'_>,
    declared: &mut HashMap<String, TensorContract>,
    legs: &mut Vec<TensorContract>,
) -> Result<Expr, Error> {
    let ScaleFactor::PerBlock { by } = factor else {
        let new_q = match step {
            AffineStep::Slice { start, len } => q_src.slice(axis.0, start, len),
            AffineStep::Shard { replicas } => q_src.shard_among(axis.0, replicas),
            AffineStep::Stride { start, len, step } => q_src.stride(axis.0, start, len, step),
            AffineStep::Gather { indices } => q_src.gather(axis.0, indices),
        };
        return Ok(Expr::Scale {
            src: Box::new(new_q),
            factor,
        });
    };

    let q_ty = resolver.infer_whole(&q_src, name)?;
    let s_ty = resolver.infer_whole(&by, name)?;
    if q_ty.rank() != s_ty.rank() {
        return Err(Error::Contract(format!(
            "'{name}': Scale factors have shape {:?}, which is not a blocking of {:?}",
            s_ty.shape, q_ty.shape
        )));
    }
    let axis_idx = usize::from(axis.0);
    if axis_idx >= q_ty.rank() {
        return Err(Error::Contract(format!(
            "'{name}': axis {} out of bounds for rank-{} tensor",
            axis.0,
            q_ty.rank()
        )));
    }
    let q_dim = q_ty.shape[axis_idx];
    let s_dim = s_ty.shape[axis_idx];
    if s_dim <= 0 || q_dim % s_dim != 0 {
        return Err(Error::Contract(format!(
            "'{name}': Scale factors have shape {:?}, which does not divide axis {} of {:?}",
            s_ty.shape, axis.0, q_ty.shape
        )));
    }
    let g_a = q_dim / s_dim;

    let s_base = match by.as_ref() {
        Expr::Out(s_name) => declared
            .get(s_name)
            .filter(|c| c.expr.is_affine())
            .map(|c| c.expr.clone())
            .unwrap_or_else(|| (*by).clone()),
        _ => (*by).clone(),
    };

    let (new_q, new_s) = match step {
        AffineStep::Slice { start, len } => {
            if start % g_a != 0 || len % g_a != 0 {
                return Err(Error::Contract(format!(
                    "'{name}': Slice [{start}, {}) along axis {} splits {g_a}-element scale blocks",
                    start + len,
                    axis.0
                )));
            }
            let s_start = start / g_a;
            let s_len = len / g_a;
            let new_s = if s_start == 0 && s_len == s_dim {
                s_base
            } else {
                s_base.slice(axis.0, s_start, s_len)
            };
            (q_src.slice(axis.0, start, len), new_s)
        }
        AffineStep::Shard { replicas } => {
            let partition = Partition::new(target.tp_rank, target.tp_size).grouped(replicas)?;
            if partition.world > 1 {
                let (start, len) = local_range(
                    q_dim,
                    partition.world,
                    partition.rank,
                    &format!("'{name}' along axis {}", axis.0),
                )?;
                if s_dim > 1 && (start % g_a != 0 || len % g_a != 0) {
                    return Err(Error::Contract(format!(
                        "'{name}': Shard along axis {} (tp_size={}) splits {g_a}-element scale blocks",
                        axis.0, target.tp_size
                    )));
                }
            }
            let new_s = if s_dim == 1 {
                s_base
            } else {
                s_base.shard_among(axis.0, replicas)
            };
            (q_src.shard_among(axis.0, replicas), new_s)
        }
        AffineStep::Stride { start, len, step } => {
            if g_a > 1 {
                return Err(Error::Contract(format!(
                    "'{name}': Stride with step {step} along axis {} splits {g_a}-element scale blocks",
                    axis.0
                )));
            }
            (
                q_src.stride(axis.0, start, len, step),
                s_base.stride(axis.0, start, len, step),
            )
        }
        AffineStep::Gather { indices } => {
            if g_a == 1 {
                let new_s = simplify_index_selection(s_base, axis.0, &indices, s_dim);
                (q_src.gather(axis.0, indices), new_s)
            } else {
                let g_usize = usize::try_from(g_a).unwrap_or(1);
                if indices.is_empty() || !indices.len().is_multiple_of(g_usize) {
                    return Err(Error::Contract(format!(
                        "'{name}': Gather of {} indices along axis {} is not a multiple of {g_a}-element scale blocks",
                        indices.len(),
                        axis.0
                    )));
                }
                let mut block_indices = Vec::with_capacity(indices.len() / g_usize);
                for chunk in indices.chunks_exact(g_usize) {
                    let first = chunk[0];
                    if first < 0 || first % g_a != 0 {
                        return Err(Error::Contract(format!(
                            "'{name}': Gather along axis {} scrambles elements across {g_a}-element scale blocks",
                            axis.0
                        )));
                    }
                    for (u, &idx) in chunk.iter().enumerate() {
                        if idx != first + u as i64 {
                            return Err(Error::Contract(format!(
                                "'{name}': Gather along axis {} scrambles elements across {g_a}-element scale blocks",
                                axis.0
                            )));
                        }
                    }
                    block_indices.push(first / g_a);
                }
                let new_s = simplify_index_selection(s_base, axis.0, &block_indices, s_dim);
                (q_src.gather(axis.0, indices), new_s)
            }
        }
    };

    let leg_name = format!("{name}.scale_factor{}", legs.len());
    let new_s_ty = resolver.infer_whole(&new_s, &leg_name)?;
    let leg =
        TensorContract::inferred(leg_name.clone(), new_s, new_s_ty.encoding.clone()).internal();
    resolver.publish(&leg_name, new_s_ty);
    declared.insert(leg_name.clone(), leg.clone());
    legs.push(leg);

    Ok(Expr::Scale {
        src: Box::new(new_q),
        factor: ScaleFactor::PerBlock {
            by: Box::new(Expr::Out(leg_name)),
        },
    })
}

fn simplify_index_selection(base: Expr, axis: u8, indices: &[i64], full_extent: i64) -> Expr {
    if indices.len() as i64 == full_extent
        && indices.iter().enumerate().all(|(i, &idx)| idx == i as i64)
    {
        return base;
    }
    let Some((&first, rest)) = indices.split_first() else {
        return base;
    };
    if rest.is_empty() {
        return base.slice(axis, first, 1);
    }
    let step = rest[0] - first;
    if step >= 1
        && rest
            .iter()
            .zip(indices)
            .all(|(next, prev)| next - prev == step)
    {
        if step == 1 {
            return base.slice(axis, first, indices.len() as i64);
        }
        return base.stride(axis, first, indices.len() as i64, step);
    }
    base.gather(axis, indices.to_vec())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::contract::TensorType;
    use crate::file::File;
    use crate::plan::compile;
    use crate::types::{CheckpointFormat, FileId, QuantScheme, QuantSpec, TensorId};
    use crate::verify::{ContractView, verify_plan};

    fn raw_tensor(id: u32, name: &str, offset: u64, shape: &[i64], dtype: DType) -> RawTensor {
        let elems: u64 = shape.iter().map(|&d| d as u64).product();
        RawTensor {
            id: TensorId(id),
            name: name.to_string(),
            file_id: FileId(0),
            file_offset: offset,
            span_bytes: elems * dtype.bytes_ceil(),
            shape: shape.to_vec(),
            encoding: Encoding::Raw(dtype),
            profile: None,
            factors: None,
        }
    }

    #[test]
    fn scale_equivariance_pushes_slice_shard_and_block_congruent_gather_inward() {
        let vpath = "/memfs/test_scale_equivariance.bin";
        ztensor::memfs::mount_chunks(vpath, vec![Arc::from(vec![0u8; 4096])]);
        let metadata = Metadata {
            files: vec![File {
                id: FileId(0),
                path: vpath.to_string(),
                size_bytes: 4096,
                format: CheckpointFormat::Safetensors,
            }],
            tensors: vec![
                raw_tensor(0, "w", 0, &[8, 16], DType::U8),
                raw_tensor(1, "s", 256, &[4, 1], DType::U8),
            ],
        };
        let quant = Encoding::Quant(QuantSpec {
            scheme: QuantScheme::Mxfp4E2M1E8M0,
            logical_dtype: DType::Bf16,
            group_size: 32,
            bits_per_element: 4,
            channel_axis: Some(Axis(1)),
        });

        // 1. Valid Shard pushed inward through Scale_G (g_0 = 2, g_1 = 32) at tp_size = 2 (each rank gets 4 rows = 2 blocks)
        let contract_ok = ModelContract {
            alignment: 256,
            tensors: vec![
                TensorContract::new(
                    "scales",
                    Expr::src("s")
                        .transmute(TensorType::new(vec![4, 1], Encoding::Raw(DType::E8m0))),
                    vec![4, 1],
                    Encoding::Raw(DType::E8m0),
                )
                .internal(),
                TensorContract::new(
                    "w_sharded",
                    Expr::src("w")
                        .transmute(TensorType::new(vec![8, 32], quant.clone()))
                        .scale_per_block(Expr::out("scales"))
                        .shard(0),
                    vec![8, 32],
                    Encoding::Raw(DType::Bf16),
                ),
            ],
            groups: Vec::new(),
            factors: Default::default(),
        };
        let target_tp2 = StorageTarget {
            tp_size: 2,
            tp_rank: 1,
            ..StorageTarget::default()
        };
        let plan = compile(&metadata, &contract_ok, target_tp2)
            .expect("congruent Shard(Scale) should compile");
        verify_plan(&plan, Some(&ContractView::of(&contract_ok))).expect("plan should verify");

        // 2. Invalid Slice splitting a 2-row scale block on axis 0 (start = 1, len = 4)
        let contract_bad_slice = ModelContract {
            alignment: 256,
            tensors: vec![
                TensorContract::new(
                    "scales",
                    Expr::src("s")
                        .transmute(TensorType::new(vec![4, 1], Encoding::Raw(DType::E8m0))),
                    vec![4, 1],
                    Encoding::Raw(DType::E8m0),
                )
                .internal(),
                TensorContract::new(
                    "w_sliced",
                    Expr::src("w")
                        .transmute(TensorType::new(vec![8, 32], quant.clone()))
                        .scale_per_block(Expr::out("scales"))
                        .slice(0, 1, 4),
                    vec![4, 32],
                    Encoding::Raw(DType::Bf16),
                ),
            ],
            groups: Vec::new(),
            factors: Default::default(),
        };
        let err = compile(&metadata, &contract_bad_slice, StorageTarget::default()).unwrap_err();
        assert!(
            err.to_string().contains("splits 2-element scale blocks"),
            "{err}"
        );

        // 3. Valid block-congruent Gather on axis 0 (swapping 2-row blocks: [2, 3, 0, 1, 6, 7, 4, 5])
        let contract_good_gather = ModelContract {
            alignment: 256,
            tensors: vec![
                TensorContract::new(
                    "scales",
                    Expr::src("s")
                        .transmute(TensorType::new(vec![4, 1], Encoding::Raw(DType::E8m0))),
                    vec![4, 1],
                    Encoding::Raw(DType::E8m0),
                )
                .internal(),
                TensorContract::new(
                    "w_gathered",
                    Expr::src("w")
                        .transmute(TensorType::new(vec![8, 32], quant.clone()))
                        .scale_per_block(Expr::out("scales"))
                        .gather(0, vec![2, 3, 0, 1, 6, 7, 4, 5]),
                    vec![8, 32],
                    Encoding::Raw(DType::Bf16),
                ),
            ],
            groups: Vec::new(),
            factors: Default::default(),
        };
        let plan_g = compile(&metadata, &contract_good_gather, StorageTarget::default())
            .expect("block-congruent Gather(Scale) should compile");
        verify_plan(&plan_g, Some(&ContractView::of(&contract_good_gather)))
            .expect("plan should verify");

        // 4. Invalid interleaved Gather on axis 0 ([0, 2, 4, 6, 1, 3, 5, 7]) scrambling 2-row scale blocks
        let contract_bad_gather = ModelContract {
            alignment: 256,
            tensors: vec![
                TensorContract::new(
                    "scales",
                    Expr::src("s")
                        .transmute(TensorType::new(vec![4, 1], Encoding::Raw(DType::E8m0))),
                    vec![4, 1],
                    Encoding::Raw(DType::E8m0),
                )
                .internal(),
                TensorContract::new(
                    "w_bad_gather",
                    Expr::src("w")
                        .transmute(TensorType::new(vec![8, 32], quant))
                        .scale_per_block(Expr::out("scales"))
                        .gather(0, vec![0, 2, 4, 6, 1, 3, 5, 7]),
                    vec![8, 32],
                    Encoding::Raw(DType::Bf16),
                ),
            ],
            groups: Vec::new(),
            factors: Default::default(),
        };
        let err_g = compile(&metadata, &contract_bad_gather, StorageTarget::default()).unwrap_err();
        assert!(
            err_g
                .to_string()
                .contains("scrambles elements across 2-element scale blocks"),
            "{err_g}"
        );
    }
}
