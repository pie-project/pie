//! What an import only copies: a tensor whose bytes are runs of the source's
//! own, one after another, as a table's shards, a bank's experts and joined
//! projections are, however large the tensor they make. Such a one is written
//! as it is read, a piece at a time; one that decodes is held whole.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use checkpoint::contract::{Expr, ModelContract, TensorContract};
use checkpoint::file::{Metadata, RawTensor};
use checkpoint::types::{Encoding, encoding_nbytes};

/// Bytes the source holds together, or, of no file, that many zeros.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run<'a> {
    pub path: Option<&'a str>,
    pub offset: u64,
    pub len: u64,
}

/// Every tensor of `metadata` by its name, where many are asked for.
pub fn by_name(metadata: &Metadata) -> HashMap<&str, &RawTensor> {
    (metadata.tensors.iter())
        .map(|tensor| (tensor.name.as_str(), tensor))
        .collect()
}

/// Where the source holds each tensor.
struct Held<'a> {
    tensors: HashMap<&'a str, &'a RawTensor>,
    files: HashMap<u32, &'a str>,
}

/// The runs `expr`'s bytes are: a source tensor as it is stored, read under
/// another shape, or several joined along the leading axis, zero rows among
/// them. None for one a value of which is computed or moved.
fn of<'a>(expr: &Expr, held: &Held<'a>, into: &mut Vec<Run<'a>>) -> Option<()> {
    match expr {
        Expr::Src(leg) => {
            let raw = held.tensors.get(leg.as_str())?;
            into.push(Run {
                path: Some(held.files.get(&raw.file_id.0)?),
                offset: raw.file_offset,
                len: raw.span_bytes,
            });
        }
        Expr::Transmute { src, .. } => of(src, held, into)?,
        Expr::Concat { axis, parts } if axis.0 == 0 => {
            for part in parts {
                of(part, held, into)?;
            }
        }
        Expr::Fill { value: 0, ty } if matches!(ty.encoding, Encoding::Raw(_)) => into.push(Run {
            path: None,
            offset: 0,
            len: encoding_nbytes(&ty.shape, &ty.encoding)?,
        }),
        _ => return None,
    }
    Some(())
}

/// The tensors of `contract` that are joined of runs, each with its own, by
/// name: `bytes` what one lands. A weight and the planes beside it (scales,
/// zero points) are laid one way: where one of them decodes, a joined one
/// does too, and the decode pairs them.
pub fn joined<'a>(
    contract: &ModelContract,
    metadata: &'a Metadata,
    bytes: impl Fn(&str) -> Option<u64>,
) -> BTreeMap<String, Vec<Run<'a>>> {
    let owner = |tensor: &TensorContract| {
        let of = tensor.scales.as_ref().map(|scales| scales.of.clone());
        (of.or_else(|| tensor.zero_points.clone())).unwrap_or_else(|| tensor.name.clone())
    };
    let read: BTreeSet<&str> = (contract.tensors.iter())
        .flat_map(|tensor| tensor.expr.outputs())
        .collect();
    let held = Held {
        tensors: by_name(metadata),
        files: (metadata.files.iter())
            .map(|file| (file.id.0, file.path.as_str()))
            .collect(),
    };
    let mut decodes: BTreeSet<String> = BTreeSet::new();
    let mut found: Vec<(&TensorContract, Vec<Run<'a>>)> = Vec::new();
    for tensor in &contract.tensors {
        if !tensor.visibility.is_public() {
            continue;
        }
        let mut runs = Vec::new();
        let whole = of(&tensor.expr, &held, &mut runs).is_some()
            && !read.contains(tensor.name.as_str())
            && Some(runs.iter().map(|run| run.len).sum()) == bytes(&tensor.name);
        if !whole {
            decodes.insert(owner(tensor));
        } else if !matches!(tensor.expr, Expr::Src(_)) {
            found.push((tensor, runs));
        }
    }
    (found.into_iter())
        .filter(|(tensor, _)| !decodes.contains(&owner(tensor)))
        .map(|(tensor, runs)| (tensor.name.clone(), runs))
        .collect()
}

#[cfg(test)]
mod tests {
    use checkpoint::contract::TensorType;
    use checkpoint::file::File;
    use checkpoint::types::{CheckpointFormat, DType, FileId, TensorId};

    use super::*;

    #[test]
    fn a_table_of_shards_is_their_runs_and_zero_rows() {
        let bf16 = Encoding::Raw(DType::Bf16);
        let tensor = |id: u32, rows: i64| RawTensor {
            id: TensorId(id),
            name: format!("shard.{id}"),
            file_id: FileId(0),
            file_offset: 100 * u64::from(id),
            span_bytes: rows as u64 * 8,
            shape: vec![rows, 4],
            encoding: bf16.clone(),
            profile: None,
            factors: None,
        };
        let metadata = Metadata {
            files: vec![File {
                id: FileId(0),
                path: "/release/model.safetensors".into(),
                size_bytes: 1000,
                format: CheckpointFormat::Safetensors,
            }],
            tensors: vec![tensor(0, 3), tensor(1, 2)],
        };
        let shards = || vec![Expr::src("shard.0"), Expr::src("shard.1")];
        let padded = Expr::concat(
            0,
            [
                shards(),
                vec![Expr::fill(0.0, TensorType::new(vec![1, 4], bf16.clone()))],
            ]
            .concat(),
        );
        let lands = |name: &str, expr, rows| {
            TensorContract::new(name.to_string(), expr, vec![rows, 4], bf16.clone())
        };
        let contract = ModelContract {
            alignment: 256,
            tensors: vec![
                lands("table", padded, 6),
                // A joined weight beside zero points that decode is decoded.
                lands("coded", Expr::concat(0, shards()), 5),
                lands("coded.biases", Expr::src("shard.1").scale(-8.0), 2)
                    .offsetting("coded".to_string()),
            ],
            groups: Vec::new(),
            factors: BTreeMap::new(),
        };
        let bytes = |name: &str| Some(if name == "table" { 48 } else { 40 });
        let found = joined(&contract, &metadata, bytes);
        let run = |offset, len| Run {
            path: Some("/release/model.safetensors"),
            offset,
            len,
        };
        let zeros = Run {
            path: None,
            offset: 0,
            len: 8,
        };
        assert_eq!(
            found.into_iter().collect::<Vec<_>>(),
            [("table".to_string(), vec![run(0, 24), run(100, 16), zeros])]
        );
    }
}
