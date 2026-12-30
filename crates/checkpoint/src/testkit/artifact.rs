//! A serving artifact made from a source container, for tests of any
//! backend: what `ztensor import` writes, without the model package's
//! own import or the hub.
//!
//! A deployment loads from a serving artifact, whose planes are stored as
//! they are served: a load converts nothing, so a quantized deployment
//! cannot be served from a float container. [`import`] runs the encode the
//! import runs (the contract's own expressions, compiled for the converting
//! target) and writes its planes as the artifact's objects, a packed
//! weight's codes, scales and zero points grouped as one object.

use std::path::Path;

use crate::contract::ModelContract;
use crate::error::Error;
use crate::executor::Execution;
use crate::executor::sink::MemorySink;
use crate::file::read::parse_metadata;
use crate::file::write::Writer;
use crate::file::zt;
use crate::layout::Records;
use crate::plan::{CONVERT_TILE_MAP_MASK, StorageTarget, compile_streaming};

/// Writes at `out` the serving artifact `contract` reads `source` into,
/// stating `records`.
///
/// `source` is a container whose tensors the contract's expressions name (a
/// test's seeded planes: a packed weight stored as the floats it is
/// quantized from, at its unpacked shape), or a release's directory.
/// `contract` is the deployment's, for its backend, so the planes land in that
/// backend's served form. The whole model passes through memory.
pub fn import(
    source: &Path,
    contract: &ModelContract,
    records: &Records,
    out: &Path,
) -> Result<(), Error> {
    let (metadata, base) = if source.is_dir() {
        (parse_metadata(source)?, source)
    } else {
        (
            zt::parse(source)?,
            source.parent().unwrap_or(Path::new(".")),
        )
    };
    let target = StorageTarget {
        tile_map_mask: CONVERT_TILE_MAP_MASK,
        max_tile_bytes: 64 << 20,
        ..StorageTarget::default()
    };
    let plan = compile_streaming(&metadata, contract, target)?;
    let mut sink = MemorySink::default();
    Execution::new(&plan, base)
        .streaming()
        .sink(&mut sink)
        .run()?;

    let name_of = |id| {
        plan.tensors
            .iter()
            .find(|decl| decl.id == id)
            .map(|decl| decl.name.clone())
            .ok_or_else(|| {
                Error::Checkpoint(format!(
                    "the plan attaches tensor {id:?} and declares no such tensor"
                ))
            })
    };
    let mut writer = Writer::create_serving(out, &Default::default(), records.clone())?;
    for attachment in &plan.attachments {
        let object = name_of(attachment.tensor)?;
        let mut planes = vec![object.clone(), name_of(attachment.scale_tensor)?];
        if let Some(zero) = attachment.zero_point_tensor {
            planes.push(name_of(zero)?);
        }
        writer.group(object, planes)?;
    }
    // A grouped object's planes are written together, codes first.
    let mut public: Vec<_> = plan
        .tensors
        .iter()
        .filter(|decl| decl.visibility.is_public())
        .collect();
    public.sort_by_key(|decl| writer.order_key(&decl.name));
    for decl in public {
        let bytes = sink.tensors.get(&decl.name).ok_or_else(|| {
            Error::Checkpoint(format!(
                "the encode published no plane named {:?}",
                decl.name
            ))
        })?;
        writer.add_tensor(decl, bytes)?;
    }
    writer.finish()
}
