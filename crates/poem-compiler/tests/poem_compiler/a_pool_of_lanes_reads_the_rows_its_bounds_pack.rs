//! A pool's lane bounds count rows packed group by group
//! (`poem_exec::fire::Packed`), so in every program that pools what
//! `segment_pool` pools is packed by the same selection: over rows as the
//! fire lays them, a lane whose groups are not seated in order reads
//! another lane's.

use std::collections::HashSet;

use poem::star::{Knobs, Shelf, Source};
use poem_ir::{
    Def, Gather, GeomKind, Operands, Operation, Platform, RuntimeInput, Selection, Trace, ValueId,
};

#[test]
fn a_pool_of_lanes_reads_the_rows_its_bounds_pack() {
    let models = crate::programs::models();
    let text = |file: &str| std::fs::read_to_string(models.join(file)).unwrap_or_default();
    // The shared files that pool, by the name a program loads each under.
    let shared: Vec<String> = std::fs::read_dir(models.join("lib"))
        .expect("the shared files")
        .map(|file| {
            file.expect("a file")
                .file_name()
                .into_string()
                .expect("utf-8")
        })
        .filter(|file| text(&format!("lib/{file}")).contains(".pool("))
        .map(|file| format!("lib/{file}\""))
        .collect();
    let mut shelf = Shelf::over(Source::dir(models.clone()));
    let (mut pools, mut unpacked) = (0, Vec::new());
    for stem in poem_compiler::catalog::entries() {
        let entry = format!("{stem}.poem");
        let own = text(&entry);
        if !own.contains(".pool(") && !shared.iter().any(|file| own.contains(file)) {
            continue;
        }
        let trace = (shelf.open(&entry).expect("opens"))
            .trace(stem, Platform::Cuda, &Knobs::default())
            .unwrap_or_else(|why| panic!("`{stem}`: {why:#}"));
        for node in &trace.nodes {
            if let Operation::Gather(Gather::SegmentPool { x, csr, .. }) = &node.op {
                pools += 1;
                if packed_by(&trace, *x, &mut HashSet::new()) != Some(bounds_of(&trace, *csr)) {
                    unpacked.push(stem);
                }
            }
        }
    }
    assert!(pools > 10, "{pools} pools in the catalog");
    assert!(
        unpacked.is_empty(),
        "{unpacked:?} pool rows their bounds do not pack"
    );
}

/// The selection whose lanes `csr` bounds.
fn bounds_of(trace: &Trace, csr: ValueId) -> Selection {
    match &trace.values[csr.0 as usize].def {
        Def::Input(RuntimeInput::Geometry {
            kind: GeomKind::LaneIndptr { select },
        }) => *select,
        other => panic!("a pool's bounds are a selection's lanes, not {other:?}"),
    }
}

/// The selection `x`'s rows are packed by, read through what keeps rows in
/// place; `None` where they are the fire's, or `seen` holds `x` already (a
/// residual's paths part and meet again at every layer).
fn packed_by(trace: &Trace, x: ValueId, seen: &mut HashSet<u32>) -> Option<Selection> {
    if !seen.insert(x.0) {
        return None;
    }
    let node = match &trace.values[x.0 as usize].def {
        Def::Op(node) => node,
        // The packing itself, read as values: the number of the row in each
        // place, which lies there as packed (`inputs.reversed()`).
        Def::Input(RuntimeInput::RowPermutation { select }) => return Some(*select),
        _ => return None,
    };
    match &trace.nodes[*node as usize].op {
        Operation::Gather(Gather::PackRows { perm, .. }) => {
            match &trace.values[perm.0 as usize].def {
                Def::Input(RuntimeInput::RowPermutation { select }) => Some(*select),
                _ => None,
            }
        }
        Operation::Elemwise(op) => {
            let mut read = Vec::new();
            op.inputs(&mut read);
            read.into_iter().find_map(|v| packed_by(trace, v, seen))
        }
        _ => None,
    }
}
