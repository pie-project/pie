use std::collections::{BTreeMap, BTreeSet};

use poem_ir::Operands;
use poem_ir::Platform;

const PLATFORM: Platform = Platform::Metal;

/// The formats each program is swept at.
const TARGETS: &[(poem_ir::Dtype, poem_ir::Dtype)] = &[
    (poem_ir::Dtype::Bf16, poem_ir::Dtype::Bf16),
    (poem_ir::Dtype::U4g64, poem_ir::Dtype::Bf16),
];

/// A part and each kind of drafter, each on a small program that has it. No
/// split: this backend has one device, and refuses the collectives one names.
const ROWS: &[&str] = &[
    "qwen35(size=d9b)-vision-u4g64-kv-bf16",
    "qwen35(drafter=mtp,size=d9b)-mtp-u4g64-kv-bf16",
    "qwen35(drafter=dflash,size=d9b)-dflash-u4g64-kv-bf16",
    "qwen35(drafter=eagle,size=d0p8b)-eagle-u4g64-kv-bf16",
    "qwen36(drafter=dflash2,size=35b_a3b)-dflash2-u4g64-kv-bf16",
    "qwen38(drafter=dspark,size=27b)-dspark-u4g64-kv-bf16",
];

const SHELL: &str = "backend-metal";

struct Refusal {
    op: &'static str,
    why: &'static str,
    file: &'static str,
    needle: &'static str,
}

const REFUSED: &[Refusal] = &[
    Refusal {
        op: "collective.all_reduce",
        why: "one device; backend-vulkan refuses it too, kernels-cuda answers it through NCCL",
        file: "src/kernels_metal/collective.rs",
        needle: "op: \"collective.all_reduce\"",
    },
    Refusal {
        op: "collective.all_gather",
        why: "one device; backend-vulkan refuses it too, kernels-cuda answers it through NCCL",
        file: "src/kernels_metal/collective.rs",
        needle: "op: \"collective.all_gather\"",
    },
    Refusal {
        op: "collective.reduce_scatter",
        why: "one device; backend-vulkan refuses it too, kernels-cuda answers it through NCCL",
        file: "src/kernels_metal/collective.rs",
        needle: "op: \"collective.reduce_scatter\"",
    },
];

fn ops_of(deployment: &str) -> BTreeSet<String> {
    let row = poem_compiler::catalog::deployment(deployment).expect("the row is in the catalog");
    row.trace(PLATFORM)
        .nodes
        .iter()
        .map(|node| node.op.name().to_string())
        .collect()
}

fn refused() -> BTreeMap<&'static str, &'static Refusal> {
    REFUSED.iter().map(|r| (r.op, r)).collect()
}

fn stopped() -> BTreeMap<String, BTreeSet<String>> {
    let refused = refused();
    let mut stopped = BTreeMap::new();
    for row in poem_compiler::catalog::deployments()
        .chain(poem_compiler::catalog::targets(TARGETS))
        .chain(poem_compiler::catalog::rows(ROWS))
    {
        let blocked: BTreeSet<String> = ops_of(&row.name)
            .into_iter()
            .filter(|op| refused.contains_key(op.as_str()))
            .collect();
        if !blocked.is_empty() {
            stopped.insert(row.name.clone(), blocked);
        }
    }
    stopped
}

#[test]
fn every_catalog_deployment_dispatches_every_case() {
    let _device = crate::device_alone();
    every_catalog_deployment_dispatches();
    every_refusal_is_still_carried();
    every_catalog_deployment_traces();
}

fn every_catalog_deployment_dispatches() {
    let refused = refused();

    let stopped: Vec<String> = stopped()
        .into_iter()
        .map(|(deployment, ops)| {
            let ops: Vec<&str> = ops.iter().map(String::as_str).collect();
            format!(
                "{deployment} names {}, which {SHELL} refuses ({})",
                ops.join(" and "),
                ops.iter()
                    .map(|op| refused[op].why)
                    .collect::<Vec<_>>()
                    .join("; ")
            )
        })
        .collect();

    assert!(
        stopped.is_empty(),
        "{} catalog row(s) name an op {SHELL} refuses; cover the op:\n  {}",
        stopped.len(),
        stopped.join("\n  ")
    );
}

fn every_refusal_is_still_carried() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut gone = Vec::new();
    for refusal in REFUSED {
        let path = root.join(refusal.file);
        let source = std::fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("{} reads: {error}", refusal.file));
        if !source.contains(refusal.needle) {
            gone.push(format!(
                "`{}` is listed as refused, but `{}` no longer carries `{}` — either it is \
                 covered now (drop it from REFUSED) or the site \
                 moved (repoint the entry)",
                refusal.op, refusal.file, refusal.needle
            ));
        }
    }
    assert!(gone.is_empty(), "{}", gone.join("\n  "));
}

fn every_catalog_deployment_traces() {
    let mut empty = Vec::new();
    for row in poem_compiler::catalog::deployments()
        .chain(poem_compiler::catalog::targets(TARGETS))
        .chain(poem_compiler::catalog::rows(ROWS))
    {
        let trace = row.trace(PLATFORM);
        if trace.nodes.is_empty() {
            empty.push(row.name.clone());
        }
        assert_eq!(
            trace.platform, PLATFORM,
            "{} traced for {:?}, not {PLATFORM:?}",
            row.name, trace.platform
        );
    }
    assert!(empty.is_empty(), "rows that trace to nothing: {empty:?}");
}
