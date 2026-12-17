use std::collections::{BTreeMap, BTreeSet};

use poem_ir::Operands;
use poem_ir::Platform;

/// The formats each program is swept at.
const TARGETS: &[(poem_ir::Dtype, poem_ir::Dtype)] = &[
    (poem_ir::Dtype::Bf16, poem_ir::Dtype::Bf16),
    (poem_ir::Dtype::U4g64, poem_ir::Dtype::Bf16),
];

/// A split, a part and each kind of drafter, each on a small program that
/// has it.
const ROWS: &[&str] = &[
    "qwen35(size=d9b)-u4g64-kv-bf16-tp2",
    "qwen35(size=d9b)-vision-u4g64-kv-bf16",
    "qwen35(drafter=mtp,size=d9b)-mtp-u4g64-kv-bf16",
    "qwen35(drafter=dflash,size=d9b)-dflash-u4g64-kv-bf16",
    "qwen35(drafter=eagle,size=d0p8b)-eagle-u4g64-kv-bf16",
    "qwen36(drafter=dflash2,size=35b_a3b)-dflash2-u4g64-kv-bf16",
    "qwen38(drafter=dspark,size=27b)-dspark-u4g64-kv-bf16",
];

const PLATFORM: Platform = Platform::Cuda;

const SHELL: &str = "backend-cuda";

struct Refusal {
    op: &'static str,
    why: &'static str,
    file: &'static str,
    needle: &'static str,
}

const REFUSED: &[Refusal] = &[];

/// ROCm serves the split M-RoPE (`rope_mrope::split`).
fn refuses_split_mrope(op: &poem_ir::ops::Operation) -> bool {
    !cfg!(feature = "rocm")
        && matches!(
            op,
            poem_ir::ops::Operation::Elemwise(poem_ir::ops::Elemwise::Rope {
                k: Some(_),
                turn: poem_ir::Turn::Mrope {
                    form: poem_ir::ops::MropeForm::Split,
                    ..
                },
                ..
            })
        )
}

#[cfg(feature = "rocm")]
const CANNOT_SERVE: &[(&str, &[&str])] = &[];
#[cfg(not(feature = "rocm"))]
const CANNOT_SERVE: &[(&str, &[&str])] = &[
    ("gemma4(size=26b_a4b)-vision-u4g64-kv-bf16", &[SPLIT_MROPE]),
    ("gemma4(size=31b)-vision-u4g64-kv-bf16", &[SPLIT_MROPE]),
    ("gemma4(size=e2b)-vision-bf16-kv-bf16", &[SPLIT_MROPE]),
    ("gemma4(size=e2b)-vision-u4g64-kv-bf16", &[SPLIT_MROPE]),
    ("gemma4(size=e4b)-vision-bf16-kv-bf16", &[SPLIT_MROPE]),
    ("gemma4(size=e4b)-vision-u4g64-kv-bf16", &[SPLIT_MROPE]),
];

/// Each row, traced once: its name, the ops it names (the
/// split M-RoPE under its own name) and whether it traced to nothing on
/// [`PLATFORM`]. A row that does not trace panics by name.
struct Traced {
    name: String,
    ops: BTreeSet<String>,
    empty: bool,
    platform: Platform,
}

fn traced(rows: impl Iterator<Item = &'static poem_compiler::catalog::Deployment>) -> Vec<Traced> {
    let rows: Vec<_> = rows.collect();
    let traced =
        poem_compiler::catalog::sweep_over(rows.iter().copied(), PLATFORM, |row, trace| Traced {
            name: row.name.clone(),
            ops: trace
                .nodes
                .iter()
                .map(|node| {
                    if refuses_split_mrope(&node.op) {
                        SPLIT_MROPE.to_string()
                    } else {
                        node.op.name().to_string()
                    }
                })
                .collect(),
            empty: trace.nodes.is_empty(),
            platform: trace.platform,
        });
    if traced.len() < rows.len() {
        for row in &rows {
            if !traced.iter().any(|t| t.name == row.name) {
                drop(row.trace(PLATFORM));
            }
        }
    }
    traced
}

const SPLIT_MROPE: &str = "elemwise.rope(turn=Mrope, form=Split)";

fn refused() -> BTreeMap<&'static str, &'static Refusal> {
    let mut refused: BTreeMap<&'static str, &'static Refusal> =
        REFUSED.iter().map(|r| (r.op, r)).collect();
    refused.insert(SPLIT_MROPE, &SPLIT_MROPE_REFUSAL);
    refused
}

static SPLIT_MROPE_REFUSAL: Refusal = Refusal {
    op: SPLIT_MROPE,
    why: "gemma's per-block rotate_half has no CUDA kernel; metal, vulkan and wgpu cover it",
    file: "src/dispatch/attn.rs",
    needle: "",
};

fn stopped(traced: &[Traced]) -> BTreeMap<String, BTreeSet<String>> {
    let refused = refused();
    let mut stopped = BTreeMap::new();
    for row in traced {
        let blocked: BTreeSet<String> = row
            .ops
            .iter()
            .filter(|op| refused.contains_key(op.as_str()))
            .cloned()
            .collect();
        if !blocked.is_empty() {
            stopped.insert(row.name.clone(), blocked);
        }
    }
    stopped
}

/// Over the catalog's sample, and the rows [`CANNOT_SERVE`] exempts, which
/// the exemptions are checked against.
#[test]
fn every_catalog_deployment_dispatches_every_case() {
    let mut names = BTreeSet::new();
    let exempted = CANNOT_SERVE
        .iter()
        .filter_map(|(name, _)| poem_compiler::catalog::deployment(name));
    every_catalog_deployment_dispatches_over(
        poem_compiler::catalog::sample()
            .chain(poem_compiler::catalog::targets(TARGETS))
            .chain(poem_compiler::catalog::rows(ROWS))
            .chain(exempted)
            .filter(|row| names.insert(row.name.clone())),
    );
}

/// [`every_catalog_deployment_dispatches_every_case`] over every row and split
/// the catalog builds, not a sample of them.
#[test]
#[ignore = "every row: the nightly sweep"]
fn every_catalog_deployment_dispatches_every_row() {
    every_catalog_deployment_dispatches_over(
        poem_compiler::catalog::every()
            .chain(poem_compiler::catalog::targets(TARGETS))
            .chain(poem_compiler::catalog::rows(ROWS)),
    );
}

fn every_catalog_deployment_dispatches_over(
    rows: impl Iterator<Item = &'static poem_compiler::catalog::Deployment>,
) {
    let traced = traced(rows);
    let stopped = stopped(&traced);
    every_catalog_deployment_dispatches(&stopped);
    no_exemption_outlives_its_reason(&stopped);
    every_refusal_is_still_carried();
    every_catalog_deployment_traces(&traced);
}

fn every_catalog_deployment_dispatches(stopped: &BTreeMap<String, BTreeSet<String>>) {
    let refused = refused();
    let exempt: BTreeMap<&str, &[&str]> = CANNOT_SERVE.iter().copied().collect();

    let unlisted: Vec<String> = stopped
        .iter()
        .filter(|(deployment, _)| !exempt.contains_key(one_rank(deployment)))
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
        unlisted.is_empty(),
        "{} catalog row(s) name a refused op and are not in CANNOT_SERVE. Either cover the op, \
         or list the row WITH the op that stops it:\n  {}",
        unlisted.len(),
        unlisted.join("\n  ")
    );
}

/// The one-rank deployment `deployment` splits: a split is stopped by what stops the
/// deployment it splits, so it is exempted under that one's name.
fn one_rank(deployment: &str) -> &str {
    deployment
        .rsplit_once("-tp")
        .filter(|(_, ranks)| ranks.parse::<u32>().is_ok())
        .map_or(deployment, |(whole, _)| whole)
}

fn no_exemption_outlives_its_reason(stopped: &BTreeMap<String, BTreeSet<String>>) {
    let mut stale = Vec::new();

    for (deployment, stoppers) in CANNOT_SERVE {
        if poem_compiler::catalog::deployment(deployment).is_none() {
            stale.push(format!("{deployment} is exempted but is not a catalog row"));
            continue;
        }
        let listed: BTreeSet<String> = stoppers.iter().map(|op| (*op).to_string()).collect();
        match stopped.get(*deployment) {
            Some(blocked) if *blocked == listed => {}
            Some(blocked) => stale.push(format!(
                "{deployment} is exempted over {listed:?}, but what stops it is {blocked:?}"
            )),
            None => stale.push(format!(
                "{deployment} is exempted over {listed:?}, but nothing refused stops it any more — \
                 drop the exemption"
            )),
        }
    }

    assert!(
        stale.is_empty(),
        "{} stale exemption(s):\n  {}",
        stale.len(),
        stale.join("\n  ")
    );
}

fn every_refusal_is_still_carried() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut gone = Vec::new();
    for refusal in REFUSED.iter().chain(std::iter::once(&SPLIT_MROPE_REFUSAL)) {
        if refusal.needle.is_empty() {
            let elemwise = root.join("src/dispatch/elemwise.rs");
            let source = std::fs::read_to_string(&elemwise).expect("elemwise.rs reads");
            assert!(
                source.contains("MropeForm::Split"),
                "the split M-RoPE refusal has gone from dispatch/elemwise.rs"
            );
            continue;
        }
        let path = root.join(refusal.file);
        let source = std::fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("{} reads: {error}", refusal.file));
        if !source.contains(refusal.needle) {
            gone.push(format!(
                "`{}` is listed as refused, but `{}` no longer carries `{}` — either it is \
                 covered now (drop it from REFUSED, and drop the rows it exempted) or the site \
                 moved (repoint the entry)",
                refusal.op, refusal.file, refusal.needle
            ));
        }
    }
    assert!(gone.is_empty(), "{}", gone.join("\n  "));
}

fn every_catalog_deployment_traces(traced: &[Traced]) {
    let mut empty = Vec::new();
    for row in traced {
        if row.empty {
            empty.push(row.name.clone());
        }
        assert_eq!(
            row.platform, PLATFORM,
            "{} traced for {:?}, not {PLATFORM:?}",
            row.name, row.platform
        );
    }
    assert!(empty.is_empty(), "rows that trace to nothing: {empty:?}");
}
