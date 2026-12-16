use poem_ir::{Attn, Fault, Operation, Platform, Trace};

fn stated(trace: &Trace) -> Vec<(Option<u32>, Option<u32>, bool)> {
    (trace.nodes.iter())
        .filter_map(|node| match &node.op {
            Operation::Attn(Attn::Paged {
                window,
                ahead,
                causal,
                ..
            }) => Some((*window, *ahead, *causal)),
            _ => None,
        })
        .collect()
}

fn modernbert(entry: &str) -> Trace {
    let bf16 = poem::Precision::of(poem::Dtype::Bf16);
    crate::equivalence::imported(entry, bf16, &[], None)
        .unwrap_or_else(|why| panic!("{entry}: {}", why.0))
        .trace(Platform::Cuda)
}

/// ModernBERT's local layers read their release's `local_attention // 2` keys
/// on either side of their own and its global ones every key.
#[test]
fn modernbert_reads_as_far_ahead_as_behind() {
    let (local, global) = ((Some(65), Some(64), false), (None, None, false));
    for entry in [
        "modernbert_base.poem",
        "modernbert_large.poem",
        "modernbert_mini.poem",
    ] {
        let rows = stated(&modernbert(entry));
        assert!(
            rows.contains(&local) && rows.iter().all(|&row| row == local || row == global),
            "{entry}: {rows:?}"
        );
    }
}

/// No older package's model bounds the keys ahead of a row, and its trace is
/// written without the field.
#[test]
fn no_older_deployment_bounds_the_keys_ahead_of_a_row() {
    none_bounds_them_over(poem_compiler::catalog::sample());
}

/// [`no_older_deployment_bounds_the_keys_ahead_of_a_row`] over every row and split the catalog builds, not a sample of them.
#[test]
#[ignore = "every row: the nightly sweep"]
fn no_older_deployment_bounds_the_keys_ahead_of_a_row_every_row() {
    none_bounds_them_over(poem_compiler::catalog::every());
}

fn none_bounds_them_over(rows: impl Iterator<Item = &'static poem_compiler::catalog::Deployment>) {
    let rows: Vec<_> = rows.collect();
    for platform in [Platform::Cuda, Platform::Metal] {
        for (name, written) in crate::common::sweep_each(&rows, platform, |deployment, trace| {
            let json = serde_json::to_string(&trace).expect("a trace writes");
            (deployment.name.clone(), json.contains("\"ahead\":"))
        }) {
            assert!(!written, "{name} on {platform:?} states `ahead`");
        }
    }
}

/// A causal row reads no key ahead of its own, so a bound on them is refused.
#[test]
fn a_causal_row_that_bounds_the_keys_ahead_is_refused() {
    let mut trace = modernbert("modernbert_mini.poem");
    for node in &mut trace.nodes {
        if let Operation::Attn(Attn::Paged { causal, .. }) = &mut node.op {
            *causal = true;
        }
    }
    let faults = poem_ir::check(&trace).expect_err("the trace is refused");
    assert!(
        (faults.iter()).any(|fault| matches!(fault, Fault::CausalAhead { ahead: 64, .. })),
        "{faults:?}"
    );
}
