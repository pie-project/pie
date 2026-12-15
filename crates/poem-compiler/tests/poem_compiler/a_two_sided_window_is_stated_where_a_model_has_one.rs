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

/// ModernBERT's local layers read their release's `local_attention // 2` keys
/// on either side of their own and its global ones every key. No other model
/// bounds the keys ahead of a row, and its trace is written without the field.
#[test]
fn only_modernbert_bounds_the_keys_ahead_of_a_row() {
    let bert = (poem_compiler::catalog::every())
        .filter(|deployment| deployment.name.starts_with("modernbert"))
        .take(1);
    only_modernbert_bounds_them_over(poem_compiler::catalog::sample().chain(bert));
}

/// [`only_modernbert_bounds_the_keys_ahead_of_a_row`] over every row and split the catalog builds, not a sample of them.
#[test]
#[ignore = "every row: the nightly sweep"]
fn only_modernbert_bounds_the_keys_ahead_of_a_row_every_row() {
    only_modernbert_bounds_them_over(poem_compiler::catalog::every());
}

fn only_modernbert_bounds_them_over(
    rows: impl Iterator<Item = &'static poem_compiler::catalog::Deployment>,
) {
    let rows: Vec<_> = rows.collect();
    let mut bounded = 0;
    for platform in [Platform::Cuda, Platform::Metal] {
        for (name, ahead, written) in
            crate::common::sweep_each(&rows, platform, |deployment, trace| {
                let json = serde_json::to_string(&trace).expect("a trace writes");
                (
                    deployment.name.clone(),
                    stated(&trace),
                    json.contains("\"ahead\":"),
                )
            })
        {
            let local = (Some(65), Some(64), false);
            if name.starts_with("modernbert") {
                bounded += 1;
                assert!(written && ahead.contains(&local), "{name}: {ahead:?}");
                assert!(
                    (ahead.iter()).all(|&row| row == local || row == (None, None, false)),
                    "{name}: {ahead:?}"
                );
            } else {
                assert!(!written, "{name} on {platform:?} states `ahead`");
            }
        }
    }
    assert!(bounded > 0, "the catalog ships a ModernBERT");
}

/// A causal row reads no key ahead of its own, so a bound on them is refused.
#[test]
fn a_causal_row_that_bounds_the_keys_ahead_is_refused() {
    let deployment = (poem_compiler::catalog::every())
        .find(|deployment| deployment.name.starts_with("modernbert"))
        .expect("the catalog ships a ModernBERT");
    let mut trace = deployment.trace(Platform::Cuda);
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
