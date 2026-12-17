use poem::Platform;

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
    "qwen36_35b_a3b(drafter=dflash2)-dflash2-u4g64-kv-bf16",
    "qwen38_27b(drafter=dspark)-dspark-u4g64-kv-bf16",
];

/// An engine refuses to bake a plan whose request classes leave a merge
/// unwritten (`this plan does not bake: Classes([Uncovered ..])`), so a
/// deployment that fails here ships but never boots.
#[test]
fn every_deployment_resolves_its_request_classes() {
    every_deployment_resolves_its_request_classes_over(
        poem_compiler::catalog::sample()
            .chain(poem_compiler::catalog::targets(TARGETS))
            .chain(poem_compiler::catalog::rows(ROWS)),
    );
}

/// [`every_deployment_resolves_its_request_classes`] over every row and split the catalog builds, not a sample of them.
#[test]
#[ignore = "every row: the nightly sweep"]
fn every_deployment_resolves_its_request_classes_every_row() {
    every_deployment_resolves_its_request_classes_over(
        poem_compiler::catalog::every()
            .chain(poem_compiler::catalog::targets(TARGETS))
            .chain(poem_compiler::catalog::rows(ROWS)),
    );
}

fn every_deployment_resolves_its_request_classes_over(
    rows: impl Iterator<Item = &'static poem_compiler::catalog::Deployment>,
) {
    let rows: Vec<_> = rows.collect();
    let mut faults = Vec::new();
    for platform in [Platform::Cuda, Platform::Metal] {
        faults.extend(
            crate::common::sweep_each(&rows, platform, |deployment, trace| {
                poem_ir::check::classes::resolve_classes(&trace)
                    .err()
                    .map(|found| {
                        format!(
                            "`{}` on {platform:?}: {} fault(s), first: {}",
                            deployment.name,
                            found.len(),
                            found[0].say(&trace)
                        )
                    })
            })
            .into_iter()
            .flatten(),
        );
    }
    assert!(faults.is_empty(), "\n{}\n", faults.join("\n"));
}
