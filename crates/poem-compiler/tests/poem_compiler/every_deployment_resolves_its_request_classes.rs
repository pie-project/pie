use poem::Platform;

/// The formats each program is swept at.
const TARGETS: &[(poem_ir::Dtype, poem_ir::Dtype)] = &[
    (poem_ir::Dtype::Bf16, poem_ir::Dtype::Bf16),
    (poem_ir::Dtype::U4g64, poem_ir::Dtype::Bf16),
];

/// An engine refuses to bake a plan whose request classes leave a merge
/// unwritten (`this plan does not bake: Classes([Uncovered ..])`), so a
/// deployment that fails here ships but never boots.
#[test]
fn every_deployment_resolves_its_request_classes() {
    every_deployment_resolves_its_request_classes_over(
        poem_compiler::catalog::sample().chain(poem_compiler::catalog::targets(TARGETS)),
    );
}

/// [`every_deployment_resolves_its_request_classes`] over every row and split the catalog builds, not a sample of them.
#[test]
#[ignore = "every row: the nightly sweep"]
fn every_deployment_resolves_its_request_classes_every_row() {
    every_deployment_resolves_its_request_classes_over(
        poem_compiler::catalog::every().chain(poem_compiler::catalog::targets(TARGETS)),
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
