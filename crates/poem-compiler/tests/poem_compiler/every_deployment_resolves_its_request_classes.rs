use poem::Platform;

/// An engine refuses to bake a plan whose request classes leave a merge
/// unwritten (`this plan does not bake: Classes([Uncovered ..])`), so a
/// deployment that fails here ships but never boots.
#[test]
fn every_deployment_resolves_its_request_classes() {
    every_deployment_resolves_its_request_classes_over(
        poem_compiler::catalog::deployments().chain(poem_compiler::catalog::split_sample()),
    );
}

/// [`every_deployment_resolves_its_request_classes`] over every split the catalog builds, not a sample of them.
#[test]
#[ignore = "every split: the nightly sweep"]
fn every_deployment_resolves_its_request_classes_every_split() {
    every_deployment_resolves_its_request_classes_over(poem_compiler::catalog::splits());
}

fn every_deployment_resolves_its_request_classes_over(
    rows: impl Iterator<Item = &'static poem_compiler::catalog::Deployment>,
) {
    let mut faults = Vec::new();
    for deployment in rows {
        for platform in [Platform::Cuda, Platform::Metal] {
            let trace = deployment.trace(platform);
            if let Err(found) = poem_ir::check::classes::resolve_classes(&trace) {
                faults.push(format!(
                    "`{}` on {platform:?}: {} fault(s), first: {}",
                    deployment.name,
                    found.len(),
                    found[0].say(&trace)
                ));
            }
        }
    }
    assert!(faults.is_empty(), "\n{}\n", faults.join("\n"));
}
