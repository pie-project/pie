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

fn mtp_row(id: &str) -> &'static poem_compiler::catalog::Deployment {
    poem_compiler::catalog::deployments()
        .find(|row| {
            row.model.id == id
                && row.deploy.drafter.as_deref() == Some("mtp")
                && row.deploy.parts.is_empty()
        })
        .unwrap_or_else(|| panic!("this build ships no `{id}` mtp row"))
}

#[test]
fn a_draft_head_states_its_chain_every_case() {
    one_unchained_layer_drafts_one();
    a_chained_head_drafts_its_chain();
    every_head_output_states_a_depth(
        poem_compiler::catalog::deployment_sample()
            .chain(poem_compiler::catalog::targets(TARGETS))
            .chain(poem_compiler::catalog::rows(ROWS)),
    );
}

/// [`a_draft_head_states_its_chain_every_case`]'s depths over every deployment, not a sample of them.
#[test]
#[ignore = "every row: the nightly sweep"]
fn every_head_output_states_a_depth_every_row() {
    every_head_output_states_a_depth(
        poem_compiler::catalog::deployments()
            .chain(poem_compiler::catalog::targets(TARGETS))
            .chain(poem_compiler::catalog::rows(ROWS)),
    );
}

/// Qwen3.5's head is one MTP layer, not chained: its `mtp.drafts` holds four
/// copies of the one proposal (`models/lib/drafters.poem`), and the depth a guest
/// reads is 1.
fn one_unchained_layer_drafts_one() {
    for platform in [Platform::Cuda, Platform::Metal] {
        let trace =
            poem_compiler::catalog::deployment("qwen35(drafter=mtp,size=d0p8b)-mtp-bf16-kv-bf16")
                .expect("the target is spelled")
                .trace(platform);
        assert_eq!(trace.facts.draft_depth, Some(1), "{platform:?}");
    }
}

/// Qwen 3.8's head feeds each draft back in: its chain is its depth.
fn a_chained_head_drafts_its_chain() {
    let trace = mtp_row("qwen38-flash-next").trace(Platform::Cuda);
    assert_eq!(trace.facts.draft_depth, Some(2));
}

/// A text that reads `mtp.drafts` out from a head states the head's depth;
/// a block drafter's block is its own fact, and nothing states a depth for
/// an output it does not have.
fn every_head_output_states_a_depth(
    rows: impl Iterator<Item = &'static poem_compiler::catalog::Deployment>,
) {
    let mut heads = 0;
    for row in rows {
        let Ok(trace) = row.try_trace(Platform::Cuda) else {
            continue;
        };
        let drafts = trace.outputs.iter().find(|o| o.name == "mtp.drafts");
        match (drafts, trace.drafter, trace.facts.draft_depth) {
            (Some(_), None, Some(depth)) => {
                assert!(depth >= 1, "{}", row.name);
                heads += 1;
            }
            (Some(_), None, None) => panic!("`{}` reads drafts out and states no depth", row.name),
            (None, _, Some(depth)) => {
                panic!("`{}` states depth {depth} and drafts nothing", row.name)
            }
            _ => {}
        }
    }
    assert!(heads > 0, "the catalog ships draft heads");
}
