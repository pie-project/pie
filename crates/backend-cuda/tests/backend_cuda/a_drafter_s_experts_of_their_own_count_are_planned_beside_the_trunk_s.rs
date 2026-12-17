//! DeepSeek-V4.1-Flash routes its trunk over 384 experts and its DSpark
//! drafter's stages over 128 of their own. Imported with that drafter, one
//! load's residency is planned over banks of two expert counts: each bank
//! by its own experts, so the plan ranks them all and a weight cache that
//! takes every routed bank takes the drafter's beside the trunk's. The V4.1
//! miniature states sixteen of each; here its drafter keeps eight, so trunk
//! and drafter differ as the release's do.

use std::path::{Path, PathBuf};

use crate::common::{contract_of, counts, write_planes};
use poem::star::{Deploy, Program, Source};
use poem::{Dtype, Platform};
use poem_compiler::catalog::Deployment;
use poem_ir::{Def, Linear, Operation, Trace};

/// The V4.1 miniature's program.
const ENTRY: &str = "deepseek4(size=v4p1_flash_mini).poem";
/// The file of its family, whose `SIZES` the test restates.
const FAMILY: &str = "deepseek4.poem";
/// The miniature, a size of the tests' own read after its family's.
const MINIATURE: &str = "../poem-compiler/tests/poem_compiler/sizes/deepseek4.poem";
/// What the test restates of the miniature: its drafter's experts, eight
/// against the trunk's sixteen, and every expert narrowed so the checkpoint
/// stays small.
const RESTATED: [(&str, &str); 3] = [
    ("dspark_experts = 16,", "dspark_experts = 8,"),
    ("moe_inter = 2304,", "moe_inter = 256,"),
    ("shared_inter = 2304,", "shared_inter = 256,"),
];
/// The drafter, a part the miniature's checkpoint ships.
const DRAFTER: &str = "dspark";

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The V4.1 miniature's program as [`RESTATED`] restates it: every other
/// statement as the miniature makes it.
fn program() -> Program {
    let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let read = |path: &Path| std::fs::read_to_string(path).expect("a model's file is read");
    let mut family = read(&models.join(FAMILY));
    family.push('\n');
    family.push_str(&read(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join(MINIATURE),
    ));
    for (from, to) in RESTATED {
        assert!(family.contains(from), "{FAMILY} states `{from}`");
        family = family.replace(from, to);
    }
    let mut files: Vec<_> = poem::star::shared_files(&models)
        .expect("the shared files are read")
        .into_iter()
        .filter(|(name, _)| name != FAMILY)
        .collect();
    files.push((FAMILY.to_string(), family));
    let source = Source::files(files).expect("the files are held");
    // Held in memory, it is read by the family's importer in the checkout.
    poem_compiler::catalog::open_spelled_with(&source, ENTRY, &models.join("../importers"))
        .unwrap_or_else(|why| panic!("{why:#}"))
}

/// The weights read at a routed select's `bank` port, each once.
fn banks(trace: &Trace) -> std::collections::BTreeSet<usize> {
    trace
        .nodes
        .iter()
        .filter_map(|node| match &node.op {
            Operation::Linear(Linear::IndexedMatmul { bank, .. }) => {
                match trace.values.get(bank.0 as usize).map(|decl| &decl.def) {
                    Some(Def::Weight(at)) => Some(*at as usize),
                    _ => None,
                }
            }
            _ => None,
        })
        .collect()
}

#[test]
fn a_drafter_s_experts_of_their_own_count_are_planned_beside_the_trunk_s() {
    let deploy = Deploy {
        parts: vec![DRAFTER.to_string()],
        ..poem_compiler::catalog::one_rank(Dtype::Bf16, Dtype::Bf16)
    };
    let row = Deployment::of_target(program(), deploy).unwrap_or_else(|why| panic!("{}", why.0));
    let trace = row.trace(Platform::Cuda);
    assert_eq!(
        counts(&trace).into_iter().collect::<Vec<_>>(),
        [8, 16],
        "the trunk routes over sixteen experts and its drafter over eight"
    );
    let banks = banks(&trace);
    let experts = |at: &usize| trace.params[*at].shape.first().copied();
    assert!(
        banks.iter().any(|at| experts(at) == Some(8))
            && banks.iter().any(|at| experts(at) == Some(16)),
        "the routed banks hold eight experts and sixteen"
    );
    let dir = std::env::temp_dir().join(format!("pie-draft-experts-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("the scratch directory is made");
    let scratch = Scratch(dir);
    let floats = scratch.0.join("floats.zt");
    write_planes(&floats, &trace);
    let artifact = scratch.0.join("serving.zt");
    checkpoint::testkit::artifact::import(
        &floats,
        &contract_of(&floats, &trace),
        &checkpoint::layout::Records::canonical(),
        &artifact,
    )
    .unwrap_or_else(|why| panic!("{} imports: {why}", row.name));
    drop(std::fs::remove_file(&floats));

    // The plan a load of it ranks, as a serve's prospect ranks it.
    let target =
        checkpoint::plan::StorageTarget::for_backend(checkpoint::types::BackendKind::Cuda, 0, 1);
    let prospect =
        backend_cuda::weights::prospect(&trace, &contract_of(&artifact, &trace), &artifact, target)
            .unwrap_or_else(|why| panic!("{} with its drafter is planned: {why}", row.name));
    // A weight cache that takes a bank leaves it off the weight tier: one
    // that takes the trunk's alone leaves the drafter's there, one that
    // takes every routed bank leaves the drafter's off too.
    let resident = |cached: &[usize]| {
        backend_cuda::experts::Plan::cut(&prospect.ranking.clone().caching(cached))
            .resident_bytes(&trace)
            .expect("the plan's resident bytes")
    };
    let trunk: Vec<usize> = banks
        .iter()
        .copied()
        .filter(|at| experts(at) == Some(16))
        .collect();
    let every: Vec<usize> = banks.iter().copied().collect();
    let bytes = backend_cuda::weights::plane_bytes(&trace).expect("the planes' bytes");
    let drafter: u64 = banks
        .iter()
        .filter(|at| experts(at) == Some(8))
        .map(|at| bytes[*at])
        .sum();
    let (by_trunk, by_every) = (resident(&trunk), resident(&every));
    assert!(
        resident(&[]) > by_trunk && by_trunk - by_every >= drafter,
        "a cache of every routed bank takes the drafter's {drafter} bytes beside the \
         trunk's (resident: none cached {}, the trunk's {by_trunk}, every bank's {by_every})",
        resident(&[]),
    );
}
