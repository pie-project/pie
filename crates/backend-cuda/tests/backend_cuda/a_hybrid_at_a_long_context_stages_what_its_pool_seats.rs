//! A hybrid's beam work names its sets' rs buffer pages, an rs page a
//! token's rows: bounded by lanes and contexts alone, a fire's staged
//! tables are every lane's context in pages, gigabytes a staging slot at
//! Qwen 3.5's 262144 tokens, a slot a fire in flight, each pinned and
//! faulted in at load (Qwen3.5-0.8B under a 16 GB budget grew the host
//! past 28 GB before it was ready). A fire names no more pages than the
//! pool seats: the Qwen 3.5 miniature loads at that context with its
//! staging and its slab a pool's pages, and serves.

use std::path::Path;

use crate::common::contract_of;
use backend_cuda::Lane;
use poem::star::{Program, Source};
use poem::{Dtype, Platform, Request};
use poem_compiler::Budget;
use poem_compiler::catalog::Deployment;
use poem_ir::Trace;

const ENTRY: &str = "qwen35(layers=4,size=d0p8b).poem";
/// Qwen 3.5's own context.
const CONTEXT: u32 = 262_144;
const LANES: u32 = 128;
const CEILING: u32 = 256;
/// What the load may take of the card past what this process held before
/// it, as a serve's budget states it.
const ALLOWANCE: u64 = 4 << 30;
/// The staging slots' pinned bytes the load may hold, every slot's: 230
/// MiB of them a pool's pages, 1090 MiB the lanes' contexts in rs pages.
const STAGING_MAX: u64 = 384 << 20;
/// The inputs' slab on the device: 121 MiB of it a pool's pages, 292 MiB
/// the lanes' contexts.
const SLAB_MAX: u64 = 192 << 20;

fn program() -> Program {
    let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    // The family's file is among them: the entry is it called with a size.
    let files = poem::star::shared_files(&models).expect("the shared files are read");
    let source = Source::files(files).expect("the files are held");
    // Held in memory, it is read by the family's importer in the checkout.
    poem_compiler::catalog::open_spelled_with(&source, ENTRY, &models.join("../importers"))
        .unwrap_or_else(|why| panic!("{why:#}"))
}

/// The miniature, imported, loaded at [`CONTEXT`] tokens for `lanes`
/// lanes and fires of `ceiling` rows; `None` with no CUDA device.
fn load(
    lanes: u32,
    ceiling: u32,
) -> Option<(backend_cuda::Shell, Trace, String, tempfile::TempDir)> {
    if !crate::common::require_device() {
        return None;
    }
    let deploy = poem_compiler::catalog::one_rank(Dtype::Bf16, Dtype::Bf16);
    let row = Deployment::of_target(program(), deploy).unwrap_or_else(|why| panic!("{}", why.0));
    let trace = row.trace(Platform::Cuda);
    let (scratch, artifact, _) = crate::common::imported(&trace, crate::common::write_planes);

    let contract = contract_of(&artifact, &trace);
    let _turn = crate::common::budgeted_load();
    let allowance = crate::common::past_held(0, ALLOWANCE);
    let target =
        checkpoint::plan::StorageTarget::for_backend(checkpoint::types::BackendKind::Cuda, 0, 1);
    let prospect = backend_cuda::weights::prospect(&trace, &contract, &artifact, target)
        .unwrap_or_else(|why| panic!("{why}"));
    let shell = backend_cuda::Shell::load(backend_cuda::Boot {
        patches: backend_cuda::tune::patches(&trace, 1),
        kv_budget: None,
        allowance,
        residency: backend_cuda::experts::Plan::cut(&prospect.ranking),
        ..crate::common::boot(
            trace.clone(),
            &contract,
            &artifact,
            Budget::new(lanes, ceiling),
            CONTEXT,
            lanes,
        )
    })
    .unwrap_or_else(|why| panic!("{} loads: {why}", row.name));
    Some((shell, trace, row.name.clone(), scratch))
}

#[test]
fn a_hybrid_at_a_long_context_stages_what_its_pool_seats() {
    let Some((mut shell, trace, name, _scratch)) = load(LANES, CEILING) else {
        return;
    };
    let staging = shell.staging_bytes();
    let (_, _, _, slab) = shell.footprint();
    eprintln!(
        "{} at {CONTEXT} tokens, {LANES} lanes: staging {} MiB pinned, slab {} MiB",
        name,
        staging >> 20,
        slab >> 20
    );
    assert!(
        staging <= STAGING_MAX,
        "the staging slots pin {staging} bytes at a {CONTEXT}-token context, more than \
         {STAGING_MAX}: a fire's tables are sized by its lanes' contexts, not its pool"
    );
    assert!(
        slab <= SLAB_MAX,
        "the inputs' slab is {slab} bytes at a {CONTEXT}-token context, more than {SLAB_MAX}"
    );

    // And it serves: a prompt, then a decode on the same lane.
    shell.open(0).unwrap_or_else(|why| panic!("{why}"));
    for (width, from) in [(7u32, 0u32), (1, 7)] {
        let tokens: Vec<u32> = (from..from + width).map(|at| (at * 7 + 3) % 1000).collect();
        let lane = Lane {
            slot: 0,
            word: trace.facts.word(&Request::new(width, false)),
            tokens: &tokens,
        };
        let out = shell
            .fire(&[lane])
            .unwrap_or_else(|why| panic!("a fire of {width}: {why}"));
        assert!(
            out.iter().flatten().all(|v| v.is_finite()),
            "a fire of {width}: a non-finite logit"
        );
    }
}

/// A fire of 8192 rows at 262144 tokens: a dense plane at every row by the
/// context is 256 MiB a staging slot. The masks its lanes state hold to the
/// allowance, 2048 rows at the context, which the load states; a mask the
/// device resolves takes a lane's row beside them.
#[test]
fn a_wide_fire_at_a_long_context_stages_its_masks_by_the_allowance() {
    const WIDE: u32 = 8192;
    const FEW: u32 = 8;
    let Some((shell, _trace, name, _scratch)) = load(FEW, WIDE) else {
        return;
    };
    let staging = shell.staging_bytes();
    let rows = shell.mask_bits() / u64::from(CONTEXT);
    eprintln!(
        "{name} at {CONTEXT} tokens, {WIDE} rows: staging {} MiB pinned, masks of {rows} rows",
        staging >> 20
    );
    assert!(
        staging <= WIDE_STAGING_MAX,
        "the staging slots pin {staging} bytes for {WIDE}-row fires at a {CONTEXT}-token \
         context, more than {WIDE_STAGING_MAX}: a fire's masks are laid at every row by the \
         context"
    );
    assert_eq!(
        shell.mask_bits(),
        (backend_cuda::inputs::MASK_ALLOWANCE * 8 / u64::from(CONTEXT)) * u64::from(CONTEXT),
        "the stated masks hold to the allowance's rows at the context"
    );
}

/// What [`a_wide_fire_at_a_long_context_stages_its_masks_by_the_allowance`]'s
/// load may pin: its masks a slot are 64 MiB and a lane's row each, where
/// every row by the context was 256 MiB, five slots of them.
const WIDE_STAGING_MAX: u64 = 512 << 20;
