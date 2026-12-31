//! A lane whose mask over its group makes a step's staged image pass the slab
//! the load sized, which counts no such mask, is refused alone; the lanes
//! beside it fire. It is the request's own fault where its mask alone passes
//! it. Over a dry device: a fire is staged and lowered, not run.

use std::path::Path;

use backend_xla::{Boot, DeviceBoot, Lane, Seated, Shell};
use engine::fire::{Mask, Masking};
use poem::ops::{attn, elemwise, gather};
use poem::{Dtype, ForwardHybrid, Input, Platform, Request, StateRows, Weight, fact, trace_hybrid};
use poem_compiler::Budget;

const ROWS: u32 = 4096;
const WIDE: u32 = 64;
const CONTEXT: u32 = 64;
const PAGE: u32 = 16;
const SLOTS: u32 = 4;

/// Rows of a table that attend one another as their lane's mask lets them,
/// beside a reading that keeps a cache (a pool lays one).
struct Encoder;

impl ForwardHybrid for Encoder {
    fn states(&self) -> StateRows {
        let mut spec = StateRows::new();
        spec.kv("kv", Dtype::Bf16, [u64::from(WIDE); 2], WIDE);
        spec
    }

    fn forward(&self, inputs: Input) {
        (inputs.recorder()).declare_switch("reading", &["encode", "decode"]);
        let table = Weight::sym("table", [16, u64::from(WIDE)], Dtype::Bf16);
        let encode = inputs.on(fact::switch_is("reading", "encode"));
        let x = gather::embed(&encode.tokens(), &table, 16);
        let (segments, perm) = (encode.group_indptr(), encode.row_permutation());
        let packed = gather::pack_rows(&x, &perm);
        let mask = poem_ir::RaggedMask::Stated;
        let y = attn::ragged(
            &packed, &packed, &packed, &segments, &segments, WIDE, 0.125, mask,
        )
        .expect("the heads group");
        let y = gather::unpack_rows(&y, &perm);
        poem::output("encoded", &elemwise::add(&x, &y), None);

        let decode = inputs.on(fact::switch_is("reading", "decode"));
        let x = gather::embed(&decode.tokens(), &table, 16);
        let pages = decode.kv("kv");
        let (page, offset) = (decode.write_page("kv"), decode.write_offset("kv"));
        attn::kv_append(&x, Some(&x), pages, &page, &offset);
        let y = attn::attend(
            &x, &decode, "kv", 1, 1, WIDE, 0.125, None, None, None, false, None, None, false, false,
        );
        poem::output("logits", &elemwise::add(&x, &y), None);
    }
}

fn load() -> Shell {
    let trace = trace_hybrid("encoder", &Encoder, Platform::Xla);
    let pages = u64::from(SLOTS * CONTEXT / PAGE);
    let paging = backend_xla::store::kv::Paging::of(PAGE, CONTEXT, SLOTS, pages)
        .expect("the paging lays out");
    let kv_budget = backend_xla::store::pool_demand(&trace, paging).expect("the pools size");
    let contract = checkpoint::contract::ModelContract {
        alignment: 1,
        tensors: Vec::new(),
        groups: Vec::new(),
        factors: Default::default(),
    };
    let boot = Boot {
        trace,
        contract: &contract,
        checkpoint: Path::new("/dev/null"),
        budget: Budget::new(SLOTS, ROWS),
        patches: None,
        page_size: PAGE,
        context: CONTEXT,
        slots: SLOTS,
        kv_budget: Some(kv_budget),
        allowance: engine::Allowance::WHOLE,
        device: &DeviceBoot::default(),
        steps: Some(&engine::StepRules::runtime()),
    };
    Shell::load_dry(boot, None, false).unwrap_or_else(|why| panic!("it loads: {why}"))
}

/// The lane a step of masked lanes of `rows` is refused for, each a group, and
/// whether for its own request's sake.
fn refused(shell: &mut Shell, rows: &[u32]) -> Option<(u32, bool)> {
    let tokens = vec![0; ROWS as usize];
    let asked = Request::new(2, false).switched("reading", "encode");
    let word = shell.trace().facts.word(&asked);
    let masks: Vec<Masking> = (rows.iter())
        .map(|&rows| {
            let row = |_| Mask::new(vec![0, rows], u64::from(rows));
            Masking::Rows((0..rows).map(row).collect())
        })
        .collect();
    let seated: Vec<Seated<'_>> = (0u32..)
        .zip(rows.iter().zip(&masks))
        .map(|(slot, (&rows, mask))| Seated {
            kv_less: true,
            mask: Some(mask),
            group: Some(slot),
            ..Seated::of(Lane {
                slot,
                word,
                tokens: &tokens[..rows as usize],
            })
        })
        .collect();
    let why = shell.fire_full(&seated).err()?;
    let lane = why.lane();
    let lane = lane.unwrap_or_else(|| panic!("the step is refused whole: {why}"));
    // (else a shortage, by the words a driver tells one by)
    let own = why.requests_own();
    assert_ne!(own, why.to_string().contains(" exhausted: "), "{why}");
    Some((lane, own))
}

#[test]
fn a_lane_whose_group_mask_passes_the_slab_is_refused_alone() {
    let mut shell = load();
    assert_eq!(refused(&mut shell, &[16, 3000]), Some((1, true)));
    assert_eq!(refused(&mut shell, &[3000, 16]), Some((0, true)));
    // (each fits by itself: past the slab for what stands beside it)
    assert_eq!(refused(&mut shell, &[700, 800, 700]), Some((1, false)));
    assert_eq!(refused(&mut shell, &[16, 32]), None);
}
