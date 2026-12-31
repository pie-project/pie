//! A program that packs its groups and reads no mask over them refuses the
//! lane that states one, by name; the lanes beside it fire. Over a dry
//! device: a fire is staged and lowered, not run.

use std::path::Path;

use backend_xla::{Boot, DeviceBoot, Lane, Seated, Shell};
use engine::fire::{Mask, Masking};
use poem::ops::{attn, elemwise, gather};
use poem::{Dtype, ForwardHybrid, Input, Platform, Request, StateRows, Weight, fact, trace_hybrid};
use poem_compiler::Budget;

const ROWS: u32 = 64;
const WIDE: u32 = 64;
const PAGE: u32 = 16;
const SLOTS: u32 = 4;

/// Rows that attend their whole group, beside a reading that keeps a cache
/// (a pool lays one).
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
        let (bounds, perm) = (encode.group_indptr(), encode.row_permutation());
        let packed = gather::pack_rows(&x, &perm);
        let whole = poem_ir::RaggedMask::GroupBlockDiagonal;
        let y = attn::ragged(
            &packed, &packed, &packed, &bounds, &bounds, WIDE, 0.125, whole,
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
    let pages = u64::from(SLOTS * ROWS / PAGE);
    let paging =
        backend_xla::store::kv::Paging::of(PAGE, ROWS, SLOTS, pages).expect("the paging lays out");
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
        context: ROWS,
        slots: SLOTS,
        kv_budget: Some(kv_budget),
        allowance: engine::Allowance::WHOLE,
        device: &DeviceBoot::default(),
        steps: Some(&engine::StepRules::runtime()),
    };
    Shell::load_dry(boot, None, false).unwrap_or_else(|why| panic!("it loads: {why}"))
}

/// The lane a step is refused for, `masked` saying which of its lanes state
/// a mask.
fn refused(shell: &mut Shell, masked: &[bool]) -> Option<u32> {
    let asked = Request::new(2, false).switched("reading", "encode");
    let word = shell.trace().facts.word(&asked);
    let mask = Masking::Extent(Mask::new(vec![1, 7], 8));
    let seated: Vec<Seated<'_>> = (0u32..)
        .zip(masked)
        .map(|(slot, &masked)| Seated {
            kv_less: true,
            mask: masked.then_some(&mask),
            group: Some(slot),
            ..Seated::of(Lane {
                slot,
                word,
                tokens: &[0; 8],
            })
        })
        .collect();
    let why = shell.fire_full(&seated).err()?;
    let lane = why.lane();
    Some(lane.unwrap_or_else(|| panic!("the step is refused whole: {why}")))
}

#[test]
fn a_stated_mask_no_attention_reads_refuses_its_lane() {
    let mut shell = load();
    assert_eq!(refused(&mut shell, &[false, true]), Some(1));
    assert_eq!(refused(&mut shell, &[false, false]), None);
}
