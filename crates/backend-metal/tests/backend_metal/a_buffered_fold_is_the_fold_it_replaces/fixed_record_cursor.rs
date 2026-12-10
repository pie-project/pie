use backend_metal::Lane;
use backend_metal::serve::Seated;
use backend_metal::store::layout::FIXED;
use engine::chunk::SlotCopy;
use engine::fire::{FoldLen, Lineage, RsReset, RsSnapshot, RsVerb};
use engine::transfer::{DeviceReach, MemoryDomain};
use poem::{Dtype, ForwardHybrid, Input, Platform, Request, StateRows, Weight, ops};
use poem_compiler::Budget;

use crate::a_scattered_pool_serves_the_same_logits::{Load, fixture_from};

#[test]
fn replacing_a_fixed_record_updates_its_recurrent_cursor() {
    struct Conv;
    impl ForwardHybrid for Conv {
        fn states(&self) -> StateRows {
            let mut states = StateRows::new();
            states.state("trunk", [2, 64], Dtype::Bf16);
            states
        }

        fn forward(&self, inputs: Input) {
            let embed = Weight::sym("embed", [64, 64], Dtype::Bf16);
            let x = ops::gather::embed(&inputs.tokens(), &embed, 64);
            let conv = Weight::sym("conv", [2, 64], Dtype::Bf16);
            let x = ops::ssm::causal_conv1d(&x, &conv, None, inputs.state("trunk"), 2);
            let logits = ops::gather::gather_rows(&x, &inputs.readout_rows());
            poem::output("logits", &logits, None);
        }
    }

    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        eprintln!("skipping the recurrent cursor test: no Metal device");
        return;
    }
    let trace = poem::trace_hybrid("live-copy-conv", &Conv, Platform::Metal);
    let word = |rows| trace.facts.word(&Request::new(rows, false));
    let (single, pair) = (word(1), word(2));
    let fixture = fixture_from(trace, "live-copy-conv");
    let mut shell = Load {
        budget: Budget::new(1, 16),
        context: 64,
        measure: engine::rates::Measuring::Skip,
        ..Load::default()
    }
    .boot(&fixture)
    .expect("the control loads");
    shell.raise_whole().expect("the widest rung opens");
    let layout = shell.pool_layout();
    let fixed = layout.fixed.expect("fixed state");
    let rs = layout.rs.expect("recurrent buffer");
    let first = (1 + layout.tables) * fixed.per_chunk;
    let src: Vec<_> = (first..first + layout.pieces).collect();
    let dst: Vec<_> = (first + layout.pieces..first + 2 * layout.pieces).collect();
    let middle: Vec<_> = (first + 2 * layout.pieces..first + 3 * layout.pieces).collect();
    let rs_chunk = (first + 3 * layout.pieces).div_ceil(fixed.per_chunk);
    shell
        .commit_segments((rs_chunk + 1).div_ceil(layout.segment_chunks))
        .expect("the control's slots are resident");
    let buffer = |base, folded, fold| RsVerb::Buffer {
        pages: vec![rs_chunk * rs.per_chunk],
        base,
        folded,
        fold: FoldLen::Host(fold),
        lineage: Lineage::Set,
    };
    let fold_one = buffer(0, 0, 1);
    let hold = buffer(0, 0, 0);
    let old = Seated {
        held: Some(0),
        set: 1,
        refs: true,
        record: Some(&dst),
        rs: &fold_one,
        rs_reset: RsReset::Fresh,
        ..Seated::of(Lane {
            slot: 0,
            word: single,
            tokens: &[17],
        })
    };
    let restored = Seated {
        set: 2,
        rs: &hold,
        rs_reset: RsReset::Held,
        ..old
    };
    let copies: Vec<_> = src.iter().copied().zip(dst.iter().copied()).collect();
    shell
        .fire_seated(&[old])
        .expect("the old owner folds through slot 1");
    shell
        .copy_records(&copies, &[])
        .expect("the older record replaces the slot");
    shell
        .fire_seated(&[restored])
        .expect("the replacement record starts at slot 0");

    shell
        .fire_seated(&[Seated {
            set: 3,
            record: Some(&src),
            ..old
        }])
        .expect("the source now folds through slot 1");
    let device = MemoryDomain::Device {
        ordinal: 0,
        reach: DeviceReach::HostShared,
    };
    shell
        .copy_slots(&SlotCopy {
            shape: FIXED,
            src: device,
            dst: device,
            slots: src
                .iter()
                .copied()
                .zip(middle.iter().copied())
                .chain(middle.iter().copied().zip(dst.iter().copied()))
                .collect(),
            runs: Vec::new(),
        })
        .expect("the folded source replaces the slot through the intermediate record");
    for &(from, to) in &copies {
        let source = shell.read_slot_bytes(FIXED, from).expect("source bytes");
        let copied = shell.read_slot_bytes(FIXED, to).expect("copied bytes");
        assert_eq!(copied, source, "the copy chain carries the state bytes");
    }

    shell
        .fire_seated(&[Seated {
            set: 4,
            held: Some(1),
            readable: 1,
            rs: &buffer(1, 0, 0),
            ..restored
        }])
        .expect("the copy holds slot 0 even before the runtime reports its fold");

    let prompt = Lane {
        slot: 0,
        word: pair,
        tokens: &[17, 18],
    };
    shell
        .fire_seated(&[Seated {
            lane: prompt,
            set: 5,
            rs: &buffer(0, 0, 2),
            ..old
        }])
        .expect("the old owner folds through slot 2");
    let snapshots = [RsSnapshot {
        row: 1,
        fixed: vec![(FIXED, dst.clone())],
    }];
    shell
        .fire_seated(&[Seated {
            lane: prompt,
            set: 6,
            record: Some(&src),
            rs: &RsVerb::Fold,
            rs_snapshots: &snapshots,
            ..old
        }])
        .expect("the prompt snapshots its state after row 1");
    shell
        .fire_seated(&[Seated {
            held: Some(1),
            folded: 1,
            readable: 1,
            set: 7,
            rs: &buffer(1, 1, 0),
            ..restored
        }])
        .expect("the snapshot starts at its own boundary of 1");
}

#[test]
fn warming_text_pipelines_leaves_no_recurrent_cursor() {
    struct Conv;
    impl ForwardHybrid for Conv {
        fn states(&self) -> StateRows {
            let mut states = StateRows::new();
            states.state("trunk", [2, 64], Dtype::Bf16);
            states
        }

        fn forward(&self, inputs: Input) {
            let embed = Weight::sym("embed", [64, 64], Dtype::Bf16);
            let x = ops::gather::embed(&inputs.tokens(), &embed, 64);
            let conv = Weight::sym("conv", [2, 64], Dtype::Bf16);
            let x = ops::ssm::causal_conv1d(&x, &conv, None, inputs.state("trunk"), 2);
            let logits = ops::gather::gather_rows(&x, &inputs.readout_rows());
            poem::output("logits", &logits, None);
        }
    }

    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        eprintln!("skipping the recurrent cursor test: no Metal device");
        return;
    }
    let trace = poem::trace_hybrid("warm-clear-conv", &Conv, Platform::Metal);
    let single = trace.facts.word(&Request::new(1, false));
    let fixture = fixture_from(trace, "warm-clear-conv");
    let mut shell = Load {
        budget: Budget::new(1, 16),
        context: 64,
        measure: engine::rates::Measuring::Skip,
        ..Load::default()
    }
    .boot(&fixture)
    .expect("the control loads");
    shell.warm_pipelines().expect("the text warm walk runs");
    shell.raise_whole().expect("the widest rung opens");
    let layout = shell.pool_layout();
    let fixed = layout.fixed.expect("fixed state");
    let rs = layout.rs.expect("recurrent buffer");
    let first = (1 + layout.tables) * fixed.per_chunk;
    let first_record: Vec<_> = (first..first + layout.pieces).collect();
    let rs_chunk = (first + 2 * layout.pieces).div_ceil(fixed.per_chunk);
    shell
        .commit_segments((rs_chunk + 1).div_ceil(layout.segment_chunks))
        .expect("the first record and rs page are resident");
    let hold = RsVerb::Buffer {
        pages: vec![rs_chunk * rs.per_chunk],
        base: 0,
        folded: 0,
        fold: FoldLen::Host(0),
        lineage: Lineage::Set,
    };
    shell
        .fire_seated(&[Seated {
            held: Some(0),
            set: 1,
            refs: true,
            record: Some(&first_record),
            rs: &hold,
            rs_reset: RsReset::Held,
            ..Seated::of(Lane {
                slot: 0,
                word: single,
                tokens: &[17],
            })
        }])
        .expect("warming text pipelines left no stale frozen_ahead cursor on the first record");
}
