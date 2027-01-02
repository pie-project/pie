use command::{Access, Command, CommandGraph, IndexType, Region, Slot};
use std::ops::Range;

fn span(slot: u32, bytes: Range<u64>) -> Region {
    Region {
        slot: Slot(slot),
        bytes,
    }
}

fn copy() -> Command {
    Command::IndexedCopy {
        src: span(0, 32..192),
        indices: span(1, 8..20),
        count: span(2, 0..4),
        index_type: IndexType::U32,
        dst: span(3, 16..64),
        block_bytes: 16,
        max_count: 3,
    }
}

fn graph(action: Command) -> CommandGraph {
    CommandGraph {
        resources: vec![],
        commands: vec![action],
        dependencies: vec![],
    }
}

#[test]
fn effects_cover_all_choices_without_expanding_them() {
    let effects = graph(copy()).effects(0).unwrap();
    let actual: Vec<_> = effects
        .into_iter()
        .map(|e| {
            let command::View::Range(r) = e.view() else {
                panic!("expected bytes")
            };
            (r.clone(), e.access())
        })
        .collect();
    assert_eq!(
        actual,
        [
            (span(0, 32..192), Access::Read),
            (span(1, 8..20), Access::Read),
            (span(2, 0..4), Access::Read),
            (span(3, 16..64), Access::Write),
        ]
    );
}

#[test]
fn repeated_experts_keep_order_and_the_last_block_is_valid() {
    let action = copy();
    let rows: Vec<_> = action.indexed_blocks(3, &[9, 4, 9]).unwrap().collect();
    assert_eq!(
        rows,
        [span(0, 176..192), span(0, 96..112), span(0, 176..192)]
    );
    assert!(action.indexed_blocks(3, &[9, 4, 10]).is_none());
    assert!(action.indexed_blocks(3, &[9, 4]).is_none());
    assert!(action.indexed_blocks(4, &[0; 4]).is_none());
    assert_eq!(action.indexed_blocks(0, &[]).unwrap().count(), 0);
}

#[test]
fn ple_row_zero_is_data_and_inactive_ids_are_ignored() {
    let mut action = copy();
    let Command::IndexedCopy { src, .. } = &mut action else {
        unreachable!()
    };
    src.bytes = 0..1_600_000_000;
    let rows: Vec<_> = action
        .indexed_blocks(2, &[0, 99_999_999, u64::MAX])
        .unwrap()
        .collect();
    assert_eq!(
        rows,
        [span(0, 0..16), span(0, 1_599_999_984..1_600_000_000)]
    );
    assert_eq!(graph(action).effects(0).unwrap().len(), 4);
}

#[test]
fn malformed_extents_and_products_fail_before_execution() {
    for (width, n) in [(0, 3), (15, 3), (16, 4), (u64::MAX, 3), (16, u64::MAX)] {
        let mut action = copy();
        let Command::IndexedCopy {
            block_bytes,
            max_count,
            ..
        } = &mut action
        else {
            unreachable!()
        };
        *block_bytes = width;
        *max_count = n;
        assert!(graph(action).effects(0).is_none());
    }
}

#[test]
fn index_width_is_part_of_the_contract() {
    let mut action = copy();
    let id = 1u64 << 32;
    let Command::IndexedCopy { src, .. } = &mut action else {
        unreachable!()
    };
    src.bytes = 0..(id + 1) * 16;
    assert!(action.indexed_blocks(1, &[id]).is_none());
    let Command::IndexedCopy {
        count,
        indices,
        index_type,
        ..
    } = &mut action
    else {
        unreachable!()
    };
    *index_type = IndexType::U64;
    count.bytes = 0..8;
    indices.bytes = 0..24;
    assert_eq!(
        action.indexed_blocks(1, &[id]).unwrap().next(),
        Some(span(0, id * 16..(id + 1) * 16))
    );
}

#[test]
fn a_logical_source_cannot_supply_a_destination_or_control_words() {
    for slot in 0..4 {
        let mut p = graph(copy());
        p.resources.push(command::Resource {
            slot: Slot(slot),
            kind: command::Kind::Source,
            max_bytes: 192,
            alignment: 4,
        });
        assert_eq!(p.source_roles_valid(), slot == 0);
        p.commands[0] = Command::Call {
            kernel: command::KernelId(0),
            operands: vec![command::Operand::Read(command::View::Whole(Slot(slot)))],
        };
        assert!(!p.source_roles_valid());
    }
}
