use poem_exec::feeds::state_seats;
use poem_ir::RowCount;

/// A guest reads what the load seats: a lane's share of the fire, never
/// past what the program states.
#[test]
fn a_seat_under_the_stated_most_is_what_a_guest_reads() {
    let stated = |rows| poem_ir::GuestInput {
        rows: Some(rows),
        name: String::new(),
        default: None,
        grid: None,
        behind: false,
    };
    let tiled = |most| RowCount::Tiled { most, tile: 300 };
    let run = |most| RowCount::Sized {
        most,
        of: Some(9000),
    };
    let mut inputs = [
        stated(RowCount::Most(100)),
        stated(RowCount::Most(5000)),
        stated(tiled(5000)),
        stated(RowCount::Unbounded),
        stated(RowCount::Sized {
            most: 100,
            of: None,
        }),
        stated(RowCount::Exact(7)),
        stated(run(2000)),
    ];
    state_seats(&mut inputs, &[0, 1, 2, 3, 4, 5, 6].map(|id| (id, 1000)));
    assert_eq!(
        inputs.map(|input| input.rows.unwrap()),
        [
            RowCount::Most(100),
            RowCount::Most(1000),
            tiled(1000),
            RowCount::Most(1000),
            RowCount::Most(1000),
            RowCount::Exact(7),
            run(1000),
        ]
    );
}
