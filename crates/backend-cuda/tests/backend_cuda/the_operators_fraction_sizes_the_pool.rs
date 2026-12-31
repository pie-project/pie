use backend_cuda::device::elastic::map_unit_for;
use backend_cuda::device::elastic::{
    budget_bytes, budget_room, ceiling_of, mapped_on_demand, room_past, safety_floor_bytes,
};
use backend_cuda::store::kv::Paging;
use backend_cuda::store::{
    Accounting, MEASURING, decoded_weight_reserve, holds, one_slot_bytes, tokens_within, window_of,
};
use engine::Allowance;

const CARD: u64 = 48_305_799_168;

const WEIGHTS: u64 = 13_761_281_792;

#[test]
fn the_operators_fraction_sizes_the_pool_every_case() {
    // The floor is the mapped pool's: the cards these cases record served
    // on it. A flat range (ROCm) takes what the card has left.
    if mapped_on_demand() {
        the_load_takes_the_card_and_charges_what_is_already_on_it();
        a_stated_budget_caps_what_the_load_takes();
        a_stated_budget_counts_the_weights_the_load_took();
        the_card_does_not_hold_a_deployment_whose_weights_leave_no_context();
        a_working_set_halves_into_its_room_and_a_small_plane_maps_finely();
    } else {
        a_flat_range_takes_what_the_card_has_left();
    }
    the_decoded_weight_tiles_are_held_out_of_the_pool();
    the_bodies_are_held_ahead_of_the_rows_and_the_tile_before_any_capture();
    a_sliding_row_holds_its_window_and_not_the_context();
}

fn a_working_set_halves_into_its_room_and_a_small_plane_maps_finely() {
    let working = |tokens: u32| u64::from(tokens) << 20;
    for (room, tokens) in [(u64::MAX, 8192), (8191 << 20, 4096), (0, 1024)] {
        assert_eq!(tokens_within(8192, 1024, room, working), tokens, "{room}");
    }
    const GRANULARITY: u64 = 2 << 20;
    const HANDLE: u64 = 32 << 20;
    // (each plane rounded up in 32 MiB units left a 24 GB card no sequence)
    for (plane, unit) in [
        (4 << 20, GRANULARITY),
        (28 << 20, GRANULARITY),
        (16 << 30, HANDLE),
    ] {
        assert_eq!(map_unit_for(plane, GRANULARITY, HANDLE), unit, "{plane}");
    }
    let (claim, room) = (1800 << 20, 4 << 30);
    assert_eq!(holds(claim, room, 1 << 30, 0), Ok((1 << 30, 0)));
    assert_eq!(holds(claim, room, room, 0), Err(room - claim));
}

fn a_sliding_row_holds_its_window_and_not_the_context() {
    // gemma-4-31b: 50 sliding rows (16 kv heads of 256, a window of 1024)
    // beside 10 global ones (4 of 512).
    const GLOBAL: u64 = 10 * 2 * 4 * 512 * 2;
    const SLIDING: u64 = 50 * 2 * 16 * 256 * 2;
    let trace = poem_compiler::catalog::deployment("gemma4(size=31b)-u4g64-kv-bf16")
        .expect("the catalog ships gemma-4-31b")
        .trace(poem::Platform::Cuda);
    let window = window_of(&trace).expect("every sliding read looks through the window");
    assert_eq!(window.map(|window| window.tokens), Some(1024));
    let at = |context: u32| {
        Paging::of(16, context, 1, 1)
            .expect("a page size of 16 is a paging")
            .windowed(window, 2048)
    };
    let one = |context: u32| one_slot_bytes(&trace, at(context)).expect("the rows size");
    // The window straddles 65 pages and one fire's 2048 rows add 129 more.
    assert_eq!(one(34_816), GLOBAL * 34_816 + SLIDING * 16 * (65 + 129));
    assert_eq!(one(6144), GLOBAL * 6144 + SLIDING * 16 * (65 + 129));
    assert_eq!(
        one(1024),
        (GLOBAL + SLIDING) * 1024,
        "a window that spans the context is no window"
    );
    // Held between fires, as the staging ring and the declared-context fit
    // size it: the window's 65 pages and no fire's past them.
    let held = |context: u32| {
        let paging = Paging::of(16, context, 1, 1)
            .expect("a page size of 16 is a paging")
            .held(window);
        one_slot_bytes(&trace, paging).expect("the rows size")
    };
    assert_eq!(held(34_816), GLOBAL * 34_816 + SLIDING * 16 * 65);
    assert_eq!(one(34_816) - held(34_816), SLIDING * 16 * 129);
    assert_eq!(
        held(1024),
        one(1024),
        "a window that spans the context is no window"
    );
    assert_eq!(
        at(34_816).window_pages_at(8 * 2176),
        1 + 65 + 129 + 7 * 2176 / 2,
        "past one sequence, a windowed page for every two kv pages"
    );
}

fn the_bodies_are_held_ahead_of_the_rows_and_the_tile_before_any_capture() {
    // gemma-4-31b 4-bit at a 6144 envelope on a 48 GB card.
    const SEQUENCE: u64 = 5280 << 20;
    const SPARE: u64 = 6581 << 20;
    const PROGRAMS: u64 = 1024 << 20;
    const MLP_PLANE: u64 = 21_504 * 5376 * 2;
    let live = SEQUENCE + SPARE;

    assert_eq!(
        holds(SEQUENCE, live, MEASURING, PROGRAMS),
        Ok((SPARE - PROGRAMS, PROGRAMS)),
        "bodies still to arm are held everything past the sequence and the programs"
    );
    assert_eq!(
        holds(SEQUENCE, live, MEASURING, SPARE + 1),
        Ok((0, SPARE)),
        "and programs past the card leave them nothing: arming refuses the load by name"
    );

    // The tile a stream is warmed with at load covers the widest plane its
    // regions decode.
    let tile = decoded_weight_reserve(MLP_PLANE, 1);
    assert!(
        (MLP_PLANE..MLP_PLANE + (8 << 20)).contains(&tile),
        "in the scratch grain"
    );
}

fn the_decoded_weight_tiles_are_held_out_of_the_pool() {
    // An affine plane is decoded to bf16 before the dense gemm: the widest
    // is gemma-4-31b's lm_head.
    const VOCAB: u64 = 262_144;
    const HIDDEN: u64 = 5376;
    const GRAIN: u64 = 8 << 20;

    let lm_head = VOCAB * HIDDEN * 2;
    let tile = decoded_weight_reserve(lm_head, 1);
    assert_eq!(
        tile,
        lm_head.next_multiple_of(GRAIN),
        "one tile a stream, in the scratch grain"
    );
    assert_eq!(
        decoded_weight_reserve(lm_head, 2),
        2 * tile,
        "a side stream holds its own"
    );
    assert_eq!(
        decoded_weight_reserve(0, 4),
        0,
        "a dense load decodes nothing"
    );
}

fn a_flat_range_takes_what_the_card_has_left() {
    assert_eq!(safety_floor_bytes(), 0, "a flat range holds nothing back");
    let free = CARD - WEIGHTS;
    assert_eq!(
        budget_bytes(free, CARD, Allowance::WHOLE),
        free,
        "all the card has left, no share of it"
    );
    assert_eq!(
        ceiling_of(CARD, WEIGHTS, Allowance::WHOLE),
        CARD,
        "the card itself"
    );
    let budget = Allowance {
        budget: Some(8 << 30),
    };
    assert_eq!(
        budget_bytes(free, CARD, budget),
        8 << 30,
        "a stated budget still caps it"
    );
    let accounting = Accounting::of(CARD, Allowance::WHOLE, WEIGHTS, 2 << 30);
    assert_eq!(accounting.pool, CARD - WEIGHTS);
    assert_eq!(accounting.floor, 0);
}

fn the_load_takes_the_card_and_charges_what_is_already_on_it() {
    let floor = safety_floor_bytes();
    assert_eq!(floor, 64 << 20, "the driver's 64 MiB, on every card");

    let free = CARD - WEIGHTS;
    let asked = budget_bytes(free, CARD, Allowance::WHOLE);
    assert_eq!(asked, 34_477_408_512);
    assert_eq!(
        asked + WEIGHTS + floor,
        CARD,
        "no share of the card is set aside: what is on it, the floor and the load's room are all \
         of it"
    );
    assert_eq!(
        budget_bytes(1 << 30, CARD, Allowance::WHOLE),
        (1 << 30) - floor
    );
    assert_eq!(budget_bytes(floor, CARD, Allowance::WHOLE), 0);
}

fn a_stated_budget_caps_what_the_load_takes() {
    let floor = safety_floor_bytes();
    let free = CARD - WEIGHTS;
    let budget = |bytes: u64| Allowance {
        budget: Some(bytes),
    };
    assert_eq!(
        budget_bytes(free, CARD, budget(8 << 30)),
        (8 << 30) - floor,
        "under the card, the budget is what the load takes"
    );
    assert_eq!(
        budget_bytes(free, CARD, budget(u64::MAX)),
        budget_bytes(free, CARD, Allowance::WHOLE),
        "past it, the card stands"
    );
}

fn a_stated_budget_counts_the_weights_the_load_took() {
    // (of this made-up card alone: `room_under` reads the real one, and what
    // the process's last load stated)
    let room = |ceiling, free| room_past(ceiling, CARD - free, free, CARD);
    const BEFORE: u64 = 3 << 30;
    const BUDGET: u64 = 20 << 30;
    let floor = safety_floor_bytes();
    let stated = Allowance {
        budget: Some(BUDGET),
    };
    // The ceiling is resolved once, on the card as the load found it.
    let ceiling = ceiling_of(CARD, BEFORE, stated);
    assert_eq!(ceiling, BEFORE + BUDGET);
    assert_eq!(
        room(ceiling, CARD - BEFORE),
        budget_bytes(CARD - BEFORE, CARD, stated),
        "before the load takes anything, the room is the budget's"
    );
    // The pool opens with the weights resident: they are inside the budget.
    let free = CARD - BEFORE - WEIGHTS;
    assert_eq!(
        room(ceiling, free),
        BUDGET - WEIGHTS - floor,
        "the pool has what the budget leaves past the weights"
    );
    assert_eq!(
        budget_room(BUDGET, WEIGHTS, free),
        room(ceiling, free),
        "as it is read off what the load itself holds"
    );
    assert_eq!(
        budget_bytes(free, CARD, stated),
        BUDGET - floor,
        "resolved with the weights resident, the budget would be counted past them"
    );
    assert_eq!(
        room(ceiling, CARD - BEFORE - BUDGET),
        0,
        "a load holding its budget has no room"
    );
    // What the process took before its loads (its context) is on the card
    // when the ceiling is resolved and is not held before: the budget
    // counts it.
    const CONTEXT: u64 = 800 << 20;
    let held = BEFORE + CONTEXT;
    let ceiling = ceiling_of(CARD, held - CONTEXT, stated);
    assert_eq!(
        room(ceiling, CARD - held - WEIGHTS),
        BUDGET - CONTEXT - WEIGHTS - floor,
        "the pool has what the budget leaves past the context and the weights"
    );
    assert_eq!(
        ceiling_of(
            CARD,
            BEFORE,
            Allowance {
                budget: Some(u64::MAX)
            }
        ),
        CARD,
        "a budget past the card leaves the card"
    );

    // With no budget the ceiling is the card whenever it is resolved, and
    // every reading under it is the room the allowance states then.
    for held in [0, BEFORE, BEFORE + WEIGHTS, CARD] {
        assert_eq!(ceiling_of(CARD, held, Allowance::WHOLE), CARD);
    }
    let whole = ceiling_of(CARD, BEFORE, Allowance::WHOLE);
    for free in [CARD, CARD - BEFORE, free, 1 << 30, 0] {
        assert_eq!(
            room(whole, free),
            budget_bytes(free, CARD, Allowance::WHOLE)
        );
    }
}

fn the_card_does_not_hold_a_deployment_whose_weights_leave_no_context() {
    let floor = safety_floor_bytes();

    let roomy = Accounting::of(CARD, Allowance::WHOLE, WEIGHTS, 2 << 30);
    assert_eq!(roomy.card, CARD);
    assert_eq!(roomy.weights, WEIGHTS);
    assert_eq!(roomy.floor, floor);
    assert_eq!(roomy.pool, 34_477_408_512);
    assert_eq!(roomy.ceiling, CARD, "no budget stated: the card");
    assert_eq!(
        roomy.pool + roomy.weights + roomy.floor,
        roomy.ceiling,
        "weight tier + elastic pool + safety floor = the card"
    );
    roomy.admit().expect("34.4 GB holds a 2 GiB sequence");

    // Weights that fit the card, leaving the pool 2 GiB under a 4 GiB
    // sequence.
    let tight = Accounting::of(CARD, Allowance::WHOLE, CARD - floor - (2 << 30), 4 << 30);
    let refusal = tight
        .admit()
        .expect_err("a pool under one slot at the declared context is not a deployment")
        .to_string();
    for term in [
        &CARD.to_string(),
        &tight.ceiling.to_string(),
        &tight.weights.to_string(),
        &tight.floor.to_string(),
        &tight.pool.to_string(),
        &tight.minimum.to_string(),
    ] {
        assert!(
            refusal.contains(term.as_str()),
            "the refusal spells every term of the sentence; {term} missing from: {refusal}"
        );
    }
    assert!(
        refusal.contains("budget_device") && refusal.contains("quantized"),
        "and it names what changes the answer: {refusal}"
    );

    // Dense weights past the card: no pool would make room for them.
    let over = Accounting::of(CARD, Allowance::WHOLE, 46 << 30, 4 << 30);
    let refusal = over
        .admit()
        .expect_err("weights past the card are not a deployment")
        .to_string();
    assert!(
        refusal.contains(&(46u64 << 30).to_string()) && refusal.contains(&over.ceiling.to_string()),
        "the refusal names the weights' bytes and the card's: {refusal}"
    );
    assert!(
        refusal.contains("quantized") && refusal.contains("tensor parallelism"),
        "and what a model that big needs: {refusal}"
    );

    let demand = 36 << 30;
    Accounting::of(CARD, Allowance::WHOLE, WEIGHTS, demand / 2)
        .admit()
        .expect("the card holds half of it");
    assert!(
        Accounting::of(CARD, Allowance::WHOLE, WEIGHTS, demand)
            .admit()
            .is_err(),
        "the same card does not hold it all"
    );
    assert!(
        Accounting::of(
            CARD,
            Allowance {
                budget: Some(WEIGHTS + (8 << 30))
            },
            WEIGHTS,
            demand / 2
        )
        .admit()
        .is_err(),
        "nor does a budget under it"
    );
}
