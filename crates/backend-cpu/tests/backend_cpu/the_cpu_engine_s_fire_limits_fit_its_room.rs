//! The cpu engine's fire limits are fitted to the room its host leaves it
//! (`[engine.memory] budget_device` where stated), not stated constants: a
//! tighter room fits a narrower token top, a rung of the doubling lattice to
//! the context or the program's own window, a lane a row at most and a seat a
//! lane.

use poem::{Dtype, Platform};

#[test]
fn the_cpu_engine_s_fire_limits_fit_its_room() {
    let trace = poem_compiler::catalog::trace_of(
        "siglip2(layers=1)",
        Dtype::Bf16,
        Dtype::Bf16,
        Platform::Cuda,
    );
    let weights: u64 = (trace.params.iter())
        .map(|param| param.shape.iter().product::<u64>() * 4)
        .sum();
    let fit = |room: u64| {
        let mut budgets = engine::load::Budgets {
            max_context: 1024,
            ..engine::load::Budgets::default()
        };
        let host = backend_cpu::HostRoom {
            device: engine::load::Allowance {
                budget: Some(weights + room),
            },
            weights_held: false,
        };
        backend_cpu::fit_budgets(&trace, &mut budgets, host)
            .unwrap_or_else(|why| panic!("the host fits a fire: {why}"));
        budgets
    };
    let loose = fit(8 << 30);
    assert_eq!(loose.max_tokens, 1024, "a wide room fits the context");
    // The room a quarter less each time: its top narrows before it holds no
    // fire at all, which `fit` refuses.
    let tight = std::iter::successors(Some(256 << 20), |room: &u64| Some(room - room / 4))
        .map(fit)
        .find(|budgets| budgets.max_tokens < loose.max_tokens)
        .expect("a room narrow enough");
    for budgets in [&tight, &loose] {
        assert!(
            budgets.max_tokens.is_power_of_two()
                || Some(budgets.max_tokens) == trace.facts.default_pass()
        );
        assert!(budgets.max_lanes >= 1 && budgets.max_lanes <= budgets.max_tokens);
        assert_eq!(budgets.slots, budgets.max_lanes);
        assert_eq!(budgets.buckets.last(), Some(&budgets.max_tokens));
        assert!(
            budgets.max_voxels.is_some_and(|rows| rows > 0),
            "the vision reading's ceiling is fitted beside them"
        );
    }
}

/// A speech encoder's window, which no guest cuts, is a fire's rows where
/// the room holds it and not the rung past it.
#[test]
fn a_fire_holds_the_window_the_program_states() {
    let trace = poem_compiler::catalog::trace_of(
        "whisper(size=small)",
        Dtype::Bf16,
        Dtype::Bf16,
        Platform::Cuda,
    );
    let weights: u64 = (trace.params.iter())
        .map(|param| param.shape.iter().product::<u64>() * 4)
        .sum();
    let rows = |mib: u64| {
        let mut budgets = engine::load::Budgets {
            max_context: 2048,
            ..engine::load::Budgets::default()
        };
        let host = backend_cpu::HostRoom {
            device: engine::load::Allowance {
                budget: Some(weights + (mib << 20)),
            },
            weights_held: false,
        };
        // (a room that holds no fire holds none of the window's rows)
        backend_cpu::fit_budgets(&trace, &mut budgets, host).map_or(0, |()| budgets.max_tokens)
    };
    // the least room that holds more than the rung below the window
    let (mut short, mut enough) = (0, 16 << 10);
    while enough - short > 1 {
        let mib = (short + enough) / 2;
        if rows(mib) > 1024 {
            enough = mib;
        } else {
            short = mib;
        }
    }
    assert_eq!(rows(enough), 1500, "at {enough} MiB");
}

/// A language model whose vision part reads patches is fitted with room for
/// a picture beside its text.
#[test]
fn a_program_with_a_vision_part_fits_a_wide_host() {
    let id = "qwen35(size=d0p8b)";
    let deploy = poem::star::Deploy {
        parts: vec!["vision".into()],
        ..poem_compiler::catalog::one_rank(Dtype::F32, Dtype::Bf16)
    };
    let trace = poem_compiler::catalog::traced(id, &deploy, id, Platform::Cuda)
        .unwrap_or_else(|why| panic!("`{id}` does not trace: {}", why.0));
    let weights: u64 = (trace.params.iter())
        .map(|param| param.shape.iter().product::<u64>() * 4)
        .sum();
    let mut budgets = engine::load::Budgets {
        max_context: 4096,
        ..engine::load::Budgets::default()
    };
    let host = backend_cpu::HostRoom {
        device: engine::load::Allowance {
            budget: Some(weights + (24 << 30)),
        },
        weights_held: false,
    };
    backend_cpu::fit_budgets(&trace, &mut budgets, host).unwrap_or_else(|why| panic!("{why}"));
    assert_eq!(
        (budgets.max_tokens, budgets.max_patches),
        (4096, Some(4096))
    );
}

/// The host is this engine's device: a budget stated for a host tier, which
/// it has none of, is refused by the key that bounds its load.
#[test]
fn a_host_tier_stated_is_refused_naming_the_engine_s_own_budget() {
    let stated = |host_kv_budget| {
        let device = engine::Allowance {
            budget: Some(8 << 30),
        };
        let residency = engine::Residency {
            device,
            host_kv_budget,
            ..engine::Residency::default()
        };
        backend_cpu::HostRoom::stated(&residency, false).map(|room| room.device == device)
    };
    assert_eq!(stated(None), Ok(true));
    let why = stated(Some(8 << 30)).unwrap_err();
    assert!(
        why.contains("budget_host") && why.contains("budget_device"),
        "{why}"
    );
}

/// A load the host does not hold, its weights as f32 and the largest once more
/// while it is laid out, is refused before it starts, with what it takes and
/// what there is.
#[test]
fn a_load_past_the_host_s_room_is_refused_with_both_sizes() {
    let trace = poem_compiler::catalog::trace_of(
        "qwen3(size=0p6b)",
        Dtype::Bf16,
        Dtype::Bf16,
        Platform::Cuda,
    );
    let bytes = |param: &poem_ir::Param| param.shape.iter().product::<u64>() * 4;
    let weights: u64 = trace.params.iter().map(bytes).sum();
    let takes = weights + trace.params.iter().map(bytes).max().expect("weights");
    let load = |budget: u64| {
        let device = engine::load::Allowance {
            budget: Some(budget),
        };
        let host = backend_cpu::HostRoom {
            device,
            weights_held: false,
        };
        host.holds_load(&trace)
    };
    assert_eq!(load(takes), Ok(()));
    let why = load(weights).expect_err("no room to lay the largest out");
    let (takes, room) = (takes.div_ceil(1 << 20), weights >> 20);
    for told in [
        "qwen3".to_string(),
        format!("takes {takes} MiB"),
        format!("may take {room} MiB"),
    ] {
        assert!(why.contains(&told), "{why}: does not say {told}");
    }
}
