//! A route drawing its top-k only from its best groups of experts
//! (DeepSeek-V3's `linear.moe_route` with `groups`) is refused at load, by
//! name, on an engine with no kernel for it (ROCm's), not at the fire that
//! would dispatch it; a route of no groups loads.

use poem::ops::linear::moe_route;
use poem::pattern::template;
use poem_ir::RouteScore;

fn trace(groups: Option<(u32, u32)>) -> poem_ir::Trace {
    template(|p| {
        let logits = p.rows("logits", 16);
        let score = RouteScore::Sigmoid {
            renormalize: true,
            scaling: 2.5,
        };
        let (routes, weights) =
            moe_route(&logits, 16, 4, score, None, None, None, None, None, groups);
        p.export("routes", &routes);
        p.export("weights", &weights);
    })
    .trace
}

#[test]
fn a_grouped_route_is_refused_at_load_where_no_kernel_takes_it() {
    let why = engine::load::refuse_grouped_routes("rocm", &trace(Some((4, 2))))
        .expect_err("a grouped route is refused")
        .to_string();
    assert!(
        why.contains("rocm") && why.contains("linear.moe_route") && why.contains("groups"),
        "the refusal names the engine and the op: {why}"
    );
    engine::load::refuse_grouped_routes("rocm", &trace(None)).expect("an ungrouped route loads");
}
