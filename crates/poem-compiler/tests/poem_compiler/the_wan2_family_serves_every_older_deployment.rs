//! The Wan family's closure: every older deployment of the `wan2`
//! package is served by the program of its size, gated weight by weight
//! (`gate`) and, for a single-dtype one, imported to its one dtype as its
//! target (`gate_by_target`), each over a fixture of its bf16 release (a
//! diffusers pipeline), which the bf16 deployments serve as stored
//! (`gate_as_stored`).

use crate::equivalence::diffusion::{
    Faults, bf16_twin, each_fault_is_caught, serve_every, wan_release,
};

/// Each size's model id and the entry serving it.
const MOVED: &[(&str, &str)] = &[
    ("wan22-ti2v-5b", "wan22_ti2v_5b.poem"),
    ("wan22-t2v-a14b", "wan22_t2v_a14b.poem"),
    ("wan21-t2v-1.3b", "wan21_t2v_1p3b.poem"),
    ("wan22-mini-d128", "wan22_mini_d128.poem"),
    ("wan22-mini-nano", "wan22_mini_nano.poem"),
];

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let served = serve_every("wan2", MOVED, |d, dir| {
        Some(wan_release(&bf16_twin(d)).write(dir))
    });
    assert_eq!(served, (8, 8, 5));
}

#[test]
fn each_minimum_fault_is_caught() {
    each_fault_is_caught(&Faults {
        bf16: ("wan22-mini-nano-bf16-kv-bf16", "wan22_mini_nano.poem"),
        other_size: "wan22-ti2v-5b-bf16-kv-bf16",
        u4: Some((
            "wan21-t2v-1.3b-u4g64-kv-bf16",
            "wan21_t2v_1p3b.poem",
            "wan21-t2v-1.3b-bf16-kv-bf16",
        )),
        release: wan_release,
        weight: "dit.blocks.0.attn1.to_q.weight",
    });
}

/// A14B's two experts compile to one stretch of token rows and one of
/// voxels in the program, as in the older package while it was here: the
/// gate compares the two traces, and a script that returns to an axis is
/// alike in both.
#[test]
fn both_experts_compile_as_one_stretch_of_each_axis() {
    let older = (poem_compiler::catalog::repository())
        .deployment("wan22-t2v-a14b-bf16-kv-bf16")
        .map(|d| d.trace(poem::Platform::Cuda));
    let program = poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        "wan22_t2v_a14b.poem",
    )
    .and_then(|p| p.trace("a14b", poem::Platform::Cuda, &poem::star::Knobs::default()))
    .expect("the program traces");
    let budgets = poem_compiler::Budgets::of(poem_compiler::Budget::new(4, 64))
        .with_voxels(poem_compiler::VoxelLadder::new(64, 1));
    let traces =
        (older.iter().map(|trace| ("the older package", trace))).chain([("the program", &program)]);
    for (from, trace) in traces {
        let velocities = trace.outputs.iter().filter(|o| o.name == "velocity");
        assert_eq!(velocities.count(), 2, "{from}: a velocity an expert");
        poem_compiler::compile_axes(trace, &budgets, &poem_compiler::DeviceProfile::default())
            .unwrap_or_else(|e| panic!("{from}: {e}"));
    }
}
