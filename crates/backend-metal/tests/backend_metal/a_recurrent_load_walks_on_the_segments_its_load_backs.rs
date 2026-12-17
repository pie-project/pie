#![cfg(target_vendor = "apple")]

//! A load serving recurrent verbs walks its pipelines on the segments the
//! load itself backs: the null chunk and the tables run. The walk's lanes
//! name slot refs past the tables run, and its buffering verbs name rs-list
//! pages there; no kernel reads them (the walk drops its fires), so none is
//! checked backed. The rs pages were, so a load whose backed bottom ended
//! right at the tables run's end was refused in its walk ("this fire wants
//! 763 committed chunks of the state pool and the load reserved 762": a
//! tensor-parallel dsv41 stage, every streamed shape ring-filled and so
//! nothing seated past the tables, in chunks of a segment each).

use super::a_scattered_pool_serves_the_same_logits::{Load, fixture_of};

#[test]
fn a_recurrent_load_walks_on_the_segments_its_load_backs() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    let fixture = fixture_of("qwen35(layers=4,size=d0p8b)", None);
    // Chunks of a segment each: the bottom the load backs ends at the
    // tables run's end, where the walk's refs begin.
    let chunk = backend_metal::store::pool::SEGMENT_BYTES;
    let mut shell = Load {
        context: 256,
        residency: backend_metal::ResidencyPlan::default().with_chunk_bytes(chunk),
        measure: engine::rates::Measuring::Skip,
        ..Load::default()
    }
    .boot(&fixture)
    .unwrap_or_else(|why| panic!("the shell loads: {why}"));
    assert!(shell.serves_rs_verbs(), "the walk takes buffering verbs");
    assert_eq!(
        shell.pool_layout().segment_chunks,
        1,
        "a chunk is a segment"
    );
    let steps = shell.step_shapes();
    shell
        .warm_pipelines_over(&steps)
        .unwrap_or_else(|why| panic!("the walk runs on what the load backs: {why}"));
    shell.seal_pipelines().expect("the pipelines seal");
}
