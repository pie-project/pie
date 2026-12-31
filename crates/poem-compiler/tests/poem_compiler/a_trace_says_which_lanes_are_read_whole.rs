//! Which readings need a lane's rows in one fire, and what bounds them, is
//! told by the trace: a program need state neither.

use poem_compiler::catalog;
use poem_ir::{Bound, Dtype, Fact, Platform, Whole};

#[test]
fn a_reading_s_need_and_its_bound_follow_from_what_it_reads() {
    let read = |stem: &str, reading: &str| {
        let trace = catalog::trace_of(stem, Dtype::Bf16, Dtype::Bf16, Platform::Cuda);
        let classes = poem_ir::resolve_classes(&trace).expect("its classes resolve");
        let bit = (trace.facts.table.iter())
            .position(|fact| matches!(fact, Fact::Switch { value, .. } if value == reading))
            .unwrap_or_else(|| panic!("`{stem}` has no reading `{reading}`"));
        let class = (classes.classes.iter())
            .position(|class| class.words.iter().all(|word| (word >> bit) & 1 == 1))
            .expect("a class of the reading");
        let read = trace.readings(&classes)[class].expect("it reads token rows");
        (read.whole, read.bound)
    };
    // An encoder's rows read one another, as many as its position table
    // holds; its decoder's read those behind them and the memory's.
    let heard = read("whisper", "audio.encode");
    assert_eq!(heard, (Whole::Lane, Some(Bound::Positions(1500))));
    assert_eq!(read("whisper", "decode").0, Whole::Cut);
    // Its distances past 128 share a bucket: no length ends them.
    assert_eq!(read("t5", "encode"), (Whole::Lane, None));
}

/// A voice's prompt and the queries that read it ride one pass, which no guest
/// cuts: a load is told the rows of both.
#[test]
fn a_prompt_read_across_lanes_states_its_pass() {
    let trace = catalog::trace_of("chatterbox", Dtype::Bf16, Dtype::Bf16, Platform::Cuda);
    let classes = poem_ir::resolve_classes(&trace).expect("its classes resolve");
    let [stated, _] = trace.whole_rows(&classes);
    assert!(stated >= 150 + 32, "{stated}");
    assert!(trace.facts.default_pass() >= Some(150 + 32));
}

#[test]
fn a_picture_is_cut_where_none_of_its_rows_reads_ahead() {
    let cuts = |name: &str| {
        let served =
            catalog::deployment(name).unwrap_or_else(|| panic!("`{name}` names a deployment"));
        let trace = served.trace(Platform::Cuda);
        let classes = poem_ir::resolve_classes(&trace).expect("its classes resolve");
        trace.cuts_pictures(&classes)
    };
    assert!(cuts(
        "mistral3(layers=2,size=small_3p1_24b)-vision-bf16-kv-bf16"
    ));
    // Its pictures' rows read one another.
    assert!(!cuts("gemma3(layers=6,size=4b)-vision-bf16-kv-bf16"));
    // Each row reads its lane's last.
    assert!(!cuts(
        "hunyuan4(experts=16,layers=4,size=preview)-bf16-kv-bf16"
    ));
}

/// A picture stretched to one size comes no smaller where a fire is narrow, so
/// one no fire may hold a part of states its rows: a load's top holds them.
#[test]
fn a_picture_of_one_size_no_fire_cuts_states_its_rows() {
    for (name, rows) in [
        ("gemma3(layers=6,size=4b)-vision-bf16-kv-bf16", 256),
        ("moondream2(layers=1)-vision-bf16-kv-bf16", 729),
    ] {
        let served =
            catalog::deployment(name).unwrap_or_else(|| panic!("`{name}` names a deployment"));
        let facts = served.trace(Platform::Cuda).facts;
        assert!(!facts.split_picture_rows, "{name}");
        assert_eq!(facts.picture_rows, Some(rows), "{name}");
    }
}
