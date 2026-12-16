//! Each Gemma 3 size states the context its release serves
//! (`poem::facts::CONTEXT`): its config's length, which the global layers'
//! linear scaling already reaches, where a reading of the config alone
//! would stretch it by the factor. A miniature states none.

fn stated(entry: &str) -> Option<i64> {
    let program = poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        entry,
    )
    .unwrap_or_else(|e| panic!("{entry}: {e}"));
    poem::facts::context(&program.stated_facts())
}

#[test]
fn each_size_states_its_release_s_context() {
    for (entry, context) in [
        ("gemma3_1b.poem", 32_768),
        ("gemma3_4b.poem", 131_072),
        ("gemma3_12b.poem", 131_072),
        ("gemma3_27b.poem", 131_072),
    ] {
        assert_eq!(stated(entry), Some(context), "{entry}");
    }
    assert_eq!(stated("gemma3_mini.poem"), None);
}
