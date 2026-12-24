/// A Moonshine decode's two sets, the encoder's rows (the memory, the
/// stem's 2665 of a clip of its longest, 64 s) and the decoder's tokens (a
/// sequence of 6.5 a second of the clip, its prompt counted, as its
/// release caps it, and the stop), each fill a slot of their own: it
/// serves the larger, 2665 tokens. Its config's `max_position_embeddings`
/// (194), which a load would otherwise read as its context, is no limit of
/// its rotary decoder, and holds not even a 6 s clip's memory.
#[test]
fn a_speech_decoder_serves_the_context_its_longest_clip_takes() {
    for size in ["tiny", "base"] {
        let name = format!("moonshine(size={size})-bf16-kv-bf16");
        let deployment = poem_compiler::catalog::deployment(&name)
            .unwrap_or_else(|| panic!("no program serves `{name}`"));
        let (memory, sequence) = (2665, (64.0 * 6.5) as i64 + 1);
        assert_eq!(
            poem::meta::context(&deployment.meta()),
            Some(i64::max(memory, sequence)),
            "`{name}`"
        );
    }
}

/// A Cohere Transcribe decode's two sets, the encoder's rows (the memory,
/// 439 of a clip of its release's longest, 35 s) and the decoder's tokens
/// (its prompt, 9 tokens, the 256 its release writes a segment, and the
/// stop), each fill a slot of their own: it serves the larger, 439 tokens,
/// and states the 1024 tokens its learned position table indexes. Its
/// config's `max_seq_len` (1024) would read as its context.
#[test]
fn a_speech_decoder_of_a_conformer_serves_the_context_its_longest_clip_takes() {
    let name = "cohere_transcribe(size=2b)-bf16-kv-bf16";
    let deployment = poem_compiler::catalog::deployment(name)
        .unwrap_or_else(|| panic!("no program serves `{name}`"));
    let meta = deployment.meta();
    let (memory, prompt, cap) = (439, 9, 256);
    assert_eq!(
        poem::meta::context(&meta),
        Some(i64::max(memory, prompt + cap + 1)),
        "`{name}`"
    );
    assert!(meta.contains(r#""positions":1024"#), "`{name}`: {meta}");
}
