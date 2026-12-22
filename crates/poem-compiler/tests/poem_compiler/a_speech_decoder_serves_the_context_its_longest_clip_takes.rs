/// A Moonshine decode's two sets, the encoder's rows (the memory, the
/// stem's 2665 of a clip of its longest, 64 s) and the decoder's tokens
/// (its prompt and a transcript the route asks for at up to 32 tokens and
/// 16 a second), each fill a slot of their own: it serves a context that
/// holds the larger, 4096 tokens. Its config's `max_position_embeddings`
/// (194), which a load would otherwise read as its context, is no limit of
/// its rotary decoder, and holds not even a 6 s clip's memory.
#[test]
fn a_speech_decoder_serves_the_context_its_longest_clip_takes() {
    for size in ["tiny", "base"] {
        let name = format!("moonshine(size={size})-bf16-kv-bf16");
        let deployment = poem_compiler::catalog::deployment(&name)
            .unwrap_or_else(|| panic!("no program serves `{name}`"));
        let context = poem::meta::context(&deployment.meta());
        assert_eq!(context, Some(4096), "`{name}`");
        let (memory, prompt, transcript) = (2665, 1, 32 + 16 * 64);
        assert!(
            context >= Some(i64::max(memory, prompt + transcript + 1)),
            "`{name}` holds its longest clip's memory, and its prompt and transcript"
        );
    }
}

/// A Cohere Transcribe decode's two sets, the encoder's rows (the memory,
/// 439 of a clip of its release's longest, 35 s) and the decoder's tokens
/// (its prompt, 9 tokens, and a transcript the route asks for at up to 32
/// tokens and 16 a second), each fill a slot of their own: it serves a
/// context that holds the larger, 4096 tokens, as it did before its
/// config's `max_seq_len` (1024) would have been read as its context.
#[test]
fn a_speech_decoder_of_a_conformer_serves_the_context_its_longest_clip_takes() {
    let name = "cohere_transcribe(size=2b)-bf16-kv-bf16";
    let deployment = poem_compiler::catalog::deployment(name)
        .unwrap_or_else(|| panic!("no program serves `{name}`"));
    let context = poem::meta::context(&deployment.meta());
    assert_eq!(context, Some(4096), "`{name}`");
    let (memory, prompt, transcript) = (439, 9, 32 + 16 * 35);
    assert!(
        context >= Some(i64::max(memory, prompt + transcript + 1)),
        "`{name}` holds its longest clip's memory, and its prompt and transcript"
    );
}
