/// A Whisper decode's two sets, the encoder's rows (the memory, 1500 of a
/// 30 s window) and the decoder's tokens (its prompt, 4 tokens, the 224 its
/// release's `sample_len` writes, and the stop), each fill a slot of their
/// own: it serves the larger, 1500 tokens, and states the 448 tokens its
/// learned position table indexes, past which no transcript writes. Its
/// config's `max_target_positions` (448), which a load would otherwise
/// read as its context, bounds the tokens alone and holds not even the
/// memory.
#[test]
fn a_speech_decoder_serves_the_context_its_memory_and_transcript_take() {
    for size in ["base", "small", "large_v3", "large_v3_turbo"] {
        let name = format!("whisper(size={size})-bf16-kv-bf16");
        let deployment = poem_compiler::catalog::deployment(&name)
            .unwrap_or_else(|| panic!("no program serves `{name}`"));
        let meta = deployment.meta();
        let (memory, prompt, cap) = (1500, 4, 448 / 2);
        assert_eq!(
            poem::meta::context(&meta),
            Some(i64::max(memory, prompt + cap + 1)),
            "`{name}`"
        );
        assert!(meta.contains(r#""positions":448"#), "`{name}`: {meta}");
    }
}
