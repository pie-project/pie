/// A Whisper decode's lane holds the encoder's rows (the memory, 1500 of a
/// 30 s window) and past them the decoder's tokens (what came before the
/// window, its prompt and its transcript), as many as the learned position
/// table indexes (448), and the stop: it serves both together, 1949 tokens,
/// and states the table's 448, past which no transcript writes. Its config's
/// `max_target_positions` (448), which a load would otherwise read as its
/// context, bounds the tokens alone and holds not even the memory.
#[test]
fn a_speech_decoder_serves_the_context_its_memory_and_transcript_take() {
    for size in ["base", "small", "large_v3", "large_v3_turbo"] {
        let name = format!("whisper(size={size})-bf16-kv-bf16");
        let deployment = poem_compiler::catalog::deployment(&name)
            .unwrap_or_else(|| panic!("no program serves `{name}`"));
        let meta = deployment.meta();
        let (memory, table) = (1500, 448);
        assert_eq!(
            poem::meta::context(&meta),
            Some(memory + table + 1),
            "`{name}`"
        );
        assert!(meta.contains(r#""positions":448"#), "`{name}`: {meta}");
    }
}
