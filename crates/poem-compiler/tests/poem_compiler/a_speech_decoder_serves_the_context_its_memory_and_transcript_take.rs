/// A Whisper decode's two sets, the encoder's rows (the memory, 1500 of a
/// 30 s window) and the decoder's tokens (its prompt, 4 tokens, and a
/// transcript the route asks for at up to 32 tokens and 16 a second, 512
/// of a whole window), each fill a slot of their own: it serves a context
/// that holds the larger, 4096 tokens. Its config's `max_target_positions`
/// (448), which a load would otherwise read as its context, bounds the
/// tokens alone and holds not even the memory.
#[test]
fn a_speech_decoder_serves_the_context_its_memory_and_transcript_take() {
    for size in ["base", "small", "large_v3", "large_v3_turbo"] {
        let name = format!("whisper(size={size})-bf16-kv-bf16");
        let deployment = poem_compiler::catalog::deployment(&name)
            .unwrap_or_else(|| panic!("no program serves `{name}`"));
        let context = poem::meta::context(&deployment.meta());
        assert_eq!(context, Some(4096), "`{name}`");
        let (memory, prompt, transcript, positions) = (1500, 4, 32 + 16 * 30, 448);
        assert!(
            context >= Some(memory.max(prompt + transcript + 1).max(positions)),
            "`{name}` holds a whole window's memory, and its prompt and transcript"
        );
    }
}
