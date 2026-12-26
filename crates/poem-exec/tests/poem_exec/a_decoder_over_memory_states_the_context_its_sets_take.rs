/// Whether `stem`'s decoder reads a memory: its tokens state the memory's
/// rows, which lie ahead of them in its lane's kv (`memory_rows`,
/// `compat::seq2seq`).
fn reads_memory(stem: &str) -> bool {
    let name = format!("{stem}-bf16-kv-bf16");
    poem_compiler::catalog::deployment(&name).is_some_and(|deployment| {
        let trace = deployment.trace(poem_ir::Platform::Cuda);
        trace.inputs.iter().any(|input| input.name == "memory_rows")
    })
}

/// The rows its encoder writes of the most audio one pass hears, where
/// its meta states it as the driver reads it (`meta.audio`): the stem's
/// convolutions (`convs`) over the frames of its window (`chunk`) or of its
/// longest clip (`largest`: a frame a hop, and the one past it, or a frame
/// a sample where it hears samples).
fn encoder_rows(meta: &serde_json::Value) -> Option<i64> {
    let audio = meta.get("audio")?;
    let frames = match audio.get("chunk").and_then(|c| c.as_i64()) {
        Some(chunk) => chunk,
        None => {
            let samples = (audio.get("largest")?.as_f64()? * audio.get("rate")?.as_f64()?) as i64;
            match audio.get("hop").and_then(|h| h.as_i64()) {
                Some(hop) => samples / hop + 1,
                None => samples,
            }
        }
    };
    let rows = audio
        .get("convs")?
        .as_array()?
        .iter()
        .try_fold(frames, |len, conv| {
            let c: Vec<i64> = conv
                .as_array()?
                .iter()
                .map(|n| n.as_i64())
                .collect::<Option<_>>()?;
            let (kernel, stride, before, after) = match c[..] {
                [k, s, p] => (k, s, p, p),
                [k, s, b, a] => (k, s, b, a),
                _ => return None,
            };
            Some((len + before + after - kernel) / stride + 1)
        })?;
    Some(rows)
}

/// The decoder's tokens a pass takes, where its meta states its release's
/// cap: its prompt, the transcript the cap lets it write (a cap a second
/// of its longest clip counts the prompt), and the stop.
fn decoder_tokens(meta: &serde_json::Value) -> Option<i64> {
    let transcribe = meta.get("transcribe")?;
    let prompt = transcribe.get("prompt")?.as_array()?.len() as i64;
    let cap = transcribe.get("cap")?;
    if let Some(most) = cap.get("most").and_then(|n| n.as_i64()) {
        return Some(prompt + most + 1);
    }
    let rate = cap.get("a_second")?.as_f64()?;
    let largest = meta.get("audio")?.get("largest")?.as_f64()?;
    Some((largest * rate).floor() as i64 + 1)
}

/// Every program whose decoder reads a memory ahead of its tokens states the
/// context it serves: a checkpoint's config bounds a decoder's positions
/// alone, and read as the context it held not even the memory of a clip
/// (Whisper's 1500 rows against 448, Moonshine's against 194). One lane's kv
/// holds both, so the context holds them together: the rows its encoder
/// writes of its window or its longest clip, where the program states them,
/// and its prompt, the transcript its release caps and the stop, where its
/// meta states them.
#[test]
fn a_decoder_over_memory_states_the_context_its_sets_take() {
    let mut seen = Vec::new();
    let mut unstated = Vec::new();
    for stem in poem_compiler::catalog::entries() {
        if !reads_memory(stem) {
            continue;
        }
        seen.push(stem.to_string());
        let name = format!("{stem}-bf16-kv-bf16");
        let meta = poem_compiler::catalog::deployment(&name).unwrap().meta();
        let Some(context) = poem::meta::context(&meta) else {
            unstated.push(stem.to_string());
            continue;
        };
        let meta: serde_json::Value = serde_json::from_str(&meta).unwrap();
        let rows = encoder_rows(&meta).unwrap_or(0);
        let tokens = decoder_tokens(&meta).unwrap_or(0);
        assert!(
            context >= rows + tokens,
            "`{stem}` serves {context}: its memory of {rows} rows and its decoder's {tokens} \
             tokens fill one lane"
        );
    }
    for stem in [
        "whisper",
        "moonshine",
        "cohere_transcribe",
        "bart",
        "florence2",
    ] {
        assert!(
            seen.iter().any(|s| s == stem),
            "`{stem}` reads a memory beside its decoder: {seen:?}"
        );
    }
    assert!(
        unstated.is_empty(),
        "a decoder over memory states the context it serves: {unstated:?}"
    );
}
