use poem_compiler::{Budget, Budgets, DeviceProfile, VoxelLadder, compile_axes};
use poem_ir::{Def, Fact, InputAxis, RuntimeInput, ValueId};

/// The switch values every word of a lane class holds.
fn switches(facts: &poem_ir::Facts, words: &[u64]) -> Vec<(String, String)> {
    (facts.table.iter().enumerate())
        .filter_map(|(bit, fact)| match fact {
            Fact::Switch { name, value } if words.iter().all(|w| w & (1 << bit) != 0) => {
                Some((name.clone(), value.clone()))
            }
            _ => None,
        })
        .collect()
}

/// A decoder over memory: a lane class that reads a guest's rows and
/// neither kv nor tokens, its words those of a class that reads kv and one
/// switch's value more (the stream `memory` beside the decoder's tokens).
/// Its lane is seated in a working set of its own beside the decoder's
/// (`compat::seq2seq`), and each set fills a slot the context bounds.
/// Each such program of `stem`, by its memory's input names.
fn memories(stem: &str) -> Option<Vec<String>> {
    let name = format!("{stem}-bf16-kv-bf16");
    let trace = poem_compiler::catalog::deployment(&name)?.trace(poem_ir::Platform::Cuda);
    let budgets = Budgets::of(Budget::new(4, 4096)).with_voxels(VoxelLadder::new(65536, 4));
    let compiled = compile_axes(&trace, &budgets, &DeviceProfile::default()).ok()?;
    let classes = poem_exec::feeds::lane_classes(&trace, &compiled, &[]);
    let said: Vec<_> = (classes.classes.iter())
        .map(|class| switches(&trace.facts, &class.words))
        .collect();
    let mut found = Vec::new();
    for (i, decl) in trace.values.iter().enumerate() {
        let Def::Input(RuntimeInput::Guest {
            id,
            axis: InputAxis::Row,
            ..
        }) = decl.def
        else {
            continue;
        };
        let readers = poem_exec::feeds::reader_classes(&trace, &compiled, ValueId(i as u32));
        let beside = readers.iter().any(|m| {
            let memory = &classes.classes[m];
            !memory.reads_kv
                && !memory.embeds
                && (classes.classes.iter().enumerate()).any(|(d, decoder)| {
                    decoder.reads_kv
                        && !said[d].is_empty()
                        && said[m].len() == said[d].len() + 1
                        && said[d].iter().all(|s| said[m].contains(s))
                })
        });
        if beside {
            found.push(trace.inputs[id as usize].name.clone());
        }
    }
    Some(found)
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

/// Every program whose decoder reads a memory lane beside its tokens
/// states the context it serves: a checkpoint's config bounds a decoder's
/// positions alone, and read as the context it held not even the memory of
/// a clip (Whisper's 1500 rows against 448, Moonshine's against 194). The
/// memory and the decoder's tokens each fill a set of their own, so the
/// context holds the larger: the rows its encoder writes of its window or
/// its longest clip, where the program states them, and its prompt, the
/// transcript its release caps and the stop, where its meta states them.
#[test]
fn a_decoder_over_memory_states_the_context_its_sets_take() {
    let mut seen = Vec::new();
    let mut unstated = Vec::new();
    for stem in poem_compiler::catalog::entries() {
        let Some(memory) = memories(stem) else {
            continue;
        };
        if memory.is_empty() {
            continue;
        }
        seen.push(stem.to_string());
        let name = format!("{stem}-bf16-kv-bf16");
        let meta = poem_compiler::catalog::deployment(&name).unwrap().meta();
        let Some(context) = poem::meta::context(&meta) else {
            unstated.push(format!("{stem} (memory {memory:?})"));
            continue;
        };
        let meta: serde_json::Value = serde_json::from_str(&meta).unwrap();
        if let Some(rows) = encoder_rows(&meta) {
            assert!(
                context >= rows,
                "`{stem}` serves {context}: its memory of {rows} rows fills a set"
            );
        }
        if let Some(tokens) = decoder_tokens(&meta) {
            assert!(
                context >= tokens,
                "`{stem}` serves {context}: its decoder's {tokens} tokens fill a set"
            );
        }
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
