use poem_compiler::{Budget, Budgets, DeviceProfile, VoxelLadder, compile_axes};
use poem_ir::{Def, Fact, InputAxis, RowCount, RuntimeInput, ValueId};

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

/// The most rows a lane of the program's own guest inputs reads, where it
/// states one: the largest memory its encoder writes (a window's).
fn fixed_rows(stem: &str) -> Option<i64> {
    let name = format!("{stem}-bf16-kv-bf16");
    let trace = poem_compiler::catalog::deployment(&name)?.trace(poem_ir::Platform::Cuda);
    (trace.values.iter())
        .filter_map(|decl| match decl.def {
            Def::Input(RuntimeInput::Guest {
                id,
                axis: InputAxis::Row,
                ..
            }) => Some(&trace.inputs[id as usize]),
            _ => None,
        })
        .filter_map(|input| match input.rows {
            Some(RowCount::Most(n)) => Some(i64::from(n)),
            _ => None,
        })
        .max()
}

/// The decoder's tokens the asr route asks for a clip of the program's
/// window, where its meta states one: its prompt, and the route's most
/// (`drivers/asr` `max_tokens`: 32, and 16 a second) and the stop.
fn route_tokens(meta: &serde_json::Value) -> Option<i64> {
    let audio = meta.get("audio")?;
    let seconds = audio.get("pad_to")?.as_i64()? / audio.get("rate")?.as_i64()?;
    let prompt = meta.get("transcribe")?.get("prompt")?.as_array()?.len() as i64;
    Some(prompt + 32 + 16 * seconds + 1)
}

/// Every program whose decoder reads a memory lane beside its tokens
/// states the context it serves: a checkpoint's config bounds a decoder's
/// positions alone, and read as the context it held not even the memory of
/// a clip (Whisper's 1500 rows against 448, Moonshine's against 194). The
/// memory and the decoder's tokens each fill a set of their own, so where
/// the program fixes its largest memory (Whisper's window), the context
/// holds the larger of it and the tokens the route asks of that window.
/// Where its clips' memory is bounded by the longest clip its release
/// hears, that bound is the program's to state, and the context's to
/// hold, with it.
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
        if let Some(rows) = fixed_rows(stem) {
            let tokens = route_tokens(&meta).unwrap_or(0);
            assert!(
                context >= rows.max(tokens),
                "`{stem}` serves {context}: its memory of {rows} rows and its \
                 decoder's {tokens} tokens each fill a set"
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
