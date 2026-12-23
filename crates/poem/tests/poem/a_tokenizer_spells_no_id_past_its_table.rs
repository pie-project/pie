//! A tokenizer's ids are rows of the token table its program gathers the
//! lanes' tokens from: every id it spells, and every special it pins, below
//! the table's rows. A release's tokenizer file spelling a token past them
//! that the release never embeds (PaliGemma's `<image>` beside pi0's
//! table, which its release fills with a picture's rows instead;
//! nemotron_asr's `<blank>`, past its decoder's blank at `blank_token_id`)
//! is no id of the model's, and its spec states none.

use std::path::PathBuf;

use poem::Platform;
use poem::star::{Knobs, Program, Source};
use poem_ir::{Def, Gather, Operation, RuntimeInput};

#[test]
fn a_tokenizer_spells_no_id_past_its_table() {
    let source = Source::dir(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models"));
    for entry in ["pi0.poem", "nemotron_asr.poem"] {
        let program = Program::open(&source, entry).unwrap_or_else(|e| panic!("{e:#}"));
        let trace = program
            .trace("m", Platform::Cuda, &Knobs::default())
            .unwrap_or_else(|e| panic!("{entry}: {e:#}"));
        let rows = (trace.nodes.iter())
            .filter_map(|node| match &node.op {
                Operation::Gather(Gather::Embed { ids, vocab, .. })
                    if trace.values[ids.0 as usize].def == Def::Input(RuntimeInput::Tokens) =>
                {
                    Some(*vocab)
                }
                _ => None,
            })
            .max()
            .expect("it gathers its tokens");
        let (spec, _) = &program.tokenizers()["tokenizer"];
        assert!(
            spec.vocab <= rows,
            "{entry}: {} ids, {rows} rows",
            spec.vocab
        );
        for (token, &id) in &spec.specials {
            assert!(id < rows, "{entry}: {token:?} at {id}, past {rows} rows");
        }
    }
}
