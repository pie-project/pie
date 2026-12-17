//! A gemma miniature cut to fewer layers than its shared tail begins at
//! (a checkpoint stating a shallower depth, as a catalog walk over another
//! model's snapshot cuts every miniature) traces on the backends that read
//! a readout row as its token: the fold never reaches the tail, so its rows
//! are read out unsplit.

use poem::Platform;
use poem::star::{Knobs, Program, Source};

#[test]
fn a_miniature_cut_short_of_its_shared_tail_traces() {
    let models = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let source = Source::dir(&models);
    for (entry, layers) in [("gemma4_e4b_mini_l30.poem", 24), ("gemma4_e2b.poem", 6)] {
        let program = Program::open(&source, entry).unwrap_or_else(|why| panic!("{why:#}"));
        let knobs = Knobs {
            layers: Some(layers),
            ..Knobs::default()
        };
        for platform in [Platform::Metal, Platform::Xla] {
            program
                .trace(entry, platform, &knobs)
                .unwrap_or_else(|why| {
                    panic!("{entry} at {layers} layers on {platform:?}: {why:#}")
                });
        }
    }
}
