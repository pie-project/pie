//! A gemma miniature cut to fewer layers than its shared tail begins at
//! (a checkpoint stating a shallower depth, as a catalog walk over another
//! model's snapshot cuts every miniature) traces on the backends that read
//! a readout row as its token: the fold never reaches the tail, so its rows
//! are read out unsplit.

use poem::Platform;
use poem::star::Knobs;

#[test]
fn a_miniature_cut_short_of_its_shared_tail_traces() {
    for (entry, layers) in [
        ("gemma4(layers=30,size=e4b,vision=false)", 24),
        ("gemma4(size=e2b)", 6),
    ] {
        let program = crate::programs::program(entry);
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
