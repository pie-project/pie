//! A conversation's period is the length of the frame its model states.

use std::path::PathBuf;

use poem::meta::period_us;
use poem::star::{Program, Source};

#[test]
fn a_period_is_the_length_of_a_stated_frame() {
    let source = Source::dir(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models"));
    for (entry, args, us) in [
        ("haru.poem", &[][..], Some(133_333)),
        ("fish_realtime.poem", &["size=mini_atd"], Some(320_000)),
        ("fish_realtime.poem", &[], None),
    ] {
        let args = poem::Args::parse(args.iter().copied()).unwrap();
        let program = Program::open_with_args(&source, entry, &args)
            .unwrap_or_else(|e| panic!("{entry}: {e:#}"));
        assert_eq!(period_us(&program.meta()), us, "{entry}");
    }
}
