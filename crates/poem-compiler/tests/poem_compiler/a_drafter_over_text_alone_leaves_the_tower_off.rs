//! A release holding a vision tower and a drafter that drafts over text alone
//! is served without the tower, and says so, where nobody says which; asked for both, it is
//! refused by name.

use poem::Platform;
use poem::star::Knobs;

#[test]
fn a_drafter_over_text_alone_leaves_the_tower_off() {
    let traced = |entry: &str| {
        let program = crate::programs::program(entry);
        let parts = program.parts().map(str::to_string).collect::<Vec<_>>();
        let trace = program.trace(entry, Platform::Cuda, &Knobs::default());
        (
            parts,
            program.warns(),
            trace.map(drop).map_err(|why| format!("{why:#}")),
        )
    };
    for (entry, drafter, sees) in [
        ("gemma4(drafter=mtp,size=26b_a4b", "mtp", false),
        ("gemma4(drafter=dflash,size=26b_a4b", "dflash", false),
        ("qwen35(drafter=dflash,size=d9b", "dflash", false),
        ("qwen35(drafter=mtp,size=3p6_35b_a3b", "mtp", false),
        ("qwen35(drafter=mtp,size=d9b", "mtp", true),
    ] {
        let (parts, warns, trace) = traced(&format!("{entry})"));
        trace.unwrap_or_else(|why| panic!("{entry}): {why}"));
        assert!(parts.iter().any(|p| p == drafter), "{entry}): {parts:?}");
        assert_eq!(parts.iter().any(|p| p == "vision"), sees, "{entry})");
        assert_eq!(warns.is_empty(), sees, "{entry}): {warns:?}");

        let (_, _, trace) = traced(&format!("{entry},vision=true)"));
        match trace {
            Ok(()) => assert!(sees, "{entry},vision=true) is served"),
            Err(why) => assert!(!sees && why.contains("without `vision`"), "{entry}: {why}"),
        }
    }
}
