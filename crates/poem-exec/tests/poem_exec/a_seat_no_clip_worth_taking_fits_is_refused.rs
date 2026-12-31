use poem_exec::feeds::{context_beside, refuses_clips};
use poem_ir::RowCount;

/// A program given its clips is refused a load that seats under a sixteenth of
/// the most it states, or under the whole where every clip is padded to it; one
/// that draws, or an input of a default size, is served what is seated. Of a
/// sound stated in many minutes half a minute is enough, and five seconds of one
/// the program speaks.
#[test]
fn a_seat_no_clip_worth_taking_fits_is_refused() {
    let input = |name: &str, default| poem_ir::GuestInput {
        rows: Some(RowCount::Most(384_000)),
        name: name.into(),
        default,
        grid: None,
        behind: false,
    };
    let inputs = [input("mel", None), input("latents", Some(4096))];
    let given = poem_ir::Facts::default();
    let refused =
        |facts: &poem_ir::Facts, seat| refuses_clips(facts, &inputs, &[(0, seat), (1, 512)]);
    assert_eq!(refused(&given, 24_000), None);
    let why = refused(&given, 512).expect("refused");
    assert!(
        why.contains("`mel` 512 voxels a lane of the 384000 voxels"),
        "{why}"
    );
    // (its frames of 128 bands, a hundred a second)
    let heard = poem_ir::Facts {
        seconds: vec![(0, 12_800)],
        ..poem_ir::Facts::default()
    };
    let why = refused(&heard, 20_000).expect("refused");
    assert!(
        why.contains("`mel` 1.5 s of sound a lane of the 30.0 s"),
        "{why}"
    );
    assert!(!why.contains("latents"), "{why}");
    let hour = [poem_ir::GuestInput {
        rows: Some(RowCount::Most(3600 * 12_800)),
        ..input("mel", None)
    }];
    let heard = |seconds: u64| refuses_clips(&heard, &hour, &[(0, seconds * 12_800)]);
    assert_eq!(heard(30), None);
    assert!(heard(29).is_some());
    let speaks = poem_ir::Facts {
        speaks: true,
        seconds: vec![(0, 40)],
        ..poem_ir::Facts::default()
    };
    let frames = [poem_ir::GuestInput {
        rows: Some(RowCount::Most(25_600)),
        ..input("aligned", None)
    }];
    let spoken = |seat: u64| refuses_clips(&speaks, &frames, &[(0, seat)]);
    assert_eq!(spoken(200), None);
    assert!(spoken(17).is_some_and(|why| why.contains("five seconds")));
    let padded = poem_ir::Facts {
        whole_clips: true,
        ..poem_ir::Facts::default()
    };
    assert!(refused(&padded, 383_999).is_some());
    assert_eq!(refused(&padded, 384_000), None);
    let draws = poem_ir::Facts {
        draws: true,
        ..poem_ir::Facts::default()
    };
    assert_eq!(refused(&draws, 512), None);
}

/// A declared context stays where every clip is whole beside it, is cut to
/// about what leaves them whole where none is, and no further than its least.
#[test]
fn a_declared_context_gives_of_its_length_to_a_clip() {
    let served = |context: u32, most: u32| {
        let short = |at: u32| Ok::<_, ()>(at > most);
        context_beside(context, 16, short).unwrap()
    };
    assert_eq!(served(262_144, 262_144), 262_144);
    let cut = served(262_144, 100_000);
    assert!((83_000..=100_000).contains(&cut) && cut % 16 == 0, "{cut}");
    assert_eq!(served(262_144, 100), 4096);
    assert_eq!(served(2048, 100), 2048, "no longer than the least");
}
