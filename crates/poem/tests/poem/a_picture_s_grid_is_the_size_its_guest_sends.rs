//! A voxel input stating its `grid` takes a picture of that size alone, so
//! the grid must be the size its guest sends: at every size of every
//! program stating one, the size its meta gives the guest (an `image`'s
//! crop or resize, cut to its whole `patch`es where it states them, a
//! `detection`'s `size`, a `frame`, a `gaussians`' `picture`, a chat
//! `picture`'s `fixed` frame), or, where its meta names none, the size its
//! example resizes to (`SIDE`, SAM 2's). An input that takes a map of
//! the picture's patches, not the picture (a depth head's), states that
//! many of them. A grid derived otherwise
//! refuses every picture: siglip2 so400m's guest resizes to 384 and cuts
//! the 6 pixels its stem never reads, sending 378.

use std::path::{Path, PathBuf};

use poem::Platform;
use poem::star::{Knobs, Program, Source};
use serde_json::Value as Json;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The entries of `models/` with an input stating a grid.
fn stating_a_grid() -> Vec<String> {
    let mut entries: Vec<String> = std::fs::read_dir(root().join("models"))
        .unwrap()
        .filter_map(|f| {
            let path = f.unwrap().path();
            let text = std::fs::read_to_string(&path).ok()?;
            let states = text
                .lines()
                .any(|line| line.contains(".input(") && line.contains("grid = ["));
            states.then(|| path.file_name()?.to_str().map(str::to_string))?
        })
        .collect();
    entries.sort();
    entries
}

/// The side a guest that states it in its own code resizes every picture to.
fn guest_side(guest: &Path) -> u32 {
    let text = std::fs::read_to_string(guest).unwrap();
    let line = text
        .lines()
        .find(|line| line.starts_with("const SIDE: u32 = "))
        .expect("the guest states its `SIDE`");
    line["const SIDE: u32 = ".len()..]
        .trim_end_matches(';')
        .parse()
        .unwrap()
}

/// The `[h, w]` the guest of `entry` sends a picture at.
fn sent(entry: &str, meta: &Json) -> [u32; 2] {
    let n = |v: &Json| u32::try_from(v.as_u64().expect("a size")).unwrap();
    let hw = |v: &Json| [n(&v["height"]), n(&v["width"])];
    if let Some(image) = meta.get("image") {
        let [h, w] = hw(image.get("crop").unwrap_or(&image["resize"]));
        return match image.get("patch").map(n) {
            Some(p) => [h - h % p, w - w % p],
            None => [h, w],
        };
    }
    if let Some(size) = meta.get("detection").map(|d| n(&d["size"])) {
        return [size, size];
    }
    if let Some(frame) = meta.get("frame") {
        return [n(&frame[0]), n(&frame[1])];
    }
    if let Some(gaussians) = meta.get("gaussians") {
        let side = n(&gaussians["picture"]["side"]);
        return [side, side];
    }
    if let Some(fixed) = meta.pointer("/picture/frame/fixed") {
        return hw(fixed);
    }
    match entry {
        "sam2.poem" => {
            let side = guest_side(&root().join("examples/promptable-segmentation/src/lib.rs"));
            [side, side]
        }
        _ => panic!("`{entry}` states a grid, and names no size its guest sends a picture at"),
    }
}

/// The side of a patch where input `name` takes a map of the picture's, a
/// cell a patch: an input of the `depth` heads' (its guest, the depth
/// example, sends `[h / patch, w / patch]`).
fn patch_of(meta: &Json, name: &str) -> Option<u32> {
    let depth = meta.get("depth")?;
    let mut heads = depth["heads"].as_object()?.values();
    heads
        .any(|head| head["input"] == name)
        .then(|| u32::try_from(depth["patch"].as_u64().expect("a patch")).unwrap())
}

#[test]
fn a_picture_s_grid_is_the_size_its_guest_sends() {
    let models = Source::dir(root().join("models"));
    let entries = stating_a_grid();
    assert!(entries.len() >= 6, "{entries:?}");
    for entry in &entries {
        let program = Program::open(&models, entry).unwrap_or_else(|e| panic!("{e:#}"));
        for size in program.sizes() {
            let sized = |extra: &[&str]| {
                let pairs: Vec<String> = std::iter::once(format!("size={size}"))
                    .chain(extra.iter().map(|s| s.to_string()))
                    .collect();
                let args = poem::Args::parse(pairs.iter().map(String::as_str)).unwrap();
                Program::open_with_args(&models, entry, &args)
            };
            // One layer where the program takes a depth: the grid is stated
            // before any layer.
            let program = sized(&["layers=1"])
                .or_else(|_| sized(&[]))
                .unwrap_or_else(|e| panic!("`{entry}` at `{size}`: {e:#}"));
            let meta: Json = serde_json::from_str(&program.meta()).unwrap();
            let picture = sent(entry, &meta);
            let trace = program
                .trace("m", Platform::Cuda, &Knobs::default())
                .unwrap_or_else(|e| panic!("`{entry}` at `{size}`: {e:#}"));
            let grids: Vec<(&str, [u32; 2])> = trace
                .inputs
                .iter()
                .filter_map(|input| Some((input.name.as_str(), input.grid?)))
                .collect();
            assert!(!grids.is_empty(), "`{entry}` at `{size}` states no grid");
            for (name, grid) in grids {
                let want = picture.map(|side| side / patch_of(&meta, name).unwrap_or(1));
                assert_eq!(
                    grid, want,
                    "`{entry}` at `{size}`: input `{name}` reads {grid:?}; its guest sends {want:?}"
                );
            }
        }
    }
}
