//! The prologue every windowed launch goes through (`window.cuh`, and
//! `window.h`, ROCm's copy of it) cuts a body's pointers as an array is
//! sliced, at every first row, count and width of a small plane: compiled for
//! the host, for it is plain integer arithmetic. No device.

use std::process::Command;

const CUDA: &str = include_str!("../../../../kernels/cuda/include/window.cuh");
const ROCM: &str = include_str!("../../../../kernels/rocm/include/window.h");

const WALK: &str = r#"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#define __device__
#define __forceinline__ inline
#include "window.h"
using namespace pie;

static void check(bool ok, const char* what, int line) {
    if (!ok) { std::printf("line %d: %s\n", line, what); std::exit(1); }
}
#define CHECK(x) check(x, #x, __LINE__)

// What a body is told, kept to compare.
struct Told { Live live{false, 0, 0}; int* row; const int* lane; int* none; int plain; } told;
static void body(Live live, int* row, const int* lane, int* none, int plain) {
    told = {live, row, lane, none, plain};
}
// A launch over `n` items as a kernel's threads walk it.
static void twice(Live live, int* y, const int* x, unsigned long long n, int width) {
    for (unsigned long long i = 0; i < n; ++i) {
        if (live.past<unsigned long long>(i, width)) return;
        y[i] = 2 * x[i];
    }
}
// A struct of planes says how each lies; one of none is `whole`.
struct Planes {
    int* rows;
    const int* ids;
    int pieces;
    Planes cut(const Cut& at) const { return {at(by_rows(rows, 3)), at(by_lanes(ids, pieces)), pieces}; }
};
struct Plain { int* rows; };
static Planes cut_planes;
static Plain cut_plain;
static void planes(Live, Planes of, Plain plain) {
    cut_planes = of;
    cut_plain = plain;
}
static FireWindow over(const unsigned* words) {
    FireWindow win;
    std::memcpy(static_cast<void*>(&win), &words, sizeof win);
    return win;
}

int main() {
    const unsigned R = 9;
    static int plane[R * 5], lanes[R * 5];
    for (unsigned width = 1; width <= 5; ++width)
        for (unsigned first = 0; first < R; ++first)
            for (unsigned rows = 0; first + rows <= R; ++rows)
                for (unsigned lane0 = 0; lane0 < R; ++lane0) {
                    alignas(8) const unsigned words[4] = {rows, first, R - lane0, lane0};
                    windowed<&body>(over(words), by_rows(plane, width),
                                    by_lanes<const int>(lanes, width), by_rows<int>(nullptr, width), 7);
                    CHECK(told.row == plane + first * width);
                    CHECK(told.lane == lanes + lane0 * width);
                    CHECK(told.none == nullptr && told.plain == 7);
                    windowed<&planes>(over(words), Planes{plane, lanes, 2}, whole(Plain{plane}));
                    CHECK(cut_planes.rows == plane + first * 3 && cut_planes.pieces == 2);
                    CHECK(cut_planes.ids == lanes + lane0 * 2 && cut_plain.rows == plane);
                    CHECK(told.live.rows_or(1000) == rows);
                    CHECK(told.live.rows(R) == rows && told.live.rows(2 * R, 2) == 2 * rows);
                    CHECK(told.live.lanes(R) == R - lane0 && told.live.lanes(0) == 0);
                    for (unsigned long long i = 0; i < R * width; ++i)
                        CHECK(told.live.past<unsigned long long>(i, width) == (i / width >= rows));

                    // Against the same rows sliced: these written, no other.
                    int x[R * 5], y[R * 5], want[R * 5];
                    for (unsigned i = 0; i < R * width; ++i) {
                        x[i] = int(3 * i + 1);
                        y[i] = -1;
                        const unsigned row = i / width;
                        want[i] = row >= first && row < first + rows ? 2 * x[i] : -1;
                    }
                    windowed<&twice>(over(words), by_rows(y, width), by_rows<const int>(x, width),
                                     (unsigned long long)(R - first) * width, int(width));
                    CHECK(std::memcmp(y, want, sizeof(int) * R * width) == 0);
                }
    // A launch the host cut: its pointers as they are, its own extent live.
    windowed<&body>(over(nullptr), by_rows(plane, 3), by_lanes<const int>(lanes), by_rows<int>(nullptr, 3), 1);
    CHECK(told.row == plane && told.lane == lanes && told.none == nullptr);
    CHECK(told.live.rows(R) == R && told.live.lanes(R) == R && !told.live.past(1000000));
    // Rows past 2^32 items.
    alignas(8) const unsigned far[4] = {1, 3000000000u, 1, 0};
    windowed<&body>(over(far), by_rows(plane, 8), by_lanes<const int>(lanes), by_rows<int>(nullptr, 1), 0);
    CHECK((const char*)told.row - (const char*)plane == 3000000000ll * 8 * 4);
    std::puts("ok");
}
"#;

#[test]
fn a_window_is_cut_in_one_place_as_an_array_is_sliced() {
    assert_eq!(CUDA, ROCM, "one prologue for both");
    let dir = tempfile::tempdir().expect("a scratch directory");
    let (source, built) = (dir.path().join("walk.cpp"), dir.path().join("walk"));
    std::fs::write(dir.path().join("window.h"), ROCM).expect("the prologue is laid");
    std::fs::write(&source, WALK).expect("the walk is laid");
    let compiled = Command::new("c++")
        .args(["-std=c++17", "-O1", "-o"])
        .args([&built, &source])
        .output();
    let Ok(compiled) = compiled else {
        eprintln!("not asked: no c++ here");
        return;
    };
    let told = |out: &std::process::Output| {
        let (said, why) = (&out.stdout, &out.stderr);
        String::from_utf8_lossy(said).into_owned() + &String::from_utf8_lossy(why)
    };
    assert!(compiled.status.success(), "{}", told(&compiled));
    let walked = Command::new(&built).output().expect("it runs");
    assert!(walked.status.success(), "{}", told(&walked));
}

/// The kernels that read a window's first row or lane themselves, how many
/// lines of each do, and why its pointers cannot come to it cut.
const READ_THEIR_OWN: [(&str, usize, &str); 13] = [
    (
        "cuda/attn/fa2.cu",
        6,
        "it plans: later kernels read the first row or lane it writes",
    ),
    (
        "cuda/attn/paged.cu",
        2,
        "it plans: later kernels read the first row or lane it writes",
    ),
    (
        "cuda/attn/prefill_sm100.cu",
        2,
        "it finds its rows through the fire's own table of lanes",
    ),
    (
        "cuda/attn/prefill_sm90.cu",
        1,
        "it finds its rows through the fire's own table of lanes",
    ),
    (
        "cuda/attn/ragged.cu",
        1,
        "it plans: later kernels read the first row or lane it writes",
    ),
    (
        "cuda/elemwise/hc.cu",
        1,
        "a row's exponent atoms lie by its own number",
    ),
    (
        "cuda/elemwise/hc_sm100.cu",
        1,
        "a row's exponent atoms lie by its own number",
    ),
    (
        "cuda/linear/act_quant.cu",
        1,
        "`rmsnorm_act_quant_e4m3` lands scales interleaved across 128 rows",
    ),
    (
        "cuda/linear/moe/mega_sm100.cu",
        1,
        "it reads `moe_route_order`'s list, which names the fire's own rows",
    ),
    (
        "cuda/linear/moe/route.cu",
        2,
        "`moe_route_order` and its scan list the fire's own rows for kernels bound whole",
    ),
    (
        "rocm/attn/mla.hip",
        2,
        "`latent_gather`: its window lies in its block of parameters",
    ),
    (
        "rocm/attn/paged_k1.hip",
        6,
        "they plan, or fold by such a plan",
    ),
    (
        "rocm/linear/quant.hip",
        2,
        "`moe_route_order` and its span scatter list the fire's own rows",
    ),
];

/// The folders whose kernels still read their windows themselves.
const TO_SWEEP: [&str; 2] = ["collective", "runtime"];

/// No kernel but those named reads a window's first row or lane: a body gets
/// its pointers cut ([`CUDA`]).
#[test]
fn no_kernel_but_those_named_reads_a_first_row() {
    let kernels = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../kernels");
    let reads = |line: &str| {
        let line = line.split("//").next().unwrap_or_default();
        ["win[1]", "win[3]", "win->row_offset", "win->lane_offset"]
            .iter()
            .chain(&["window.plane(", "window.lane("])
            .any(|word| line.contains(word))
            || line.contains("Window") && line.contains("win}")
    };
    let mut wrong = Vec::new();
    let mut seen = 0;
    let mut dirs = vec![kernels.join("cuda"), kernels.join("rocm")];
    while let Some(dir) = dirs.pop() {
        for entry in std::fs::read_dir(&dir).expect("the kernels are here") {
            let path = entry.expect("an entry").path();
            let name = path.strip_prefix(&kernels).expect("under it");
            let name = name.to_str().expect("a plain name").to_owned();
            let folder = name.split('/').nth(1).unwrap_or_default();
            if path.is_dir() {
                dirs.extend((!TO_SWEEP.contains(&folder)).then_some(path));
                continue;
            }
            // (the shared headers go with the last folder that reads them, and a
            // pack is no kernel)
            if matches!(folder, "include" | "prim") || name.ends_with(".poem") {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&path) else {
                continue;
            };
            let found = text.lines().filter(|line| reads(line)).count();
            let named = READ_THEIR_OWN.iter().find(|(at, ..)| *at == name);
            seen += usize::from(named.is_some());
            if found != named.map_or(0, |(_, lines, _)| *lines) {
                wrong.push(format!("{name}: {found} lines read a first row"));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    assert_eq!(seen, READ_THEIR_OWN.len(), "a file named is gone");
}
