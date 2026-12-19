//! Ternary-Bonsai's RHT sign diagonals land in its contract value for value:
//! the program's GGUF import decodes the GGUF's `prism.hadamard.sign_{widths,
//! values}` metadata into three constant tensors, keyed by width, identical to
//! the PrismML llama.cpp fork's loaded sign arrays.
//!
//! `bonsai/rht_signs.packed` is the fork's decode of the real
//! `Ternary-Bonsai-2-27B-PTQ1_0.gguf`: all 28672 signs, bit-packed LSB-first
//! (1 is +1, 0 is -1), the widths 5120, 6144 and 17408 concatenated in that
//! order. A GGUF stating that table, and naming without holding every tensor
//! the import reads, must land each sign constant equal to it; a table the
//! Bonsai rotation cannot use is refused. Loyal 6GB states the same table
//! signed after the Hadamard (`explicit-post`), which only its size reads.

use std::collections::BTreeMap;

use crate::sparse_gguf::{Kv, Scratch, reads_by};

const WIDTH_HIDDEN: u32 = 5120;
const WIDTH_SSM_OUT: u32 = 6144;
const WIDTH_FFN_DOWN: u32 = 17408;
const BONSAI_SIGN_WIDTHS: [u32; 3] = [WIDTH_HIDDEN, WIDTH_SSM_OUT, WIDTH_FFN_DOWN];

/// The value-for-value oracle: the fork's 28672 loaded signs, bit-packed.
const PACKED: &[u8] = include_bytes!("../bonsai/rht_signs.packed");
const TOTAL: usize = 28672;

/// Unpack the committed oracle into the three `±1` vectors, keyed by width, in
/// the stored width order.
fn oracle() -> BTreeMap<u32, Vec<i8>> {
    assert_eq!(
        PACKED.len(),
        TOTAL.div_ceil(8),
        "packed fixture is 3584 bytes"
    );
    let mut bits = Vec::with_capacity(TOTAL);
    for i in 0..TOTAL {
        let bit = (PACKED[i / 8] >> (i % 8)) & 1;
        bits.push(if bit == 1 { 1i8 } else { -1i8 });
    }
    let mut out = BTreeMap::new();
    let mut off = 0usize;
    for w in BONSAI_SIGN_WIDTHS {
        let span = w as usize;
        out.insert(w, bits[off..off + span].to_vec());
        off += span;
    }
    assert_eq!(off, TOTAL, "widths tile the oracle exactly");
    out
}

/// The Bonsai GGUF metadata stating the sign table `widths` / `values` over
/// Hadamard blocks of `block`, signed as `mode` says.
fn table(block: u32, widths: &[u32], values: &[i8]) -> Vec<(&'static str, Kv)> {
    stated("explicit", block, widths, values)
}

fn stated(mode: &str, block: u32, widths: &[u32], values: &[i8]) -> Vec<(&'static str, Kv)> {
    vec![
        ("general.architecture", Kv::Str("qwen35".into())),
        ("prism.hadamard.gdn_v_grouped", Kv::Bool(true)),
        ("prism.hadamard.sign_mode", Kv::Str(mode.into())),
        ("prism.hadamard.block_size", Kv::U32(block)),
        (
            "prism.hadamard.sign_widths",
            Kv::I32s(widths.iter().map(|&w| w as i32).collect()),
        ),
        (
            "prism.hadamard.sign_values",
            Kv::I32s(values.iter().map(|&v| i32::from(v)).collect()),
        ),
    ]
}

/// The deployment the signs are read by: Bonsai 2.5's program over its
/// release's own ternary blocks.
const DEPLOYMENT: &str = "qwen36_bonsai(size=27b_2p5)-ptq1_0-kv-bf16";

/// Loyal 6GB's: the same trunk signed after the Hadamard.
const LOYAL: &str = "qwen36_bonsai(size=27b_loyal)-ptq1_0-kv-bf16";

/// What [`DEPLOYMENT`] reads of a GGUF stating `kvs`.
fn reads(scratch: &Scratch, kvs: &[(&str, Kv)]) -> Vec<String> {
    reads_as(DEPLOYMENT, scratch, kvs)
}

fn reads_as(deployment: &str, scratch: &Scratch, kvs: &[(&str, Kv)]) -> Vec<String> {
    let deployment = poem_compiler::testing::deployment(deployment);
    reads_by(&scratch.0, "bonsai-signs", kvs, |src| {
        deployment.contract(src, poem::Platform::Metal)
    })
}

/// The `±1` values of the bf16 constant the recorded read of `weight` lands.
fn landed(log: &[String], weight: &str) -> Vec<i8> {
    let read = log
        .iter()
        .find(|r| r.contains(&format!("name: \"{weight}\"")))
        .unwrap_or_else(|| panic!("no read of `{weight}`"));
    let bytes = &read[read.find("bytes: [").expect("a constant's bytes") + 8..];
    let bytes: Vec<u8> = bytes[..bytes.find(']').unwrap()]
        .split(", ")
        .map(|b| b.parse().unwrap())
        .collect();
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| match u16::from_le_bytes(*b) {
            0x3F80 => 1,
            0xBF80 => -1,
            other => panic!("`{weight}` holds {other:#06x}, not a bf16 ±1"),
        })
        .collect()
}

#[test]
fn the_contract_carries_the_forks_signs_value_for_value() {
    let scratch = Scratch::new("bonsai-signs");
    carries_the_oracle(&reads(
        &scratch,
        &table(1024, &BONSAI_SIGN_WIDTHS, &values()),
    ));
}

/// Loyal's signs, stated `explicit-post`, land as Bonsai's do; Bonsai's
/// size refuses such a table, and Loyal's one signed before the Hadamard.
#[test]
fn loyal_reads_the_table_signed_after_the_hadamard() {
    let scratch = Scratch::new("loyal-signs");
    let post = stated("explicit-post", 1024, &BONSAI_SIGN_WIDTHS, &values());
    carries_the_oracle(&reads_as(LOYAL, &scratch, &post));
    let pre = table(1024, &BONSAI_SIGN_WIDTHS, &values());
    for (deployment, kvs) in [(DEPLOYMENT, &post), (LOYAL, &pre)] {
        let refused = std::panic::catch_unwind(|| reads_as(deployment, &scratch, kvs));
        assert!(refused.is_err(), "`{deployment}` read a table not its own");
    }
}

fn values() -> Vec<i8> {
    let oracle = oracle();
    BONSAI_SIGN_WIDTHS
        .iter()
        .flat_map(|w| oracle[w].iter().copied())
        .collect()
}

fn carries_the_oracle(log: &[String]) {
    let oracle = oracle();
    let mut checked = 0;
    for width in BONSAI_SIGN_WIDTHS {
        let bank = match width {
            5120 => "bonsai.hidden",
            6144 => "bonsai.ssm",
            17408 => "bonsai.ffn_down",
            other => panic!("no Bonsai sign bank is {other} wide"),
        };
        let signs = landed(log, bank);
        assert_eq!(
            signs, oracle[&width],
            "width {width}: signs differ from the fork oracle"
        );
        checked += signs.len();
    }
    assert_eq!(checked, TOTAL, "all 28672 signs checked");
}

#[test]
fn a_table_off_the_1024_block_is_refused() {
    let values = values();
    let scratch = Scratch::new("bonsai-signs-block");
    let refused =
        std::panic::catch_unwind(|| reads(&scratch, &table(512, &BONSAI_SIGN_WIDTHS, &values)));
    assert!(
        refused.is_err(),
        "a 512-wide Hadamard block is not the Bonsai rotation's"
    );
}
