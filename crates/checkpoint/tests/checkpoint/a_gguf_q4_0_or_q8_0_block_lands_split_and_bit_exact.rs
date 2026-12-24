//! A GGUF Q4_0 or Q8_0 block cast to i4g32 or i8g32 lands as its codes and
//! its f16 gain, split on the host: every weight `g·(c − 2^(bits−1))` is the
//! one GGUF's own `d·q` reads, bit for bit. A Q4_1 block cast to u4g32 lands
//! as its codes, its gain and its minimum, the two in bf16.

use checkpoint::contract::{Expr, ModelContract, TensorContract};
use checkpoint::file::read::parse_metadata;
use checkpoint::plan::{CONVERT_TILE_MAP_MASK, StorageInstr, StorageTarget, TileMapKind, compile};
use checkpoint::types::{DType, Encoding, QuantScheme, QuantSpec};

const ROWS: usize = 2;
const COLS: usize = 64;
const BLOCKS: usize = ROWS * COLS / 32;

fn gguf(tensors: &[(&str, u32, Vec<u8>)]) -> Vec<u8> {
    gguf_wide(tensors, COLS as u64)
}

fn gguf_wide(tensors: &[(&str, u32, Vec<u8>)], columns: u64) -> Vec<u8> {
    const ALIGN: usize = 32;
    let mut head = Vec::new();
    head.extend_from_slice(b"GGUF");
    head.extend_from_slice(&3u32.to_le_bytes());
    head.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    head.extend_from_slice(&0u64.to_le_bytes());
    let mut data = Vec::new();
    for (name, type_id, payload) in tensors {
        head.extend_from_slice(&(name.len() as u64).to_le_bytes());
        head.extend_from_slice(name.as_bytes());
        head.extend_from_slice(&2u32.to_le_bytes());
        for dim in [columns, ROWS as u64] {
            head.extend_from_slice(&dim.to_le_bytes());
        }
        head.extend_from_slice(&type_id.to_le_bytes());
        head.extend_from_slice(&(data.len() as u64).to_le_bytes());
        data.extend_from_slice(payload);
        while !data.len().is_multiple_of(ALIGN) {
            data.push(0);
        }
    }
    while !head.len().is_multiple_of(ALIGN) {
        head.push(0);
    }
    head.extend_from_slice(&data);
    head
}

/// `BLOCKS` blocks of `bytes` code bytes, each behind a gain of its own.
fn blocks(bytes: usize, seed: u8) -> Vec<u8> {
    (0..BLOCKS)
        .flat_map(|b| {
            let gain = half::f16::from_f32(0.25 + b as f32 * 0.5).to_bits();
            let codes = (0..bytes).map(move |i| {
                (i as u8)
                    .wrapping_mul(73)
                    .wrapping_add(seed)
                    .wrapping_add(b as u8 * 29)
            });
            gain.to_le_bytes().into_iter().chain(codes)
        })
        .collect()
}

/// GGUF's own reading of a block: Q4_0 `d·(q − 8)`, element `j < 16` the
/// low nibble of byte `j`; Q8_0 `d·q`, `q` signed.
fn gguf_weights(block: &[u8], q4: bool) -> Vec<f32> {
    let d = half::f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
    (0..32)
        .map(|j| {
            let q = if q4 {
                let byte = block[2 + j % 16];
                i32::from(if j < 16 { byte & 0xF } else { byte >> 4 }) - 8
            } else {
                i32::from(block[2 + j] as i8)
            };
            d * q as f32
        })
        .collect()
}

/// Q4_1 blocks: `BLOCKS` of 16 code bytes, each behind a gain and a minimum
/// that bf16 rounds.
fn q4_1_blocks() -> Vec<u8> {
    let factor = |v: f32| half::f16::from_f32(v).to_le_bytes();
    (blocks(16, 0x51).as_chunks::<18>().0.iter().enumerate())
        .flat_map(|(b, block)| {
            let gain = factor(0.1003 + b as f32 * 0.37);
            let least = factor(-1.707 - b as f32 * 0.91);
            [&gain[..], &least[..], &block[2..]].concat()
        })
        .collect()
}

#[test]
fn a_gguf_q4_1_block_lands_split_as_u4g32() {
    let dir = tempfile::tempdir().expect("a scratch directory");
    let blocks = q4_1_blocks();
    let file = gguf(&[("q", 3, blocks.clone())]);
    std::fs::write(dir.path().join("model.gguf"), file).expect("the checkpoint is written");
    let shape = vec![ROWS as i64, COLS as i64];
    let contract = |group_size| {
        let Encoding::Quant(u4) = spec(QuantScheme::MlxAffineU4, 4) else {
            unreachable!("a quantized encoding");
        };
        let to = Encoding::Quant(QuantSpec { group_size, ..u4 });
        let read = Expr::src("q").cast(to.clone());
        ModelContract {
            alignment: 256,
            tensors: vec![TensorContract::new("w", read, shape.clone(), to)],
            groups: Vec::new(),
            factors: Default::default(),
        }
    };
    let metadata = parse_metadata(dir.path()).expect("the checkpoint reads");
    let target = StorageTarget {
        tile_map_mask: CONVERT_TILE_MAP_MASK,
        ..StorageTarget::default()
    };
    assert!(
        compile(&metadata, &contract(64), target.clone()).is_err(),
        "two blocks share no factor"
    );
    let plan = compile(&metadata, &contract(32), target).expect("the contract compiles");
    let landed = checkpoint::executor::Execution::new(&plan, dir.path())
        .run()
        .expect("the plan executes");
    let plane = |name: &str| &landed.tensors[name];
    let factors = |name: &str| -> Vec<f32> {
        (plane(name).as_chunks::<2>().0.iter())
            .map(|b| half::bf16::from_le_bytes(*b).to_f32())
            .collect()
    };
    let (codes, scales, least) = (plane("w"), factors("w.scales"), factors("w.biases"));
    assert_eq!(codes.len(), ROWS * COLS / 2);
    for (at, block) in blocks.as_chunks::<20>().0.iter().enumerate() {
        let stored = |i: usize| half::f16::from_le_bytes([block[i], block[i + 1]]).to_f32();
        let once = |v: f32| half::bf16::from_f32(v).to_f32();
        assert_eq!((scales[at], least[at]), (once(stored(0)), once(stored(2))));
        for j in 0..32 {
            let byte = block[4 + j % 16];
            let q = if j < 16 { byte & 0xF } else { byte >> 4 };
            let held = codes[at * 16 + j / 2] >> (4 * (j % 2)) & 0xF;
            assert_eq!(held, q, "block {at}, weight {j}");
        }
    }
}

/// One Q4_K block of 256 weights cast to u4g32: each code as GGUF reads it,
/// each group's scale and minimum the unit times its six bits, rounded once.
#[test]
fn a_gguf_q4_k_block_lands_split_as_u4g32() {
    let dir = tempfile::tempdir().expect("a scratch directory");
    let mut blocks = Vec::new();
    for (b, units) in [(0.0123f32, 0.0457f32), (0.00071, 0.0019)]
        .iter()
        .enumerate()
    {
        blocks.extend(half::f16::from_f32(units.0).to_le_bytes());
        blocks.extend(half::f16::from_f32(units.1).to_le_bytes());
        blocks.extend((0..140u8).map(|i| i.wrapping_mul(97).wrapping_add(b as u8 * 41)));
    }
    let file = gguf_wide(&[("q", 12, blocks.clone())], 256);
    std::fs::write(dir.path().join("model.gguf"), file).expect("the checkpoint is written");
    let to = spec(QuantScheme::MlxAffineU4, 4);
    let contract = ModelContract {
        alignment: 256,
        tensors: vec![TensorContract::new(
            "w",
            Expr::src("q").cast(to.clone()),
            vec![ROWS as i64, 256],
            to,
        )],
        groups: Vec::new(),
        factors: Default::default(),
    };
    let metadata = parse_metadata(dir.path()).expect("the checkpoint reads");
    let target = StorageTarget {
        tile_map_mask: CONVERT_TILE_MAP_MASK,
        ..StorageTarget::default()
    };
    let plan = compile(&metadata, &contract, target).expect("the contract compiles");
    let landed = checkpoint::executor::Execution::new(&plan, dir.path())
        .run()
        .expect("the plan executes");
    let factor = |name: &str, at: usize| {
        let bytes = &landed.tensors[name][2 * at..][..2];
        half::bf16::from_le_bytes([bytes[0], bytes[1]]).to_f32()
    };
    for (row, block) in blocks.as_chunks::<144>().0.iter().enumerate() {
        let unit = |i: usize| half::f16::from_le_bytes([block[i], block[i + 1]]).to_f32();
        let once = |v: f32| half::bf16::from_f32(v).to_f32();
        // ggml's `kmask` reading of the twelve bytes: scales, then minimums.
        let word = |i: usize| u32::from_le_bytes(block[4 + 4 * i..][..4].try_into().unwrap());
        let (a, b, c) = (word(0), word(1), word(2));
        let sixes = [
            a & 0x3f3f_3f3f,
            (c & 0x0f0f_0f0f) | (((a >> 6) & 0x0303_0303) << 4),
            b & 0x3f3f_3f3f,
            ((c >> 4) & 0x0f0f_0f0f) | (((b >> 6) & 0x0303_0303) << 4),
        ];
        let six = |i: usize| f32::from(sixes[i / 4].to_le_bytes()[i % 4]);
        for g in 0..8 {
            let at = row * 8 + g;
            assert_eq!(factor("w.scales", at), once(unit(0) * six(g)), "scale {at}");
            assert_eq!(
                factor("w.biases", at),
                once(-(unit(2) * six(8 + g))),
                "minimum {at}"
            );
        }
        for j in 0..256 {
            let byte = block[16 + j / 64 * 32 + j % 32];
            let q = if j % 64 < 32 { byte & 0xF } else { byte >> 4 };
            let held = landed.tensors["w"][row * 128 + j / 2] >> (4 * (j % 2)) & 0xF;
            assert_eq!(held, q, "row {row}, weight {j}");
        }
    }
}

fn landed_weights(codes: &[u8], gains: &[u8], bits: u32) -> Vec<f32> {
    let per_byte = (8 / bits) as usize;
    let mask = ((1u16 << bits) - 1) as u8;
    (0..ROWS * COLS)
        .map(|i| {
            let code = (codes[i / per_byte] >> ((i % per_byte) as u32 * bits)) & mask;
            let at = i / 32 * 2;
            let gain = half::f16::from_bits(u16::from_le_bytes([gains[at], gains[at + 1]]));
            gain.to_f32() * (f32::from(code) - (1 << (bits - 1)) as f32)
        })
        .collect()
}

fn spec(scheme: QuantScheme, bits: u8) -> Encoding {
    Encoding::Quant(QuantSpec {
        scheme,
        logical_dtype: DType::Bf16,
        bits_per_element: bits,
        group_size: 32,
        channel_axis: None,
    })
}

#[test]
fn a_gguf_q4_0_or_q8_0_block_lands_split_and_bit_exact() {
    let dir = tempfile::tempdir().expect("a scratch directory");
    let (q4, q8) = (blocks(16, 0x3c), blocks(32, 0xa5));
    std::fs::write(
        dir.path().join("model.gguf"),
        gguf(&[("q4", 2, q4.clone()), ("q8", 8, q8.clone())]),
    )
    .expect("the checkpoint is written");

    let shape = vec![ROWS as i64, COLS as i64];
    let (i4, i8) = (spec(QuantScheme::Int4B8, 4), spec(QuantScheme::Int8B128, 8));
    let contract = ModelContract {
        alignment: 256,
        tensors: vec![
            TensorContract::new("w4", Expr::src("q4").cast(i4.clone()), shape.clone(), i4),
            TensorContract::new("w8", Expr::src("q8").cast(i8.clone()), shape, i8),
        ],
        groups: Vec::new(),
        factors: Default::default(),
    };
    let metadata = parse_metadata(dir.path()).expect("the checkpoint reads");
    // The split runs where an import lands its artifact.
    let target = StorageTarget {
        tile_map_mask: CONVERT_TILE_MAP_MASK,
        ..StorageTarget::default()
    };
    let plan = compile(&metadata, &contract, target).expect("the contract compiles");
    let splits = plan
        .instrs
        .iter()
        .filter(|instr| {
            matches!(
                instr,
                StorageInstr::TileMap {
                    kind: TileMapKind::Split,
                    ..
                }
            )
        })
        .count();
    assert_eq!(splits, 2, "each block lands by one split");
    let storage = checkpoint::executor::Execution::new(&plan, dir.path())
        .run()
        .expect("the plan executes");

    for (name, source, bits) in [("w4", &q4, 4u32), ("w8", &q8, 8)] {
        let id = plan.tensors.iter().find(|d| d.name == name).unwrap().id;
        let attachment = plan
            .attachments
            .iter()
            .find(|a| a.tensor == id)
            .expect("the codes are paired with their gains");
        let gains_name = &plan
            .tensors
            .iter()
            .find(|d| d.id == attachment.scale_tensor)
            .unwrap()
            .name;
        let (codes, gains) = (&storage.tensors[name], &storage.tensors[gains_name]);
        assert_eq!(codes.len(), ROWS * COLS * bits as usize / 8);
        let stored: Vec<u8> = source
            .chunks_exact(source.len() / BLOCKS)
            .flat_map(|b| [b[0], b[1]])
            .collect();
        assert_eq!(*gains, stored, "{name}'s gains are the blocks' own");
        let want: Vec<f32> = source
            .chunks_exact(source.len() / BLOCKS)
            .flat_map(|b| gguf_weights(b, bits == 4))
            .collect();
        let got = landed_weights(codes, gains, bits);
        let differ = want
            .iter()
            .zip(&got)
            .filter(|(w, g)| w.to_bits() != g.to_bits())
            .count();
        assert_eq!(
            differ, 0,
            "{name}: {differ} weights read otherwise than GGUF's"
        );
    }
}
