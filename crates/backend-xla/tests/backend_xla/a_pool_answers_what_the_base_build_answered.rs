//! Catalog models with random weights fired through the engine: every
//! readout of a fixed scenario, bit for bit. With `PIE_XLA_GOLDEN_DUMP=<dir>`
//! the readouts are written there (one file a model); with
//! `PIE_XLA_GOLDEN=<dir>` they are compared against what a build wrote
//! there. `PIE_XLA_WEIGHTS_HELD=1` loads told the weights are held (a
//! deployment that does not stream: nothing streams, and every program is
//! the base build's, which `PIE_XLA_DUMP` dumps show). Skipped without a
//! PJRT plugin.

use crate::common_llm::{Model, scenario};

fn file(dir: &str, name: &str) -> std::path::PathBuf {
    std::path::Path::new(dir).join(format!("{name}.bits"))
}

fn encode(readouts: &[Vec<u32>]) -> Vec<u8> {
    let mut out = Vec::new();
    for r in readouts {
        out.extend_from_slice(&(r.len() as u32).to_le_bytes());
        for v in r {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

fn run(name: &str, layers: Option<u32>, context: u32, long: Option<u32>) {
    let Some(_device) = crate::common_dit::device() else {
        return;
    };
    let held = std::env::var("PIE_XLA_WEIGHTS_HELD").is_ok_and(|v| v == "1");
    let mut model = if held {
        Model::load_held(name, layers, context, 7)
    } else {
        Model::load(name, layers, context, 7)
    };
    let readouts = scenario(&mut model, long);
    assert!(
        readouts.iter().all(|r| !r.is_empty()),
        "{name}: every fire reads out"
    );
    let bytes = encode(&readouts);
    if let Ok(dir) = std::env::var("PIE_XLA_GOLDEN_DUMP") {
        std::fs::create_dir_all(&dir).expect("the dump directory");
        std::fs::write(file(&dir, name), &bytes).expect("the dump writes");
    }
    if let Ok(dir) = std::env::var("PIE_XLA_GOLDEN") {
        let want = std::fs::read(file(&dir, name)).expect("the golden file reads");
        assert!(
            want == bytes,
            "{name}: the readouts differ from the golden build's ({} vs {} bytes)",
            bytes.len(),
            want.len()
        );
        eprintln!("{name}: {} readouts bit-identical", readouts.len());
    }
}

#[test]
fn a_dense_model_answers_bit_for_bit() {
    run("qwen3(layers=2,size=0p6b)", None, 256, None);
}

/// The hybrids' decode conv runs as the pool's Mosaic kernel, whose output
/// differs from the base build's at the ulp (the base build's XLA folds the
/// in-projection matmul into the conv's fusion; the state lands bit for bit,
/// the top tokens agree), so these two gates compare against a dump of this
/// build.
#[test]
fn a_gated_delta_hybrid_answers_bit_for_bit() {
    run("qwen35(layers=4,size=d0p8b)", None, 256, None);
}

#[test]
fn a_wide_model_answers_bit_for_bit_past_a_tall_prompt() {
    // kv rows of whole pool rows (8 heads of 128): the tall prompt's pages
    // land by block and by the Mosaic kernel straight into the pool
    run("qwen3(size=0p6b)", Some(2), 1024, Some(700));
}

#[test]
fn a_wide_hybrid_answers_bit_for_bit() {
    // conv and delta state of real widths (6144 conv channels): the decode
    // conv by the pool's Mosaic kernel, the delta step by its own
    run("qwen35(size=d0p8b)", Some(4), 512, None);
}

#[test]
fn a_routed_model_answers_bit_for_bit() {
    run(
        "qwen3_moe(experts=16,layers=4,size=30b_a3b)",
        None,
        256,
        None,
    );
}

#[test]
fn a_windowed_model_answers_bit_for_bit_past_its_window() {
    run(
        "gemma4(layers=1,size=e4b,vision=false)",
        None,
        1024,
        Some(700),
    );
}

#[test]
fn a_windowed_sink_model_answers_bit_for_bit_past_its_window() {
    // gpt-oss: a window of 128 rows beside full attention, learned sinks
    run(
        "gpt_oss(experts=16,layers=5,size=20b)-bf16-mxfp4-kv-bf16@experts=mxfp4",
        None,
        1024,
        Some(300),
    );
}

/// Prompts a sequence, decodes two steps, then decodes on: with `park`, its
/// kv list slots and its record go to the host tier (the kv slots on to the
/// slot file and back, where the load seats one) between the steps and
/// return to fresh device slots. With `bytes`, every slot parked on the host
/// comes back through its bytes (`read_tier_slots`) written into other host
/// slots (`write_tier_slots`), as a snapshot restores. Every readout.
fn parked(name: &str, park: bool, disk: Option<&std::path::Path>, bytes: bool) -> Vec<Vec<u32>> {
    use crate::common_llm::{Refs, Seq, bits, tokens};
    use engine::Tiers;
    use engine::chunk::SlotCopy;
    use engine::transfer::MemoryDomain;
    let mut model = Model::load_with(name, None, 256, 7, disk);
    let device = model.loaded.caps.device.domain;
    let mut refs = Refs::of(&model);
    let vocab = model.vocab;
    let mut out = Vec::new();
    let mut a = Seq::new(0);
    let lane = a.lane(&model, &mut refs, tokens(1, 37, vocab));
    out.extend(model.fire(vec![lane]).iter().map(|v| bits(v)));
    a.held = 37;
    for step in 0..2u64 {
        let lane = a.lane(&model, &mut refs, tokens(10 + step, 1, vocab));
        out.extend(model.fire(vec![lane]).iter().map(|v| bits(v)));
        a.held += 1;
    }
    if park {
        let facts = model.loaded.caps.chunks.clone();
        assert!(facts.host_chunks > 0, "{name}: a host tier");
        let kv = facts.shapes[0].id;
        let copy = |model: &mut Model, shape, src, dst, slots: Vec<(u32, u32)>| {
            model
                .engine
                .copy(&SlotCopy {
                    shape,
                    src,
                    dst,
                    slots,
                    runs: Vec::new(),
                })
                .expect("the slots move");
        };
        // Out: kv slots to host refs 0.., each record shape's pieces in
        // host chunks after them.
        let host: Vec<(u32, u32)> =
            a.kv.iter()
                .enumerate()
                .map(|(i, &r)| (r, i as u32))
                .collect();
        copy(&mut model, kv, device, MemoryDomain::HostPinned, host);
        let spc = facts.shapes[0].slots_per_chunk;
        let mut chunk = (a.kv.len() as u32).div_ceil(spc);
        // Through bytes: host slots `refs` of `shape` read, zeroed, and
        // written back in reverse order (each slot's bytes at another ref);
        // the refs each slot now lies at.
        let through = |model: &mut Model, shape, refs: Vec<u32>| -> Vec<u32> {
            if !bytes {
                return refs;
            }
            let len = facts.shape(shape).expect("a fixed shape").slot_bytes as usize;
            let read = model
                .engine
                .read(&[(shape, refs.clone())])
                .expect("the host slots read");
            assert_eq!(
                read.len(),
                refs.len() * len,
                "{name}: a host slot reads as its device slot's bytes"
            );
            assert!(
                model
                    .engine
                    .write(&[(shape, refs.clone())], &read[1..])
                    .is_err(),
                "{name}: a byte count that differs is refused"
            );
            let zeros = vec![0u8; read.len()];
            model
                .engine
                .write(&[(shape, refs.clone())], &zeros)
                .expect("the host slots write");
            let again: Vec<u32> = refs.iter().rev().copied().collect();
            model
                .engine
                .write(&[(shape, again.clone())], &read)
                .expect("the host slots write");
            assert_eq!(
                model
                    .engine
                    .read(&[(shape, refs.clone())])
                    .expect("the host slots read"),
                read.chunks(len)
                    .rev()
                    .flatten()
                    .copied()
                    .collect::<Vec<u8>>(),
                "{name}: written host slots read back"
            );
            // slot i's bytes now lie at again[i]
            again
        };
        let kv_host = through(&mut model, kv, (0..a.kv.len() as u32).collect());
        let on_disk = facts.disk_chunks > 0;
        if on_disk {
            let to: Vec<(u32, u32)> = kv_host
                .iter()
                .enumerate()
                .map(|(i, &h)| (h, i as u32 + 3))
                .collect();
            copy(
                &mut model,
                kv,
                MemoryDomain::HostPinned,
                MemoryDomain::LocalDisk,
                to,
            );
        }
        let mut records = Vec::new();
        for (shape, pieces) in &a.record {
            let s = facts.shape(*shape).expect("a fixed shape");
            let base = chunk * s.slots_per_chunk;
            chunk += (pieces.len() as u32).div_ceil(s.slots_per_chunk);
            let pairs: Vec<(u32, u32)> = pieces
                .iter()
                .enumerate()
                .map(|(i, p)| (p[0], base + i as u32))
                .collect();
            copy(&mut model, *shape, device, MemoryDomain::HostPinned, pairs);
            let held = (0..pieces.len() as u32).map(|i| base + i).collect();
            records.push((*shape, through(&mut model, *shape, held)));
        }
        // In: fresh device slots.
        let fresh: Vec<u32> = (0..a.kv.len()).map(|_| refs.take(kv)).collect();
        let (from, back): (MemoryDomain, Vec<(u32, u32)>) = if on_disk {
            (
                MemoryDomain::LocalDisk,
                fresh
                    .iter()
                    .enumerate()
                    .map(|(i, &r)| (i as u32 + 3, r))
                    .collect(),
            )
        } else {
            (
                MemoryDomain::HostPinned,
                fresh.iter().zip(&kv_host).map(|(&r, &h)| (h, r)).collect(),
            )
        };
        copy(&mut model, kv, from, device, back);
        a.kv = fresh;
        for (at, (shape, held)) in records.into_iter().enumerate() {
            let fresh: Vec<u32> = held.iter().map(|_| refs.take(shape)).collect();
            let back: Vec<(u32, u32)> = held.iter().zip(&fresh).map(|(&h, &r)| (h, r)).collect();
            copy(&mut model, shape, MemoryDomain::HostPinned, device, back);
            a.record[at].1 = fresh.iter().map(|&r| [r, r]).collect();
        }
    }
    for step in 0..3u64 {
        let lane = a.lane(&model, &mut refs, tokens(20 + step, 1, vocab));
        out.extend(model.fire(vec![lane]).iter().map(|v| bits(v)));
        a.held += 1;
    }
    out
}

/// A working set parked on the host tier (its kv slots through the slot
/// file too) and restored to fresh device slots decodes on bit for bit as
/// it would have unparked (CONTRACT-BC 22).
#[test]
fn a_parked_working_set_decodes_on_as_it_would_have() {
    let Some(_device) = crate::common_dit::device() else {
        return;
    };
    let dir = std::env::temp_dir().join(format!("pie-xla-park-{}", std::process::id()));
    for name in ["qwen3(layers=2,size=0p6b)", "qwen35(layers=4,size=d0p8b)"] {
        let stayed = parked(name, false, None, false);
        let moved = parked(name, true, Some(&dir), false);
        assert!(
            stayed == moved,
            "{name}: the parked working set answers otherwise"
        );
        let snapped = parked(name, true, None, true);
        assert!(
            stayed == snapped,
            "{name}: the working set restored through its host slots' bytes answers otherwise"
        );
        eprintln!(
            "{name}: {} readouts bit-identical after park and restore",
            moved.len()
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// 64 prompts, then three decodes of all 64 lanes (a decode wide enough for
/// the page-copy kernel): every readout.
fn many_lanes(name: &str, layers: Option<u32>) -> Vec<Vec<u32>> {
    use crate::common_llm::set_knob;
    use crate::common_llm::{Refs, Seq, bits, tokens};
    set_knob("SLOTS", 64);
    set_knob("LANES", 64);
    set_knob("TOKENS", 128);
    let mut model = Model::load(name, layers, 256, 7);
    set_knob("SLOTS", 4);
    set_knob("LANES", 8);
    let vocab = model.vocab;
    let mut refs = Refs::of(&model);
    let mut seqs: Vec<Seq> = (0..64).map(Seq::new).collect();
    let mut out = Vec::new();
    for (i, seq) in seqs.iter_mut().enumerate() {
        let n = 17 + (i % 23);
        let lane = seq.lane(&model, &mut refs, tokens(i as u64, n, vocab));
        let r = model.fire(vec![lane]);
        seq.held += n as u32;
        out.push(bits(&r[0]));
    }
    for step in 0..3u32 {
        let lanes: Vec<_> = seqs
            .iter_mut()
            .enumerate()
            .map(|(i, seq)| seq.lane(&model, &mut refs, vec![(i as u32 * 31 + step) % vocab]))
            .collect();
        for r in model.fire(lanes) {
            out.push(bits(&r));
        }
        for seq in &mut seqs {
            seq.held += 1;
        }
    }
    out
}

#[test]
fn a_wide_decode_of_many_lanes_answers_bit_for_bit() {
    let Some(_device) = crate::common_dit::device() else {
        return;
    };
    let name = "qwen3(size=0p6b)";
    let bytes = encode(&many_lanes(name, Some(2)));
    let tag = "qwen3-0.6b-many";
    if let Ok(dir) = std::env::var("PIE_XLA_GOLDEN_DUMP") {
        std::fs::create_dir_all(&dir).expect("the dump directory");
        std::fs::write(file(&dir, tag), &bytes).expect("the dump writes");
    }
    if let Ok(dir) = std::env::var("PIE_XLA_GOLDEN") {
        let want = std::fs::read(file(&dir, tag)).expect("the golden file reads");
        assert!(
            want == bytes,
            "{tag}: the readouts differ from the golden build's"
        );
        eprintln!("{tag}: bit-identical");
    }
}
