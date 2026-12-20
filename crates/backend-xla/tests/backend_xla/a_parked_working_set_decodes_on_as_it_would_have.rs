//! A working set parked on the host tier and restored to fresh device slots
//! decodes on bit for bit as it would have unparked. Skipped without a PJRT
//! plugin.

use crate::common_llm::Model;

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
