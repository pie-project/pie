#![cfg(target_vendor = "apple")]

//! A kv chunk emptied by packing is handed out only once the copy out of it
//! has landed. The pool is filled with kv pages, then freed so that one
//! chunk keeps a single page another chunk has room for: the channel
//! registered next takes that chunk, and the load zeroes its ring from the
//! host, which the device's queue does not order. A copy held on the device
//! (`device::hold_next_frame`) keeps the packing's copy behind it waiting
//! meanwhile. The moved page holds what it held, byte for byte; handed out
//! before the copy landed, it held the ring's zeros.

use std::time::Duration;

use super::a_refused_lane_is_refused_alone::contract_for;
use super::a_scattered_pool_serves_the_same_logits::fixture_of;
use engine::channel::ChannelRegistration;
use engine::chunk::{SlotKind, SlotRole};
use engine::driver::DeviceDriver;
use engine::load::{Budgets, Checkpoint, LoadRequest, Residency};
use engine::transfer::KvCopy;
use engine::wire::PageKind;
use shard::vm_pool::VmPool;

#[test]
fn a_packed_kv_chunk_is_handed_out_once_copied() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    let fixture = fixture_of("qwen3-micro-text", None);
    let mut engine = backend_metal::Metal::new(Default::default(), contract_for);
    let mut info = DeviceDriver::load(
        &mut engine,
        LoadRequest {
            trace: fixture.trace.clone(),
            checkpoint: Checkpoint::Path(fixture.container.clone()),
            budgets: Budgets {
                max_lanes: 2,
                max_tokens: 16,
                buckets: vec![16],
                max_adapters: 0,
                page_size: 16,
                max_context: 64,
                context_from: Default::default(),
                slots: 2,
                max_patches: None,
                max_images: None,
                max_voxels: None,
                max_clips: None,
            },
            residency: Residency {
                device: engine::Allowance::WHOLE,
                device_kv_budget: Some(256 << 20),
                ..Residency::default()
            },
            ordinal: 0,
            frames_in_flight: 1,
            steps: Default::default(),
        },
    )
    .expect("the miniature loads");
    let device = info.device_facts.as_ref().expect("device facts").domain;
    let facts = &info.loaded.caps.chunks;
    let kv = facts
        .shapes
        .iter()
        .find(|s| {
            s.role == SlotRole::State && matches!(s.kind, SlotKind::List { window: None, .. })
        })
        .expect("a kv shape")
        .clone();
    let per_chunk = kv.slots_per_chunk;
    let rings_per_chunk = facts
        .shapes
        .iter()
        .find(|s| s.role == SlotRole::Channel)
        .expect("a channel shape")
        .slots_per_chunk;
    let mut pool = VmPool::new();
    pool.set_capabilities(info.supports_pool, info.supports_tiers);
    pool.init(facts, device, info.initial_chunk_table.take());

    // Every chunk kv's.
    let mut events = Vec::new();
    let mut pages = Vec::new();
    while pool
        .alloc_pages(
            &mut engine,
            PageKind::Kv,
            &[pages.len() as u32],
            &mut events,
        )
        .is_ok()
    {
        pages.push(pages.len() as u32);
    }
    let slots: Vec<u32> = pages
        .iter()
        .map(|&page| pool.translate_kv_page(page).expect("pinned"))
        .collect();
    // One chunk keeps the page in its first slot, where the ring goes; a
    // second has room for it; a third is left whole.
    let mut chunks: Vec<u32> = slots.iter().map(|slot| slot / per_chunk).collect();
    chunks.sort_unstable();
    chunks.dedup();
    let &[emptied, roomy, whole, ..] = chunks.as_slice() else {
        panic!("kv took {} chunks of {per_chunk} slots", chunks.len());
    };
    let kept = pages[slots
        .iter()
        .position(|&slot| slot == emptied * per_chunk)
        .expect("a page in the chunk's first slot")];
    let freed: Vec<u32> = pages
        .iter()
        .zip(&slots)
        .filter(|&(&page, &slot)| {
            (slot / per_chunk == emptied && page != kept) || slot == roomy * per_chunk
        })
        .map(|(&page, _)| page)
        .collect();
    pool.free_pages(PageKind::Kv, &freed).expect("pages free");
    let copy = |from: u32, to: u32| KvCopy {
        src: device,
        dst: device,
        src_page_ids: vec![from],
        dst_page_ids: vec![to],
        moves: Vec::new(),
        windowed: Vec::new(),
    };
    let spare = whole * per_chunk;
    let held: Vec<u8> = (0..kv.slot_bytes).map(|at| (at % 251) as u8 + 1).collect();
    let shell = engine.shell_mut().expect("loaded");
    shell
        .write_slot_bytes(kv.id, emptied * per_chunk, &held)
        .expect("the kept page is written");
    // What a copy of it holds, nothing in its way: a slot's padding is not
    // copied.
    DeviceDriver::copy_kv(&mut engine, &copy(emptied * per_chunk, spare)).expect("a copy");
    let held = engine
        .shell_mut()
        .expect("loaded")
        .read_slot_bytes(kv.id, spare)
        .expect("the copy reads");

    // Let go from a thread of its own: the packing waits for it here.
    backend_metal::device::hold_next_frame();
    DeviceDriver::copy_kv(&mut engine, &copy(spare, spare + 1))
        .expect("a copy ahead of the packing's");
    let release = backend_metal::device::release_held_frame_after(Duration::from_secs(1));

    let mut ring = ChannelRegistration {
        id: engine::ChannelId(7),
        shape: vec![1],
        capacity: 4,
        ..ChannelRegistration::default()
    };
    pool.prepare_channel(&mut engine, &mut ring, &mut events)
        .expect("the ring takes the chunk packing frees");
    DeviceDriver::open_channel(&mut engine, &ring).expect("the ring is zeroed");
    release.join().expect("the release thread ends");

    assert_eq!(pool.kv_chunks_relocated(), 1);
    assert!(
        ring.slots.contains(&(emptied * rings_per_chunk)),
        "the ring {ring:?} lies where the page was"
    );
    let now = pool.translate_kv_page(kept).expect("the page moved");
    assert_eq!(now, roomy * per_chunk);
    let moved = engine
        .shell_mut()
        .expect("loaded")
        .read_slot_bytes(kv.id, now)
        .expect("the moved page reads");
    let lost = moved.iter().zip(&held).filter(|(a, b)| a != b).count();
    assert_eq!(lost, 0, "bytes of the moved page lost, of {}", held.len());
}
