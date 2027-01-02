//! Standard input carries one event history per line from checks/lifetime.py.
//! Both runs use the shard's public API. The second injects a faulty device report.
use shard::storage::lifetime::{Allocation, Evidence::*, UseId};
use std::io;

fn replay(events: &str, inject_fault: bool) -> bool {
    let mut allocation = Allocation::default();
    let mut retired = false;
    for event in events.bytes() {
        let id = UseId(if event % 2 == 1 { 1 } else { 2 });
        match event {
            b'0' => {
                allocation.retire();
                retired = true;
            }
            b'1' | b'2' => assert!(allocation.track(id), "refused fresh use in {events}"),
            b'3' | b'4' if inject_fault && !retired => allocation.observe(id, Stopped),
            b'3' | b'4' => allocation.observe(id, Unknown),
            b'5' | b'6' => allocation.observe(id, Stopped),
            b'7' | b'8' => allocation.observe(id, NeverSubmitted),
            _ => panic!("invalid history {events}"),
        }
    }
    allocation.reusable()
}

fn main() -> io::Result<()> {
    for line in io::stdin().lines() {
        let events = line?;
        println!("{} {}", replay(&events, false), replay(&events, true));
    }
    Ok(())
}
