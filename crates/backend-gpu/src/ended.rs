//! A device beyond help, told to the shard it serves
//! ([`engine::Completion::on_device_fault`]): what is in flight ends by its
//! name, and a served process exits for its supervisor. An engine embedded
//! in a program installs no sink that exits: each call answers by the name.

use std::sync::{Arc, Mutex};

use engine::DeviceFaultSink;

/// Where a device's end is told: once, by the first word said of it,
/// whether the shard asked before it or after.
#[derive(Clone, Default)]
pub struct Ended(Arc<Mutex<Told>>);

#[derive(Default)]
struct Told {
    sink: Option<DeviceFaultSink>,
    why: Option<String>,
    /// Its engine is going: what its device says now ends nothing.
    left: bool,
}

/// An engine's ear on its device's end, held as long as it serves: dropped
/// ahead of the device, whose own teardown may find it lost.
#[derive(Debug)]
pub struct Heard(Ended);

impl Drop for Heard {
    fn drop(&mut self) {
        let mut told = self.0.told();
        told.left = true;
        told.sink = None;
    }
}

impl std::fmt::Debug for Ended {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Ended").field(&self.told().why).finish()
    }
}

impl Ended {
    fn told(&self) -> std::sync::MutexGuard<'_, Told> {
        self.0.lock().expect("ended lock poisoned")
    }

    /// The device is beyond help, for `why`: the first word stands.
    pub fn tell(&self, why: &str) {
        let sink = {
            let mut told = self.told();
            if told.left || told.why.is_some() {
                return;
            }
            told.why = Some(why.to_string());
            told.sink.clone()
        };
        if let Some(sink) = sink {
            sink(why.to_string());
        }
    }

    /// Tells `sink` until what it answers is dropped, at once where the
    /// device ended before.
    #[must_use]
    pub fn to(&self, sink: DeviceFaultSink) -> Heard {
        let why = {
            let mut told = self.told();
            told.sink = Some(Arc::clone(&sink));
            told.why.clone()
        };
        if let Some(why) = why {
            sink(why);
        }
        Heard(self.clone())
    }
}

/// `fault`, a device's loss, with what to do about it where its driver
/// named the cause: `said` is the driver's own word.
#[must_use]
pub fn words(fault: &crate::error::Fault, said: &str) -> String {
    if said.contains("Out of memory") {
        return format!(
            "the device's memory ran out while serving: free what other programs hold of it, or \
             start with a smaller `[engine.memory] budget_device` ({fault})"
        );
    }
    fault.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Fault;

    /// The first word is told, once, to a shard that asked before the end
    /// and to one that asks after it; none once its engine is going.
    #[test]
    fn an_end_is_told_once_whenever_it_is_asked_for() {
        let heard = Arc::new(Mutex::new(Vec::new()));
        let sink = || -> DeviceFaultSink {
            let heard = Arc::clone(&heard);
            Arc::new(move |why| heard.lock().unwrap().push(why))
        };
        let before = Ended::default();
        let _served = before.to(sink());
        before.tell("lost");
        before.tell("lost again");
        let after = Ended::default();
        after.tell("silent");
        let _served = after.to(sink());
        let going = Ended::default();
        drop(going.to(sink()));
        going.tell("lost in its teardown");
        assert_eq!(*heard.lock().unwrap(), ["lost", "silent"]);
    }

    /// Memory is named where the driver named it, and only there.
    #[test]
    fn the_words_name_memory_only_where_the_driver_did() {
        let lost = |why: &str| {
            let fault = Fault::DeviceLost {
                what: "submit",
                why: why.to_string(),
            };
            words(&fault, why)
        };
        assert!(lost("Unknown: Out of memory").contains("budget_device"));
        assert!(!lost("Unknown: Device is lost").contains("memory"));
    }
}
