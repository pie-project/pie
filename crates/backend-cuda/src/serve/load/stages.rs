//! What a load's time went to, stage by stage, said in one line at its end:
//! most of its stages print nothing of their own.

use std::cell::RefCell;
use std::time::Instant;

/// When the stage running now began, and the seconds of each before it.
type Stages = (Option<Instant>, Vec<(&'static str, f64)>);

thread_local! {
    static STAGES: RefCell<Stages> = const { RefCell::new((None, Vec::new())) };
}

/// A load begins on this thread.
pub(super) fn begin() {
    STAGES.with_borrow_mut(|stages| *stages = (Some(Instant::now()), Vec::new()));
}

/// The stage running now was `stage`, and is done. One done again (a fit
/// laid again) is counted with itself.
pub(super) fn done(stage: &'static str) {
    STAGES.with_borrow_mut(|(began, stages)| {
        let now = Instant::now();
        let took = began
            .replace(now)
            .map_or(0.0, |began| (now - began).as_secs_f64());
        match stages.iter_mut().find(|(name, _)| *name == stage) {
            Some((_, seconds)) => *seconds += took,
            None => stages.push((stage, took)),
        }
    });
}

/// Every stage by its seconds, the load over.
pub(super) fn said() -> String {
    STAGES.with_borrow_mut(|stages| {
        let (_, stages) = std::mem::take(stages);
        let total: f64 = stages.iter().map(|(_, seconds)| seconds).sum();
        let each: Vec<String> = (stages.iter())
            .map(|(name, seconds)| format!("{name} {seconds:.1}"))
            .collect();
        format!("{total:.1} s: {}", each.join(", "))
    })
}
