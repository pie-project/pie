//! The host's waits on a device, none of them inside the driver: a wait asks
//! its event, looks whether the device is lost, and sleeps a little. One that
//! hangs without a word is waited for as every engine's is
//! ([`engine::silence`]); given up, its waits end by that name.
#![allow(unsafe_code)]

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use engine::silence::{GivenUp, RULE, Rule, Watch, Watched, Work};

use crate::device::health::FaultSink;
use crate::error::Result;

/// A wait shorter than this only yields; a longer one sleeps for a part of
/// what it has waited, so it ends late by that part at most.
const YIELDS: Duration = Duration::from_millis(1);
const PART: u32 = 64;
const NAP: Duration = Duration::from_millis(1);

/// What a device owes: the waits on it and the host functions posted.
#[derive(Default)]
struct Owed {
    count: usize,
    /// When something last landed, or the first of what is owed now began.
    since: Option<Instant>,
    given_up: Option<GivenUp>,
    sink: Option<FaultSink>,
}

pub struct Waits {
    ordinal: i32,
    owed: Mutex<Owed>,
}

/// A device given up, whatever it is asked to let go of stays: a free or a
/// destroy waits on it inside the driver.
static STANDING: AtomicBool = AtomicBool::new(false);

/// Whether what a drop would let go of is left standing.
#[must_use]
pub fn standing() -> bool {
    STANDING.load(Ordering::Acquire)
}

/// Each device's, from its first wait on; its watch lives as the process.
fn waits(ordinal: i32) -> Arc<Waits> {
    static WAITS: Mutex<BTreeMap<i32, Arc<Waits>>> = Mutex::new(BTreeMap::new());
    let mut held = WAITS.lock().expect("waits lock poisoned");
    Arc::clone(
        held.entry(ordinal)
            .or_insert_with(|| watched(ordinal, RULE)),
    )
}

fn watched(ordinal: i32, rule: Rule) -> Arc<Waits> {
    let waits = Arc::new(Waits {
        ordinal,
        owed: Mutex::default(),
    });
    match Watch::start("cuda", Arc::clone(&waits), rule) {
        Ok(watch) => std::mem::forget(watch),
        Err(why) => tracing::warn!("no watch on a silent device {ordinal}: {why}"),
    }
    waits
}

/// Something the device owes, until it drops.
pub struct Waiting(Arc<Waits>);

impl Waiting {
    pub fn landed(&self) {
        self.0.owed().since = Some(Instant::now());
    }
}

impl Drop for Waiting {
    fn drop(&mut self) {
        self.0.owed().count -= 1;
    }
}

/// Counts something device `ordinal` owes from now.
#[must_use]
pub fn owe(ordinal: i32) -> Waiting {
    let waits = waits(ordinal);
    let mut owed = waits.owed();
    if owed.count == 0 {
        owed.since = Some(Instant::now());
    }
    owed.count += 1;
    drop(owed);
    Waiting(waits)
}

/// Where device `ordinal`'s giving up is told, `None` for nowhere.
pub fn tell(ordinal: i32, sink: Option<FaultSink>) {
    waits(ordinal).owed().sink = sink;
}

/// Why device `ordinal` was given up, if it was.
#[must_use]
pub fn given_up(ordinal: i32) -> Option<GivenUp> {
    standing().then(|| waits(ordinal).owed().given_up).flatten()
}

impl Waits {
    fn owed(&self) -> MutexGuard<'_, Owed> {
        self.owed.lock().expect("owed lock poisoned")
    }
}

impl Watched for Waits {
    fn quiet(&self) -> Option<Duration> {
        let owed = self.owed();
        (owed.since.filter(|_| owed.count > 0)).map(|since| since.elapsed())
    }

    /// What is owed stands on a queue until it lands, so none is ever empty.
    fn work(&self) -> Work {
        Work::Working
    }

    fn give_up(&self, why: GivenUp) {
        let sink = {
            let mut owed = self.owed();
            owed.given_up.get_or_insert(why);
            owed.sink.take()
        };
        STANDING.store(true, Ordering::Release);
        // A step's end runs what its caller left it: not on the watch.
        #[cfg(feature = "device")]
        {
            let ordinal = self.ordinal;
            let _ = std::thread::Builder::new()
                .name("pie-stranded".to_string())
                .spawn(move || {
                    crate::device::ctx::run_stranded(ordinal);
                    if let Some(sink) = sink {
                        sink(why.to_string());
                    }
                });
        }
        #[cfg(not(feature = "device"))]
        let _ = (sink, self.ordinal);
    }
}

/// Waits until `landed` says so, for something device `ordinal` owes; the
/// device lost, answers that instead.
pub fn until(
    ordinal: i32,
    call: &'static str,
    mut landed: impl FnMut() -> Result<bool>,
) -> Result<()> {
    super::guard::waits(call);
    if landed()? {
        return Ok(());
    }
    let (began, waiting) = (Instant::now(), owe(ordinal));
    loop {
        if let Some(lost) = crate::device::health::lost(ordinal, call) {
            return Err(lost);
        }
        match began.elapsed() {
            waited if waited < YIELDS => std::thread::yield_now(),
            waited => std::thread::sleep((waited / PART).min(NAP)),
        }
        if landed()? {
            waiting.landed();
            return Ok(());
        }
    }
}

/// Waits until `event`, of the device this thread is bound to, has landed.
pub fn event(event: *mut c_void) -> Result<()> {
    #[cfg(feature = "device")]
    {
        use crate::device::rt;
        const CALL: &str = "cudaEventQuery";
        let ordinal = crate::device::ctx::current()?;
        if let Some(lost) = crate::device::health::lost(ordinal, CALL) {
            return Err(lost);
        }
        until(ordinal, CALL, || {
            // SAFETY: the caller's live event.
            match unsafe { rt::cudaEventQuery(event.cast()) } {
                rt::cudaError::cudaErrorNotReady => {
                    #[allow(unused_must_use)]
                    // SAFETY: takes no arguments; it clears the not-ready
                    // status the query left on this thread.
                    unsafe {
                        rt::cudaGetLastError();
                    }
                    Ok(false)
                }
                code => crate::device::ctx::check(CALL, code).map(|()| true),
            }
        })
    }
    #[cfg(not(feature = "device"))]
    {
        let _ = event;
        Err(crate::error::Fault::Runtimeless)
    }
}

/// Waits until what `stream` holds now has landed.
pub fn stream(stream: *mut c_void) -> Result<()> {
    let mark = crate::device::graph::Event::new()?;
    mark.record(stream)?;
    mark.settle()
}

#[cfg(all(test, feature = "device"))]
mod tests {
    use super::*;

    const CHILD: &str = "PIE_TEST_SILENCE_CHILD";

    /// A stream that lands nothing past the rule's end: its wait, its posted
    /// step and the sink are told by the rule's words, a later call is
    /// refused by them, and the teardown waits for nothing.
    #[test]
    fn a_silent_device_is_given_up() {
        if !crate::device::present() {
            eprintln!("skipping: no device on this machine");
            return;
        }
        let out = std::process::Command::new(std::env::current_exe().expect("the test binary"))
            .args(["--exact", "device::silence::tests::silent_child"])
            .args(["--nocapture", "--test-threads=1"])
            .env(CHILD, "1")
            .output()
            .expect("the child runs");
        let said = String::from_utf8_lossy(&out.stdout).into_owned()
            + &String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success() && said.contains("all told"), "{said}");
    }

    #[test]
    fn silent_child() {
        if std::env::var_os(CHILD).is_none() {
            return;
        }
        let rule = Rule {
            says: Duration::from_millis(100),
            ends: Duration::from_secs(1),
            ..RULE
        };
        let device = crate::device::Context::bind(0, None).expect("device 0 opens");
        // Work that lands late, but lands, is no silence.
        let quick = watched(7, rule);
        let owing = Waiting(Arc::clone(&quick));
        {
            let mut owed = quick.owed();
            (owed.count, owed.since) = (1, Some(Instant::now()));
        }
        for _ in 0..15 {
            std::thread::sleep(Duration::from_millis(100));
            owing.landed();
        }
        assert_eq!(quick.owed().given_up, None);
        drop(owing);

        // A host function that never returns holds the stream.
        crate::device::ctx::host_fn_on(
            device.stream(),
            Box::new(|| {
                loop {
                    std::thread::park();
                }
            }),
        )
        .expect("the stream takes it");
        std::thread::sleep(Duration::from_millis(200));
        let waits = waits(0);
        match Watch::start("cuda", Arc::clone(&waits), rule) {
            Ok(watch) => std::mem::forget(watch),
            Err(why) => panic!("{why}"),
        }
        let (told, heard) = std::sync::mpsc::channel();
        let sunk = told.clone();
        tell(0, Some(Arc::new(move |why| drop(sunk.send(why)))));
        crate::device::ctx::host_fn_on(
            device.stream(),
            Box::new(move || drop(told.send("the step".to_string()))),
        )
        .expect("the stream takes it");
        let why = stream(device.stream()).expect_err("it never lands");
        assert!(why.to_string().starts_with("DeviceSilent"), "{why}");
        let heard: Vec<String> = (0..2)
            .map(|_| heard.recv_timeout(Duration::from_secs(5)).expect("told"))
            .collect();
        assert_eq!(heard[0], "the step");
        assert!(heard[1].starts_with("DeviceSilent"), "{}", heard[1]);
        assert!(device.synchronize().is_err(), "a later call is refused");
        let began = Instant::now();
        drop(device);
        assert!(
            began.elapsed() < Duration::from_secs(5),
            "the teardown waited"
        );
        println!("all told");
        // As the server ends after a fault: an exit that ran the driver's own
        // teardown would wait for the stream.
        comm::watchdog::hard_exit(0);
    }
}
