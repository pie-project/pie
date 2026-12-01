//! TEMP host timing marks.
#![allow(unsafe_code)]
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
pub static ALLOCS: AtomicU64 = AtomicU64::new(0);
pub static BYTES: AtomicU64 = AtomicU64::new(0);
pub struct Counting<A>(pub A);
unsafe impl<A: std::alloc::GlobalAlloc> std::alloc::GlobalAlloc for Counting<A> {
    unsafe fn alloc(&self, l: std::alloc::Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(l.size() as u64, Ordering::Relaxed);
        unsafe { self.0.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: std::alloc::Layout) {
        unsafe { self.0.dealloc(p, l) }
    }
    unsafe fn alloc_zeroed(&self, l: std::alloc::Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(l.size() as u64, Ordering::Relaxed);
        unsafe { self.0.alloc_zeroed(l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: std::alloc::Layout, n: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(n as u64, Ordering::Relaxed);
        unsafe { self.0.realloc(p, l, n) }
    }
}
static BUF: Mutex<Vec<(&'static str, u64, u64, u64)>> = Mutex::new(Vec::new());
static START: std::sync::Once = std::sync::Once::new();
#[allow(clippy::print_stderr)]
pub fn mark(label: &'static str) {
    let us = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_micros() as u64)
        .unwrap_or(0);
    let a = ALLOCS.load(Ordering::Relaxed);
    let b = BYTES.load(Ordering::Relaxed);
    BUF.lock().unwrap().push((label, us, a, b));
    START.call_once(|| {
        std::thread::spawn(|| loop {
            std::thread::sleep(std::time::Duration::from_millis(1000));
            let taken = std::mem::take(&mut *BUF.lock().unwrap());
            let mut out = String::new();
            for (l, t, a, b) in taken {
                out.push_str(&format!("[tm] {l} {t} {a} {b}\n"));
            }
            eprint!("{out}");
        });
    });
}
