//! Every launch a naming walk makes, a line each, to the file
//! `PIE_RECORD_LAUNCHES` names: the kernel, its groups, each operand as
//! (reservation, offset, extent) and each scalar. Two builds' files over the
//! same fires are compared line by line. Reservations are named in the order
//! a load's launches first bind them.

use std::fmt::Write as _;
use std::io::Write as _;
use std::sync::{LazyLock, Mutex};

use crate::kernels_slang::{ArgValue, Fire};

/// An operand as its handle resolves.
pub struct Bound {
    pub slab: u64,
    pub bytes: u64,
    pub offset: u64,
    pub extent: u64,
    pub origin: u64,
    pub end: u64,
}

struct File {
    out: std::io::BufWriter<std::fs::File>,
    slabs: Vec<u64>,
}

impl File {
    fn slab(&mut self, id: u64) -> usize {
        let held = self.slabs.iter().position(|&slab| slab == id);
        held.unwrap_or_else(|| {
            self.slabs.push(id);
            self.slabs.len() - 1
        })
    }
}

static FILE: LazyLock<Option<Mutex<File>>> = LazyLock::new(|| {
    let path = std::env::var_os("PIE_RECORD_LAUNCHES")?;
    let out = std::fs::File::create(&path).expect("the launches' file opens");
    Some(Mutex::new(File {
        out: std::io::BufWriter::new(out),
        slabs: Vec::new(),
    }))
});

fn with(write: impl FnOnce(&mut File)) {
    if let Some(file) = FILE.as_ref() {
        write(
            &mut file
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
    }
}

#[must_use]
pub fn on() -> bool {
    FILE.is_some()
}

/// A line of its own: the load or the fire the launches after it are of.
pub fn head(line: &str) {
    with(|file| writeln!(file.out, "{line}").expect("the launches' file is written"));
}

/// Ends a load: its reservations are named anew, and the file is whole.
pub fn end() {
    with(|file| {
        file.slabs.clear();
        file.out.flush().expect("the launches' file is written");
    });
}

/// Bytes the host lays: a fire's tables and inputs, by their hash.
pub fn write(slab: u64, bytes: u64, offset: u64, laid: &[u8]) {
    with(|file| {
        let slab = file.slab(slab);
        let hash = laid.iter().fold(0xcbf2_9ce4_8422_2325u64, |hash, &byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        });
        let len = laid.len();
        writeln!(file.out, "  lay {slab}/{bytes}@{offset}+{len} {hash:016x}")
            .expect("the launches' file is written");
    });
}

pub fn launch(fire: Fire, args: &[ArgValue], bound: &dyn Fn(u32) -> Option<Bound>) {
    with(|file| {
        let mut line = format!(
            "  {}:{} {} {:?} {:?}",
            fire.file,
            fire.entrypoint,
            fire.tier.name(),
            fire.groups,
            fire.group
        );
        for arg in args {
            let _ = match *arg {
                ArgValue::Buffer(handle) | ArgValue::BufferMut(handle) => {
                    let way = if matches!(arg, ArgValue::BufferMut(_)) {
                        "w"
                    } else {
                        "r"
                    };
                    match bound(handle) {
                        None => write!(line, " {way}nil"),
                        Some(at) => {
                            let slab = file.slab(at.slab);
                            write!(
                                line,
                                " {way}{slab}/{}@{}+{}[{}..{}]",
                                at.bytes, at.offset, at.extent, at.origin, at.end
                            )
                        }
                    }
                }
                ArgValue::I32(v) => write!(line, " {v}i"),
                ArgValue::U32(v) => write!(line, " {v}u"),
                ArgValue::F32(v) => write!(line, " {:08x}f", v.to_bits()),
                ArgValue::Zeros(n) => write!(line, " 0x{n}"),
            };
        }
        writeln!(file.out, "{line}").expect("the launches' file is written");
    });
}
