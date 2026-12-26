//! Whole fires with values and no TPU: a dry shell seats, stages and traces
//! each fire as the runtime's, and its program is run on the buffers the
//! fires before it left.

use std::collections::HashMap;
use std::path::Path;

use engine::chunk::{ShapeId, SlotKind};
use poem::Dtype;
use poem_ir::Trace;

use super::readout_value::params_of;
use super::{Boot, Seated, Shell};
use crate::api::DeviceBoot;
use crate::bench::Bench;
use crate::exec::ran::{self, Ran};
use crate::trace::Source;

/// What every pool and ring holds before a fire writes it: a row read where
/// none was written shows.
const UNWRITTEN: f32 = 96.0;

pub(super) struct Fires<'a> {
    pub shell: Shell,
    trace: &'a Trace,
    weight: &'a dyn Fn(&str, usize) -> Vec<f32>,
    /// What the fires before left of each buffer a program reads and writes.
    kept: HashMap<Source, Vec<u8>>,
}

impl<'a> Fires<'a> {
    /// `trace` loaded over a dry device, two lanes of at most `context` rows
    /// a fire, its weights `weight`'s by name and count.
    pub fn of(trace: &'a Trace, context: u32, weight: &'a dyn Fn(&str, usize) -> Vec<f32>) -> Self {
        let contract = checkpoint::contract::ModelContract {
            alignment: 1,
            tensors: Vec::new(),
            groups: Vec::new(),
            factors: Default::default(),
        };
        let mut shell = Shell::load_dry(
            Boot {
                trace: trace.clone(),
                contract: &contract,
                checkpoint: Path::new("/dev/null"),
                budget: poem_compiler::Budget::new(2, context),
                patches: None,
                page_size: 16,
                context,
                slots: 2,
                kv_budget: None,
                allowance: engine::Allowance::WHOLE,
                device: &DeviceBoot::default(),
                steps: None,
            },
            None,
            false,
        )
        .unwrap();
        // (no on-chip memory: the walks any backend runs, for a TPU's kernels)
        shell.tuning.vmem_bytes = 0;
        Fires {
            shell,
            trace,
            weight,
            kept: HashMap::new(),
        }
    }

    /// Fires `lanes`, every program the shell runs for them in its order (a
    /// fresh record's zeroing, a ring's pages before and after the fire): the
    /// output ring after it, and the rows of it the shell hands each lane
    /// back (`Shell::kept`). `None` without a device to run them on.
    pub fn fire(&mut self, lanes: &[Seated<'_>]) -> Option<(Vec<f32>, Vec<Vec<u32>>)> {
        ran::take();
        let fired = self.shell.fire_full(lanes).unwrap();
        let handed = fired.kept.map_or_else(Vec::new, |kept| {
            (kept.readback.iter())
                .map(|lane| {
                    lane.as_ref()
                        .map_or_else(Vec::new, |(_, rows)| rows.clone())
                })
                .collect()
        });
        let mut read = Vec::new();
        for program in ran::take() {
            read = self.run(&program)?.unwrap_or(read);
        }
        Some((read, handed))
    }

    /// Runs one program: the output ring's rows where it writes them.
    fn run(&mut self, Ran { sig, text, image }: &Ran) -> Option<Option<Vec<f32>>> {
        let mut b = Bench::new();
        let mut params = Vec::new();
        for (source, (dims, elem)) in sig.params.iter().zip(params_of(text)) {
            let (r, w) = (dims[0], dims.get(1).copied().unwrap_or(1));
            let cells = (r * w) as usize;
            let half = ((UNWRITTEN.to_bits() >> 16) as u16).to_le_bytes();
            let (dtype, unwritten) = match elem.as_str() {
                "ui32" => (Dtype::U32, half.repeat(2 * cells)),
                "f32" => (Dtype::F32, UNWRITTEN.to_le_bytes().repeat(cells)),
                "bf16" => (Dtype::Bf16, half.repeat(cells)),
                other => panic!("{source:?} lies in {other}"),
            };
            params.push(match *source {
                Source::Stage => {
                    let mut words = image.clone();
                    words.resize(cells, 0);
                    b.u32(r, w, &words)
                }
                Source::Weight {
                    param, transposed, ..
                } => {
                    let v = (self.weight)(&self.trace.params[param as usize].name, cells);
                    let (r, w) = (r as usize, w as usize);
                    let v: Vec<f32> = match transposed {
                        true => (0..cells).map(|i| v[i % w * r + i / w]).collect(),
                        false => v,
                    };
                    b.bf16(r as u32, w as u32, &v)
                }
                source => {
                    let held = self.kept.get(&source).cloned();
                    b.raw(dtype, r, w, held.unwrap_or(unwritten))
                }
            });
        }
        let ids: Vec<u32> = params.iter().map(|t| t.buf).collect();
        let results: Vec<usize> = (sig.results.iter())
            .map(|result| result.expect("every result is a buffer the fire keeps").1)
            .collect();
        let to: Vec<u32> = results.iter().map(|&at| ids[at]).collect();
        if !b.run_module(text, &ids, &to).unwrap() {
            return None;
        }
        let mut read = None;
        for &at in &results {
            self.kept
                .insert(sig.params[at], b.bytes(params[at]).to_vec());
            if matches!(sig.params[at], Source::Readout { .. }) {
                read = Some(b.read_f32(params[at]).to_vec());
            }
        }
        Some(read)
    }

    /// A record of its own for each of `lanes` lanes: a slot a piece, each
    /// shape's from a chunk no other shape lies in ([`Pools::scratch`]'s lie
    /// over one another).
    ///
    /// [`Pools::scratch`]: crate::store::Pools::scratch
    pub fn records(&self, lanes: u32) -> Vec<Vec<(ShapeId, Vec<[u32; 2]>)>> {
        let facts = self.shell.chunk_facts();
        let mut chunks = (0..facts.total_chunks).filter(|&chunk| !facts.is_reserved(chunk));
        let mut records = vec![Vec::new(); lanes as usize];
        for shape in &facts.shapes {
            let SlotKind::Fixed { pieces } = shape.kind else {
                continue;
            };
            assert!(
                lanes * pieces <= shape.slots_per_chunk,
                "a chunk holds the lanes'"
            );
            let from = chunks.next().expect("a chunk a shape") * shape.slots_per_chunk;
            for (at, record) in (0..).zip(&mut records) {
                let slot = |piece| [from + at * pieces + piece; 2];
                record.push((shape.id, (0..pieces).map(slot).collect()));
            }
        }
        records
    }
}
