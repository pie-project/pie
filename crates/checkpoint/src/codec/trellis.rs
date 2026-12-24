//! A tail-biting trellis over a table: a row's weights in streams of
//! `steps` codes of `rate` bits, the state at each step the last bits of the
//! stream up to its end, wrapping from the stream's first step to its last.
//! The state, mixed, picks a row of a small table, turns it and signs each
//! of its values: `values` weights a step, whatever the rate.

use serde::{Deserialize, Serialize};

use super::invalid;
use crate::error::Error;

/// How a trellis's streams are stored and its states mixed.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Trellis {
    /// The steps of a stream.
    pub steps: u32,
    /// The state's mixer: for each `(shift, by)`, `s ^= s >> shift` and then
    /// `s *= by`, modulo the states' count.
    pub mix: Vec<(u32, u32)>,
    /// What a table's integer counts for: an f32's bits.
    pub unit: u32,
    /// The weights a row holds.
    pub cols: u32,
    pub rates: Rates,
    /// None where a row's streams lie as plain bytes.
    pub tiles: Option<Tiles>,
}

/// The bits of a step's code.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Rates {
    /// The one rate of every row.
    Uniform(u32),
    /// One an expert, in a table stored beside the codes: the columns its
    /// rate and its first byte are read from.
    PerExpert { rate: u32, at: u32 },
}

/// Rows stored `rows` together, `steps` steps of each at a time: those bytes
/// are cut into planes of 16, 8, 4 and 2 (the widest first), each plane
/// every row's in turn, as little-endian words of 4 bytes (2 in the plane of
/// 2) whose bits are the stream's, the highest first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tiles {
    pub rows: u32,
    pub steps: u32,
}

/// The widest state and the most values a step gives.
const MAX_STATE_BITS: u32 = 16;
const MAX_VALUES: usize = 8;

impl Trellis {
    /// The state's bits over a table of `rows` rows of `values`: a row, a
    /// sign a value, and a turn.
    pub(super) fn state_bits(rows: usize, values: usize) -> Result<u32, Error> {
        if !rows.is_power_of_two() || !values.is_power_of_two() || values > MAX_VALUES {
            return Err(invalid(format!(
                "a trellis table is a power of two rows of up to {MAX_VALUES} values (a power \
                 of two), not [{rows}, {values}]"
            )));
        }
        let bits = rows.ilog2() + values as u32 + values.ilog2();
        if bits > MAX_STATE_BITS {
            return Err(invalid(format!(
                "a trellis table of [{rows}, {values}] takes a state of {bits} bits, over \
                 {MAX_STATE_BITS}"
            )));
        }
        Ok(bits)
    }

    /// Refuses a stream this decodes nothing of, a step giving `values`.
    pub(super) fn check(&self, values: usize) -> Result<(), Error> {
        let per_stream = u64::from(self.steps) * values as u64;
        if self.steps < MAX_STATE_BITS
            || !self.steps.is_multiple_of(8)
            || self.cols == 0
            || !u64::from(self.cols).is_multiple_of(per_stream)
        {
            return Err(invalid(format!(
                "a trellis stream of {} steps does not cut a row of {} weights: its steps are a \
                 multiple of 8, no fewer than the {MAX_STATE_BITS} a state may span, and give \
                 {per_stream} weights a stream",
                self.steps, self.cols
            )));
        }
        if self.mix.iter().any(|&(shift, _)| shift >= 32) {
            return Err(invalid("a trellis mixer shifts by fewer than 32 bits"));
        }
        if let Some(tiles) = self.tiles
            && (tiles.rows == 0
                || tiles.steps == 0
                || !tiles.steps.is_multiple_of(16)
                || !(self.cols / values as u32).is_multiple_of(tiles.steps))
        {
            return Err(invalid(format!(
                "trellis tiles of {tiles:?} do not cut rows of {} weights",
                self.cols
            )));
        }
        Ok(())
    }

    /// The bytes of a row at `rate`, a step giving `values`.
    pub(super) fn row_bytes(&self, rate: u32, values: usize) -> Result<usize, Error> {
        if !(1..=8).contains(&rate) {
            return Err(invalid(format!(
                "a trellis step's code is 1 to 8 bits, not {rate}"
            )));
        }
        Ok(self.cols as usize / values * rate as usize / 8)
    }

    /// Every state's values, `values` a state.
    pub(super) fn states(&self, table: &[f32], values: usize, state_bits: u32) -> Vec<f32> {
        let mask = (1u32 << state_bits) - 1;
        let row_bits = state_bits - values as u32 - values.ilog2();
        let unit = f32::from_bits(self.unit);
        let mut out = Vec::with_capacity(values << state_bits);
        for state in 0..=mask {
            let mut s = state;
            for &(shift, by) in &self.mix {
                s ^= s >> shift;
                s = s.wrapping_mul(by) & mask;
            }
            let row = (s & ((1 << row_bits) - 1)) as usize * values;
            let turn = (s >> (row_bits + values as u32)) as usize;
            out.extend((0..values).map(|d| {
                let v = table[row + (d + turn) % values] * unit;
                if s >> (row_bits + d as u32) & 1 == 1 {
                    -v
                } else {
                    v
                }
            }));
        }
        out
    }

    /// A band of rows' tiles, `band`, as each row's plain bytes, `rows`.
    pub(super) fn untiled(tiles: Tiles, rate: u32, row_bytes: usize, band: &[u8], rows: &mut [u8]) {
        let held = tiles.rows as usize;
        let tile = (tiles.steps * rate / 8) as usize;
        for at in (0..row_bytes).step_by(tile) {
            let mut from = &band[at * held..(at + tile) * held];
            let mut done = 0;
            while done < tile {
                let left = tile - done;
                let plane = if left >= 16 { 16 } else { 1 << left.ilog2() };
                let (bytes, rest) = from.split_at(plane * held);
                from = rest;
                for (r, words) in bytes.chunks_exact(plane).enumerate() {
                    let to = &mut rows[r * row_bytes + at + done..][..plane];
                    for (word, out) in words
                        .chunks_exact(plane.min(4))
                        .zip(to.chunks_exact_mut(plane.min(4)))
                    {
                        out.copy_from_slice(word);
                        out.reverse();
                    }
                }
                done += plane;
            }
        }
    }

    /// The values of a row's streams `bytes` at `rate`, times `gain`.
    pub(super) fn row(
        &self,
        bytes: &[u8],
        rate: u32,
        states: &[f32],
        values: usize,
        gain: f32,
        out: &mut [f32],
    ) {
        let steps = self.steps as usize;
        let mask = states.len() / values - 1;
        let per_stream = steps * rate as usize / 8;
        for (stream, out) in bytes
            .chunks_exact(per_stream)
            .zip(out.chunks_exact_mut(steps * values))
        {
            // Two bytes hold any step's code: eight bits from any bit.
            let code = |t: usize| {
                let bit = t * rate as usize;
                let (byte, skip) = (bit / 8, bit % 8);
                let word = usize::from(stream[byte]) << 8
                    | stream.get(byte + 1).map_or(0, |&b| usize::from(b));
                (word >> (16 - skip - rate as usize)) & ((1 << rate) - 1)
            };
            // The stream bites its tail: it starts at the state it ends at.
            let mut state = (steps - MAX_STATE_BITS as usize..steps)
                .fold(0, |s, t| (s << rate | code(t)) & mask);
            for (t, out) in out.chunks_exact_mut(values).enumerate() {
                state = (state << rate | code(t)) & mask;
                for (out, v) in out.iter_mut().zip(&states[state * values..]) {
                    *out = v * gain;
                }
            }
        }
    }
}
