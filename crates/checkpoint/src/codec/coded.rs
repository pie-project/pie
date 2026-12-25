//! Weights a release stores as codes no scheme of ours names: read out as
//! values, once, by an import. A [`Code`] states how, every width, level and
//! constant of it the importer's or a plane's; its operands are the planes.

use serde::{Deserialize, Serialize};

use super::invalid;
use super::trellis::{Rates, Trellis};
use crate::contract::TensorType;
use crate::error::Error;
use crate::types::{DType, Encoding};
use half::{bf16, f16};

/// How values are read out of a release's planes, its operands in order.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Code {
    /// Codes on a table of levels and their gains.
    Levels(Levels),
    /// Trellis streams, a gain a row, the table, and, where each expert has
    /// a rate of its own, the experts' table of them.
    Trellis(Trellis),
    /// Values whose input side is stored turned, the signs of each input,
    /// and the orthogonal mix `[n, n]` across `n` equal blocks: stored are
    /// `W Kᵀ` of `K = (mix ⊗ H) signs`, `H` the normalised Sylvester
    /// Hadamard of a block; read are `W`.
    Turned,
    /// `[rows, cols]` values, `[rows, rank]` and `[rank, cols]`: the values
    /// plus the product.
    LowRank,
    /// `[n, cols]` values and each row's place in them, u32; with `starts`,
    /// its place in the one of several tables, laid end to end from those
    /// rows, that a third operand (u8) names.
    Rows { starts: Vec<u32> },
}

/// Codes on a table of levels: `band` rows together, `block` columns at a
/// time, a block its `planes` in turn, each the next bits of a code from the
/// lowest. A plane is `(bits, run)`: `run` columns at a time, every row's in
/// turn, the first column in the lowest bits. Gains are one a `group` of a
/// row, a band's laid group by group, every row's in turn.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Levels {
    /// The levels, in the order of their codes: f32 bits.
    pub levels: Vec<u32>,
    pub cols: u32,
    pub band: u32,
    pub block: u32,
    pub planes: Vec<(u32, u32)>,
    pub group: u32,
}

/// One plane a [`Code`] reads: what it holds and its bytes.
pub struct Operand<'a> {
    pub ty: &'a TensorType,
    pub bytes: &'a [u8],
}

fn dtype(ty: &TensorType) -> Result<DType, Error> {
    match ty.encoding {
        Encoding::Raw(dtype) => Ok(dtype),
        Encoding::Quant(_) => Err(invalid(format!(
            "a coded weight reads raw planes, not {ty:?}"
        ))),
    }
}

fn is(ty: &TensorType, want: DType, what: &str) -> Result<(), Error> {
    if dtype(ty)? == want {
        return Ok(());
    }
    Err(invalid(format!("{what} are {want:?}, not {ty:?}")))
}

fn floats(ty: &TensorType, what: &str) -> Result<(), Error> {
    match dtype(ty)? {
        DType::F32 | DType::F16 | DType::Bf16 => Ok(()),
        _ => Err(invalid(format!("{what} are f32, f16 or bf16, not {ty:?}"))),
    }
}

fn count(ty: &TensorType) -> Result<usize, Error> {
    usize::try_from(ty.element_count()?).map_err(|_| invalid(format!("{ty:?} has no extent")))
}

fn matrix(ty: &TensorType, what: &str) -> Result<[usize; 2], Error> {
    let [rows, cols] = ty.shape[..] else {
        return Err(invalid(format!("{what} are [rows, cols], not {ty:?}")));
    };
    match (usize::try_from(rows), usize::try_from(cols)) {
        (Ok(rows), Ok(cols)) if rows > 0 && cols > 0 => Ok([rows, cols]),
        _ => Err(invalid(format!("{what} are empty: {ty:?}"))),
    }
}

/// The rows and columns `ty`'s values lie in, its leading axes one.
fn rows_of(ty: &TensorType, what: &str) -> Result<[usize; 2], Error> {
    let cols = ty.shape.last().and_then(|&n| usize::try_from(n).ok());
    match (count(ty)?, cols) {
        (n, Some(cols)) if n > 0 && cols > 0 => Ok([n / cols, cols]),
        _ => Err(invalid(format!("{what} are empty: {ty:?}"))),
    }
}

fn raw(shape: Vec<i64>, to: DType) -> TensorType {
    TensorType::raw(shape, to)
}

impl Code {
    /// What the operands `parts` read as, at `to`; refused where they are
    /// not what this code reads.
    pub fn infer(&self, parts: &[TensorType], to: &Encoding) -> Result<TensorType, Error> {
        let to = match to {
            Encoding::Raw(to @ (DType::F32 | DType::F16 | DType::Bf16)) => *to,
            other => {
                return Err(invalid(format!(
                    "a coded weight lands as f32, f16 or bf16 values, not {other:?}"
                )));
            }
        };
        let wrong = |wants: &str| invalid(format!("it reads {wants}, not {} planes", parts.len()));
        match self {
            Self::Levels(levels) => {
                let [codes, gains] = parts else {
                    return Err(wrong("codes and gains"));
                };
                is(codes, DType::U8, "codes on a table")?;
                floats(gains, "their gains")?;
                let rows = levels.rows(count(codes)?, count(gains)?)?;
                Ok(raw(vec![rows as i64, i64::from(levels.cols)], to))
            }
            Self::Trellis(trellis) => {
                let (codes, gains, table, rates) = match (parts, trellis.rates) {
                    ([codes, gains, table], Rates::Uniform(_)) => (codes, gains, table, None),
                    ([codes, gains, table, rates], Rates::PerExpert { rate, at }) => {
                        (codes, gains, table, Some((rates, rate.max(at) as usize)))
                    }
                    _ => return Err(wrong("streams, gains, a table, and any rates an expert")),
                };
                is(codes, DType::U8, "trellis streams")?;
                floats(gains, "their gains")?;
                is(table, DType::I8, "a trellis table's values")?;
                let [states, values] = matrix(table, "a trellis table's values")?;
                Trellis::state_bits(states, values)?;
                trellis.check(values)?;
                let [experts, rows] = rows_of(gains, "trellis gains")?;
                if let Some(tiles) = trellis.tiles
                    && !rows.is_multiple_of(tiles.rows as usize)
                {
                    return Err(invalid(format!(
                        "{rows} rows are no whole number of the {} tiled together",
                        tiles.rows
                    )));
                }
                match (trellis.rates, rates) {
                    (Rates::Uniform(rate), _) => {
                        let row = trellis.row_bytes(rate, values)?;
                        if count(gains)?.checked_mul(row) != Some(count(codes)?) {
                            return Err(invalid(format!(
                                "{} rows of {row} bytes are not the streams {codes:?}",
                                count(gains)?
                            )));
                        }
                    }
                    (_, Some((rates, last))) => {
                        is(rates, DType::U32, "an expert's rate and first byte")?;
                        let [held, columns] = matrix(rates, "the experts' rates")?;
                        if gains.rank() != 2 || held != experts || last >= columns {
                            return Err(invalid(format!(
                                "rates {rates:?} are not those of the gains {gains:?}"
                            )));
                        }
                    }
                    (Rates::PerExpert { .. }, None) => unreachable!("matched above"),
                }
                let mut shape = gains.shape.clone();
                shape.push(i64::from(trellis.cols));
                Ok(raw(shape, to))
            }
            Self::Turned => {
                let [values, signs, mix] = parts else {
                    return Err(wrong("values, signs and a mix"));
                };
                floats(values, "turned values")?;
                floats(signs, "a turn's signs")?;
                floats(mix, "a turn's mix")?;
                let [_, cols] = rows_of(values, "turned values")?;
                let [n, m] = matrix(mix, "a turn's mix")?;
                if n != m || count(signs)? != cols || cols % n != 0 || !(cols / n).is_power_of_two()
                {
                    return Err(invalid(format!(
                        "a turn of {signs:?} and {mix:?} does not turn {cols} inputs: a sign \
                         each, and a square mix of blocks a power of two wide"
                    )));
                }
                Ok(raw(values.shape.clone(), to))
            }
            Self::LowRank => {
                let [values, a, b] = parts else {
                    return Err(wrong("values and two factors"));
                };
                for ty in parts {
                    floats(ty, "values and their factors")?;
                }
                let [rows, cols] = matrix(values, "values")?;
                let [[a_rows, rank], [b_rank, b_cols]] =
                    [matrix(a, "factors")?, matrix(b, "factors")?];
                if (a_rows, b_rank, b_cols) != (rows, rank, cols) {
                    return Err(invalid(format!("{a:?} by {b:?} is no {values:?}")));
                }
                Ok(raw(values.shape.clone(), to))
            }
            Self::Rows { starts } => {
                let (values, at) = match (parts, starts.is_empty()) {
                    ([values, at], true) => (values, at),
                    ([values, at, tables], false) => {
                        is(tables, DType::U8, "the tables rows lie in")?;
                        if count(tables)? != count(at)? {
                            return Err(invalid(format!("{tables:?} names no table for {at:?}")));
                        }
                        (values, at)
                    }
                    _ => return Err(wrong("values, rows and any tables they lie in")),
                };
                floats(values, "rows")?;
                is(at, DType::U32, "rows' places")?;
                let [_, cols] = matrix(values, "rows")?;
                Ok(raw(vec![count(at)? as i64, cols as i64], to))
            }
        }
    }

    /// The bytes of the values `parts` hold, at `to`.
    pub fn read(&self, parts: &[Operand<'_>], to: &Encoding) -> Result<Vec<u8>, Error> {
        let types: Vec<TensorType> = parts.iter().map(|p| p.ty.clone()).collect();
        let out = self.infer(&types, to)?;
        for part in parts {
            if part.ty.byte_size()? != part.bytes.len() as u64 {
                return Err(invalid(format!(
                    "{:?} is read from {} bytes",
                    part.ty,
                    part.bytes.len()
                )));
            }
        }
        let to = dtype(&out)?;
        let [rows, cols] = rows_of(&out, "coded values")?;
        match self {
            Self::Levels(levels) => levels.read(parts, rows, to),
            Self::Trellis(trellis) => read_trellis(trellis, parts, rows, to),
            Self::Turned => {
                let (signs, mix) = (values(&parts[1])?, values(&parts[2])?);
                let from = Values::of(&parts[0])?;
                let block = cols / (mix.len().isqrt());
                let gain = (block as f32).sqrt().recip();
                by_bands(rows, 1, cols, to, |row, out| {
                    let mut turned = vec![0.0f32; cols];
                    from.take(row * cols, &mut turned);
                    for block in turned.chunks_exact_mut(block) {
                        hadamard(block);
                    }
                    for (from, mix) in turned
                        .chunks_exact(block)
                        .zip(mix.chunks_exact(cols / block))
                    {
                        for (out, &by) in out.chunks_exact_mut(block).zip(mix) {
                            for (out, v) in out.iter_mut().zip(from) {
                                *out += v * by;
                            }
                        }
                    }
                    for (out, sign) in out.iter_mut().zip(&signs) {
                        *out *= sign * gain;
                    }
                    Ok(())
                })
            }
            Self::LowRank => {
                let from = Values::of(&parts[0])?;
                let (a, b) = (values(&parts[1])?, values(&parts[2])?);
                let rank = a.len() / rows;
                by_bands(rows, 1, cols, to, |row, out| {
                    from.take(row * cols, out);
                    for (b, by) in b.chunks_exact(cols).zip(&a[row * rank..][..rank]) {
                        for (out, v) in out.iter_mut().zip(b) {
                            *out += v * by;
                        }
                    }
                    Ok(())
                })
            }
            Self::Rows { starts } => {
                let from = Values::of(&parts[0])?;
                let held = from.len() / cols;
                let at = words(parts[1].bytes);
                by_bands(rows, 1, cols, to, |row, out| {
                    let start = match parts.get(2) {
                        None => Some(0),
                        Some(tables) => starts.get(usize::from(tables.bytes[row])).copied(),
                    };
                    let place = start.and_then(|s| usize::try_from(s.checked_add(at[row])?).ok());
                    match place.filter(|&place| place < held) {
                        Some(place) => from.take(place * cols, out),
                        None => {
                            return Err(invalid(format!(
                                "row {row} is stored as row {} of table {:?}, past the {held} held",
                                at[row],
                                parts.get(2).map(|t| t.bytes[row])
                            )));
                        }
                    }
                    Ok(())
                })
            }
        }
    }
}

impl Levels {
    fn bits(&self) -> u32 {
        self.planes.iter().map(|&(bits, _)| bits).sum()
    }

    /// The rows `codes` bytes hold, `gains` of them stored.
    fn rows(&self, codes: usize, gains: usize) -> Result<usize, Error> {
        let whole = |n: u32, by: u32| by > 0 && n.is_multiple_of(by);
        let narrow = self.planes.len() <= 8 && self.planes.iter().all(|&(bits, _)| bits <= 8);
        let bits = if narrow { self.bits() } else { 0 };
        let cuts = (1..=8).contains(&bits)
            && self.levels.len() == 1 << bits
            && self.cols > 0
            && self.band > 0
            && whole(self.cols, self.block)
            && whole(self.cols, self.group)
            && self.planes.iter().all(|&(bits, run)| {
                bits > 0 && whole(self.block, run) && (u64::from(run) * u64::from(bits)) % 8 == 0
            });
        if !cuts {
            return Err(invalid(format!(
                "codes on {} levels are not laid out so: rows of {} in bands of {}, blocks of \
                 {}, planes (bits, run) {:?}, a gain a {}",
                self.levels.len(),
                self.cols,
                self.band,
                self.block,
                self.planes,
                self.group
            )));
        }
        let row_bytes = self.cols as usize * bits as usize / 8;
        let rows = codes / row_bytes;
        if rows == 0
            || !codes.is_multiple_of(row_bytes)
            || !rows.is_multiple_of(self.band as usize)
            || rows.checked_mul((self.cols / self.group) as usize) != Some(gains)
        {
            return Err(invalid(format!(
                "{codes} bytes of codes and {gains} gains are no whole bands of {} rows of \
                 {row_bytes} bytes, a gain a {}",
                self.band, self.group
            )));
        }
        Ok(rows)
    }

    fn read(&self, parts: &[Operand<'_>], rows: usize, to: DType) -> Result<Vec<u8>, Error> {
        let levels: Vec<f32> = self.levels.iter().map(|&v| f32::from_bits(v)).collect();
        let gains = values(&parts[1])?;
        let [cols, band, block, group] =
            [self.cols, self.band, self.block, self.group].map(|n| n as usize);
        let bits = self.bits() as usize;
        let band_bytes = band * cols * bits / 8;
        by_bands(rows, band, cols, to, |at, out| {
            let mut stored = &parts[0].bytes[at * band_bytes..][..band_bytes];
            let mut codes = vec![0u8; band * cols];
            for from in (0..cols).step_by(block) {
                let mut low = 0;
                for &(bits, run) in &self.planes {
                    let (bits, run) = (bits as usize, run as usize);
                    let bytes = run * bits / 8;
                    for col in (from..from + block).step_by(run) {
                        let (plane, rest) = stored.split_at(band * bytes);
                        stored = rest;
                        for (row, plane) in plane.chunks_exact(bytes).enumerate() {
                            for (k, code) in codes[row * cols + col..][..run].iter_mut().enumerate()
                            {
                                let (byte, skip) = (k * bits / 8, k * bits % 8);
                                let word = u32::from(plane[byte])
                                    | plane.get(byte + 1).map_or(0, |&b| u32::from(b) << 8);
                                *code |= (((word >> skip) & ((1 << bits) - 1)) << low) as u8;
                            }
                        }
                    }
                    low += bits;
                }
            }
            let gains = &gains[at * band * (cols / group)..];
            for (row, (codes, out)) in codes
                .chunks_exact(cols)
                .zip(out.chunks_exact_mut(cols))
                .enumerate()
            {
                for (g, (codes, out)) in codes
                    .chunks_exact(group)
                    .zip(out.chunks_exact_mut(group))
                    .enumerate()
                {
                    let gain = gains[g * band + row];
                    for (out, &code) in out.iter_mut().zip(codes) {
                        *out = levels[usize::from(code)] * gain;
                    }
                }
            }
            Ok(())
        })
    }
}

fn read_trellis(
    trellis: &Trellis,
    parts: &[Operand<'_>],
    rows: usize,
    to: DType,
) -> Result<Vec<u8>, Error> {
    let [states, wide] = matrix(parts[2].ty, "a trellis table's values")?;
    let table: Vec<f32> = parts[2]
        .bytes
        .iter()
        .map(|&b| f32::from(b.cast_signed()))
        .collect();
    let states = trellis.states(&table, wide, Trellis::state_bits(states, wide)?);
    let gains = values(&parts[1])?;
    let codes = parts[0].bytes;
    // Each expert's rate and streams (the one expert's, of a plain weight).
    let experts: Vec<(u32, &[u8])> = match trellis.rates {
        Rates::Uniform(rate) => vec![(rate, codes)],
        Rates::PerExpert { rate, at } => {
            let table = words(parts[3].bytes);
            let [experts, columns] = matrix(parts[3].ty, "the experts' rates")?;
            table
                .chunks_exact(columns)
                .enumerate()
                .map(|(e, held)| {
                    let (rate, at) = (held[rate as usize], held[at as usize] as usize);
                    let bytes = trellis.row_bytes(rate, wide)? * (rows / experts);
                    let run = at.checked_add(bytes).and_then(|end| codes.get(at..end));
                    let run = run.ok_or_else(|| {
                        invalid(format!(
                            "expert {e}'s {bytes} bytes from {at} run past the {} stored",
                            codes.len()
                        ))
                    })?;
                    Ok((rate, run))
                })
                .collect::<Result<_, Error>>()?
        }
    };
    let cols = trellis.cols as usize;
    let per_expert = rows / experts.len();
    let band = trellis.tiles.map_or(1, |tiles| tiles.rows as usize);
    by_bands(rows, band, cols, to, |at, out| {
        let first = at * band;
        let (rate, codes) = experts[first / per_expert];
        let row_bytes = trellis.row_bytes(rate, wide)?;
        let stored = &codes[first % per_expert * row_bytes..][..band * row_bytes];
        let mut plain = Vec::new();
        let streams = match trellis.tiles {
            None => stored,
            Some(tiles) => {
                plain.resize(stored.len(), 0);
                Trellis::untiled(tiles, rate, row_bytes, stored, &mut plain);
                &plain
            }
        };
        for ((bytes, out), &gain) in streams
            .chunks_exact(row_bytes)
            .zip(out.chunks_exact_mut(cols))
            .zip(&gains[first..])
        {
            trellis.row(bytes, rate, &states, wide, gain, out);
        }
        Ok(())
    })
}

/// `x` times the Sylvester Hadamard of its length, unnormalised.
fn hadamard(x: &mut [f32]) {
    let mut half = 1;
    while half < x.len() {
        for pair in x.chunks_exact_mut(2 * half) {
            let (a, b) = pair.split_at_mut(half);
            for (a, b) in a.iter_mut().zip(b) {
                (*a, *b) = (*a + *b, *a - *b);
            }
        }
        half *= 2;
    }
}

/// A float plane read a run at a time.
struct Values<'a> {
    bytes: &'a [u8],
    dtype: DType,
}

impl<'a> Values<'a> {
    fn of(part: &Operand<'a>) -> Result<Self, Error> {
        floats(part.ty, "values")?;
        Ok(Self {
            bytes: part.bytes,
            dtype: dtype(part.ty)?,
        })
    }

    fn len(&self) -> usize {
        self.bytes.len() / self.dtype.bytes_ceil() as usize
    }

    /// The values from `at` on, as many as `out` holds.
    fn take(&self, at: usize, out: &mut [f32]) {
        if self.dtype == DType::F32 {
            let from = self.bytes[at * 4..].as_chunks().0;
            for (out, b) in out.iter_mut().zip(from) {
                *out = f32::from_le_bytes(*b);
            }
            return;
        }
        let from = self.bytes[at * 2..].as_chunks().0;
        let halves = out.iter_mut().zip(from);
        if self.dtype == DType::F16 {
            halves.for_each(|(out, b)| *out = f16::from_le_bytes(*b).to_f32());
        } else {
            halves.for_each(|(out, b)| *out = bf16::from_le_bytes(*b).to_f32());
        }
    }
}

fn values(part: &Operand<'_>) -> Result<Vec<f32>, Error> {
    let from = Values::of(part)?;
    let mut out = vec![0.0; from.len()];
    from.take(0, &mut out);
    Ok(out)
}

fn words(bytes: &[u8]) -> Vec<u32> {
    let words = bytes.as_chunks().0;
    words.iter().map(|b| u32::from_le_bytes(*b)).collect()
}

/// `rows` rows of `cols` values at `to`, each `band` of them computed by
/// `run` (given the band's index and its zeroed values), across the host's
/// threads.
#[allow(
    clippy::disallowed_methods,
    reason = "available_parallelism is Err on wasm32, so one worker: the serial branch returns before the scope; off wasm32 threads are the host's"
)]
fn by_bands(
    rows: usize,
    band: usize,
    cols: usize,
    to: DType,
    run: impl Fn(usize, &mut [f32]) -> Result<(), Error> + Sync,
) -> Result<Vec<u8>, Error> {
    let width = to.bytes_ceil() as usize;
    let band_bytes = band * cols * width;
    let bands = rows / band;
    let bytes = (bands.checked_mul(band_bytes))
        .ok_or_else(|| invalid(format!("{rows} rows of {cols} values are too many")))?;
    let mut out = vec![0u8; bytes];
    let lands = |first: usize, out: &mut [u8]| -> Result<(), Error> {
        let mut held = vec![0.0f32; band * cols];
        for (at, out) in out.chunks_exact_mut(band_bytes).enumerate() {
            held.fill(0.0);
            run(first + at, &mut held)?;
            match to {
                DType::F32 => (out.as_chunks_mut().0.iter_mut().zip(&held))
                    .for_each(|(out, v)| *out = v.to_le_bytes()),
                DType::F16 => (out.as_chunks_mut().0.iter_mut().zip(&held))
                    .for_each(|(out, v)| *out = f16::from_f32(*v).to_le_bytes()),
                _ => (out.as_chunks_mut().0.iter_mut().zip(&held))
                    .for_each(|(out, v)| *out = bf16::from_f32(*v).to_le_bytes()),
            }
        }
        Ok(())
    };
    let workers = if rows * cols < 1 << 16 {
        1
    } else {
        std::thread::available_parallelism().map_or(1, std::num::NonZero::get)
    };
    if workers <= 1 {
        return lands(0, &mut out).map(|()| out);
    }
    let per_worker = bands.div_ceil(workers);
    let lands = &lands;
    std::thread::scope(|scope| {
        let workers: Vec<_> = (out.chunks_mut(per_worker * band_bytes).enumerate())
            .map(|(at, out)| scope.spawn(move || lands(at * per_worker, out)))
            .collect();
        workers.into_iter().try_for_each(|worker| {
            worker
                .join()
                .unwrap_or_else(|_| Err(invalid("a coded weight's reader stopped")))
        })
    })?;
    Ok(out)
}
