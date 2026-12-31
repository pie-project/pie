//! The small network that reads a word no list holds: BART of one layer a
//! side and one head, its letters read once and its phonemes said one by one,
//! the likeliest each.

/// Its width, and its inner one, eights both.
const WIDTH: usize = 128;
const INNER: usize = 1024;
/// The letters' and the phonemes' ids, some of them no one's.
const IDS: usize = 63;
/// The places it tells apart, the first two of its table no place's.
const PLACES: usize = 64;
const START: usize = 1;
const END: usize = 2;
const UNKNOWN: usize = 3;

/// A matrix and what is added past it.
struct Linear {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

/// An attention's queries, keys, values, its way out and the norm after it.
struct Attention([Linear; 5]);

/// What a side ends in: a layer in, one out, and the norm after them.
struct Ends([Linear; 3]);

struct Side {
    places: Vec<f32>,
    norm: Linear,
}

pub struct Net {
    letters: Vec<char>,
    phonemes: Vec<char>,
    shared: Vec<f32>,
    bias: Vec<f32>,
    encoder: (Side, Attention, Ends),
    decoder: (Side, Attention, Attention, Ends),
}

fn half(bits: u16) -> f32 {
    let (sign, size) = (u32::from(bits >> 15) << 31, u32::from(bits & 0x7fff));
    let size = match size {
        // (one with no exponent of its own)
        ..1024 => (size as f32 / 16_777_216.0).to_bits(),
        _ => (size << 13) + (112 << 23),
    };
    f32::from_bits(sign | size)
}

struct Halves<'d>(std::slice::Iter<'d, [u8; 2]>);

impl Halves<'_> {
    fn take(&mut self, n: usize) -> Option<Vec<f32>> {
        let taken: Vec<f32> = (self.0.by_ref().take(n))
            .map(|&b| half(u16::from_le_bytes(b)))
            .collect();
        (taken.len() == n).then_some(taken)
    }

    fn linear(&mut self, inputs: usize, outputs: usize) -> Option<Linear> {
        Some(Linear {
            weight: self.take(inputs * outputs)?,
            bias: self.take(outputs)?,
        })
    }

    fn side(&mut self) -> Option<Side> {
        Some(Side {
            places: self.take((PLACES + 2) * WIDTH)?,
            norm: self.linear(1, WIDTH)?,
        })
    }

    fn attention(&mut self) -> Option<Attention> {
        Some(Attention([
            self.linear(WIDTH, WIDTH)?,
            self.linear(WIDTH, WIDTH)?,
            self.linear(WIDTH, WIDTH)?,
            self.linear(WIDTH, WIDTH)?,
            self.linear(1, WIDTH)?,
        ]))
    }

    fn ends(&mut self) -> Option<Ends> {
        Some(Ends([
            self.linear(WIDTH, INNER)?,
            self.linear(INNER, WIDTH)?,
            self.linear(1, WIDTH)?,
        ]))
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sums = [0.0; 8];
    for (a, b) in a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0) {
        for ((sum, a), b) in sums.iter_mut().zip(a).zip(b) {
            *sum += a * b;
        }
    }
    sums.iter().sum()
}

/// GELU by the error function, to seven digits.
fn gelu(x: f32) -> f32 {
    let z = (x / std::f32::consts::SQRT_2).abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let series = [
        0.170_872_77,
        -0.822_152_23,
        1.488_515_9,
        -1.135_204,
        0.278_868_07,
        -0.186_288_06,
        0.096_784_18,
        0.374_091_96,
        1.000_023_7,
        -1.265_512_2,
    ];
    let tail = t * (series.iter().fold(0.0, |sum, c| sum * t + c) - z * z).exp();
    x * if x < 0.0 {
        tail / 2.0
    } else {
        1.0 - tail / 2.0
    }
}

impl Linear {
    fn of(&self, x: &[f32]) -> Vec<f32> {
        let rows = self.weight.chunks_exact(x.len());
        rows.zip(&self.bias).map(|(w, b)| dot(w, x) + b).collect()
    }

    /// The norm of a row, this its scale and shift.
    fn norm(&self, x: &mut [f32]) {
        let n = x.len() as f32;
        let mean = x.iter().sum::<f32>() / n;
        let spread = (x.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / n + 1e-5).sqrt();
        for ((x, w), b) in x.iter_mut().zip(&self.weight).zip(&self.bias) {
            *x = (*x - mean) / spread * w + b;
        }
    }
}

/// `x`, with `more` on top, normed.
fn on(x: &mut [f32], more: &[f32], norm: &Linear) {
    x.iter_mut().zip(more).for_each(|(x, m)| *x += m);
    norm.norm(x);
}

impl Attention {
    /// The keys and values of a row.
    fn held(&self, x: &[f32]) -> (Vec<f32>, Vec<f32>) {
        (self.0[1].of(x), self.0[2].of(x))
    }

    fn read(&self, x: &mut [f32], held: &[(Vec<f32>, Vec<f32>)]) {
        let asked = self.0[0].of(x);
        let scale = (WIDTH as f32).sqrt();
        let near: Vec<f32> = held.iter().map(|(k, _)| dot(&asked, k) / scale).collect();
        let most = near.iter().copied().fold(f32::MIN, f32::max);
        let near: Vec<f32> = near.iter().map(|n| (n - most).exp()).collect();
        let all: f32 = near.iter().sum();
        let mut sum = vec![0.0; WIDTH];
        for (n, (_, value)) in near.iter().zip(held) {
            sum.iter_mut()
                .zip(value)
                .for_each(|(s, v)| *s += n / all * v);
        }
        on(x, &self.0[3].of(&sum), &self.0[4]);
    }
}

impl Ends {
    fn of(&self, x: &mut [f32]) {
        let inner: Vec<f32> = self.0[0].of(x).into_iter().map(gelu).collect();
        on(x, &self.0[1].of(&inner), &self.0[2]);
    }
}

impl Net {
    pub fn of(letters: &str, phonemes: &str, weights: &[u8]) -> Option<Net> {
        let mut rest = Halves(weights.as_chunks().0.iter());
        Some(Net {
            letters: letters.chars().collect(),
            phonemes: phonemes.chars().collect(),
            shared: rest.take(IDS * WIDTH)?,
            bias: rest.take(IDS)?,
            encoder: (rest.side()?, rest.attention()?, rest.ends()?),
            decoder: (
                rest.side()?,
                rest.attention()?,
                rest.attention()?,
                rest.ends()?,
            ),
        })
    }

    fn row(&self, side: &Side, id: usize, place: usize) -> Vec<f32> {
        let at = |table: &[f32], row: usize| table[row * WIDTH..][..WIDTH].to_vec();
        let mut row = at(&self.shared, id);
        on(&mut row, &at(&side.places, place + 2), &side.norm);
        row
    }

    /// `word` as it may be said.
    pub fn read(&self, word: &str) -> String {
        let known = |c: char| self.letters.iter().rposition(|&l| l == c && c != '_');
        let letters = word.chars().map(|c| known(c).unwrap_or(UNKNOWN));
        let ids: Vec<usize> = (std::iter::once(START).chain(letters.take(PLACES - 2)))
            .chain([END])
            .collect();
        let (side, attention, ends) = &self.encoder;
        let rows = |(place, &id): (usize, &usize)| self.row(side, id, place);
        let mut rows: Vec<Vec<f32>> = ids.iter().enumerate().map(rows).collect();
        let held: Vec<_> = rows.iter().map(|row| attention.held(row)).collect();
        for row in &mut rows {
            attention.read(row, &held);
            ends.of(row);
        }
        let (side, attention, across, ends) = &self.decoder;
        let held: Vec<_> = rows.iter().map(|row| across.held(row)).collect();
        let (mut before, mut id, mut out) = (Vec::new(), START, String::new());
        for place in 0..PLACES {
            let mut row = self.row(side, id, place);
            before.push(attention.held(&row));
            attention.read(&mut row, &before);
            across.read(&mut row, &held);
            ends.of(&mut row);
            let likely = (self.shared.as_chunks::<WIDTH>().0.iter().zip(&self.bias))
                .map(|(w, b)| dot(w, &row) + b);
            id = (likely.enumerate())
                .fold(
                    (0, f32::MIN),
                    |best, one| if one.1 > best.1 { one } else { best },
                )
                .0;
            if id == END {
                break;
            }
            out.extend(self.phonemes.get(id).filter(|_| id > UNKNOWN));
        }
        out
    }
}
