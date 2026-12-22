//! What the speech programs share: a reading's KV, and the rows a lane
//! reads out for codes.

use inferlet::eta::prelude::*;
use inferlet::lane::{Lane, prefill_cuts};

/// A reading's KV, its slots reserved as its rows need them.
pub struct Kv {
    pub lane: Lane,
    pub ws: WorkingSet,
    reserved: u32,
}

impl Kv {
    pub fn new(lane: Lane, rows: u32) -> Result<Kv> {
        let mut kv = Kv {
            lane,
            ws: WorkingSet::new(),
            reserved: 0,
        };
        kv.grow(rows)?;
        Ok(kv)
    }

    /// Slots for `rows` rows in all.
    pub fn grow(&mut self, rows: u32) -> Result<()> {
        if rows > self.reserved {
            self.ws.reserve(rows).context("reserve KV slots")?;
            self.reserved = rows;
        }
        Ok(())
    }

    /// A pass of `lane` over `tokens` at rows `from..` of this KV, its
    /// `inputs` bound and `readout` read out, for the caller to give its
    /// epilogue.
    pub fn pass_of(
        &self,
        lane: &Lane,
        tokens: &Channel,
        count: u32,
        from: u32,
        inputs: &[(&str, &Channel)],
        readout: &Channel,
    ) -> Result<ForwardPass> {
        let to = from + count;
        let indptr = Channel::from([0u32, count]);
        let kv_len = Channel::from([to]);
        let slots = Channel::from_iter(from..to);
        let pass = lane.pass()?;
        pass.embed(tokens, &indptr)?;
        for (name, ch) in inputs {
            pass.input(0, name, ch)?;
        }
        pass.state(
            &[&self.ws],
            StateGeometry {
                positions: Some(&slots),
                slots: Some(&slots),
                kv_len: Some(&kv_len),
                fold: Fold::All,
                ..StateGeometry::default()
            },
        )?;
        pass.readout(readout)?;
        Ok(pass)
    }

    /// [`Kv::pass_of`] its own lane, every row read out.
    pub fn pass(
        &self,
        tokens: &Channel,
        count: u32,
        from: u32,
        inputs: &[(&str, &Channel)],
    ) -> Result<ForwardPass> {
        self.pass_of(
            &self.lane,
            tokens,
            count,
            from,
            inputs,
            &Channel::from_iter(0..count),
        )
    }

    /// One fire over `tokens` at rows `from..`, its `inputs` bound,
    /// answering every row's readout.
    pub fn fire(
        &self,
        tokens: &[u32],
        from: u32,
        inputs: &[(&str, &Channel)],
        pipe: &Pipeline,
    ) -> Result<Fired> {
        let count = tokens.len() as u32;
        let toks = Channel::from_iter(tokens.iter().map(|&t| t as i32));
        let pass = self.pass(&toks, count, from, inputs)?;
        let width = self.lane.width("hidden")?;
        let out = Channel::new([count, width], dtype::f32);
        pass.epilogue(move || out.put(reshape(intrinsics::output(0, "hidden"), [count, width])));
        pass.submit(pipe)
            .with_context(|| format!("the `{}` fire", self.lane.reading))?;
        Ok(Fired { out })
    }
}

/// The rows a codec-frame model reads: each its token and the rows of the
/// code table it sums, one a book, `weights` what each counts for; `scale`
/// what its token does, for a model that scales it.
#[derive(Clone, Debug, PartialEq)]
pub struct Rows {
    books: usize,
    tokens: Vec<i32>,
    scale: Vec<f32>,
    codes: Vec<i32>,
    weights: Vec<f32>,
}

impl Rows {
    #[must_use]
    pub const fn new(books: usize) -> Rows {
        Rows {
            books,
            tokens: Vec::new(),
            scale: Vec::new(),
            codes: Vec::new(),
            weights: Vec::new(),
        }
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.tokens.len()
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Its rows `at`, a piece of it.
    #[must_use]
    pub fn part(&self, at: core::ops::Range<u32>) -> Rows {
        let (from, to) = (at.start as usize, at.end as usize);
        let (b0, b1) = (from * self.books, to * self.books);
        Rows {
            books: self.books,
            tokens: self.tokens[from..to].to_vec(),
            scale: self.scale[from..to].to_vec(),
            codes: self.codes[b0..b1].to_vec(),
            weights: self.weights[b0..b1].to_vec(),
        }
    }

    /// A row a token, which sums no code.
    pub fn words(&mut self, tokens: &[u32]) {
        for &token in tokens {
            self.tokens.push(token as i32);
            self.scale.push(1.0);
            self.codes.extend(vec![0; self.books]);
            self.weights.extend(vec![0.0; self.books]);
        }
    }

    /// A row a frame of `codes` (a code a book, a book's rows of the table
    /// `stride` past the last one's), each beside `token`.
    pub fn frames(&mut self, codes: &[u32], stride: u32, token: u32) {
        for row in codes.chunks(self.books) {
            self.tokens.push(token as i32);
            self.scale.push(1.0);
            self.weights.extend(vec![1.0; self.books]);
            self.codes.extend(
                (row.iter().enumerate()).map(|(book, &code)| (book as u32 * stride + code) as i32),
            );
        }
    }

    /// A row that is the code table's `row` alone, `token` counting nothing.
    pub fn stands(&mut self, row: u32, token: u32) {
        self.tokens.push(token as i32);
        self.scale.push(0.0);
        self.weights.push(1.0);
        self.weights.extend(vec![0.0; self.books - 1]);
        self.codes.push(row as i32);
        self.codes.extend(vec![0; self.books - 1]);
    }
}

impl Kv {
    /// [`Kv::read`] of a prompt that may pass one pass: a pass at a time
    /// (`prefill_cuts`), each piece but the last fired here at the rows it
    /// holds, its last row read out and dropped; the last piece's pass is
    /// the caller's. A prompt within one pass is read whole, as by `read`.
    pub fn prefill(&mut self, rows: &Rows, from: u32, pipe: &Pipeline) -> Result<ForwardPass> {
        let cuts = prefill_cuts(rows.len() as u32, inferlet::model::max_pass_rows());
        let Some((last, before)) = cuts.split_last().filter(|(_, before)| !before.is_empty())
        else {
            return self.read(rows, from);
        };
        for cut in before {
            let pass = self.read(&rows.part(cut.clone()), from + cut.start)?;
            let done = Channel::new([1], dtype::u32);
            pass.epilogue(move || done.put(iota(1)));
            pass.submit(pipe).context("a prompt's piece")?;
        }
        self.read(&rows.part(last.clone()), from + last.start)
    }

    /// A pass over `rows` at rows `from..` of this KV, the last read out:
    /// their codes and weights, the tokens' scale where the lane takes one
    /// (`embed_scale`), and nothing said of whatever else it takes.
    pub fn read(&mut self, rows: &Rows, from: u32) -> Result<ForwardPass> {
        let n = rows.len() as u32;
        self.grow(from + n)?;
        let mut inputs = Vec::new();
        for input in &self.lane.decl.inputs {
            let name = input.name.as_str();
            let of = [n, input.width];
            let held = match name {
                "codes" => Channel::from_shaped(of, rows.codes.as_slice()),
                "code_weights" => Channel::from_shaped(of, rows.weights.as_slice()),
                "embed_scale" => Channel::from_shaped(of, rows.scale.as_slice()),
                _ => Channel::from_shaped(of, vec![0f32; (n * input.width) as usize].as_slice()),
            };
            inputs.push((name, held));
        }
        let inputs: Vec<_> = inputs.iter().map(|(name, held)| (*name, held)).collect();
        self.pass_of(
            &self.lane,
            &Channel::from(rows.tokens.clone()),
            n,
            from,
            &inputs,
            &Channel::from([n - 1]),
        )
    }
}

/// A fire's readout, every row of it.
pub struct Fired {
    out: Channel,
}

impl Fired {
    pub async fn all(self) -> Result<Vec<f32>> {
        self.out.take_host::<Vec<f32>>().await
    }
}

/// The rows `lane` reads out for `codes`, one a code.
pub async fn embed(lane: &Lane, codes: &[u32], pipe: &Pipeline) -> Result<Vec<f32>> {
    looked_up(lane, "hidden", codes.iter().map(|&c| c as i32), pipe).await
}

/// The `rows` of a table `lane` reads out as `output`.
pub async fn table(
    lane: &Lane,
    output: &'static str,
    rows: std::ops::Range<u32>,
    pipe: &Pipeline,
) -> Result<Vec<f32>> {
    looked_up(lane, output, rows.map(|r| r as i32), pipe).await
}

async fn looked_up(
    lane: &Lane,
    output: &'static str,
    tokens: impl ExactSizeIterator<Item = i32>,
    pipe: &Pipeline,
) -> Result<Vec<f32>> {
    let width = lane.width(output)?;
    let n = tokens.len() as u32;
    let pass = lane.pass()?;
    pass.embed(&Channel::from_iter(tokens), &Channel::from([0u32, n]))?;
    pass.readout(&Channel::from_iter(0..n))?;
    let out = Channel::new([n, width], dtype::f32);
    pass.epilogue(move || out.put(reshape(intrinsics::output(0, output), [n, width])));
    pass.submit(pipe)
        .with_context(|| format!("the `{}` fire", lane.reading))?;
    out.take_host::<Vec<f32>>().await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_row_sums_its_books_rows_of_the_code_table() {
        let mut rows = Rows::new(3);
        rows.words(&[7]);
        rows.frames(&[1, 2, 3], 10, 5);
        rows.stands(42, 5);
        assert_eq!(rows.tokens, [7, 5, 5]);
        assert_eq!(rows.scale, [1.0, 1.0, 0.0]);
        assert_eq!(rows.codes, [0, 0, 0, 1, 12, 23, 42, 0, 0]);
        assert_eq!(rows.weights, [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]);
    }
}
