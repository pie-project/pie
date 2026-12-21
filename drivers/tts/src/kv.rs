//! What the speech programs share: a reading's KV, and the rows a lane
//! reads out for codes.

use inferlet::eta::prelude::*;
use inferlet::lane::Lane;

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
    let width = lane.width("hidden")?;
    let n = codes.len() as u32;
    let pass = lane.pass()?;
    pass.embed(
        &Channel::from_iter(codes.iter().map(|&t| t as i32)),
        &Channel::from([0u32, n]),
    )?;
    pass.readout(&Channel::from_iter(0..n))?;
    let out = Channel::new([n, width], dtype::f32);
    pass.epilogue(move || out.put(reshape(intrinsics::output(0, "hidden"), [n, width])));
    pass.submit(pipe)
        .with_context(|| format!("the `{}` fire", lane.reading))?;
    out.take_host::<Vec<f32>>().await
}
