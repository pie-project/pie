//! A reading's lane, and the passes over it.

use inferlet::eta::prelude::*;
use inferlet::model;

/// A lane of reading `reading`.
#[derive(Clone)]
pub struct Lane {
    reading: &'static str,
    decl: model::LaneDecl,
}

impl Lane {
    pub fn of(reading: &'static str) -> Result<Lane> {
        let decl = model::lane_of(&[("reading", reading)])
            .map_err(|why| format!("this model has no `{reading}` lane: {why}"))?;
        Ok(Lane { reading, decl })
    }

    pub fn input(&self, name: &str) -> Result<&model::InputDecl> {
        self.decl
            .inputs
            .iter()
            .find(|i| i.name == name)
            .ok_or_else(|| format!("the `{}` lane takes no input `{name}`", self.reading))
    }

    /// The width of its output `name`.
    pub fn width(&self, name: &str) -> Result<u32> {
        self.decl
            .outputs
            .iter()
            .find(|o| o.name == name)
            .map(|o| o.width)
            .ok_or_else(|| format!("the `{}` lane writes no `{name}`", self.reading))
    }

    pub fn pass(&self) -> Result<ForwardPass> {
        let pass = ForwardPass::new();
        pass.switch(0, "reading", self.reading)?;
        Ok(pass)
    }
}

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

    /// A pass over `tokens` at rows `from..`, every row read out, its
    /// `inputs` bound, for the caller to give its epilogue.
    pub fn pass(
        &self,
        tokens: &Channel,
        count: u32,
        from: u32,
        inputs: &[(&str, &Channel)],
    ) -> Result<ForwardPass> {
        let to = from + count;
        let indptr = Channel::from([0u32, count]);
        let kv_len = Channel::from([to]);
        let slots = Channel::from_iter(from..to);
        let pass = self.lane.pass()?;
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
        pass.readout(&Channel::from_iter(0..count))?;
        Ok(pass)
    }

    /// One fire over `tokens` at rows `from..`, its `inputs` bound,
    /// answering every row's readout.
    pub async fn fire(
        &self,
        tokens: &[u32],
        from: u32,
        inputs: &[(&str, &Channel)],
        pipe: &Pipeline,
    ) -> Result<Vec<f32>> {
        let count = tokens.len() as u32;
        let toks = Channel::from_iter(tokens.iter().map(|&t| t as i32));
        let pass = self.pass(&toks, count, from, inputs)?;
        let width = self.lane.width("hidden")?;
        let out = Channel::new([count, width], dtype::f32);
        pass.epilogue(move || out.put(reshape(intrinsics::output(0, "hidden"), [count, width])));
        pass.submit(pipe)
            .with_context(|| format!("the `{}` fire", self.lane.reading))?;
        out.take_host::<Vec<f32>>().await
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
