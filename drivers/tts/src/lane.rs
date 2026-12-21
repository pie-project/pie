//! What the speech programs share: a model's lane by its reading (and
//! stream), a reading's KV, and one-token markers.

use inferlet::eta::IntoConst;
use inferlet::eta::prelude::*;
use inferlet::model;

/// A lane of reading `reading`, on `stream` where the reading has streams.
#[derive(Clone)]
pub struct Lane {
    pub reading: String,
    pub stream: Option<String>,
    pub decl: model::LaneDecl,
}

impl Lane {
    pub fn of(reading: &str) -> Result<Lane> {
        Lane::on(reading, None)
    }

    pub fn on(reading: &str, stream: Option<&str>) -> Result<Lane> {
        let mut switches = vec![("reading", reading)];
        switches.extend(stream.map(|s| ("stream", s)));
        let decl = model::lane_of(&switches).map_err(|why| match stream {
            Some(s) => format!("this model has no `{reading}` lane on stream `{s}`: {why}"),
            None => format!("this model has no `{reading}` lane: {why}"),
        })?;
        Ok(Lane {
            reading: reading.to_string(),
            stream: stream.map(str::to_string),
            decl,
        })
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

    /// Sets lane `at` of `pass` to this lane's reading and stream.
    pub fn switch(&self, pass: &ForwardPass, at: u32) -> Result<()> {
        pass.switch(at, "reading", &self.reading)?;
        if let Some(stream) = &self.stream {
            pass.switch(at, "stream", stream)?;
        }
        Ok(())
    }

    pub fn pass(&self) -> Result<ForwardPass> {
        let pass = ForwardPass::new();
        self.switch(&pass, 0)?;
        Ok(pass)
    }
    /// One fire of this lane over a clip of `frames` frames, its `inputs`
    /// each a row a frame at the element its input reads (features as f32,
    /// codes as i32), answering `outputs` (`(name, rows)`) in order.
    pub async fn clip<'a, T>(
        &self,
        frames: u32,
        inputs: &[(&str, &'a [T])],
        outputs: &[(&str, u32)],
        pipe: &Pipeline,
    ) -> Result<Vec<Vec<f32>>>
    where
        &'a [T]: IntoConst,
    {
        let pass = self.pass()?;
        pass.release_on_drop();
        for &(name, data) in inputs {
            let width = self.input(name)?.width;
            if data.len() != (frames * width) as usize {
                return Err(format!(
                    "the `{}` lane's `{name}` is {width} wide: {} values do not make {frames} frames",
                    self.reading,
                    data.len()
                ));
            }
            pass.input(0, name, &Channel::from_shaped([frames, 1, 1, width], data))?;
        }
        let mut chans = Vec::new();
        for &(name, rows) in outputs {
            chans.push((
                Channel::new([rows, self.width(name)?], dtype::f32),
                name.to_string(),
                rows,
            ));
        }
        let puts: Vec<(Channel, String, u32)> =
            chans.iter().map(|(c, n, r)| (*c, n.clone(), *r)).collect();
        pass.epilogue(move || {
            for (ch, name, rows) in &puts {
                ch.put(intrinsics::output_rows(0, name, *rows));
            }
        });
        pass.submit(pipe)
            .with_context(|| format!("the `{}` fire", self.reading))?;
        let mut out = Vec::new();
        for (ch, _, _) in chans {
            out.push(ch.take_host::<Vec<f32>>().await?);
        }
        Ok(out)
    }
}

/// The one token `text` encodes to.
pub fn one(text: &str) -> Result<u32> {
    match model::encode(text).as_slice() {
        [id] => Ok(*id),
        ids => Err(format!("`{text}` encodes to {ids:?}, not one marker")),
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
