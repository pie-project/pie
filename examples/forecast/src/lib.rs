//! Forecasting: a series in, the median of each step ahead and its
//! quantiles out.
//!
//! The model is read by its meta's `forecast`. A row is a patch of the
//! series, its values scaled by a mean and spread, then a mark a value (given
//! or padded); the first row is padded at its front. The last row's (or, of
//! an encoder and a decoder, the start token's) output is each step's
//! quantiles, scaled back. Past the steps one pass reads out, the medians
//! join the series and it is read again.

use std::collections::BTreeMap;

use inferlet::eta::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
#[serde(default)]
struct Input {
    /// The attached series' name (`pie run --file series=sales.csv`).
    series: String,
    /// The series itself, in place of a file.
    values: String,
    /// The steps to forecast; those of one pass if unstated.
    horizon: Option<usize>,
    /// The series' class, of a model that states `classes`.
    class: i32,
}

impl Default for Input {
    fn default() -> Self {
        Input {
            series: "series".into(),
            values: String::new(),
            horizon: None,
            class: 0,
        }
    }
}

#[derive(Serialize)]
struct Output {
    median: Vec<f32>,
    /// Each step's value at each level the model states (`"0.1"`).
    quantiles: BTreeMap<String, Vec<f32>>,
}

/// The meta's `forecast`.
#[derive(Deserialize)]
struct Spec {
    /// The values a row holds, and the most of a series that are read.
    patch: usize,
    context: usize,
    /// The steps one pass reads out, and the most the release forecasts.
    horizon: usize,
    most: usize,
    scale: Scale,
    /// A series spread less than this is flat: centered alone.
    least_spread: f64,
    marks: Marks,
    /// The input each row gives the series' class on, and how many there are.
    classes: Option<Classes>,
    /// The quantiles read out, the median in their middle.
    levels: Vec<f32>,
    /// Where a step's level is in an output row.
    lay: Lay,
    /// The encoder the series is read by, and the decoder's lanes; one
    /// causal lane reads it where unstated.
    encode: Option<Encode>,
    output: String,
    /// The output whose quantiles, about its own median, are spread about
    /// `output`'s.
    spread: Option<String>,
    /// Averaged with the negated series' forecast, negated.
    #[serde(default)]
    mirror: bool,
    /// No quantile crosses the next.
    #[serde(default)]
    ordered: bool,
    /// A series never negative is forecast never negative.
    #[serde(default)]
    floor: bool,
}

#[derive(Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
enum Scale {
    /// Each row by the whole series.
    Series,
    /// Each row by the series up to the row's end.
    Running,
    /// Each row by the first row alone of this many values or more.
    First(usize),
}

#[derive(Deserialize)]
struct Classes {
    input: String,
    count: i32,
}

#[derive(Deserialize)]
struct Marks {
    given: f32,
    padded: f32,
}

#[derive(Deserialize)]
struct Lay {
    first: usize,
    step: usize,
    level: usize,
}

#[derive(Deserialize)]
struct Encode {
    reading: String,
    output: String,
    /// The token whose row ends the series.
    end: i32,
    /// The decoder: its reading, the token it starts from, the stream and
    /// input that take the encoder's rows, and its own stream.
    decode: String,
    start: i32,
    tokens: String,
    memory: String,
}

/// A step's value at each level.
type Step = Vec<f64>;

/// The `patches` rows of `series`, and the last one's mean and spread.
fn rows(spec: &Spec, series: &[f64]) -> (Vec<f32>, f64, f64) {
    let pad = series.len().next_multiple_of(spec.patch) - series.len();
    // The mean and spread at each row's end, of the series up to it or, up to
    // the first row of enough values, of the row's own.
    let least = match spec.scale {
        Scale::First(least) => least,
        _ => 0,
    };
    let (mut n, mut mean, mut squares) = (0.0, 0.0, 0.0);
    let mut stats = Vec::new();
    for (i, &v) in series.iter().enumerate() {
        n += 1.0;
        let off = v - mean;
        mean += off / n;
        squares += off * (v - mean);
        if (pad + i + 1).is_multiple_of(spec.patch) {
            stats.push((mean, f64::sqrt(squares / n)));
            if least > 0 {
                if n >= least as f64 {
                    break;
                }
                (n, mean, squares) = (0.0, 0.0, 0.0);
            }
        }
    }
    let last = stats[stats.len() - 1];
    if spec.scale != Scale::Running {
        stats = vec![last; (pad + series.len()) / spec.patch];
    }
    let mut out = Vec::with_capacity(2 * (pad + series.len()));
    for (row, (mean, spread)) in stats.into_iter().enumerate() {
        let by = if spread <= spec.least_spread {
            1.0
        } else {
            spread
        };
        let given = |i: usize| (row * spec.patch + i).checked_sub(pad);
        out.extend((0..spec.patch).map(|i| match given(i) {
            Some(at) => ((series[at] - mean) / by) as f32,
            None => 0.0,
        }));
        out.extend((0..spec.patch).map(|i| match given(i) {
            Some(_) => spec.marks.given,
            None => spec.marks.padded,
        }));
    }
    (out, last.0, last.1)
}

/// One pass: `build` lays its lanes, each `(name, rows, width)` of lane 0 is
/// read back.
async fn fire(
    build: impl FnOnce(&ForwardPass) -> Result<()>,
    outputs: &[(&str, u32, u32)],
) -> Result<Vec<Vec<f32>>> {
    let pipe = Pipeline::new();
    let pass = ForwardPass::new();
    pass.release_on_drop();
    build(&pass)?;
    let read: Vec<(String, u32, Channel)> = outputs
        .iter()
        .map(|&(name, rows, width)| {
            let ch = Channel::new([rows, width], dtype::f32);
            (name.to_string(), rows, ch)
        })
        .collect();
    let put = read.clone();
    pass.epilogue(move || {
        for (name, rows, ch) in &put {
            ch.put(intrinsics::output_rows(0, name, *rows));
        }
    });
    pass.submit(&pipe).map_err(|e| format!("pass: {e}"))?;
    let mut out = Vec::with_capacity(read.len());
    for (_, _, ch) in read {
        out.push(ch.take_host::<Vec<f32>>().await?);
    }
    pipe.close();
    Ok(out)
}

fn width_of(switches: &[(&str, &str)], output: &str) -> Result<u32> {
    let lane = model::lane_of(switches)?;
    lane.outputs
        .iter()
        .find(|o| o.name == output)
        .map(|o| o.width)
        .ok_or_else(|| format!("the model reads out no `{output}`"))
}

/// The output rows of `n` `patches` rows: `output`'s, and `spread`'s where
/// the model states one.
async fn read(spec: &Spec, class: i32, mut patches: Vec<f32>, n: u32) -> Result<Vec<Vec<f32>>> {
    let wide = 2 * spec.patch as u32;
    let Some(encode) = &spec.encode else {
        let mut outputs = Vec::new();
        for name in [Some(&spec.output), spec.spread.as_ref()]
            .into_iter()
            .flatten()
        {
            outputs.push((name.as_str(), 1, width_of(&[], name)?));
        }
        let ws = WorkingSet::new();
        ws.reserve(n).map_err(|e| format!("reserve: {e}"))?;
        return fire(
            |pass| {
                // A kv lane states its rows as tokens, of ids this one never reads.
                let ids = Channel::from(vec![0i32; n as usize]);
                pass.embed(&ids, &Channel::from(vec![0, n]))?;
                pass.input(0, "patches", &Channel::from_shaped([n, wide], patches))?;
                if let Some(classes) = &spec.classes {
                    let class = Channel::from_shaped([n, 1], vec![class; n as usize]);
                    pass.input(0, &classes.input, &class)?;
                }
                let positions = Channel::from((0..n).collect::<Vec<u32>>());
                pass.state(
                    &[&ws],
                    StateGeometry {
                        positions: Some(&positions),
                        slots: Some(&positions),
                        kv_len: Some(&Channel::from(vec![n])),
                        ..StateGeometry::default()
                    },
                )?;
                pass.readout(&Channel::from(vec![n - 1]))
            },
            &outputs,
        )
        .await;
    };
    let hidden = width_of(&[("reading", &encode.reading)], &encode.output)?;
    let answer = width_of(
        &[("reading", &encode.decode), ("stream", &encode.tokens)],
        &spec.output,
    )?;
    let m = n + 1;
    patches.resize((m * wide) as usize, 0.0);
    let memory = fire(
        |pass| {
            pass.switch(0, "reading", &encode.reading)?;
            let mut ids = vec![0; n as usize];
            ids.push(encode.end);
            pass.embed(&Channel::from(ids), &Channel::from(vec![0, m]))?;
            pass.input(0, "patches", &Channel::from_shaped([m, wide], patches))
        },
        &[(&encode.output, m, hidden)],
    )
    .await?
    .remove(0);
    fire(
        |pass| {
            for (lane, stream) in [(0, &encode.tokens), (1, &encode.memory)] {
                pass.switch(lane, "reading", &encode.decode)?;
                pass.switch(lane, "stream", stream)?;
                pass.group(lane, 0)?;
            }
            pass.embed(
                &Channel::from(vec![encode.start]),
                &Channel::from(vec![0u32, 1, 1]),
            )?;
            let memory = Channel::from_shaped([m, hidden], memory);
            pass.input(1, &encode.memory, &memory)?;
            pass.readout(&Channel::from(vec![0u32]))
        },
        &[(&spec.output, 1, answer)],
    )
    .await
}

/// `horizon` steps past `series`, or the whole passes that reach them.
async fn forecast(
    spec: &Spec,
    class: i32,
    mut series: Vec<f64>,
    horizon: usize,
) -> Result<Vec<Step>> {
    let mid = spec.levels.len() / 2;
    let mut out: Vec<Step> = Vec::new();
    let mut spread = Vec::new();
    while out.len() < horizon {
        let (patches, mean, by) = rows(spec, &series);
        let n = patches.len() / (2 * spec.patch);
        let answer = read(spec, class, patches, n as u32).await?;
        let steps = |row: &[f32], count: usize| -> Result<Vec<Step>> {
            let at = |s, l| spec.lay.first + s * spec.lay.step + l * spec.lay.level;
            (0..count)
                .map(|s| {
                    (0..spec.levels.len())
                        .map(|l| row.get(at(s, l)).map(|&v| f64::from(v) * by + mean))
                        .collect::<Option<Step>>()
                })
                .collect::<Option<_>>()
                .ok_or_else(|| "the model's output is short of its stated steps".into())
        };
        let new = steps(&answer[0], spec.horizon)?;
        if out.is_empty()
            && let Some(row) = answer.get(1)
        {
            spread = steps(row, horizon)?;
        }
        series.extend(new.iter().map(|step| step[mid]));
        out.extend(new);
    }
    for (step, about) in out.iter_mut().zip(&spread) {
        let median = step[mid];
        for (v, a) in step.iter_mut().zip(about) {
            *v = a - about[mid] + median;
        }
    }
    Ok(out)
}

#[inferlet::main]
async fn main(input: Input) -> Result<Output> {
    let meta = inferlet::meta::meta_value()?;
    let spec = meta
        .get("forecast")
        .ok_or("the model's meta states no `forecast`: it is no forecaster")?;
    let spec = Spec::deserialize(spec).map_err(|e| format!("the model's `forecast`: {e}"))?;
    let horizon = input.horizon.unwrap_or(spec.horizon);
    if horizon == 0 || horizon > spec.most {
        return Err(format!("the model forecasts 1 to {} steps", spec.most));
    }
    let classes = spec.classes.as_ref().map_or(1, |c| c.count);
    if !(0..classes).contains(&input.class) {
        return Err(format!(
            "the model's classes of series are 0 to {}",
            classes - 1
        ));
    }
    let text = if input.values.is_empty() {
        let blob = inferlet::session::file(&input.series).ok_or_else(|| {
            let name = &input.series;
            format!("no series: give `--file {name}=<path>` or `--values \"3,4,6\"`")
        })?;
        String::from_utf8(blob.bytes()).map_err(|_| "the series is no text")?
    } else {
        input.values
    };
    let mut series = text
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|v| !v.is_empty())
        .map(|v| match v.parse::<f64>() {
            Ok(n) if n.is_finite() => Ok(n),
            _ => Err(format!("`{v}` in the series is no number")),
        })
        .collect::<Result<Vec<f64>>>()?;
    if series.is_empty() {
        return Err("the series is empty".into());
    }
    series.drain(..series.len().saturating_sub(spec.context));

    let positive = spec.floor && series.iter().all(|&v| v >= 0.0);
    let negated = spec.mirror.then(|| series.iter().map(|v| -v).collect());
    let mut steps = forecast(&spec, input.class, series, horizon).await?;
    if let Some(negated) = negated {
        let other = forecast(&spec, input.class, negated, horizon).await?;
        for (step, other) in steps.iter_mut().zip(other) {
            for (v, o) in step.iter_mut().zip(other.iter().rev()) {
                *v = (*v - o) / 2.0;
            }
        }
    }
    let (mid, top) = (spec.levels.len() / 2, spec.levels.len());
    for step in &mut steps {
        if spec.ordered {
            for l in (0..mid).rev() {
                step[l] = step[l].min(step[l + 1]);
            }
            for l in mid + 1..top {
                step[l] = step[l].max(step[l - 1]);
            }
        }
        if positive {
            step.iter_mut().for_each(|v| *v = v.max(0.0));
        }
    }
    let level = |l: usize| -> Vec<f32> { steps[..horizon].iter().map(|s| s[l] as f32).collect() };
    Ok(Output {
        median: level(mid),
        quantiles: spec
            .levels
            .iter()
            .enumerate()
            .map(|(l, at)| (at.to_string(), level(l)))
            .collect(),
    })
}
