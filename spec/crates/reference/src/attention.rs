//! Independent one-dimensional reference for finite scores and negative infinity.
//! Accumulate in f64. Compare an implementation under its declared numerical rules.

pub struct Entry {
    pub readable: bool,
    pub visible: bool,
    pub report: bool,
}
pub struct ResultRow {
    pub value: f64,
    pub log2_mass: f64,
    pub reported: Vec<(usize, f64)>,
}

/// The reader resolves the actual key only after permission is known.
/// A repeated slot contributes separately. A sink has no readable location.
pub fn row(
    entries: &[Entry],
    sink: Option<f64>,
    mut read: impl FnMut(usize) -> (f64, f64),
) -> ResultRow {
    let mut terms: Vec<_> = entries
        .iter()
        .enumerate()
        .filter(|(_, e)| e.readable && e.visible)
        .map(|(i, e)| {
            let (score, value) = read(i);
            (score, value, e.report.then_some(i))
        })
        .collect();
    if let Some(score) = sink {
        terms.push((score, 0.0, None));
    }
    let max = terms.iter().map(|t| t.0).fold(f64::NEG_INFINITY, f64::max);
    let mut row = ResultRow {
        value: 0.0,
        log2_mass: f64::NEG_INFINITY,
        reported: vec![],
    };
    if max == f64::NEG_INFINITY {
        return row;
    }
    let mass: f64 = terms.iter().map(|t| (t.0 - max).exp()).sum();
    row.log2_mass = (max + mass.ln()) * std::f64::consts::LOG2_E;
    for (s, v, index) in terms {
        let p = (s - max).exp() / mass;
        row.value += p * v;
        if let Some(i) = index {
            row.reported.push((i, p));
        }
    }
    row
}
