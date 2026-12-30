//! Which rows and columns of a release's tensors a weight is read of, told by
//! the expression that reads it: where an adapter trained on those tensors
//! corrects the weight.

use std::collections::BTreeMap;

use checkpoint::contract::Expr;
use checkpoint::types::{Axis, RepackLayout};

/// A run of a matrix weight's rows, read of one released tensor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Leg {
    pub tensor: String,
    /// The tensor is stored transposed: its columns are the weight's rows.
    pub turned: bool,
    /// The released matrix's output each of these rows is.
    pub rows: Vec<usize>,
    /// The released matrix's input each of the weight's columns is.
    pub cols: Vec<usize>,
}

/// The tensors at hand, by the shape each is stored in.
pub type Shapes = BTreeMap<String, [usize; 2]>;

/// A matrix being read.
#[derive(Clone, Debug)]
enum Read {
    /// Runs of rows, each of one tensor.
    Legs(Vec<Leg>),
    /// A tensor whose shape is not at hand: joined whole or not at all.
    Unseen(String),
    /// Each element's place in one tensor.
    Elements {
        tensor: String,
        shape: Vec<i64>,
        at: Vec<u32>,
    },
}

/// The most elements a reading that keeps no rows is followed one by one.
const FOLLOWED: usize = 1 << 21;

/// The legs of the matrix weight of shape `[rows, cols]` that `expr` reads,
/// the tensors `shapes` at hand. A tensor joined whole whose shape is not at
/// hand takes an equal part of the rows the others leave.
pub fn legs(expr: &Expr, [rows, cols]: [usize; 2], shapes: &Shapes) -> Result<Vec<Leg>, String> {
    let parts = match expr {
        Expr::Concat {
            axis: Axis(0),
            parts,
        } => parts.iter().collect(),
        whole => vec![whole],
    };
    let parts = (parts.into_iter())
        .map(|part| read(part, shapes))
        .collect::<Result<Vec<_>, _>>()?;
    let mut held = 0;
    let mut unseen = 0;
    for part in &parts {
        match part {
            Read::Legs(legs) => held += legs.iter().map(|leg| leg.rows.len()).sum::<usize>(),
            Read::Unseen(_) => unseen += 1,
            Read::Elements { shape, .. } => held += shape[0] as usize,
        }
    }
    let left = rows
        .checked_sub(held)
        .ok_or("it reads more rows than it has")?;
    if unseen > 0 && !left.is_multiple_of(unseen) {
        return Err("the tensors it joins are of extents the adapter does not tell".to_string());
    }
    let mut out: Vec<Leg> = Vec::new();
    for part in parts {
        let legs = match part {
            Read::Legs(legs) => legs,
            Read::Unseen(tensor) => vec![Leg {
                tensor,
                turned: false,
                rows: (0..left / unseen).collect(),
                cols: (0..cols).collect(),
            }],
            Read::Elements { tensor, shape, at } => vec![matrix(tensor, &shape, &at, shapes)?],
        };
        for leg in legs {
            match out.last_mut() {
                Some(last)
                    if (&last.tensor, last.turned, &last.cols)
                        == (&leg.tensor, leg.turned, &leg.cols) =>
                {
                    last.rows.extend(leg.rows);
                }
                _ => out.push(leg),
            }
        }
    }
    let taken: usize = out.iter().map(|leg| leg.rows.len()).sum();
    if taken != rows || out.iter().any(|leg| leg.cols.len() != cols) {
        return Err(format!(
            "it is [{rows}, {cols}], and what the adapter corrects makes [{taken}, {}]",
            out.first().map_or(0, |leg| leg.cols.len())
        ));
    }
    Ok(out)
}

fn read(expr: &Expr, shapes: &Shapes) -> Result<Read, String> {
    let picked = |src: &Expr, Axis(axis): Axis, pick: &dyn Fn(usize) -> Option<Vec<usize>>| {
        let past = || "it reads past the tensor the adapter corrects".to_string();
        let taken = |of: &[usize]| -> Result<Vec<usize>, String> {
            (pick(of.len()).ok_or_else(past)?.into_iter())
                .map(|i| of.get(i).copied().ok_or_else(past))
                .collect()
        };
        match read(src, shapes)? {
            Read::Unseen(tensor) => Err(format!("it takes a part of `{tensor}`")),
            Read::Legs(mut legs) if axis == 1 => {
                for leg in &mut legs {
                    leg.cols = taken(&leg.cols)?;
                }
                Ok(Read::Legs(legs))
            }
            Read::Legs(legs) => {
                let of: Vec<(usize, usize)> = (legs.iter().enumerate())
                    .flat_map(|(l, leg)| leg.rows.iter().map(move |&row| (l, row)))
                    .collect();
                let mut out: Vec<Leg> = Vec::new();
                let mut last = None;
                for i in pick(of.len()).ok_or_else(past)? {
                    let &(l, row) = of.get(i).ok_or_else(past)?;
                    if last != Some(l) {
                        out.push(Leg {
                            rows: Vec::new(),
                            ..legs[l].clone()
                        });
                        last = Some(l);
                    }
                    out.last_mut().expect("pushed above").rows.push(row);
                }
                Ok(Read::Legs(out))
            }
            Read::Elements { tensor, shape, at } => {
                let axis = usize::from(axis);
                let inner = shape[axis + 1..].iter().product::<i64>() as usize;
                let outer = shape[..axis].iter().product::<i64>() as usize;
                let extent = shape[axis] as usize;
                let picks = pick(extent).ok_or_else(past)?;
                if picks.iter().any(|&i| i >= extent) {
                    return Err(past());
                }
                let mut out = Vec::with_capacity(outer * picks.len() * inner);
                for o in 0..outer {
                    for &i in &picks {
                        let from = (o * extent + i) * inner;
                        out.extend_from_slice(&at[from..from + inner]);
                    }
                }
                let mut shape = shape;
                shape[axis] = picks.len() as i64;
                Ok(Read::Elements {
                    tensor,
                    shape,
                    at: out,
                })
            }
        }
    };
    let run = |start: i64, len: i64, step: i64| {
        move |_: usize| -> Option<Vec<usize>> {
            (0..len)
                .map(|i| usize::try_from(start + i * step).ok())
                .collect()
        }
    };
    match expr {
        Expr::Src(tensor) => Ok(match shapes.get(tensor) {
            Some(&[rows, cols]) => Read::Legs(vec![Leg {
                tensor: tensor.clone(),
                turned: false,
                rows: (0..rows).collect(),
                cols: (0..cols).collect(),
            }]),
            None => Read::Unseen(tensor.clone()),
        }),
        Expr::Slice {
            src,
            axis,
            start,
            len,
        } => picked(src, *axis, &run(*start, *len, 1)),
        Expr::Stride {
            src,
            axis,
            start,
            len,
            step,
        } => picked(src, *axis, &run(*start, *len, *step)),
        Expr::Gather { src, axis, indices } => picked(src, *axis, &|_| {
            (indices.iter().map(|&i| usize::try_from(i).ok())).collect()
        }),
        Expr::Concat {
            axis: Axis(0),
            parts,
        } => {
            let mut legs = Vec::new();
            for part in parts {
                match read(part, shapes)? {
                    Read::Legs(of) => legs.extend(of),
                    _ => return Err("it joins what the adapter does not tell apart".to_string()),
                }
            }
            Ok(Read::Legs(legs))
        }
        Expr::Cast { src, .. } => read(src, shapes),
        Expr::Repack {
            src,
            layout: RepackLayout::Transposed,
            ..
        } => match read(src, shapes)? {
            Read::Legs(legs) if legs.len() == 1 => {
                let [leg] = <[Leg; 1]>::try_from(legs).expect("one, as asked");
                Ok(Read::Legs(vec![Leg {
                    tensor: leg.tensor,
                    turned: !leg.turned,
                    rows: leg.cols,
                    cols: leg.rows,
                }]))
            }
            _ => Err("it turns several tensors at once".to_string()),
        },
        Expr::Transmute { src, to } => {
            let read = read(src, shapes)?;
            match read {
                Read::Legs(legs) => {
                    let whole = [
                        legs.iter().map(|leg| leg.rows.len()).sum::<usize>() as i64,
                        legs[0].cols.len() as i64,
                    ];
                    if to.shape == whole {
                        return Ok(Read::Legs(legs));
                    }
                    let [leg] = &legs[..] else {
                        return Err("it lays several tensors out anew at once".to_string());
                    };
                    if leg.rows.len() * leg.cols.len() > FOLLOWED {
                        return Err("it is laid out of the tensor element by element".to_string());
                    }
                    let [_, stored] = shapes[&leg.tensor];
                    let at = (leg.rows.iter())
                        .flat_map(|&row| {
                            leg.cols.iter().map(move |&col| {
                                let (r, c) = if leg.turned { (col, row) } else { (row, col) };
                                (r * stored + c) as u32
                            })
                        })
                        .collect();
                    Ok(Read::Elements {
                        tensor: leg.tensor.clone(),
                        shape: to.shape.clone(),
                        at,
                    })
                }
                Read::Elements { tensor, at, .. } => Ok(Read::Elements {
                    tensor,
                    shape: to.shape.clone(),
                    at,
                }),
                Read::Unseen(tensor) => Err(format!("it lays `{tensor}` out anew")),
            }
        }
        _ => Err("it is computed of the tensor, not a part of it".to_string()),
    }
}

/// The one leg whose elements lie at `at`: whole rows and columns of the
/// tensor, as it is stored or turned.
fn matrix(tensor: String, shape: &[i64], at: &[u32], shapes: &Shapes) -> Result<Leg, String> {
    let scattered = || "it takes elements of the tensor, not its rows and columns".to_string();
    let &[rows, cols] = shape else {
        return Err(scattered());
    };
    let (rows, cols) = (rows as usize, cols as usize);
    if rows * cols != at.len() || at.is_empty() {
        return Err(scattered());
    }
    let [_, stored] = shapes[&tensor];
    let place = |row: usize, col: usize, turned: bool| {
        let e = at[row * cols + col] as usize;
        if turned {
            (e % stored, e / stored)
        } else {
            (e / stored, e % stored)
        }
    };
    for turned in [false, true] {
        let leg = Leg {
            tensor: tensor.clone(),
            turned,
            rows: (0..rows).map(|row| place(row, 0, turned).0).collect(),
            cols: (0..cols).map(|col| place(0, col, turned).1).collect(),
        };
        let whole = (0..rows).all(|row| {
            (0..cols).all(|col| place(row, col, turned) == (leg.rows[row], leg.cols[col]))
        });
        if whole {
            return Ok(leg);
        }
    }
    Err(scattered())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The legs a weight is read of say of which released rows and columns it
    /// is, whether they are cut, gathered, joined or turned.
    #[test]
    fn a_weights_rows_and_columns_are_told_of_what_it_is_read_from() {
        let shapes: Shapes = [("m", [6, 4]), ("t", [4, 2])]
            .map(|(name, shape)| (name.to_string(), shape))
            .into();
        let m = || Expr::src("m");
        let leg = |rows: &[usize]| Leg {
            tensor: "m".to_string(),
            turned: false,
            rows: rows.to_vec(),
            cols: (0..4).collect(),
        };
        let cut = legs(&m().slice(0, 2, 2), [2, 4], &shapes);
        assert_eq!(cut, Ok(vec![leg(&[2, 3])]));
        let regrouped = Expr::concat(
            0,
            vec![
                m().slice(0, 0, 1),
                m().slice(0, 3, 1),
                m().gather(0, vec![5, 1]),
            ],
        );
        assert_eq!(
            legs(&regrouped, [4, 4], &shapes),
            Ok(vec![leg(&[0, 3, 5, 1])])
        );
        // A tensor the adapter leaves alone is as wide as what is left over.
        let joined = legs(&Expr::concat(0, vec![Expr::src("u"), m()]), [8, 4], &shapes).unwrap();
        assert_eq!(joined[0].rows, [0, 1]);
        assert_eq!(joined[1], leg(&[0, 1, 2, 3, 4, 5]));

        let raw = checkpoint::types::Encoding::Raw(checkpoint::types::DType::Bf16);
        let turned =
            crate::import::permuted(&Expr::src("t"), vec![4, 2], vec![1, 0], &raw, &[]).unwrap();
        assert_eq!(
            legs(&turned, [2, 4], &shapes),
            Ok(vec![Leg {
                tensor: "t".to_string(),
                turned: true,
                rows: vec![0, 1],
                cols: vec![0, 1, 2, 3],
            }])
        );
        assert!(legs(&m().scale(2.0), [6, 4], &shapes).is_err());
    }
}
