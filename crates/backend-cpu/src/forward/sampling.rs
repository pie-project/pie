//! What a drafter picks on the host.

use poem_ir::{Operands, Sampling};

use super::Run;

/// The column of a row's largest value, the first of equals.
fn argmax(row: &[f32]) -> i32 {
    let mut best = 0;
    for (i, v) in row.iter().enumerate() {
        if *v > row[best] {
            best = i;
        }
    }
    best as i32
}

impl Run<'_> {
    pub(super) fn sampling(&mut self, op: &Sampling) -> Result<(), String> {
        match op {
            Sampling::Argmax { xs, y } => {
                let of = xs
                    .iter()
                    .map(|&x| self.floats(x))
                    .collect::<Result<Vec<_>, _>>()?;
                let rows = of.first().ok_or("an argmax over nothing")?.rows;
                let picks = (0..rows)
                    .flat_map(|r| of.iter().map(move |x| argmax(x.row(r))))
                    .collect();
                self.put_ints(*y, rows, xs.len(), picks);
                Ok(())
            }
            _ => Err(format!("`{}` has no host forward", Operands::name(op))),
        }
    }
}
