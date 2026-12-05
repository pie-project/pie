//! The interpreter with the wafer's draw bound in: the host runs what a pass keeps, never the
//! logits.

use eta_exec::{ExecPlan, Value};

/// The interpreter with a program's draw answered (`Plane::fire_bound`): the draw's value is
/// the tokens taken, its output is never bound, and only what the stage's puts need past the
/// draw runs.
pub struct Bound<'a> {
    pub output: &'a str,
    pub draw: u32,
    pub tokens: Vec<i32>,
}

impl eta_exec::StageRunner for Bound<'_> {
    fn binds(&self, root: &eta_compiler::codegen::launch::LaunchValue) -> bool {
        root.output.as_deref() == Some(self.output)
    }

    fn run(
        &mut self,
        plan: &ExecPlan,
        sp: &eta_exec::StagePlan,
        _roots: &[u32],
        wanted: &[u32],
        vals: &mut [Value],
    ) -> eta_exec::Result<()> {
        use eta_compiler::eval::interp::Evaled;
        let package = &plan.package;
        let by_result = package.stages[sp.stage_index]
            .ops
            .iter()
            .map(|o| (o.result_id, o))
            .collect();
        let needed = crate::vm::draw::needed(wanted.iter().copied(), &by_result, self.draw);
        let no_outputs = eta_compiler::eval::interp::PassInputs::default();
        let ty_of = |id: u32| plan.types[id as usize];
        let fault = |message: String| eta_exec::Error { message };
        for &id in &sp.value_ids {
            if !needed.contains(&id) {
                continue;
            }
            if id == self.draw {
                let tokens = std::mem::take(&mut self.tokens);
                vals[id as usize] = match package.values[id as usize].dtype {
                    eta_ir::Dtype::U32 => Value::U32(tokens.iter().map(|&t| t as u32).collect()),
                    _ => Value::I32(tokens),
                };
                continue;
            }
            let Some(op) = sp.op_by_result.get(&id).and_then(|&k| sp.ops.get(k)) else {
                continue;
            };
            match eta_compiler::eval::interp::eval_op(op, vals, &ty_of, &no_outputs, &package.names)
                .map_err(|e| fault(e.to_string()))?
            {
                Evaled::One(value) => vals[id as usize] = value,
                Evaled::Two(first, second) => {
                    vals[id as usize] = first;
                    vals[id as usize + 1] = second;
                }
                Evaled::Kernel { args, .. } => match args[..] {
                    [arg] => vals[id as usize] = vals[arg as usize].clone(),
                    _ => {
                        return Err(fault(format!(
                            "value {id}: the identity boundary takes one value"
                        )));
                    }
                },
                Evaled::Sink { .. } => {}
                Evaled::Chan(_) => {
                    return Err(fault(format!(
                        "value {id}: a channel op among a stage's ops"
                    )));
                }
            }
        }
        Ok(())
    }
}
