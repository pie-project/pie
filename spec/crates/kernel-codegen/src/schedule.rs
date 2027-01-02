//! Internal placement, instruction selection and validation for a single kernel.
use super::{Error, KernelImage};
use spec_macros::{sketch, spec};

use kernel_ir::{DType, Kernel, Value};
use target::Target;

pub struct Coordinate {
    pub instance: Vec<u64>,
    pub element: Vec<u32>,
}

#[spec(
    "Distribution describes who holds a logical element. Addressing remains with the original view."
)]
pub trait Distribution {
    fn locate(&self, participant: u32, local_slot: u32) -> Option<Coordinate>;
}

pub struct Instruction {
    pub name: String,
    pub operands: Vec<Box<dyn Distribution>>,
    pub result: Box<dyn Distribution>,
    pub accumulation: Option<DType>,
    pub scratch_bytes: u64,
}

pub enum Step {
    Execute {
        instruction: Instruction,
        inputs: Vec<Value>,
        results: Vec<Value>,
    },
    Branch {
        condition: Value,
        yes: Vec<Step>,
        no: Vec<Step>,
    },
    Loop {
        count: Value,
        carried: Vec<Value>,
        body: Vec<Step>,
    },
    Redistribute {
        value: Value,
        from: Box<dyn Distribution>,
        to: Box<dyn Distribution>,
    },
    Wait {
        producer: usize,
    },
    Release {
        last_reader: usize,
    },
}

pub struct Schedule {
    pub steps: Vec<Step>,
    pub peak_bytes: u64,
}
#[spec(
    "Describe legal instructions before planning. Each emitter owns native alternatives, lane mappings and exact operand, accumulator and result constraints. Keep hardware instruction catalogs out of kernel-ir and target. Emit the checked schedule without revising its precision or effects."
)]
pub trait Emitter {
    fn instructions(&self, target: &Target, kernel: &Kernel) -> Vec<Instruction>;
    fn emit(
        &self,
        target: &Target,
        schedule: &Schedule,
        kernel: &Kernel,
    ) -> Result<KernelImage, Error>;
}

#[spec("Infer layouts across all connected uses in one kernel, including loop back edges.")]
#[ensures(
    "An unsupported schedule can be declined. A successful image exposes every launch requirement."
)]
#[ensures(
    "Count logical elements once per instance. Preserve rounding, participation, visibility and last use across redistribution and loop iterations."
)]
pub(super) fn lower(
    kernel: &Kernel,
    target: &Target,
    emitter: &dyn Emitter,
    tuning: Option<&profile::Profile>,
) -> Result<KernelImage, Error> {
    sketch! { r#"
        Check the logical program. Match the precise ISA variant, enabled features and instruction shape. Never extrapolate a subgroup layout from width alone. Propagate compatible placements across loads, dots, reductions and stores.
        Compare product orientations together. Distinguish logical transpose from physical redistribution.
        Rank legal internal schedules by conversions, packed transfers, occupancy, scratch, barriers and overlap. Start with deterministic structural estimates. Use compatible local observations or fits only within their scope. Preserve the baseline on ties or noise.
        Keep the caller's layout, public scratch contract, arithmetic and launch count fixed. Leave cross-kernel choices to the compiler. Never time a candidate or consult a native build.
        Check lane participation, duplicate copies, carried values, visibility and last readers before overwrite.
        Only emit after verifying every hard constraint. Tuning cannot relax arithmetic or effects.
    "# }
}
