//! One candidate for explicit uniform expert placement.
use spec_macros::{sketch, spec};

pub enum Unplaceable {
    Empty,
    Short { experts: u32, places: u32 },
}

pub struct Placement {
    pub experts: u32,
    pub ranks: u32,
    pub slots: u32,
    pub held: Vec<u32>,
}

impl Placement {
    #[spec("Each rank owns a block of `slots` positions. Position p holds expert p % experts.")]
    #[requires("The total number of positions fits in u32.")]
    #[ensures("Any zero dimension gives Empty. Otherwise, too few positions gives Short.")]
    pub fn uniform(experts: u32, ranks: u32, slots: u32) -> Result<Self, Unplaceable> {
        sketch! { r#"
            Check capacity across all ranks.
            Fill held in rank order, cycling through the experts from zero.
        "# }
    }
}
