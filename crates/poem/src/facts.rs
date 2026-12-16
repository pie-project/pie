//! The facts a program states of its model by name
//! (`model(..., facts = {"latent.channels": 32})`): values a guest reads,
//! not the host. The host passes them through without knowing a name.

/// One stated value.
#[derive(Debug, Clone, PartialEq)]
pub enum FactValue {
    Flag(bool),
    Int(i64),
    Float(f64),
    Text(String),
    Ints(Vec<i64>),
    Floats(Vec<f64>),
}

/// Every fact a model states, by name, in name order.
pub type Facts = Vec<(String, FactValue)>;

/// The facts of the block drafter `drafter` (`block_drafter(...)`), by the
/// names a guest reads them by: the rows of its pass, the id its mask rows
/// carry, and the first row whose readout is a proposal.
#[must_use]
pub fn of_drafter(drafter: poem_ir::BlockDrafter) -> Facts {
    vec![
        (
            "draft.mask_token".into(),
            FactValue::Int(drafter.mask_token.into()),
        ),
        (
            "draft.proposals_from".into(),
            FactValue::Int(drafter.proposals_from.into()),
        ),
        ("draft.rows".into(), FactValue::Int(drafter.rows.into())),
    ]
}
