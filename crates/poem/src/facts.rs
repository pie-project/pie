//! The facts a program states of its model by name
//! (`model(..., facts = {"latent.channels": 32})`): values a guest reads.
//! The host passes them through without knowing a name, but for
//! [`CONTEXT`], the context the model serves, which sizes its budgets.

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

/// The fact naming the context a model serves, in tokens, where its
/// checkpoint's config would read as another.
pub const CONTEXT: &str = "context.max";

/// The context `facts` state ([`CONTEXT`]), where they state one.
#[must_use]
pub fn context(facts: &Facts) -> Option<i64> {
    facts.iter().find_map(|(name, value)| match value {
        FactValue::Int(context) if name == CONTEXT => Some(*context),
        _ => None,
    })
}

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
