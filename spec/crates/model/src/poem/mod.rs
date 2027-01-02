//! The optional model language. The importer and external kernels use separate environments.
use spec_macros::{sketch, spec};
use tensor_ir::Graph;
use weights::Schema;

pub struct Definition<'a> {
    pub entry: &'a str,
    /// The application supplies the complete set of authorized modules.
    pub modules: &'a [(&'a str, &'a str)],
    /// Supplied by the application at startup. There is no automatic choice.
    pub variant: &'a str,
    pub attributes: &'a [(String, String)],
}

#[derive(Debug)]
pub enum Error {
    Syntax(String),
    Type(dtype::Invalid),
    Missing(String),
    Conflict(String),
    Source(weights::Error),
    Invalid(tensor_ir::Invalid),
}

#[spec(
    "Evaluate only the supplied modules, variant and arguments. Reject unknown variants, conflicting selections and missing required arguments. Never infer them from weights, a target or an invocation.",
    "Freeze the computation, required keys, shapes and canonical types before consulting the schema. Only the recorder may resolve immutable versions for these exact keys. Never expose lookup results or availability to model code.",
    "Record all selected components, including weightless ones. Reject missing or incompatible declarations without trying another variant. Read no payloads."
)]
pub fn record(definition: Definition<'_>, schema: &dyn Schema) -> Result<Graph, Error> {
    if definition.variant.trim().is_empty() {
        return Err(Error::Missing("variant".into()));
    }
    sketch! { r#"
        Evaluate the requested .poem variant in an isolated environment with no schema access.
        Record its operations, axes, guards, effects, casts and outputs. Keep tokenizer data opaque.
        Attach the selected keys' versions from the pinned schema and check the resulting graph.
    "# }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variant_is_required_before_lookup() {
        struct Unreadable;
        impl Schema for Unreadable {
            fn snapshot(&self) -> weights::Snapshot {
                panic!("no snapshot expected")
            }
            fn describe(&self, _: &str) -> Result<weights::Input, weights::Error> {
                panic!("no weight lookup expected")
            }
        }
        let definition = Definition {
            entry: "family",
            modules: &[],
            variant: "",
            attributes: &[],
        };
        assert!(
            matches!(record(definition, &Unreadable), Err(Error::Missing(key)) if key == "variant")
        );
    }
}
