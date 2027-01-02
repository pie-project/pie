use crate::Error;
use spec_macros::spec;
use tensor_ir::ParameterInput;
use weights::Schema;

#[spec(
    "Look up exactly the declared keys. A guard may skip a read but cannot relax startup checks. Preserve lookup failures, including ambiguous and missing names."
)]
pub(super) fn check(inputs: &[ParameterInput], schema: &dyn Schema) -> Result<(), Error> {
    for input in inputs {
        let expected = &input.parameter;
        let actual = schema.describe(&expected.name).map_err(Error::Source)?;
        if actual.parameter != *expected {
            return Err(Error::Mismatch(expected.name.clone()));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use dtype::{DType, Scalar};
    use tensor::{TensorType, parameter::Parameter};
    use tensor_ir::Value;
    use weights::{Input, Snapshot};

    struct Headers(Result<Parameter, fn() -> weights::Error>);
    impl Schema for Headers {
        fn snapshot(&self) -> Snapshot {
            Snapshot {
                owner: 2,
                generation: 1,
            }
        }
        fn describe(&self, name: &str) -> Result<Input, weights::Error> {
            assert_eq!(name, "projection");
            match &self.0 {
                Ok(p) => Ok(Input {
                    parameter: p.clone(),
                    pieces: vec![],
                }),
                Err(error) => Err(error()),
            }
        }
    }

    fn input() -> ParameterInput {
        ParameterInput {
            value: Value(0),
            parameter: Parameter {
                name: "projection".into(),
                version: 4,
                tensor: TensorType {
                    element: DType::Scalar(Scalar::BF16),
                    shape: vec![8, 4],
                },
            },
        }
    }

    #[test]
    fn binding_needs_only_declarations() {
        let schema = Headers(Ok(input().parameter));
        check(&[input()], &schema).unwrap();
    }

    #[test]
    fn extra_keys_cannot_enable_vision_and_partial_vision_cannot_fall_back() {
        struct Package(bool);
        impl Schema for Package {
            fn snapshot(&self) -> Snapshot {
                Snapshot {
                    owner: 2,
                    generation: 1,
                }
            }
            fn describe(&self, name: &str) -> Result<Input, weights::Error> {
                if name == "norm" && !self.0 {
                    return Err(weights::Error::Missing(name.into()));
                }
                assert!(matches!(name, "projection" | "norm"));
                let mut parameter = input().parameter;
                parameter.name = name.into();
                Ok(Input {
                    parameter,
                    pieces: vec![],
                })
            }
        }
        let text = [];
        let mut vision = [input(), input()];
        vision[1].value = Value(1);
        vision[1].parameter.name = "norm".into();
        check(&text, &Package(true)).unwrap();
        check(&text, &Package(false)).unwrap();
        check(&vision, &Package(true)).unwrap();
        assert!(
            matches!(check(&vision, &Package(false)), Err(Error::Source(weights::Error::Missing(n))) if n == "norm")
        );
    }

    #[test]
    fn name_version_dtype_and_shape_all_matter() {
        let p = input().parameter;
        let mut changed = [p.clone(), p.clone(), p.clone(), p];
        changed[0].name = "other".into();
        changed[1].version += 1;
        changed[2].tensor.element = DType::Scalar(Scalar::F16);
        changed[3].tensor.shape.reverse();
        for other in changed {
            assert!(matches!(
                check(&[input()], &Headers(Ok(other))),
                Err(Error::Mismatch(_))
            ));
        }
    }

    #[test]
    fn missing_or_invalid_bindings_always_fail() {
        let missing = Headers(Err(|| weights::Error::Missing("projection".into())));
        assert!(matches!(
            check(&[input()], &missing),
            Err(Error::Source(weights::Error::Missing(_)))
        ));
        for bad in [
            Headers(Err(|| weights::Error::Integrity("projection".into()))),
            Headers(Err(|| weights::Error::Ambiguous {
                name: "projection".into(),
                roots: vec![1, 2],
            })),
            Headers(Err(|| weights::Error::Missing("scale".into()))),
        ] {
            assert!(matches!(check(&[input()], &bad), Err(Error::Source(_))));
        }
    }
}
