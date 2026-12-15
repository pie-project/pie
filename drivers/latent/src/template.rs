//! How the model's text encoder reads a prompt, as its `driver_args` state
//! it: `prompt`, a pattern with one `{}` where the prompt goes (`"{}"`, the
//! text alone, where none is stated), and `drop`, how many leading rows of the
//! encoder's output are the template's own and cut (none).

use inferlet::latent::PromptTemplate;
use serde_json::Value;

/// A key this driver does not read, or a value of another type, is refused
/// by name.
pub fn of_args(args: &Value) -> Result<PromptTemplate, String> {
    let (mut prompt, mut drop) = ("{}", 0);
    match args {
        Value::Null => {}
        Value::Object(args) => {
            for (key, value) in args {
                match key.as_str() {
                    "prompt" => {
                        prompt = value.as_str().ok_or_else(|| {
                            format!("`driver_args.prompt` is a string, not {value}")
                        })?;
                    }
                    "drop" => {
                        drop = value
                            .as_u64()
                            .and_then(|n| u32::try_from(n).ok())
                            .ok_or_else(|| {
                                format!("`driver_args.drop` is a count of rows, not {value}")
                            })?;
                    }
                    other => {
                        return Err(format!(
                            "the latent driver reads `prompt` and `drop` from `driver_args`, not \
                             `{other}`"
                        ));
                    }
                }
            }
        }
        other => {
            return Err(format!(
                "the latent driver's `driver_args` is a table, not {other}"
            ));
        }
    }
    PromptTemplate::new(prompt, drop).map_err(|why| format!("`driver_args.prompt`: {why}"))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn the_template_is_the_text_alone_where_none_is_stated() {
        for args in [Value::Null, json!({}), json!({"prompt": "{}", "drop": 0})] {
            assert_eq!(of_args(&args), Ok(PromptTemplate::default()), "{args}");
        }
        let stated = of_args(&json!({"prompt": "<s>{}</s>", "drop": 3})).unwrap();
        assert_eq!(stated.drop, 3);
        assert_eq!(stated.pieces("hi").text(), "<s>hi</s>");
    }

    #[test]
    fn a_key_or_a_value_it_does_not_read_is_refused_by_name() {
        for (args, named) in [
            (json!({"promt": "{}"}), "`promt`"),
            (json!({"prompt": 1}), "`driver_args.prompt`"),
            (json!({"prompt": "nowhere"}), "`driver_args.prompt`"),
            (json!({"drop": -1}), "`driver_args.drop`"),
            (json!({"drop": "34"}), "`driver_args.drop`"),
            (json!(["{}"]), "a table"),
        ] {
            let why = of_args(&args).unwrap_err();
            assert!(why.contains(named), "{args}: {why}");
        }
    }
}
