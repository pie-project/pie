//! A driver's knobs are its model's: the program a deployment serves
//! states them (`model(..., driver, driver_args)`), and a launch whose
//! input is an Envelope (`{"path", "body", ...}`, what the gateway relays a
//! request as) carries them to the driver as its `driver_args`. A request
//! does not choose them: an Envelope that states its own is refused.

use anyhow::{Result, bail};
use serde_json::Value;

/// `input` with the served program's driver knobs laid in, where it is an
/// Envelope.
pub(super) fn laid(input: String) -> Result<String> {
    let stated = crate::catalog::served_program()
        .and_then(|deployment| deployment.program()?.program.driver());
    lay(input, stated.map(|(_, args)| args))
}

/// `input` with `args` as its `driver_args`, where it is an Envelope; as it
/// is otherwise, and where no program states any.
fn lay(input: String, args: Option<Value>) -> Result<String> {
    let Ok(Value::Object(mut envelope)) = serde_json::from_str::<Value>(&input) else {
        return Ok(input);
    };
    if !(envelope.contains_key("path") && envelope.contains_key("body")) {
        return Ok(input);
    }
    if envelope.contains_key("driver_args") {
        bail!(
            "the launch states its own `driver_args`; a driver's knobs are its model's \
             (`model(..., driver_args = ...)`), and a request does not choose them"
        );
    }
    let Some(args) = args else {
        return Ok(input);
    };
    envelope.insert("driver_args".to_string(), args);
    Ok(Value::Object(envelope).to_string())
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::lay;

    #[test]
    fn a_programs_driver_args_ride_an_envelope_and_a_request_states_none() {
        let envelope = json!({"path": "/v1/chat/completions", "body": {"model": "m"}}).to_string();
        let args = json!({"xml_tools": false, "think_cue": true});
        // Laid in.
        let laid: serde_json::Value =
            serde_json::from_str(&lay(envelope.clone(), Some(args.clone())).unwrap()).unwrap();
        assert_eq!(laid["driver_args"], args);
        assert_eq!(laid["body"]["model"], "m");
        // No program states any: as it was.
        assert_eq!(lay(envelope.clone(), None).unwrap(), envelope);
        // Not an Envelope: as it was, whatever is stated.
        for other in ["plain text", "[1, 2]", r#"{"prompt": "hi"}"#] {
            assert_eq!(lay(other.to_string(), Some(args.clone())).unwrap(), other);
        }
        // An Envelope stating its own: refused, not overridden, stated or not.
        let own =
            json!({"path": "/v1/chat/completions", "body": {}, "driver_args": {"xml_tools": true}})
                .to_string();
        for stated in [Some(args), None] {
            let refused = lay(own.clone(), stated).unwrap_err().to_string();
            assert!(refused.contains("does not choose them"), "{refused}");
        }
    }
}
