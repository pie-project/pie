use ::grammar::json_schema::{JsonSchemaOptions, json_schema_to_grammar};

#[test]
fn core_every_case() {
    test_object_min_gt_max_properties_error();
    test_object_required_exceeds_max_properties_error();
}

fn test_object_min_gt_max_properties_error() {
    let schema = r#"{"type": "object", "minProperties": 5, "maxProperties": 2}"#;
    let opts = JsonSchemaOptions {
        strict_mode: false,
        any_whitespace: false,
    };
    let result = json_schema_to_grammar(schema, &opts);
    assert!(result.is_err());
    let msg = result.unwrap_err().to_string();
    assert!(
        msg.contains("minProperties") && msg.contains("maxProperties"),
        "unexpected error: {}",
        msg
    );
}

fn test_object_required_exceeds_max_properties_error() {
    let schema = r#"{
        "type": "object",
        "properties": {"a": {"type": "string"}, "b": {"type": "string"}, "c": {"type": "string"}},
        "required": ["a", "b", "c"],
        "maxProperties": 2
    }"#;
    let opts = JsonSchemaOptions {
        any_whitespace: false,
        ..Default::default()
    };
    let result = json_schema_to_grammar(schema, &opts);
    assert!(result.is_err());
    let msg = result.unwrap_err().to_string();
    assert!(
        msg.contains("required") && msg.contains("maxProperties"),
        "unexpected error: {}",
        msg
    );
}
