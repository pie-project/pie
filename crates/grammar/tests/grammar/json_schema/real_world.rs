use crate::common::{grammar_accepts, matcher_over};
use ::grammar::bitmask;
use ::grammar::json_schema::{JsonSchemaOptions, builtin_json_grammar, json_schema_to_grammar};

#[test]
fn json_negative_cases() {
    let g = builtin_json_grammar().unwrap();

    let cases = [
        (r#"{"key": "val"#, "truncated object"),
        (r#"[1, 2, 3"#, "truncated array"),
        (r#"{"key" "value"}"#, "missing colon"),
        (r#"[1,,2]"#, "double comma"),
        ("042", "leading zero"),
        ("{'key': 'val'}", "single quotes"),
        (r#"{"a":1} extra"#, "trailing content"),
        ("{\"a\":}", "missing value"),
        ("[,1]", "leading comma"),
        ("\"unclosed", "unclosed string"),
        ("{", "single open brace"),
        ("[", "single open bracket"),
        ("{]", "mismatched brackets"),
        ("", "empty input"),
        (" ", "whitespace only"),
    ];

    for (input, desc) in &cases {
        assert!(
            !grammar_accepts(&g, input),
            "should reject {}: {:?}",
            desc,
            input
        );
    }
}

#[test]
fn bitmask_mid_json_object() {
    let mut m = matcher_over(
        builtin_json_grammar().unwrap(),
        &["{", "}", "\"", "name", ":", " ", "42", "true", "[", "]"],
    );

    assert!(m.accept_string(r#"{"name":"#));

    let bm = m.fill_next_token_mask();

    assert!(
        bitmask::get_bit(&bm, 2),
        "quote (string start) should be valid"
    );
    assert!(bitmask::get_bit(&bm, 6), "42 (number) should be valid");
    assert!(bitmask::get_bit(&bm, 7), "true should be valid");
    assert!(
        bitmask::get_bit(&bm, 0),
        "{{ (nested object) should be valid"
    );
    assert!(bitmask::get_bit(&bm, 8), "[ (array) should be valid");
    assert!(
        !bitmask::get_bit(&bm, 1),
        "}} should not be valid after colon"
    );
    assert!(
        !bitmask::get_bit(&bm, 9),
        "] should not be valid after colon"
    );
}

#[test]
fn json_schema_optional_fields() {
    let schema = r#"{
        "type": "object",
        "properties": {
            "a": {"type": "integer"},
            "b": {"type": "string"}
        },
        "additionalProperties": false
    }"#;

    let opts = JsonSchemaOptions {
        any_whitespace: false,
        strict_mode: false,
    };
    let g = json_schema_to_grammar(schema, &opts).unwrap();

    assert!(grammar_accepts(&g, r#"{}"#));
    assert!(grammar_accepts(&g, r#"{"a":42}"#));
    assert!(grammar_accepts(&g, r#"{"a":42,"b":"hello"}"#));
    assert!(!grammar_accepts(&g, r#"{"b":"hello","a":42}"#));
}
