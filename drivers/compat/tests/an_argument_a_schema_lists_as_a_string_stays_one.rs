//! A schema says an argument is a string by its `type`, or lists the strings
//! it may be (`enum`, `const`) and states none. One that also reads as JSON,
//! `"1"` or `"true"`, is a string all the same, in every family whose calls
//! are untyped text.

use compat::formats::{chatml, glm, hunyuan, intellect, lfm, mimo, minimax, muse, nemotron, qwen4};
use compat::tagged::{CallSyntax, Family};
use compat::tools::schema;
use serde_json::json;

/// The arguments of the one call `text` holds, as the client gets them.
fn read<F: Family>(family: &F, text: &str, tools: &[String]) -> String {
    let calls = match family.calls() {
        CallSyntax::Tagged { parse, .. } => parse(text).into_iter().collect(),
        CallSyntax::Turn(turn) => (turn.parse)(text).expect("the text holds a call"),
    };
    let (name, arguments) = calls.into_iter().next().expect("the text holds a call");
    family.held(name, arguments, tools).remove(0).1
}

/// The arguments of the one call `text` holds, by the ChatML readers.
fn demuxed(text: &str, tools: &[String]) -> [String; 2] {
    let bytes = || chatml::demux::Text::new(|token| vec![token as u8]);
    let id = String::new;
    let mut chatml = chatml::demux::Demux::new(bytes, None, false, id(), 0, tools, true);
    let mut qwen4 = qwen4::demux::Demux::new(bytes, (256, 257), false, id(), 0, tools);
    for token in text.bytes().map(u32::from) {
        chatml.feed(token);
        qwen4.feed(token);
    }
    [chatml.tool_calls, qwen4.tool_calls].map(|mut calls| calls.remove(0).arguments)
}

#[test]
fn an_argument_a_schema_lists_as_a_string_stays_one() {
    let named = |format: &str| json!({ "format": format });
    let none = json!({});
    let glm = glm::Variant::stated(&named("glm47"), &none).unwrap();
    let lfm = lfm::Variant::stated(&named("lfm3"), &none).unwrap();
    let m2 = minimax::Variant::stated(&named("m2"), &none).unwrap();
    let m3 = minimax::Variant::stated(&named("m3"), &none).unwrap();
    let hunyuan = hunyuan::Template::stated(&none, &none).unwrap();

    let mut wrong = Vec::new();
    for (schema, value, want) in [
        (json!({"enum": ["1", "2"]}), "1", json!("1")),
        (json!({"enum": ["true", "false"]}), "true", json!("true")),
        (json!({"const": "1"}), "1", json!("1")),
        (
            json!({"type": "string", "enum": ["1", "2"]}),
            "1",
            json!("1"),
        ),
        (json!({"type": "string"}), "{\"a\":1}", json!("{\"a\":1}")),
        (
            json!({"anyOf": [{"type": "string"}, {"type": "null"}]}),
            "1",
            json!("1"),
        ),
        (json!({"type": ["string", "null"]}), "null", json!(null)),
        (json!({"$ref": "#/$defs/some"}), "1", json!("1")),
        // (a number listed, or one no list names, is a number)
        (json!({"enum": [1, 2]}), "1", json!(1)),
        (json!({"type": "integer"}), "1", json!(1)),
        (json!({}), "1", json!(1)),
    ] {
        let tools = [
            json!({"type": "function", "function": {"name": "pick", "parameters": {
                "type": "object", "properties": {"size": schema},
                "$defs": {"some": {"anyOf": [{"$ref": "#/$defs/some"}, {"$ref": "#/$defs/one"}]},
                    "one": {"type": "string"}},
            }}})
            .to_string(),
        ];
        let want = json!({ "size": want }).to_string();
        let text = json!({ "size": value }).to_string();
        let ns = "]<]minimax[>[";
        let [chatml, qwen4] = demuxed(
            &format!(
                "<tool_call>\n<function=pick>\n<parameter=size>\n{value}\n</parameter>\n</function>\n</tool_call>"
            ),
            &tools,
        );
        for (family, got) in [
            (
                "glm",
                read(
                    &glm,
                    &format!("pick<arg_key>size</arg_key><arg_value>{value}</arg_value>"),
                    &tools,
                ),
            ),
            (
                "lfm",
                read(
                    &lfm,
                    &format!(
                        "\n<function=pick>\n<parameter=size>\n{value}\n</parameter>\n</function>\n"
                    ),
                    &tools,
                ),
            ),
            (
                "mimo",
                read(
                    &mimo::Variant::V26,
                    &format!("<function=pick><parameter=size>{value}</parameter></function>"),
                    &tools,
                ),
            ),
            (
                "minimax m2",
                read(
                    &m2,
                    &format!(
                        "\n<invoke name=\"pick\">\n<parameter name=\"size\">{value}</parameter>\n</invoke>\n</minimax:tool_call>"
                    ),
                    &tools,
                ),
            ),
            (
                "minimax m3",
                read(
                    &m3,
                    &format!(
                        "{ns}<invoke name=\"pick\">{ns}<size>{value}{ns}</size>{ns}</invoke>{ns}</tool_call>"
                    ),
                    &tools,
                ),
            ),
            (
                "hunyuan",
                read(
                    &hunyuan,
                    &format!(
                        "<tool_call:opensource>pick<arg_key:opensource>size</arg_key:opensource><arg_value:opensource>{value}</arg_value:opensource></tool_call:opensource></tool_calls:opensource>"
                    ),
                    &tools,
                ),
            ),
            (
                "nemotron",
                read(
                    &nemotron::Variant::default(),
                    &format!("<function=pick><parameter=size>{value}</parameter></function>"),
                    &tools,
                ),
            ),
            ("intellect", intellect::typed("pick", &text, &tools)),
            ("chatml", chatml),
            ("qwen4", qwen4),
            (
                "muse",
                muse::calls(
                    &format!(
                        "<atem:function_calls>\n<atem:invoke name=\"pick\">\n<atem:parameter name=\"size\">{value}</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"
                    ),&tools
                )
                .expect("the text holds a call")
                .remove(0)
                .1,
            ),
            ("invoke", schema::typed("pick", &text, &tools)),
        ] {
            if got != want {
                wrong.push(format!("{family}, {schema}: {got}, not {want}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}
