//! The GLM driver: GLM-4.5 to 5.3 chat over the OpenAI, Anthropic and Gemini
//! APIs. The releases' templates are four forms, and the route's
//! `args` say which ([`template::Variant`]).
//!
//! Its `main` serves each request by [`compat::tagged`], over the
//! release's template ([`template`]).

pub use compat::formats::glm as template;

#[inferlet::driver]
async fn serve(req: inferlet::Request, args: serde_json::Value) -> inferlet::Response {
    compat::tagged::serve::<template::Variant>(req, args).await
}

#[cfg(test)]
mod golden;

#[cfg(test)]
mod tests {
    use compat::ChatRequest;
    use inferlet::demux::Text;

    use crate::template::{STOPS, Variant};
    use serde_json::json;

    type Model = compat::tagged::Model<Variant>;

    /// The model's tokens; an answer's text is single bytes past 256.
    const THINK: (u32, u32) = (1, 2);

    fn read(format: &str, thinking: bool, answer: &[(u32, &str)]) -> compat::turn::Answer {
        let model = Model {
            family: Variant::of_args(&json!({ "format": format })).unwrap(),
            stops: vec![3],
            bos: None,
            think: Some(THINK),
        };
        let mut req = ChatRequest::new(Vec::new());
        req.tools = vec![
            json!({"function": {"name": "f", "parameters": {
            "properties": {"a": {"type": "string"}}}}})
            .to_string(),
        ];
        let text = || Text::new(|t| vec![u8::try_from(t - 256).unwrap()]);
        let demux = model.demux(text, thinking, true);
        let mut tokens = Vec::new();
        for &(token, text) in answer {
            if token != 0 {
                tokens.push(token);
            }
            for byte in text.bytes() {
                tokens.push(256 + u32::from(byte));
            }
        }
        compat::turn::answer(
            &req,
            |host| model.reader(demux, None, false, host, &req),
            tokens,
            None,
        )
    }

    #[test]
    fn an_answer_reads_as_reasoning_then_content_then_calls() {
        let lines = "\nOn it.\n<tool_call>f\n<arg_key>a</arg_key>\n<arg_value>1</arg_value>\n</tool_call>\n<tool_call>f\n</tool_call>";
        let tight = "On it.<tool_call>f<arg_key>a</arg_key><arg_value>1</arg_value></tool_call><tool_call>f</tool_call>";
        for out in [
            read("glm45", false, &[(0, "\n"), (1, "why"), (2, lines)]),
            read("glm47", true, &[(0, "why"), (2, tight)]),
        ] {
            assert_eq!(out.reasoning, "why");
            assert_eq!(out.content.trim_end(), "On it.");
            let calls: Vec<_> = out
                .tool_calls
                .iter()
                .map(|c| (c.name.as_str(), c.arguments.as_str()))
                .collect();
            assert_eq!(calls, [("f", r#"{"a":"1"}"#), ("f", "{}")]);
            assert_ne!(out.tool_calls[0].id, out.tool_calls[1].id);
        }
    }

    #[test]
    fn a_tokenizer_without_the_turns_tokens_is_refused_by_the_one_it_lacks() {
        let args = json!({"format": "glm47"});
        let Err(refused) = Model::find(&args, |t| (t != STOPS[0]).then_some(7)) else {
            panic!("found");
        };
        assert!(refused.contains(STOPS[0]), "{refused}");
        assert!(Model::find(&args, |_| Some(7)).is_ok());
        assert!(Model::find(&json!({"form": 1}), |_| Some(7)).is_err());
    }
}
