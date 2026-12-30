//! The MiniMax driver: MiniMax-M2 to M3.1 chat over the OpenAI, Anthropic and
//! Gemini APIs. The releases' templates are three forms, and each tells its
//! model what it is; the route's `args` say both
//! ([`template::Variant`]).
//!
//! Its `main` serves each request by [`compat::tagged`], over the
//! release's template ([`template`]).

pub use compat::formats::minimax as template;

#[inferlet::driver]
async fn serve(req: inferlet::Request, args: serde_json::Value) -> inferlet::Response {
    compat::tagged::serve::<template::Variant>(req, args).await
}

#[cfg(test)]
mod tests {
    use compat::{ChatRequest, Host};
    use inferlet::demux::Text;

    use crate::template::{STOPS, Variant};
    use serde_json::json;

    type Model = compat::tagged::Model<Variant>;

    /// The model's tokens; an answer's text is single bytes past 256.
    const THINK: (u32, u32) = (1, 2);

    fn read(format: &str, thinking: bool, answer: &[(u32, &str)]) -> compat::turn::Answer {
        let (meta, args) = (json!({ "format": format }), json!({"identity": ""}));
        let model = Model {
            family: Variant::stated(&meta, &args).unwrap(),
            stops: vec![3],
            bos: None,
            think: Some(THINK),
            calls_open: None,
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
        let read = |host: &Host| model.reader(demux, Some(THINK), thinking, host, &req);
        compat::turn::answer(&req, read, tokens, None)
    }

    #[test]
    fn an_answer_reads_as_reasoning_then_content_then_calls() {
        let m2 = "\n\nOn it.\n<minimax:tool_call>\n<invoke name=\"f\">\n<parameter name=\"a\">1</parameter>\n</invoke>\n<invoke name=\"f\">\n</invoke>\n</minimax:tool_call>";
        let m3 = "On it.]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"f\">]<]minimax[>[<a>1]<]minimax[>[</a>]<]minimax[>[</invoke>\n]<]minimax[>[<invoke name=\"f\">]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>";
        for out in [
            read("m25", true, &[(0, "why\n"), (2, m2)]),
            read("m3", true, &[(0, "why"), (2, m3)]),
            read("m3", false, &[(1, "why"), (2, m3)]),
            read("m3p1", false, &[(1, "why"), (2, m3)]),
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
    fn a_block_closed_before_it_opens_is_no_content() {
        let out = read("m3", false, &[(2, "Hi.")]);
        assert_eq!((out.content.as_str(), out.reasoning.as_str()), ("Hi.", ""));
    }

    #[test]
    fn a_tokenizer_without_the_turns_tokens_is_refused_by_the_one_it_lacks() {
        let (meta, args) = (json!({"format": "m25"}), json!({}));
        let Err(refused) = Model::find(&meta, &args, |t| (t != STOPS[0]).then_some(7)) else {
            panic!("found");
        };
        assert!(refused.contains(STOPS[0]), "{refused}");
        assert!(Model::find(&meta, &args, |_| Some(7)).is_ok());
        assert!(Model::find(&meta, &json!({"form": 1}), |_| Some(7)).is_err());
    }
}
