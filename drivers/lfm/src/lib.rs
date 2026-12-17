//! The LFM driver: Liquid AI's LFM2, LFM2.5 and LFM3 chat over the OpenAI,
//! Anthropic and Gemini APIs. The releases' templates are three forms, and
//! the route's `args` say which ([`template::Variant`]).
//!
//! Its `main` serves each request by [`compat::tagged`], over the
//! release's template ([`template`]).

pub use compat::formats::lfm as template;
pub use compat::formats::lfm::pythonic;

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

    #[test]
    fn an_answer_reads_as_reasoning_then_content_then_calls() {
        let python = "<|tool_call_start|>[f(a='1'), g()]<|tool_call_end|>";
        let xml = "<tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n</function>\n\
                   </tool_call>\n\n<tool_call>\n<function=g>\n</function>\n</tool_call>";
        for (format, calls) in [("lfm2", python), ("lfm25", python), ("lfm3", xml)] {
            let variant = Variant::of_args(&json!({ "format": format })).unwrap();
            let model = Model {
                family: variant,
                stops: vec![3],
                bos: None,
                think: variant.thinks().then_some((1, 2)),
            };
            // An answer's text is single bytes past 256.
            let text = || Text::new(|t| vec![u8::try_from(t - 256).unwrap()]);
            let demux = model.demux(text, variant.thinks(), true);
            let mut req = ChatRequest::new(Vec::new());
            req.tools = vec![
                json!({"function": {"name": "f", "parameters": {
                "properties": {"a": {"type": "string"}}}}})
                .to_string(),
            ];
            let mut tokens = Vec::new();
            let bytes = |text: &str| text.bytes().map(|b| 256 + u32::from(b)).collect::<Vec<_>>();
            let mut answer = Vec::new();
            if variant.thinks() {
                answer.extend(bytes("why"));
                answer.push(2);
            }
            answer.extend(bytes(&format!("On it.{calls}")));
            for token in answer {
                tokens.push(token);
            }
            let out = compat::turn::answer(
                &req,
                |host| model.reader(demux, None, false, host, &req),
                tokens,
                None,
            );
            let why = if variant.thinks() { "why" } else { "" };
            assert_eq!(out.reasoning, why, "{format}");
            assert_eq!(out.content, "On it.", "{format}");
            let calls: Vec<_> = out
                .tool_calls
                .iter()
                .map(|c| (c.name.as_str(), c.arguments.as_str()))
                .collect();
            assert_eq!(calls, [("f", r#"{"a":"1"}"#), ("g", "{}")], "{format}");
            assert_ne!(out.tool_calls[0].id, out.tool_calls[1].id);
        }
    }
    #[test]
    fn a_tokenizer_without_the_turns_tokens_is_refused_by_the_one_it_lacks() {
        let args = json!({"format": "lfm3"});
        let Err(refused) = Model::find(&args, |t| (t != STOPS[0]).then_some(7)) else {
            panic!("found");
        };
        assert!(refused.contains(STOPS[0]), "{refused}");
        assert!(Model::find(&args, |_| Some(7)).is_ok());
        assert!(Model::find(&json!({"form": 1}), |_| Some(7)).is_err());
    }
}
