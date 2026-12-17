//! The MiMo driver: MiMo-V2.6 chat over the OpenAI, Anthropic and Gemini
//! APIs.
//!
//! Its `main` serves each request by [`compat::tagged`], over the
//! release's template ([`template`]).

pub use compat::formats::mimo as template;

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

    use crate::template::{self as form, STOPS, Variant};
    use serde_json::json;

    type Model = compat::tagged::Model<Variant>;

    #[test]
    fn an_answer_reads_as_reasoning_then_content_then_calls() {
        let model = Model {
            family: form::Variant,
            stops: vec![3],
            bos: None,
            think: Some((1, 2)),
        };
        // An answer's text is single bytes past 256.
        let text = || Text::new(|t| vec![u8::try_from(t - 256).unwrap()]);
        let demux = model.demux(text, false, true);
        let req = ChatRequest::new(Vec::new());
        let mut tokens = Vec::new();
        let bytes = |text: &str| text.bytes().map(|b| 256 + u32::from(b)).collect::<Vec<_>>();
        let answer = bytes(
            "On it.<tool_call><function=f><parameter=a>1</parameter></function></tool_call>\
             <tool_call><function=g></function></tool_call>",
        );
        for token in [1].into_iter().chain(bytes("why")).chain([2]).chain(answer) {
            tokens.push(token);
        }
        let out = compat::turn::answer(
            &req,
            |host| model.reader(demux, None, false, host, &req),
            tokens,
            None,
        );
        assert_eq!(out.reasoning, "why");
        assert_eq!(out.content.trim_end(), "On it.");
        let calls: Vec<_> = out
            .tool_calls
            .iter()
            .map(|c| (c.name.as_str(), c.arguments.as_str()))
            .collect();
        assert_eq!(calls, [("f", r#"{"a":1}"#), ("g", "{}")]);
        assert_ne!(out.tool_calls[0].id, out.tool_calls[1].id);
    }
    #[test]
    fn a_tokenizer_without_the_turns_tokens_is_refused_by_the_one_it_lacks() {
        let args = json!({});
        let Err(refused) = Model::find(&args, |t| (t != STOPS[0]).then_some(7)) else {
            panic!("found");
        };
        assert!(refused.contains(STOPS[0]), "{refused}");
        assert!(Model::find(&args, |_| Some(7)).is_ok());
        assert!(Model::find(&json!({"form": 1}), |_| Some(7)).is_err());
    }
}
