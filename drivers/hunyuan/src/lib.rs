//! The Hunyuan driver: Hy4 chat over the OpenAI, Anthropic and Gemini APIs,
//! in its release's template ([`template`]).
//!
//! Its `main` serves each request by [`compat::tagged`], over the
//! release's template ([`template`]).

pub use compat::formats::hunyuan as template;

#[inferlet::driver]
async fn serve(req: inferlet::Request, args: serde_json::Value) -> inferlet::Response {
    compat::tagged::serve::<template::Template>(req, args).await
}

#[cfg(test)]
mod golden;

#[cfg(test)]
mod tests {
    use compat::ChatRequest;
    use inferlet::demux::Text;

    use crate::template::{self as form, STOPS, Template};
    use serde_json::json;

    type Model = compat::tagged::Model<Template>;

    /// An answer read: a block's tokens are 1 and 2, its text single bytes
    /// past 256.
    fn read(thinking: bool, answer: &[(u32, &str)]) -> compat::turn::Answer {
        let model = Model {
            family: Template,
            stops: vec![3],
            bos: None,
            think: Some((1, 2)),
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
        let calls = "On it.<tool_calls:opensource><tool_call:opensource>f<arg_key:opensource>a</arg_key:opensource><arg_value:opensource>1</arg_value:opensource></tool_call:opensource><tool_call:opensource>f</tool_call:opensource></tool_calls:opensource>";
        for out in [
            read(true, &[(0, "why"), (2, calls)]),
            read(false, &[(0, calls)]),
        ] {
            assert_eq!(out.content, "On it.");
            let calls: Vec<_> = out
                .tool_calls
                .iter()
                .map(|c| (c.name.as_str(), c.arguments.as_str()))
                .collect();
            assert_eq!(calls, [("f", r#"{"a":"1"}"#), ("f", "{}")]);
            assert_ne!(out.tool_calls[0].id, out.tool_calls[1].id);
        }
        let out = read(true, &[(0, "why"), (2, "Hi.")]);
        assert_eq!(out.reasoning, "why");
        assert_eq!(out.content, "Hi.");
    }

    #[test]
    fn a_tokenizer_without_the_turns_tokens_is_refused_by_the_one_it_lacks() {
        for lacks in [STOPS[0], form::THINK] {
            let Err(refused) = Model::find(&json!({}), |t| (t != lacks).then_some(7)) else {
                panic!("found");
            };
            assert!(refused.contains(lacks), "{refused}");
        }
        assert!(Model::find(&json!({}), |_| Some(7)).is_ok());
        assert!(Model::find(&json!({"form": 1}), |_| Some(7)).is_err());
    }
}
