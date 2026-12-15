//! The host boundary compat's prompt crosses, served natively by the host's
//! own ChatML template (chat_template::chatml::ChatMLInstruct), as the
//! runtime's host functions call it (crates/runtime/src/inferlet/host).
use std::cell::RefCell;
use std::sync::Arc;

thread_local! {
    static HOST: RefCell<Option<(Arc<dyn chat_template::Instruct>, Arc<tokenizer::Tokenizer>)>> = const { RefCell::new(None) };
}

pub fn serve(instruct: Arc<dyn chat_template::Instruct>, tokenizer: Arc<tokenizer::Tokenizer>) {
    HOST.with(|h| *h.borrow_mut() = Some((instruct, tokenizer)));
}

fn with<T>(f: impl FnOnce(&dyn chat_template::Instruct, &tokenizer::Tokenizer) -> T) -> T {
    HOST.with(|h| {
        let h = h.borrow();
        let (i, t) = h.as_ref().expect("serve() first");
        f(i.as_ref(), t.as_ref())
    })
}

pub mod chat {
    #[derive(Clone, Copy, Debug)]
    pub enum ReasoningEffort { Xhigh, Medium, Low }
    pub fn prefix() -> Vec<u32> { super::with(|i, _| i.prefix()) }
    pub fn system(m: &str) -> Vec<u32> { super::with(|i, _| i.system(m)) }
    pub fn user(m: &str) -> Vec<u32> { super::with(|i, _| i.user(m)) }
    pub fn first_user(m: &str) -> Vec<u32> { super::with(|i, _| i.first_user(m)) }
    pub fn open(system: Option<&str>, tools: &[String], effort: Option<ReasoningEffort>) -> Vec<u32> {
        let effort = effort.map(|e| match e {
            ReasoningEffort::Xhigh => chat_template::Effort::Xhigh,
            ReasoningEffort::Medium => chat_template::Effort::Medium,
            ReasoningEffort::Low => chat_template::Effort::Low,
        });
        super::with(|i, _| i.open(system, tools, effort))
    }
    pub fn cue_thinking(think: bool) -> Vec<u32> {
        super::with(|i, _| if think { i.cue() } else { i.cue_without_thinking() })
    }
}

pub mod model {
    pub fn encode(text: &str) -> Vec<u32> { super::with(|_, t| t.encode(text)) }
}

pub mod media {
    pub struct Image;
    impl Image {
        pub fn from_bytes(_: &[u8]) -> Result<Image, String> { Err("no pictures here".into()) }
        pub fn tokens(&self) -> Vec<u32> { Vec::new() }
    }
}

pub mod pie {
    pub mod inferlet {
        pub mod tools {
            pub struct ToolCall { pub name: String, pub arguments_json: String }
            pub fn assistant_calls(message: &str, calls: &[ToolCall], current: bool) -> Vec<u32> {
                let calls: Vec<(String, String)> =
                    calls.iter().map(|c| (c.name.clone(), c.arguments_json.clone())).collect();
                crate::with(|i, _| i.assistant_calls(message, &calls, current))
            }
            pub fn answers(results: &[(String, String)]) -> Vec<u32> {
                crate::with(|i, _| i.answers(results))
            }
        }
    }
}
