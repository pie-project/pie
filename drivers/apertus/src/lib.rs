//! The Apertus driver: Swiss AI's Apertus Instruct chat over the OpenAI,
//! Anthropic and Gemini APIs. Its two templates are two forms, which the
//! model states ([`template::Variant`]).
//!
//! Its `main` serves each request by [`compat::tagged`], over the
//! release's template ([`template`]).

pub use compat::formats::apertus as template;

#[inferlet::driver]
async fn serve(req: inferlet::Request, args: serde_json::Value) -> inferlet::Response {
    compat::tagged::serve::<template::Variant>(req, args).await
}
