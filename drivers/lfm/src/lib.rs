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
