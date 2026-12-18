//! The Nemotron driver: Nemotron 3 chat over the OpenAI, Anthropic and Gemini
//! APIs. The releases share one template but for how a past turn closes its
//! reasoning, which the route's `args` say ([`template::Variant`]).
//!
//! Its `main` serves each request by [`compat::tagged`], over the
//! release's template ([`template`]).

pub use compat::formats::nemotron as template;

#[inferlet::driver]
async fn serve(req: inferlet::Request, args: serde_json::Value) -> inferlet::Response {
    compat::tagged::serve::<template::Variant>(req, args).await
}

#[cfg(test)]
mod golden;
