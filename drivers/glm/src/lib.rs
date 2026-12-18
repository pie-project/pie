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
