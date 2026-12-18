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
