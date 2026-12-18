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
