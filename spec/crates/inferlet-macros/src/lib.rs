//! Entry point and driver macros for the SDK.

#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]

use spec_macros::{sketch, spec};

use proc_macro::TokenStream;

#[spec("Generate the guest entry point using the SDK in the consuming crate.")]
#[proc_macro_attribute]
pub fn entry(options: TokenStream, item: TokenStream) -> TokenStream {
    sketch!(
        "Check the entry signature and expose the guest ABI without installing a default algorithm."
    )
}

#[spec("Expose the driver selected by the application without embedding one in the engine.")]
#[proc_macro_attribute]
pub fn driver(options: TokenStream, item: TokenStream) -> TokenStream {
    sketch!("Check the declared routes and emit the guest-side request adapter.")
}
