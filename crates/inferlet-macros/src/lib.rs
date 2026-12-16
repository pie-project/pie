use proc_macro::TokenStream;
use quote::quote;
use syn::{FnArg, GenericArgument, ItemFn, PatType, PathArguments, Type, parse_macro_input};

fn is_string(ty: &Type) -> bool {
    matches!(ty, Type::Path(p) if p.path.is_ident("String"))
}

fn result_inner(ty: &Type) -> Option<&Type> {
    let Type::Path(p) = ty else { return None };
    let seg = p.path.segments.last()?;
    if seg.ident != "Result" {
        return None;
    }
    let PathArguments::AngleBracketed(args) = &seg.arguments else {
        return None;
    };
    match args.args.first()? {
        GenericArgument::Type(inner) => Some(inner),
        _ => None,
    }
}

#[proc_macro_attribute]
pub fn main(_attr: TokenStream, item: TokenStream) -> TokenStream {
    let mut input_fn = parse_macro_input!(item as ItemFn);
    let inner_fn_name = syn::Ident::new("__pie_main_inner", input_fn.sig.ident.span());

    if input_fn.sig.asyncness.is_none() {
        return syn::Error::new_spanned(
            input_fn.sig.ident,
            "#[inferlet::main] can only be used on async functions",
        )
        .to_compile_error()
        .into();
    }

    let first_param_ty = input_fn.sig.inputs.first().and_then(|arg| {
        if let FnArg::Typed(PatType { ty, .. }) = arg {
            Some(ty.as_ref())
        } else {
            None
        }
    });
    let typed_input = first_param_ty.is_some_and(|ty| !is_string(ty));

    let typed_output = match &input_fn.sig.output {
        syn::ReturnType::Type(_, ty) => result_inner(ty).is_some_and(|t| !is_string(t)),
        _ => false,
    };

    let input_prep = if typed_input {
        quote! {
            let typed_input = ::inferlet::serde_json::from_str(&input)
                .map_err(|e| format!("Failed to parse JSON input: {e}"))?;
        }
    } else {
        quote! { let typed_input = input; }
    };

    let output_transform = if typed_output {
        quote! {
            match result {
                Ok(v) => ::inferlet::serde_json::to_string(&v)
                    .map_err(|e| format!("Failed to serialize output: {e}")),
                Err(e) => Err(e),
            }
        }
    } else {
        quote! { result }
    };

    input_fn.sig.ident = inner_fn_name.clone();

    let expanded = quote! {
        #input_fn

        // The name the program installs under, whatever its file is called.
        const __PIE_NAME_TEXT: &str = env!("CARGO_PKG_NAME");
        #[used]
        #[unsafe(link_section = "pie.name")]
        static __PIE_NAME: [u8; __PIE_NAME_TEXT.len()] = {
            let text = __PIE_NAME_TEXT.as_bytes();
            let mut bytes = [0u8; __PIE_NAME_TEXT.len()];
            let mut i = 0;
            while i < bytes.len() {
                bytes[i] = text[i];
                i += 1;
            }
            bytes
        };

        struct __PieMain;

        impl ::inferlet::exports::pie::inferlet::run::Guest for __PieMain {
            async fn run(input: String) -> std::result::Result<String, String> {
                #input_prep
                let result = #inner_fn_name(typed_input).await;
                let _ = std::io::Write::flush(&mut std::io::stdout());
                let _ = std::io::Write::flush(&mut std::io::stderr());
                #output_transform
            }
        }

        ::inferlet::export!(__PieMain with_types_in ::inferlet);
    };

    expanded.into()
}

/// A driver: the program a route of the HTTP API mounts (`world driver`).
///
/// `async fn serve(req: Request) -> Result<Response, E>`, or
/// `async fn serve(req: Request, cfg: Cfg) -> Result<Response, E>` with `Cfg`
/// read from the route's `args` (`serde::de::DeserializeOwned`); `E` is
/// `Into<Response>`. A `Response` returned as it is serves too.
#[proc_macro_attribute]
pub fn driver(_attr: TokenStream, item: TokenStream) -> TokenStream {
    let mut input_fn = parse_macro_input!(item as ItemFn);
    if input_fn.sig.asyncness.is_none() {
        return syn::Error::new_spanned(
            input_fn.sig.ident,
            "#[inferlet::driver] can only be used on async functions",
        )
        .to_compile_error()
        .into();
    }
    let params = input_fn.sig.inputs.len();
    if !(1..=2).contains(&params) {
        return syn::Error::new_spanned(
            &input_fn.sig.inputs,
            "#[inferlet::driver] takes the request, and optionally the route's args",
        )
        .to_compile_error()
        .into();
    }
    let returns_result = match &input_fn.sig.output {
        syn::ReturnType::Type(_, ty) => result_inner(ty).is_some(),
        syn::ReturnType::Default => false,
    };
    let inner = syn::Ident::new("__pie_serve_inner", input_fn.sig.ident.span());
    input_fn.sig.ident = inner.clone();

    let call = if params == 2 {
        quote! {
            let cfg = match ::inferlet::serde_json::from_str(if args.trim().is_empty() { "{}" } else { &args }) {
                Ok(cfg) => cfg,
                Err(why) => {
                    return ::inferlet::Response::text(
                        500,
                        &format!("the route's args do not read: {why}"),
                    );
                }
            };
            #inner(req, cfg).await
        }
    } else {
        quote! {
            let _ = args;
            #inner(req).await
        }
    };
    let answer = if returns_result {
        quote! {
            match { #call } {
                Ok(response) => response,
                Err(why) => ::core::convert::Into::<::inferlet::Response>::into(why),
            }
        }
    } else {
        call
    };

    let expanded = quote! {
        #input_fn

        // The name the program installs under, whatever its file is called.
        const __PIE_NAME_TEXT: &str = env!("CARGO_PKG_NAME");
        #[used]
        #[unsafe(link_section = "pie.name")]
        static __PIE_NAME: [u8; __PIE_NAME_TEXT.len()] = {
            let text = __PIE_NAME_TEXT.as_bytes();
            let mut bytes = [0u8; __PIE_NAME_TEXT.len()];
            let mut i = 0;
            while i < bytes.len() {
                bytes[i] = text[i];
                i += 1;
            }
            bytes
        };

        struct __PieDriver;

        impl ::inferlet::driver_world::exports::pie::inferlet::handler::Guest for __PieDriver {
            async fn serve(req: ::inferlet::Request, args: String) -> ::inferlet::Response {
                let response = { #answer };
                let _ = std::io::Write::flush(&mut std::io::stdout());
                let _ = std::io::Write::flush(&mut std::io::stderr());
                response
            }
        }

        ::inferlet::driver_world::export_driver!(__PieDriver with_types_in ::inferlet::driver_world);
    };
    expanded.into()
}
