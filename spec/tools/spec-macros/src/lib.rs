use proc_macro::TokenStream;
use quote::quote;
use syn::punctuated::Punctuated;
use syn::{Expr, ExprClosure, ImplItemFn, LitStr, Token, parse_macro_input, parse_quote};

#[proc_macro_attribute]
pub fn spec(args: TokenStream, item: TokenStream) -> TokenStream {
    let rules = parse_macro_input!(args with Punctuated::<LitStr, Token![,]>::parse_terminated);
    let mut docs = Vec::<syn::Attribute>::new();
    for rule in rules {
        let text = format!("**Rule** {}", rule.value());
        docs.push(parse_quote!(#[doc = #text]));
        docs.push(parse_quote!(#[doc = ""]));
    }
    if let Ok(ty @ (syn::Item::Struct(_) | syn::Item::Enum(_) | syn::Item::Trait(_))) =
        syn::parse::<syn::Item>(item.clone())
    {
        return quote!(#(#docs)* #ty).into();
    }
    let mut f = parse_macro_input!(item as ImplItemFn);
    f.attrs.extend(docs);
    match expand(&mut f) {
        Ok(()) => quote!(#f).into(),
        Err(e) => e.into_compile_error().into(),
    }
}

fn expand(f: &mut ImplItemFn) -> syn::Result<()> {
    let mut before = Vec::new();
    let mut after = Vec::new();
    for attr in std::mem::take(&mut f.attrs) {
        let label = if attr.path().is_ident("requires") {
            "Requires"
        } else if attr.path().is_ident("ensures") {
            "Ensures"
        } else {
            f.attrs.push(attr);
            continue;
        };
        let doc = if let Ok(text) = attr.parse_args::<LitStr>() {
            format!("**{label}** {}", text.value())
        } else if attr.path().is_ident("requires") {
            let expr = attr.parse_args::<Expr>()?;
            before.push(quote!(assert!(#expr);));
            format!("**Requires** `{}`", quote!(#expr))
        } else {
            let check = attr.parse_args::<ExprClosure>()?;
            after.push(quote!({
                fn holds<T>(out: &T, check: impl FnOnce(&T) -> bool) -> bool { check(out) }
                assert!(holds(&__spec_output, #check), "postcondition failed: {}", stringify!(#check));
            }));
            format!("**Ensures** `{}`", quote!(#check))
        };
        f.attrs.push(parse_quote!(#[doc = #doc]));
        f.attrs.push(parse_quote!(#[doc = ""]));
    }
    if after.is_empty() {
        for check in before.into_iter().rev() {
            f.block.stmts.insert(0, parse_quote!(#check));
        }
        return Ok(());
    }
    let body = &f.block;
    let ty = &f.sig.output;
    let evaluate = if f.sig.asyncness.is_some() {
        quote!(async #body.await)
    } else {
        quote!((|| #ty #body)())
    };
    f.block = parse_quote!({
        #(#before)*
        let __spec_output = #evaluate;
        #(#after)*
        __spec_output
    });
    Ok(())
}

/// A body that can be inspected and type-checked only in a draft build.
#[proc_macro]
pub fn sketch(input: TokenStream) -> TokenStream {
    let hint = parse_macro_input!(input as LitStr);
    quote!({
        #[cfg(any(not(feature = "draft"), not(debug_assertions)))]
        compile_error!("replace the sketch with a body before shipping");
        panic!("unimplemented specification: {}", #hint)
    })
    .into()
}
