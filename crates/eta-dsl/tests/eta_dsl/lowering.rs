use eta_dsl::builder::Builder;
use eta_dsl::prelude::*;
use eta_dsl::{Channel, TraceError};

const VOCAB: u32 = 32_000;
const PAGE: u32 = 16;

fn leak<T>(v: T) -> &'static T {
    Box::leak(Box::new(v))
}

#[test]
fn lint_double_endpoint_host_both_ends() {
    let tok: &'static Channel = leak(Channel::new([1], dtype::i32));
    let indptr: &'static Channel = leak(Channel::from([0u32, 1]));
    let dup: &'static Channel = leak(Channel::new([1], dtype::i32));
    tok.put([1i32]);
    dup.put([0i32]);
    dup.note_host_take();

    let mut b = Builder::new(VOCAB, PAGE);
    b.outputs(crate::outputs::logits(VOCAB));
    b.bind_port(Port::EmbedTokens, tok);
    b.bind_port(Port::EmbedIndptr, indptr);
    b.stage(Stage::Epilogue, move || {
        let v = dup.take();
        tok.put(add(&v, reduce_argmax(intrinsics::output(0, "logits"))));
    });

    let err = b.build().expect_err("host-both-endpoints must fail");
    let msg = err.to_string();
    assert!(
        err.0.iter().any(|e| matches!(
            e,
            TraceError::DoubleEndpoint { role: "host", channel, .. } if *channel == dup.site()
        )),
        "expected a host DoubleEndpoint on `dup`, got:\n{msg}"
    );
    assert!(msg.contains("two host endpoints"), "message:\n{msg}");
}
