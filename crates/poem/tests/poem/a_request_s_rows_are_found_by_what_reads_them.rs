//! A `.poem` is written for one request: its author names no table of which
//! rows are whose. What the words leave out is found from a value's axis and
//! the rows it is on, and two values on axes that do not meet are refused.

use poem::star::{Knobs, Program, Source};
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Value, Weight, ops, trace_hybrid};
use poem_ir::Operands as _;

/// The ops `body` traces to, in order.
fn traced(body: &str) -> anyhow::Result<Vec<&'static str>> {
    // (rows kept that no attention reads are refused)
    let kv = if body.contains("s.kv") {
        ", kv = state([tokens, 2, 1, 64])"
    } else {
        ""
    };
    let entry = format!(
        r#"
def forward(s, inputs):
    switch("stream", ["a", "b"])
    x = s.embed(inputs.tokens()).cast(dtype.f32)
    t = inputs.input("scale", "lane", 64, dtype.f32)
{body}
    output("out", out)

def model():
    return program(struct(embed = embed(32, 64), slab = state([4, 64], dtype.f32), w = weight([64, 4], dtype.f32){kv}), forward)
"#
    );
    let trace = Program::open(&Source::files([("rows.poem", entry)])?, "rows.poem")?.trace(
        "rows",
        Platform::Cuda,
        &Knobs::default(),
    )?;
    Ok(trace
        .nodes
        .iter()
        .map(|node| node.op.name())
        .skip(2)
        .collect())
}

fn refused(body: &str) -> String {
    format!("{:#}", traced(body).expect_err(body))
}

#[test]
fn what_an_author_leaves_out_is_put_in_where_it_is_read() {
    let packed = [
        "gather.pack_rows",
        "gather.pack_rows",
        "gather.pack_rows",
        "attn.ragged",
        "gather.unpack_rows",
    ];
    let mut two = packed.to_vec();
    two.extend(packed);
    for (body, ops) in [
        ("    out = x * t", vec!["gather.rows", "elemwise.binary"]),
        ("    out = t.expand_as(x)", vec!["gather.rows"]),
        ("    out = x.read()", vec!["gather.rows"]),
        (
            "    out = x * x.sum_head(8).spread(8)",
            vec!["elemwise.reduce", "elemwise.binary"],
        ),
        (
            "    out = x.pool(\"mean\")",
            vec!["gather.pack_rows", "gather.segment_pool"],
        ),
        ("    out = ops.attention(x, x, x, 64, 1.0)", packed.to_vec()),
        (
            "    a = fact.switch(\"stream\", \"a\")\n    read = lambda q, kv: ops.attention(q, kv, kv, 64, 1.0)\n    out = merge([read(x.on(a), x.on(~a)), read(x.on(~a), x)])",
            two,
        ),
    ] {
        assert_eq!(
            traced(body).unwrap_or_else(|e| panic!("{body}: {e:#}")),
            ops,
            "{body}"
        );
    }
}

#[test]
fn rows_that_do_not_meet_are_refused_by_name() {
    for (body, why) in [
        ("    out = x + x.read()", "cannot broadcast shapes"),
        ("    out = x.read() * t", "cannot broadcast shapes"),
        ("    out = x.expand_as(t)", "the rows of a request"),
        ("    out = x.pool(\"mean\").read()", "the rows of a request"),
        (
            "    k, v = s.kv.append(x, x)\n    out = k + v",
            "not supported",
        ),
        (
            "    k, v = s.kv.append(x, x)\n    out = ops.attention(x, k, x, 64, 1.0)",
            "both",
        ),
        ("    out = s.slab.append(x)", "one slab a sequence"),
        ("    out = x + inputs.row_permutation()", "row_permutation"),
        (
            "    out = x.sum_head(8).spread(8).read()",
            "reads a row as it is",
        ),
        (
            "    out = x.sum_head(8).spread(8)",
            "`output` reads a row as it is",
        ),
        (
            "    out = x.sum_head(8).spread(8) * (x * x).sum_head(8).spread(8)",
            "lies beside none of 64",
        ),
        (
            "    out = x * x.sum_head(8).spread(4)",
            "lies beside none of 32",
        ),
        (
            "    out = x * x.tiled(2)",
            "reads a weight's row over and over",
        ),
        (
            "    out = ops.attention(x, x, x, 64, 1.0, window = 4)",
            "only an attention over kept rows",
        ),
    ] {
        let said = refused(body);
        assert!(said.contains(why), "{body}: {said}");
    }
}

type Forwarded = fn(&Input, &Value) -> Value;

/// A forward in the recorder's own words, which name the tables.
struct Tabled(Forwarded);

impl ForwardHybrid for Tabled {
    fn states(&self) -> StateRows {
        StateRows::new()
    }
    fn forward(&self, inputs: Input) {
        let table = Weight::sym("embed", [32, 64], Dtype::F32);
        let x = ops::gather::embed(&inputs.tokens(), &table, 32);
        poem::output("out", &(self.0)(&inputs, &x), None);
    }
}

#[test]
fn a_table_read_in_another_order_than_its_rows_is_refused() {
    let cases: [(Forwarded, &str); 3] = [
        (
            |inputs, x| ops::attn::dense(x, x, x, &inputs.lane_indptr(), 64, 1.0),
            "count them packed",
        ),
        (
            |inputs, x| ops::gather::pack_rows(x, &inputs.row_permutation()),
            "`output out` finds a row by its place in the fire",
        ),
        (
            |inputs, x| {
                let perm = ops::elemwise::cast(&inputs.row_permutation(), Dtype::F32);
                let perm = ops::elemwise::cast(&ops::elemwise::mul_scalar(0.0, &perm), Dtype::I32);
                ops::gather::pack_rows(x, &perm)
            },
            "a permutation computed",
        ),
    ];
    for (forward, why) in cases {
        let said = std::panic::catch_unwind(|| {
            trace_hybrid("rows", &Tabled(forward), Platform::Cuda);
        })
        .expect_err(why);
        let said = said.downcast_ref::<String>().expect("a refusal says why");
        assert!(said.contains(why), "{said}");
    }
}
