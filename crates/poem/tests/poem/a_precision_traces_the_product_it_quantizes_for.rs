use poem::{
    Dtype, ForwardHybrid, Input, Platform, Precision, StateRows, Weight, ops, trace_hybrid,
};
use poem_ir::{ActQuant, Def, Linear, Operation, Trace};

const HIDDEN: u64 = 256;

const VOCAB: u32 = 512;

struct OneProduct(Precision);

impl ForwardHybrid for OneProduct {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let table = Weight::sym("embed", [u64::from(VOCAB), HIDDEN], Dtype::Bf16);
        let x = ops::gather::embed(&inputs.tokens(), &table, VOCAB);
        let w = Weight::at("proj", [384, HIDDEN], self.0);
        poem::output("logits", &ops::linear::matmul(&x, &w), None);
    }
}

fn traced(precision: Precision) -> Trace {
    trace_hybrid("one_product", &OneProduct(precision), Platform::Cuda)
}

fn product(trace: &Trace) -> &Linear {
    trace
        .nodes
        .iter()
        .find_map(|node| match &node.op {
            Operation::Linear(
                op @ (Linear::Matmul {
                    quant: None,
                    logits: false,
                    ..
                }
                | Linear::Matmul {
                    quant: Some(_),
                    logits: false,
                    ..
                }),
            ) => Some(op),
            _ => None,
        })
        .expect("the trace holds its product")
}

fn param_of(trace: &Trace, id: poem_ir::ValueId) -> &poem_ir::Param {
    match trace.values[id.0 as usize].def {
        Def::Weight(at) => &trace.params[at as usize],
        ref other => panic!("value {} is {other:?}, not a weight", id.0),
    }
}

#[test]
fn a_precision_traces_the_product_it_quantizes_for_every_case() {
    a_plain_dtype_reads_its_activations_as_they_are();
    an_fp8_block_weight_lands_raw_codes_beside_its_block_exponents();
    an_ocp_mxfp8_weight_lands_one_exponent_a_32_of_each_row();
}

fn a_plain_dtype_reads_its_activations_as_they_are() {
    let trace = traced(Precision::of(Dtype::Bf16));
    assert!(matches!(
        product(&trace),
        Linear::Matmul {
            quant: None,
            logits: false,
            ..
        }
    ));
}

fn an_fp8_block_weight_lands_raw_codes_beside_its_block_exponents() {
    let w8a8 = Precision::ACTED
        .into_iter()
        .find(|p| p.dtype == Dtype::Fp8b128)
        .expect("fp8b128 is read at a W8A8 precision");
    let trace = traced(w8a8);
    let Linear::Matmul {
        w,
        quant: Some(quant),
        input_scales,
        scales: Some(scales),
        logits: false,
        ..
    } = product(&trace)
    else {
        panic!("an fp8b128a8 product names its block exponents")
    };
    assert_eq!(*quant, ActQuant::E4m3 { gran: 128 });
    assert_eq!(
        *input_scales, None,
        "e4m3 activations quantize under no static global"
    );
    let (codes, exps) = (param_of(&trace, *w), param_of(&trace, *scales));
    assert_eq!(
        (codes.dtype, codes.shape.as_slice()),
        (Dtype::E4m3, &[384, HIDDEN][..])
    );
    assert_eq!(
        (exps.name.as_str(), exps.dtype, exps.shape.as_slice()),
        ("proj.scales", Dtype::E8m0, &[3, 2][..]),
        "one exponent a 128x128 block"
    );
}

fn an_ocp_mxfp8_weight_lands_one_exponent_a_32_of_each_row() {
    let w8a8 = Precision::ACTED
        .into_iter()
        .find(|p| p.dtype == Dtype::Mxfp8)
        .expect("mxfp8 is read at a W8A8 precision");
    let trace = traced(w8a8);
    let Linear::Matmul {
        w,
        quant: Some(quant),
        input_scales,
        scales: Some(scales),
        logits: false,
        ..
    } = product(&trace)
    else {
        panic!("an mxfp8a8g32 product names its block exponents")
    };
    assert_eq!(*quant, ActQuant::E4m3 { gran: 32 });
    assert_eq!(*input_scales, None);
    let (codes, exps) = (param_of(&trace, *w), param_of(&trace, *scales));
    assert_eq!(
        (codes.dtype, codes.shape.as_slice()),
        (Dtype::E4m3, &[384, HIDDEN][..])
    );
    assert_eq!(
        (exps.dtype, exps.shape.as_slice()),
        (Dtype::E8m0, &[384, 8][..]),
        "one exponent a 1x32 block"
    );
}
