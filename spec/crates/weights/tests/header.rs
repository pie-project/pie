#![cfg(feature = "ztensor")]

use weights::{Error, parameter_from_header};
use ztensor::{Header, Layout, Type};

#[test]
fn standard_types_keep_their_identity_and_extensions_require_support() {
    let mut header = Header {
        name: "w".into(),
        shape: vec![2, 128],
        ty: Type::parse("g128_t3_f16_n", None).unwrap(),
        layout: None,
        encoding: None,
        shard: None,
        stored: 256..516,
        xxh3: 0,
        blocks: None,
    };
    let p = parameter_from_header(&header, 7).unwrap();
    assert_eq!(p.name, "w");
    assert_eq!(p.version, 7);
    assert_eq!(p.tensor.shape, header.shape);
    assert_eq!(Type::Standard(p.tensor.element), header.ty);
    header.shape[1] = 129;
    assert!(matches!(
        parameter_from_header(&header, 7),
        Err(Error::Mismatch(_))
    ));
    header.layout = Some(Layout::Extension {
        id: "example.blocks/1".into(),
        fields: vec![],
    });
    header.ty = Type::parse("example.code/1", header.layout.as_ref()).unwrap();
    assert!(matches!(
        parameter_from_header(&header, 7),
        Err(Error::UnknownType(_))
    ));
}
