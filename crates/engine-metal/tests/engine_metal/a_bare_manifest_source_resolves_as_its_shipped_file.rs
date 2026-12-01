//! A manifest's launch names its source as its own directory reaches it
//! (`norm.metal` beside `elemwise/elemwise.poem`, `../linear/glu_packed.metal`
//! from there): it resolves as the shipped file, its includes beside it,
//! where every fused launch would otherwise be refused at the first fire
//! ("includes `norm.metal`, which this crate does not ship").

use engine_metal::kernels_metal::resolve;

#[test]
fn a_bare_manifest_source_resolves_as_its_shipped_file() {
    let bare = resolve("norm.metal").expect("a bare manifest source resolves");
    assert_eq!(
        bare,
        resolve("elemwise/norm.metal").expect("the shipped path resolves")
    );
    assert_eq!(
        resolve("../linear/glu_packed.metal").expect("a sibling directory's source resolves"),
        resolve("linear/glu_packed.metal").expect("the shipped path resolves")
    );
    assert!(resolve("no_such_kernel.metal").is_err());
}
