//! A family a test rewrites and holds in memory has no importer beside it:
//! opened naming the checkout's importers, a release is read onto it by its
//! family's mapping.

use std::path::Path;

use poem::star::Source;

const FAMILY: &str = "deepseek3.poem";
const ENTRY: &str = "deepseek3(size=v3).poem";

#[test]
fn a_family_held_in_memory_is_read_by_its_importer() {
    let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let mut files = poem::star::shared_files(&models).expect("the shared files are read");
    let family = std::fs::read_to_string(models.join(FAMILY)).expect("the family is read");
    files.retain(|(name, _)| name != FAMILY);
    files.push((
        FAMILY.to_string(),
        family.replace("layers = 61,", "layers = 2,"),
    ));
    let source = Source::files(files).expect("the files are held");

    let alone = poem_compiler::catalog::open_spelled(&source, ENTRY)
        .unwrap_or_else(|why| panic!("{why:#}"));
    assert_eq!(
        alone.importer(),
        None,
        "a family in memory finds no importer itself"
    );

    let importers = models.join("../importers");
    let program = poem_compiler::catalog::open_spelled_with(&source, ENTRY, &importers)
        .unwrap_or_else(|why| panic!("{why:#}"));
    assert_eq!(program.importer(), Some(importers.join("deepseek3.poem")));
    // Its mapping names the format it reads (`hf`); with none, it has none.
    let release = ztensor::Source::merge(Vec::new()).expect("an empty release opens");
    let knobs = poem::star::Knobs::default();
    let refused = program
        .import_canonical(&release, &knobs, None, &poem::Lowering::default())
        .expect_err("an empty release holds no weight")
        .to_string();
    assert!(refused.contains("it reads hf"), "{refused}");
    let unread = alone
        .import_canonical(&release, &knobs, None, &poem::Lowering::default())
        .expect_err("an empty release holds no weight")
        .to_string();
    assert!(!unread.contains("it reads hf"), "{unread}");
}
