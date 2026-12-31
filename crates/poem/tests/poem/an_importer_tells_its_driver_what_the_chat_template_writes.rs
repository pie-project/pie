//! What a release's chat template writes another way than its family's others,
//! its importer reads off the template and states to the driver (`serves(c)`),
//! never in the model's name. A template that says neither, and a release
//! that states none, leave the driver its default.

use poem::star::{Program, Source};
use ztensor::provide::Catalog;

#[test]
fn an_importer_tells_its_driver_what_the_chat_template_writes() {
    const PYTHON: &str = "args_value | tojson | safe if args_value is mapping or (args_value is \
                          sequence and args_value is not string) else args_value | string";
    const JSON: &str = "args_value | string if args_value is string else args_value | tojson";
    const AHEAD: &str = "{%- if role == 'model' and message.get('tool_calls') -%}";
    let models = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models");
    for (entry, template, want) in [
        ("qwen35.poem", Some(PYTHON), r#"{"python_calls":true}"#),
        ("qwen35.poem", Some(JSON), "{}"),
        ("qwen35.poem", Some("{{ messages }}"), "{}"),
        ("qwen35.poem", None, "{}"),
        ("gemma4.poem", Some(AHEAD), r#"{"words_before_calls":true}"#),
        ("gemma4.poem", Some("{{ messages }}"), "{}"),
        ("gemma4.poem", None, "{}"),
    ] {
        let program = Program::open(&Source::dir(models), entry).unwrap();
        // As a folder states its template, and as a GGUF's header does.
        for key in ["chat_template", "tokenizer.chat_template"] {
            let release = ztensor::Source::from_parts(Vec::new(), Catalog::new()).unwrap();
            let release = match template {
                Some(template) => release.with_attribute(key, template.to_string().into()),
                None => release,
            };
            let (_, args) = program.driver(Some(&release)).unwrap().unwrap();
            assert_eq!(args, want, "{entry} {key} {template:?}");
        }
    }
}
