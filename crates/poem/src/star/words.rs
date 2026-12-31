//! What a model file or an importer may call, as the functions themselves
//! document it: printed by `ztensor words`.

use starlark::docs::{DocFunction, DocItem, DocMember, DocModule, DocParam, DocString, DocType};
use starlark::values::StarlarkValue;

/// One of the language's words.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Word {
    /// How it is called: `ops.linear.lm_head(x, w)`, `x.max(other)`.
    pub call: String,
    /// What it does, empty where its function documents nothing.
    pub about: String,
}

/// Every word, by what it is called on: the file's own globals, then a
/// value's methods, the inputs', a weight's, a state's, a module's, and an
/// importer's reads and expressions.
#[must_use]
pub fn words() -> Vec<Word> {
    let mut words = Vec::new();
    // Starlark's own library is Starlark's to document.
    let own = crate::star::package::base_library();
    let mut globals = crate::star::package::globals().documentation();
    globals.members = (globals.members.into_iter())
        .filter(|(name, _)| !own.contains(name))
        .collect();
    module("", &globals, &mut words);
    for op in crate::star::bind::every_op() {
        words.push(Word {
            call: format!("ops.{}.{}({})", op.module, op.name, op.params.join(", ")),
            about: String::new(),
        });
    }
    methods::<crate::star::forward::ValueHandle>("x", &mut words);
    for op in crate::star::bind::every_input() {
        words.push(Word {
            // (its first parameter is the inputs it is called on)
            call: format!("inputs.{}({})", op.name, op.params[1..].join(", ")),
            about: String::new(),
        });
    }
    methods::<crate::star::forward::InputHandle>("inputs", &mut words);
    methods::<crate::star::values::WeightValue>("weight", &mut words);
    methods::<crate::star::state::StateValue>("state", &mut words);
    methods::<crate::star::formats::ReadsHandle>("b", &mut words);
    methods::<crate::star::formats::ExprValue>("src", &mut words);
    words
}

fn methods<T: StarlarkValue<'static>>(on: &str, words: &mut Vec<Word>) {
    let DocType { members, .. } = DocType::from_starlark_value::<T>();
    for (name, member) in &members {
        words.push(one(&format!("{on}.{name}"), member));
    }
}

fn module(within: &str, of: &DocModule, words: &mut Vec<Word>) {
    for (name, item) in &of.members {
        let name = format!("{within}{name}");
        match item {
            // (the ops are values, and say how they are called themselves)
            DocItem::Module(_) if name == "ops" => {}
            DocItem::Module(inner) => module(&format!("{name}."), inner, words),
            DocItem::Member(member) => words.push(one(&name, member)),
            DocItem::Type(of) => words.push(Word {
                call: name,
                about: about(of.docs.as_ref()),
            }),
        }
    }
}

fn one(name: &str, member: &DocMember) -> Word {
    match member {
        DocMember::Property(property) => Word {
            call: name.to_string(),
            about: about(property.docs.as_ref()),
        },
        DocMember::Function(function) => Word {
            call: format!("{name}({})", params(function)),
            about: about(function.docs.as_ref()),
        },
    }
}

fn params(of: &DocFunction) -> String {
    let said = |p: &DocParam| match &p.default_value {
        Some(default) => format!("{} = {default}", p.name),
        None => p.name.clone(),
    };
    let of = &of.params;
    let mut said: Vec<String> = (of.pos_only.iter())
        .chain(&of.pos_or_named)
        .map(said)
        .chain(of.args.iter().map(|p| format!("*{}", p.name)))
        .chain(of.named_only.iter().map(|p| match &p.default_value {
            Some(default) => format!("{} = {default}", p.name),
            None => format!("{} = ...", p.name),
        }))
        .collect();
    said.extend(of.kwargs.iter().map(|p| format!("**{}", p.name)));
    said.join(", ")
}

fn about(docs: Option<&DocString>) -> String {
    let Some(docs) = docs else {
        return String::new();
    };
    let whole = [Some(&docs.summary), docs.details.as_ref()];
    let whole: Vec<&str> = (whole.into_iter().flatten())
        .flat_map(|text| text.split_whitespace())
        .collect();
    whole.join(" ")
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_word_says_how_it_is_called_and_what_it_does() {
        let words = super::words();
        let of = |call: &str| {
            (words.iter().find(|w| w.call.starts_with(call)))
                .unwrap_or_else(|| panic!("no word `{call}`"))
        };
        assert_eq!(of("x.max(").call, "x.max(other)");
        assert_eq!(of("x.max(").about, "Elementwise `max(this, other)`.");
        assert_eq!(of("ops.linear.lm_head(").call, "ops.linear.lm_head(act, w)");
        assert_eq!(of("inputs.positions(").call, "inputs.positions()");
        assert!(!of("linear(").about.is_empty());
        assert!(!of("state.append(").about.is_empty());
    }
}
