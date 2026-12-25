//! What an importer lands a release's weights by, in one digest: every
//! definition its `checkpoints(b, s, m)` reaches, in its file and the ones it
//! loads beside it, without their comments, blank lines and doc strings. A
//! helper no weight of the family is read by may change and the digest stays.
//! The family's own file is none of it: an artifact is held to that one when
//! it is loaded.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use starlark::syntax::ast::{AssignTargetP, AstLiteral, AstNoPayload, AstStmt, ExprP, StmtP};
use starlark::syntax::{AstModule, Dialect};

/// One file: what its top binds each name to, as text, and where it loads
/// each other from.
#[derive(Default)]
struct Bound {
    text: BTreeMap<String, String>,
    loads: BTreeMap<String, (PathBuf, String)>,
}

/// The digest of the rules of the importer at `file`.
///
/// # Errors
///
/// A file it reaches does not read or parse.
pub fn digest(file: &Path) -> anyhow::Result<String> {
    let mut files: BTreeMap<PathBuf, Bound> = BTreeMap::new();
    let mut reached: BTreeSet<(PathBuf, String)> = BTreeSet::new();
    let mut next = vec![(file.to_path_buf(), "checkpoints".to_string())];
    let mut texts: BTreeMap<(String, String), String> = BTreeMap::new();
    while let Some((file, name)) = next.pop() {
        if !reached.insert((file.clone(), name.clone())) {
            continue;
        }
        if !files.contains_key(&file) {
            files.insert(file.clone(), bound(&file)?);
        }
        let held = &files[&file];
        if let Some(from) = held.loads.get(&name) {
            next.push(from.clone());
        } else if let Some(text) = held.text.get(&name) {
            let words = text.split(|c: char| !(c.is_alphanumeric() || c == '_'));
            next.extend(words.map(|word| (file.clone(), word.to_string())));
            let stem = file.file_name().unwrap_or_default().to_string_lossy();
            texts.insert((stem.into_owned(), name), text.clone());
        }
    }
    let mut hasher = blake3::Hasher::new();
    for part in texts
        .iter()
        .flat_map(|((file, name), text)| [file, name, text])
    {
        hasher.update(&(part.len() as u64).to_le_bytes());
        hasher.update(part.as_bytes());
    }
    Ok(hasher.finalize().to_hex().to_string())
}

fn bound(file: &Path) -> anyhow::Result<Bound> {
    let said = |why: String| anyhow::anyhow!("the importer file {}: {why}", file.display());
    let text = std::fs::read_to_string(file).map_err(|why| said(why.to_string()))?;
    let ast = AstModule::parse(&file.to_string_lossy(), text, &Dialect::Extended)
        .map_err(|why| said(why.to_string()))?;
    let beside = file.parent().unwrap_or(Path::new("."));
    let mut bound = Bound::default();
    let mut top = vec![ast.statement()];
    while let Some(stmt) = top.pop() {
        let names: Vec<String> = match &stmt.node {
            StmtP::Statements(stmts) => {
                top.extend(stmts.iter().rev());
                continue;
            }
            StmtP::Load(load) => {
                let from = load.module.node.as_str();
                // (`../models/<family>.poem` is the family's own)
                if !from.starts_with("../") {
                    let from = beside.join(from.trim_start_matches("./"));
                    for arg in &load.args {
                        let its = (from.clone(), arg.their.node.clone());
                        bound.loads.insert(arg.local.node.ident.clone(), its);
                    }
                }
                continue;
            }
            StmtP::Def(def) => vec![def.name.node.ident.clone()],
            StmtP::Assign(assign) => assigned(&assign.lhs.node),
            // Anything else done at a file's top is part of all it binds.
            _ => bound.text.keys().cloned().collect(),
        };
        let mut said = ast.file_span(stmt.span).source_span().to_string();
        if let StmtP::Def(def) = &stmt.node
            && let Some(doc) = doc_of(&def.body)
        {
            said = said.replacen(ast.file_span(doc.span).source_span(), "", 1);
        }
        let said = plain(&said);
        for name in names {
            let held = bound.text.entry(name).or_default();
            held.push_str(&said);
            held.push('\n');
        }
    }
    Ok(bound)
}

/// The names `target` binds, or whose value it changes.
fn assigned(target: &AssignTargetP<AstNoPayload>) -> Vec<String> {
    match target {
        AssignTargetP::Identifier(name) => vec![name.node.ident.clone()],
        AssignTargetP::Tuple(targets) => targets.iter().flat_map(|t| assigned(&t.node)).collect(),
        AssignTargetP::Index(of) => match &of.0.node {
            ExprP::Identifier(name) => vec![name.node.ident.clone()],
            _ => Vec::new(),
        },
        AssignTargetP::Dot(..) => Vec::new(),
    }
}

/// The doc string `body` opens with.
fn doc_of(body: &AstStmt) -> Option<&AstStmt> {
    match &body.node {
        StmtP::Statements(stmts) => doc_of(stmts.first()?),
        StmtP::Expression(e) if matches!(e.node, ExprP::Literal(AstLiteral::String(_))) => {
            Some(body)
        }
        _ => None,
    }
}

/// `text` without its comments, the blank lines and the spaces that end one.
fn plain(text: &str) -> String {
    let (mut out, mut rest, mut quote) = (String::new(), text, "");
    while let Some(c) = rest.chars().next() {
        let mut taken = c.len_utf8();
        if quote.is_empty() && c == '#' {
            rest = &rest[rest.find('\n').unwrap_or(rest.len())..];
            continue;
        }
        if !quote.is_empty() && c == '\\' {
            taken += rest[1..].chars().next().map_or(0, char::len_utf8);
        } else if !quote.is_empty() && rest.starts_with(quote) {
            taken = quote.len();
            quote = "";
        } else if quote.is_empty() {
            let opens = ["\"\"\"", "'''", "\"", "'"]
                .into_iter()
                .find(|q| rest.starts_with(q));
            quote = opens.unwrap_or("");
            taken = taken.max(quote.len());
        }
        out.push_str(&rest[..taken]);
        rest = &rest[taken..];
    }
    let lines = out
        .lines()
        .map(str::trim_end)
        .filter(|line| !line.is_empty());
    lines.collect::<Vec<_>>().join("\n")
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_digest_is_of_the_rules_a_weight_is_read_by_and_not_of_their_words() {
        let dir = std::env::temp_dir().join(format!("pie-rules-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("lib")).unwrap();
        let of = |main: &str, lib: &str| {
            std::fs::write(dir.join("lib/order.poem"), lib).unwrap();
            std::fs::write(dir.join("m.poem"), main).unwrap();
            super::digest(&dir.join("m.poem")).unwrap()
        };
        let main = "load(\"../models/m.poem\", \"config\")\nload(\"./lib/order.poem\", o = \"order\")\nNAMES = {}\nNAMES[\"a\"] = \"x#y\"\ndef checkpoints(b, s, m):\n    return o(NAMES)\n";
        let lib = "def order(n):\n    return n[0:2]\ndef other(n):\n    return n\n";
        let rules = of(main, lib);
        let said = main.replace(
            "    return o",
            "    \"\"\"Reads \\\"it\\\".\"\"\"\n\n    # why\n    return o",
        );
        assert_eq!(rules, of(&said, lib), "words change no rule");
        assert_eq!(
            rules,
            of(main, &lib.replace("return n\n", "return 1\n")),
            "one not reached"
        );
        for (main, lib) in [
            (main.replace("(NAMES)", "([1])"), lib.to_string()),
            (main.replace("x#y", "x#z"), lib.to_string()),
            (main.to_string(), lib.replace("0:2", "1:2")),
        ] {
            assert_ne!(rules, of(&main, &lib));
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
