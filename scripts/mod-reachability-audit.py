"""The module-reachability audit: a file no `mod` declares is INVISIBLE.

Rust does not compile a file because it exists. It compiles a file because
some module declares it, and a `.rs` under `src/` that nothing declares is
read by nobody -- not by rustc, not by clippy, not by any test. It is not
dead code, which the compiler reports. It is code the compiler has never
seen, which nothing reports at all.

The tree has paid for this once. Commit `a86d6478d` deleted
`driver-metal-new/src/metal/bind.rs`, **886 lines the compiler had never
once read**, left behind when the module list was trimmed. The commit
message is explicit that nothing would ever have told anyone. That is the
whole reason this exists.

## Why it walks the tree instead of grepping for the stem

The obvious version -- "is there a `mod <stem>;` anywhere in the crate" --
over-reports and under-reports at once. It over-reports every `mod.rs`,
which is named by its DIRECTORY and never by its own stem, and every
`[[bin]]` target, which Cargo declares in the manifest rather than in
Rust. And it under-reports a file declared under a different parent than
the one it sits beside, which `#[path]` makes legal.

So this starts at each crate's real roots and follows declarations, which
is what rustc does.

## What counts as a declaration

`mod x;` and `pub mod x;`, with any visibility and any `cfg` -- a
`#[cfg(feature = "...")]` module is still DECLARED, and a file behind a
feature nobody enables is a different problem from a file nobody names.
An inline `mod x { ... }` declares no file, but adds a directory to the
scope of its child declarations. `#[path = "y"]` redirects, and is honoured.

A declaration `mod x;` inside `a/mod.rs` or inside `a.rs` resolves to
`a/x.rs` or `a/x/mod.rs`, which is the one rule the whole walk needs.
"""
import re, sys, pathlib, tomllib

ROOT = pathlib.Path(".")

PATH_ATTR = re.compile(r'#\s*\[\s*path\s*=\s*"([^"]+)"\s*\]')
# Ignore braces and declarations inside comments and literals. Match a
# character literal, not a lifetime such as 'a.
TOKEN = re.compile(
    r"//[^\n]*|(?P<block>/\*)"
    r'|(?:br|cr|r)(?P<hashes>#{0,255})".*?"(?P=hashes)'
    r'|"(?:\\.|[^"\\])*"'
    r"|'(?:\\(?:u\{[\da-fA-F_]+\}|x[\da-fA-F]{2}|.)|[^'\\\n])'"
    r"|(?P<attr>#\s*\[)|(?P<bracket>[\[\]])"
    r"|(?<![\w#])(?:pub(?:\s*\([^)]*\))?\s+)?mod\s+"
    r"(?:r#)?(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*(?P<end>[;{])"
    r"|(?P<brace>[{}])",
    re.S,
)
COMMENT_EDGE = re.compile(r"/\*|\*/")

def roots(crate: pathlib.Path):
    """Every file Cargo itself names as an entry point."""
    manifest = crate / "Cargo.toml"
    if not manifest.is_file():
        return []
    cfg = tomllib.loads(manifest.read_text())
    out = []

    def add(rel):
        p = crate / rel
        if p.is_file():
            out.append(p)

    lib = cfg.get("lib", {})
    add(lib.get("path", "src/lib.rs"))
    for target in ("bin", "test", "bench", "example"):
        for t in cfg.get(target, []) or []:
            if "path" in t:
                add(t["path"])
            elif "name" in t and target == "bin":
                add(f"src/bin/{t['name']}.rs")
    add("src/main.rs")
    for d, pat in (("src/bin", "*.rs"), ("tests", "*.rs"),
                   ("benches", "*.rs"), ("examples", "*.rs")):
        for p in sorted((crate / d).glob(pat)):
            out.append(p)
        for p in sorted((crate / d).glob("*/main.rs")):
            out.append(p)
    return out

def declared(text, base, file_dir):
    """Yield declarations with their directory and any path override."""
    scopes = [None]
    over = None
    brackets = 0
    pos = 0
    while m := TOKEN.search(text, pos):
        if not brackets and text[pos:m.start()].strip():
            over = None
        pos = m.end()
        if m.group("block"):
            # Rust block comments can nest.
            depth = 1
            while depth and (edge := COMMENT_EDGE.search(text, pos)):
                depth += 1 if edge.group() == "/*" else -1
                pos = edge.end()
            if depth:
                break
            continue
        if m.group().startswith("//"):
            continue
        if m.group("attr") and not brackets:
            attr_start = m.start()
            brackets = 1
            continue
        if brackets:
            # Braces inside an attribute must not clear a preceding #[path].
            if m.group("attr") or m.group("bracket") == "[":
                brackets += 1
            elif m.group("bracket") == "]":
                brackets -= 1
                if not brackets and (p := PATH_ATTR.fullmatch(text[attr_start:pos])):
                    over = p.group(1)
            continue
        if name := m.group("name"):
            directory = scopes[-1] or (file_dir if over else base)
            if m.group("end") == "{":
                scopes.append((directory / over).resolve() if over else directory / name)
            else:
                yield directory, name, over
        elif m.group("brace") == "{":
            scopes.append(scopes[-1])
        elif m.group("brace") == "}" and len(scopes) > 1:
            scopes.pop()
        over = None

def walk(root: pathlib.Path, seen: set):
    """Follow declarations from `root`, marking every file reached."""
    stack = [root]
    while stack:
        f = stack.pop()
        if f in seen or not f.is_file():
            continue
        seen.add(f)
        try:
            text = f.read_text(errors="replace")
        except OSError:
            continue
        base = f.parent if f.name in ("mod.rs", "lib.rs", "main.rs") else f.parent / f.stem
        for directory, name, over in declared(text, base, f.parent):
            if over:
                stack.append((directory / over).resolve())
                continue
            for cand in (directory / f"{name}.rs", directory / name / "mod.rs"):
                if cand.is_file():
                    stack.append(cand)
                    break

def main():
    crates = sorted(
        p
        for group in ("crates", "bin", "tools")
        if (ROOT / group).is_dir()
        for p in (ROOT / group).iterdir()
        if (p / "Cargo.toml").is_file()
    )
    orphans = []
    walked = 0
    for crate in crates:
        seen = set()
        for r in roots(crate):
            walk(r.resolve(), seen)
        walked += len(seen)
        for f in sorted((crate / "src").rglob("*.rs")):
            if f.resolve() not in seen:
                orphans.append(f)

    if walked < 400:
        print(f"mod audit: only reached {walked} files, so the walk broke "
              f"rather than the tree being clean", file=sys.stderr)
        return 2

    if orphans:
        print("Files under src/ that no `mod` declares — the compiler has "
              "never read these:", file=sys.stderr)
        for f in orphans:
            print(f"  {f}", file=sys.stderr)
        print("\nEither declare them, or delete them. A file the compiler "
              "cannot see is not dead code; it is code no check covers.",
              file=sys.stderr)
        return 1

    print(f"mod audit: {walked} files reachable, 0 orphans")
    return 0

if __name__ == "__main__":
    sys.exit(main())
