#!/usr/bin/env python3
"""The kernel lint: rules every `kernels-*` crate's device tree keeps.

The checks, the ones the rest of the convention leans on:

  * every entry point in a crate's kernel tree is named by its host code;
  * every launch the host writes with a literal symbol names, by namespace
    (and every `::pie::` scope in it, template arguments too, exists)
    and name, a kernel its unit (or a header the unit includes) defines;
  * kernels-cuda's `src/` mirrors `kernels/`: every unit has the host
    module at its path (a tier suffix `_smNN` dropped; a unit named after its
    directory, `attn/index/index.cu`, is the directory module's, and a group
    with no host submodules keeps its units in its root), and every
    host module under a group is a unit's, nests under one (`dense/voxel`), is
    a form beside one (`select_bf16` beside `select`), is a directory module
    the kernel tree also has, or says `//! Host-only:` on its first line (as
    do its submodules, then);
  * kernels-slang: every unit sits in one of the convention's groups and
    has its host module at the mirrored path; every `pie:instantiate` entry
    is named by host code (kernels-slang's `src/`, an engine's dispatch, or
    backend-vulkan's device code, or the Vulkan/WGPU Poem manifests);
    every entry and unit the host names exists;
  * the CUDA and ROCm manifests: a kernel declared `inplace` binds the input
    it may overwrite too. An arena keeps the two apart wherever another way
    of serving the span writes its result apart, and a kernel given its
    output alone then works on what an earlier fire left there;
  * the CUDA, ROCm and Metal manifests: an output a kernel reads before it
    writes it is written by another launch of its plan, or declared `inplace`
    (Metal's launcher copies the input there where the two lie apart);
  * the Metal headers: each includes the tree's own files alone, and a shader
    includes it (`pie_layout.h`, the host's copy, aside);
  * the ROCm manifests: a launch that takes `LIVE_ROWS` takes `WINDOW` too. A
    captured graph is replayed there with the arguments it was captured with,
    so the rows of the fire at hand reach a kernel by its device window alone.

A CUDA entry is a `__global__` function; the host names it in a symbol
string (`"::pie::attn::kv_append<...>"`), sometimes with a placeholder
spliced in by `format!` (`"::pie::linear::act_quant_e4m3{wide}<...>"`). A
placeholder stands for any identifier fragment, so `act_quant_e4m3{wide}`
reaches `act_quant_e4m3` and `act_quant_e4m3_v8`; a symbol that is nothing
but a placeholder (`"::pie::layout::{entry}"`) reaches nothing by itself,
and the names it is given must appear as literals elsewhere.

A Metal entry is what the shader compiler exports after the preprocessor
runs: a `[[host_name("...")]]` a macro stamps out of a template, or a plain
`kernel void`. The host names it in a string literal, the same way, and a
launch is `Fire::at("<unit>", "<entry>")`, the unit a path under `kernels/`
or a `const FILE` naming one.

Exit status is the number of findings, capped at 1.
"""

import pathlib
import re
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent

# crate -> (kernel tree, own host src, host trees that may name an entry)
CRATES = {
    "kernels-cuda": (
        "kernels/cuda",
        "crates/backend-cuda/src/kernels_cuda",
        ["crates/backend-cuda/src", "kernels/cuda"],
    ),
    "kernels-rocm": (
        "kernels/rocm",
        "crates/backend-cuda/src/kernels_rocm",
        ["crates/backend-cuda/src", "kernels/rocm"],
    ),
}

# crate -> (kernel tree, host trees), for the Metal checks. Tests are hosts:
# an entry only a test fires (an f32-out probe of a decoder) is named.
METAL = {
    "kernels-metal": (
        "kernels/metal",
        [
            "crates/backend-metal/src",
            "crates/backend-metal/tests",
            "kernels/metal",
        ],
    ),
}

# Entry points the host does not name, by path prefix, each with the reason.
UNNAMED = {}

# `__launch_bounds__(...)` and HIP's `__attribute__((...))` may sit on either
# side of `void`.
_ATTRS = (
    r"(?:(?:__launch_bounds__\s*\((?:[^()]|\([^()]*\))*\)"
    r"|__attribute__\s*\(\((?:[^()]|\((?:[^()]|\([^()]*\))*\))*\)\))\s*)*"
)
GLOBAL = re.compile(
    r"__global__\s+(?:static\s+)?" + _ATTRS + r"void\s+" + _ATTRS + r"([A-Za-z_]\w*)\s*\("
)
SYMBOL = re.compile(r'"::pie::[^"]*"')


def host_text(trees):
    """The host's string literals, op names (`"attention.decode"`) left out:
    an entry is named by a symbol or an entry literal, not by an op that
    shares its spelling."""
    text = "".join(
        p.read_text()
        for t in trees
        for pat in ("*.rs", "*.poem")
        for p in (REPO / t).rglob(pat)
    )
    # Char literals first: a '"' would pair with the next string's quote.
    text = re.sub(r"'(?:\\.|[^'\\])'", "''", text)
    literals = re.findall(r'"(?:[^"\\]|\\.)*"', text, re.S)
    return "\n".join(l for l in literals if not re.fullmatch(r'"[a-z_]+\.[a-z0-9_]+"', l))


POEM_FMT = re.compile(r'"(pie_[A-Za-z0-9_]*\{[^"]*\}[A-Za-z0-9_{}]*)"')


def spliced(host):
    """Regexes for symbol strings whose final segment has a placeholder, plus
    Tier-1 `.poem` format-string entry templates (`"pie_foo_d{}_g{}"`)."""
    out = []
    for lit in SYMBOL.findall(host):
        last = lit.strip('"').split("<", 1)[0].rsplit("::", 1)[-1]
        if "{" not in last or re.fullmatch(r"\{[^}]*\}", last):
            continue
        parts = re.split(r"\{[^}]*\}", last)
        out.append(re.compile(r"\w*".join(map(re.escape, parts))))
    for lit in POEM_FMT.findall(host):
        parts = re.split(r"\{[^}]*\}", lit)
        if max(map(len, parts)) < 3:
            continue
        out.append(re.compile(r"\w*".join(map(re.escape, parts))))
    return out


def unnamed_entries(crate):
    tree, _own_src, hosts = CRATES[crate]
    host = host_text(hosts)
    patterns = spliced(host)
    skip = UNNAMED.get(crate, set())
    found = []
    for path in sorted(p for p in (REPO / tree).rglob("*") if p.suffix in (".cu", ".cuh", ".hip")):
        rel = path.relative_to(REPO / tree).as_posix()
        if any(rel.startswith(s) for s in skip):
            continue
        text = path.read_text()
        for m in GLOBAL.finditer(text):
            name = m.group(1)
            if re.search(rf"\b{name}\b", host):
                continue
            if any(p.fullmatch(name) for p in patterns):
                continue
            line = text.count("\n", 0, m.start()) + 1
            found.append(f"{tree}/{rel}:{line}: `{name}` is named by no host code")
    return found


UNIT_CONST = re.compile(r'const ([A-Z_0-9]+): &str = "([a-z_0-9/]+\.(?:cuh?|hip))";')
LAUNCH = re.compile(
    r"Fire::at\(\s*(?:if \w+ \{ ([A-Z_0-9]+) \} else \{ ([A-Z_0-9]+) \}|([A-Z_0-9]+)|\"([^\"]+)\")"
    r'\s*,\s*(?:symbol\(\s*&?(?:format!\()?\s*)?"::((?:\w+::)*)(\w*)(\{?)'
)


def namespace_at(text, pos):
    stack = []
    for m in re.finditer(r"namespace ([\w:]+) \{|\{|\}", text[:pos]):
        if m.group(1):
            stack.append(m.group(1))
        elif m.group(0) == "{":
            stack.append(None)
        elif stack:
            stack.pop()
    return "::".join(x for x in stack if x)


def unit_kernels(tree, unit, seen):
    path = tree / unit
    if unit in seen or not path.exists():
        return set()
    seen.add(unit)
    text = path.read_text()
    found = {(namespace_at(text, m.start()), m.group(1)) for m in GLOBAL.finditer(text)}
    for inc in re.findall(r'#include "([^"]+)"', text):
        found |= unit_kernels(tree, inc, seen)
    return found


def unit_scopes(tree, unit, seen):
    """Every namespace path a unit and its headers open, and every type they
    declare (by bare name)."""
    path = tree / unit
    if unit in seen or not path.exists():
        return set(), set()
    seen.add(unit)
    text = path.read_text()
    spaces, types = set(), set()
    for m in re.finditer(r"namespace ([\w:]+) \{", text):
        outer = namespace_at(text, m.start())
        full = f"{outer}::{m.group(1)}" if outer else m.group(1)
        parts = full.split("::")
        spaces |= {"::".join(parts[: i + 1]) for i in range(len(parts))}
    types |= set(re.findall(r"\b(?:struct|class|union)\s+(\w+)", text))
    types |= set(re.findall(r"\busing\s+(\w+)\s*=", text))
    for inc in re.findall(r'#include "([^"]+)"', text):
        a, b = unit_scopes(tree, inc, seen)
        spaces |= a
        types |= b
    return spaces, types


def stray_qualifiers(literal, spaces, types):
    """The `::pie::...::` qualifiers in a launched symbol, template arguments
    included, that name neither a namespace nor a type the unit holds."""
    bad = []
    for m in re.finditer(r"::((?:\w+::)+)", literal):
        path = m.group(1).rstrip(":")
        parts = path.split("::")
        if path in spaces or not parts[0] == "pie":
            continue
        if "::".join(parts[:-1]) in spaces and parts[-1] in types:
            continue
        bad.append(path)
    return bad


def misdirected_launches(crate):
    tree = REPO / CRATES[crate][0]
    src = REPO / CRATES[crate][1]
    found = []
    for path in sorted(src.rglob("*.rs")):
        text = path.read_text()
        here = dict(UNIT_CONST.findall(text))
        parent = path.parent.with_suffix(".rs")
        above = dict(UNIT_CONST.findall(parent.read_text())) if parent.exists() else {}
        for m in LAUNCH.finditer(text):
            a, b, c, literal, qual, name, spliced = m.groups()
            fn_at = max(text.rfind(k, 0, m.start()) for k in ("\nfn ", "\npub fn ", "\npub(crate) fn "))
            local = dict(UNIT_CONST.findall(text[fn_at : m.start()]))
            units = [local.get(x) or here.get(x) or above.get(x) for x in (a, b, c) if x] or [literal]
            if None in units:
                continue
            ns = qual.rstrip(":")
            kernels = set().union(*(unit_kernels(tree, u, set()) for u in units))
            hit = any(n == ns and (k.startswith(name) if spliced else k == name) for n, k in kernels)
            if not hit:
                line = text.count("\n", 0, m.start()) + 1
                rel = path.relative_to(REPO)
                found.append(f"{rel}:{line}: `{ns}::{name}` is defined in none of {units}")
            # The whole literal: a template argument names its own scope.
            q = text.find('"::', m.start())
            literal = text[q + 1 : text.find('"', q + 1)]
            spaces, types = set(), set()
            for u in units:
                a, b = unit_scopes(tree, u, set())
                spaces |= a
                types |= b
            for stray in stray_qualifiers(literal, spaces, types):
                line = text.count("\n", 0, m.start()) + 1
                rel = path.relative_to(REPO)
                found.append(f"{rel}:{line}: `{stray}` in `{literal}` is no scope of {units}")
    return found


def stray_symbols(crate):
    """Every `"::pie::..."` literal in a host file (a launch's, or a table's
    it fires from) whose scopes no unit the file names holds."""
    tree = REPO / CRATES[crate][0]
    src = REPO / CRATES[crate][1]
    found = []
    for path in sorted(src.rglob("*.rs")):
        text = path.read_text()
        parent = path.parent.with_suffix(".rs")
        consts = dict(UNIT_CONST.findall(text))
        if parent.exists():
            consts.update(UNIT_CONST.findall(parent.read_text()))
        units = set(consts.values()) | set(re.findall(r'Fire::at\(\s*"([^"]+)"', text))
        if not units:
            continue
        spaces, types = set(), set()
        for u in units:
            a, b = unit_scopes(tree, u, set())
            spaces |= a
            types |= b
        if not spaces:
            continue
        for m in re.finditer(r'"(::pie::(?:[^"\\]|\\.|\\\n)*)"', text):
            literal = re.sub(r"\\\n\s*", "", m.group(1))
            for stray in stray_qualifiers(literal, spaces, types):
                line = text.count("\n", 0, m.start()) + 1
                rel = path.relative_to(REPO)
                found.append(f"{rel}:{line}: `{stray}` in a symbol is no scope of {sorted(units)}")
    return found


METAL_HOST_NAME = re.compile(r'host_name\(\s*((?:"[^"]*"\s*)+)\)')
METAL_PLAIN = re.compile(
    r"(?m)^\s*(?:\[\[\s*kernel\b[^\]]*\]\](?:\s*\[\[[^\]]*\]\])*|kernel)\s+void\s+(\w+)\s*\("
)
METAL_FILE = re.compile(r'const ([A-Z_0-9]+): &str = "([a-z_0-9/]+\.metal)";')
METAL_LAUNCH = re.compile(r'Fire::at\(\s*(?:"([^"]+)"|([A-Z_0-9]+))\s*,\s*"([^"]+)"')


def metal_entries(tree, unit, cache={}):
    """What `unit` exports: its text with quoted includes spliced (from the
    including file's directory, as `sources::resolve` does) and its macros
    expanded."""
    if unit in cache:
        return cache[unit]
    path = tree / unit

    def splice(at, text, depth=0):
        def one(m):
            target = (at / m.group(1)).resolve()
            return splice(target.parent, target.read_text(), depth + 1) if target.exists() else ""

        return re.sub(r'(?m)^\s*#include\s*"([^"]+)"\s*$', one, text) if depth < 8 else text

    text = splice(path.parent, path.read_text())
    text = re.sub(r"(?m)^\s*#include\s*<[^>]+>\s*$", "", text)
    text = subprocess.run(
        ["gcc", "-E", "-P", "-x", "c", "-"], input=text, capture_output=True, text=True
    ).stdout
    names = {"".join(re.findall(r'"([^"]*)"', g)) for g in METAL_HOST_NAME.findall(text)}
    for m in METAL_PLAIN.finditer(text):
        head = text[: m.start()]
        if "template" not in head[max(head.rfind(";"), head.rfind("}")) + 1 :]:
            names.add(m.group(1))
    cache[unit] = names
    return names


def metal_units(tree):
    return sorted(p.relative_to(tree).as_posix() for p in tree.rglob("*.metal"))


def metal_named(host):
    """The words the host's literals spell, and a pattern per literal that
    splices a `format!` placeholder into a name."""
    words = set(re.findall(r"\w+", host))
    spliced = []
    for lit in re.findall(r'"([^"\\]*\{[^"\\]*)"', host):
        if re.fullmatch(r"[\w{}:]+", lit) and re.search(r"\w\{|\}\w", lit):
            parts = re.split(r"\{[^}]*\}", lit)
            # A literal whose fixed text is a letter or two (`"{p}m{k}"`, a
            # tensor's name) names no kernel; as a pattern it would match
            # every entry with that letter in it.
            if max(map(len, parts)) < 3:
                continue
            spliced.append(re.compile(r"\w*".join(map(re.escape, parts))))
    return words, spliced


def metal_unnamed_entries(crate):
    tree, hosts = METAL[crate]
    tree = REPO / tree
    words, spliced = metal_named(host_text(hosts))
    found = []
    for unit in metal_units(tree):
        for name in sorted(metal_entries(tree, unit)):
            if name in words or any(p.fullmatch(name) for p in spliced):
                continue
            found.append(f"{METAL[crate][0]}/{unit}: `{name}` is named by no host code")
    return found


def metal_misdirected_launches(crate):
    tree, hosts = METAL[crate]
    tree = REPO / tree
    found = []
    for path in sorted(p for t in hosts for p in (REPO / t).rglob("*.rs")):
        text = path.read_text()
        for m in METAL_LAUNCH.finditer(text):
            consts = dict(METAL_FILE.findall(text[: m.start()]))
            unit = m.group(1) or consts.get(m.group(2))
            if unit is None:
                continue
            line = text.count("\n", 0, m.start()) + 1
            rel = path.relative_to(REPO)
            if not (tree / unit).exists():
                found.append(f"{rel}:{line}: `{unit}` is no unit under {METAL[crate][0]}")
                continue
            # `.stamp("MACRO(\"name\", ...)")` instantiates the entry at run time.
            stamp = re.match(r'\s*\.stamp\(\s*"([^"\\]*(?:\\.[^"\\]*)*)"', text[m.end() + 1 :])
            if stamp and f'\\"{m.group(3)}\\"' in stamp.group(1):
                macro = stamp.group(1).split("(", 1)[0]
                if re.search(rf"#define\s+{macro}\b", (tree / unit).read_text()):
                    continue
            if m.group(3) not in metal_entries(tree, unit):
                found.append(f"{rel}:{line}: `{m.group(3)}` is defined in none of ['{unit}']")
    return found


def metal_headers():
    """Headers that reach out of the tree, and headers no shader reaches."""
    tree = REPO / "kernels/metal"
    include = re.compile(r'(?m)^\s*#include\s*"([^"]+)"')
    headers = sorted(tree.rglob("*.h"))
    own = {p.name for p in tree.rglob("*") if p.is_file()}
    included, found = set(), []
    for path in [*tree.rglob("*.metal"), *headers]:
        names = {name.split("/")[-1] for name in include.findall(path.read_text())}
        included |= names
        if path.suffix == ".h":
            rel = path.relative_to(REPO)
            found += [f"{rel}: includes `{n}`, no file of the tree" for n in sorted(names - own)]
    for path in headers:
        if path.name != "pie_layout.h" and path.name not in included:
            found.append(f"{path.relative_to(REPO)}: no shader includes it")
    return found


# kernels-slang: one Slang tree both engines fire from. An entry is a
# `// pie:instantiate NAME ...` line; the host names it in a literal
# (`"gather_rows_copy_words"`) or splices it with `format!`
# (`"linear_kquant{}_{}_bf16"`), and names a unit in a `const` (`"linear/kquant.slang"`).
# The convention's kernel groups.
GROUPS = {
    "prim", "attn", "ssm", "linear", "elemwise", "conv", "gather", "sampling",
    "runtime",
}
SLANG_TREES = ["kernels/vulkan", "kernels/wgpu"]
SLANG_SRC = "crates/backend-gpu/src/kernels_slang"
SLANG_HOSTS = [SLANG_SRC, "crates/backend-gpu/src/dispatch", "crates/backend-vulkan/src"]
# The engines' Poem manifests pick entries too (a spec's configure names its
# `entry`), so their literals name entries the same way host Rust does.
SLANG_MANIFESTS = ["kernels/vulkan", "kernels/wgpu"]
SLANG_INSTANTIATE = re.compile(r"(?m)^\s*// pie:instantiate (\w+)")
SLANG_UNIT = re.compile(r'"([a-z_0-9/]+\.slang)"')
SLANG_ENTRY = re.compile(
    r'"((?:prim|attn|ssm|linear|elemwise|conv|gather|sampling|runtime)_[\w{}:]*)"'
)


def slang_tree(tree_rel):
    tree = REPO / tree_rel
    units = {}
    for path in sorted(tree.rglob("*.slang")):
        unit = path.relative_to(tree).with_suffix("").as_posix()
        units[unit] = SLANG_INSTANTIATE.findall(path.read_text())
    return units


def slang_pattern(literal):
    """A literal's entry pattern: a `format!` placeholder stands for any
    identifier fragment, and a literal ending in `_` is a prefix (a host
    that sorts entries by family). `None` when its fixed text is too short
    to name a kernel."""
    parts = re.split(r"\{[^}]*\}", literal)
    if len(parts) > 1 and max(map(len, parts)) < 3:
        return None
    pattern = r"\w*".join(map(re.escape, parts))
    return re.compile(pattern + r"\w*" if literal.endswith("_") else pattern)


def slang_host(unit):
    """The host module that owns `unit`: its mirror, or, for a tier or
    algorithm unit (`attn/dense_tiled`), its family's (`attn/dense.rs`),
    or a module in the same group that declares `"{unit}.slang"`."""
    head, _, stem = unit.rpartition("/")
    words = stem.split("_")
    for n in range(len(words), 0, -1):
        path = REPO / SLANG_SRC / head / ("_".join(words[:n]) + ".rs")
        if path.exists():
            return path
    for path in sorted((REPO / SLANG_SRC / head).glob("*.rs")):
        if f'"{unit}.slang"' in path.read_text():
            return path
    return None


def slang_launched(unit):
    """Whether a manifest launches `unit`: its plans are its host."""
    source = f'source = "{unit}.slang"'
    return any(source in path.read_text()
               for tree in SLANG_MANIFESTS for path in sorted((REPO / tree).rglob("*.poem")))


def slang_checks():
    findings = []
    all_units = {}
    for tree_rel in SLANG_TREES:
        units = slang_tree(tree_rel)
        for unit, names in units.items():
            all_units.setdefault(unit, []).extend(n for n in names if n not in all_units.get(unit, []))
            group = unit.split("/")[0]
            if "/" not in unit or group not in GROUPS:
                findings.append(f"{tree_rel}/{unit}.slang: `{group}` is not one of the convention's groups")
            elif group != "prim" and slang_host(unit) is None and not slang_launched(unit):
                findings.append(f"{tree_rel}/{unit}.slang: no host module at {SLANG_SRC}/{unit}.rs")
    entries = {name for names in all_units.values() for name in names}
    patterns = []
    for root in SLANG_HOSTS:
        for path in sorted((REPO / root).rglob("*.rs")):
            text = path.read_text()
            rel = path.relative_to(REPO)
            for m in SLANG_UNIT.finditer(text):
                if m.group(1)[: -len(".slang")] not in all_units:
                    line = text.count("\n", 0, m.start()) + 1
                    findings.append(f"{rel}:{line}: `{m.group(1)}` is no unit under {SLANG_TREES}")
            for m in SLANG_ENTRY.finditer(text):
                pattern = slang_pattern(m.group(1))
                if pattern is None:
                    continue
                patterns.append(pattern)
                if not any(pattern.fullmatch(e) for e in entries):
                    line = text.count("\n", 0, m.start()) + 1
                    findings.append(f"{rel}:{line}: `{m.group(1)}` names no `pie:instantiate` entry")
    for root in SLANG_MANIFESTS:
        for path in sorted((REPO / root).rglob("*.poem")):
            # Only as namers: a manifest's other literals (attribute names
            # such as "conv_width") share the groups' prefixes.
            for m in SLANG_ENTRY.finditer(path.read_text()):
                pattern = slang_pattern(m.group(1))
                if pattern is not None:
                    patterns.append(pattern)
    for tree_rel in SLANG_TREES:
        for unit, names in slang_tree(tree_rel).items():
            for name in names:
                plain = re.sub(r"_(chunked|committed)_snap", r"_\1", name, count=1)
                if not any(p.fullmatch(name) or p.fullmatch(plain) for p in patterns):
                    findings.append(f"{tree_rel}/{unit}.slang: `{name}` is named by no host code")
    return findings


# kernels-cuda's host mirror (conventions.md section 7).
MIRROR = ("kernels/cuda", "crates/backend-cuda/src/kernels_cuda")
MIRROR_GROUPS = ["attn", "collective", "conv", "elemwise", "gather", "linear", "runtime",
                 "sampling", "ssm"]
TIER = re.compile(r"_sm\d+a?$")


def manifest_functions(text):
    """Each top-level `def` of a manifest, by name, with its body."""
    parts = re.split(r"(?m)^def (\w+)\(", text)
    return {
        name: re.split(r"(?m)^\S", body.split("\n", 1)[-1])[0]
        for name, body in zip(parts[1::2], parts[2::2])
    }


def inplace_inputs(tree):
    """Kernels of `kernels/<tree>` declared `inplace` whose launches do not
    bind the input: its configure function, or one that function calls."""
    found = []
    for path in sorted((REPO / "kernels" / tree).rglob("*.poem")):
        text = path.read_text()
        functions = manifest_functions(text)

        def bodies(name, seen):
            if name in seen or name not in functions:
                return ""
            seen.add(name)
            body = functions[name]
            return body + "".join(bodies(n, seen) for n in set(re.findall(r"\b(\w+)\(", body)))

        for block in re.findall(r"(?ms)^kernel\(\n(.*?)^\)", text):
            pairs = re.search(r"inplace = \{(.*?)\}", block)
            if not pairs:
                continue
            symbol = re.search(r'"([^"]+)"', block).group(1)
            configures = set(re.findall(r"configure = (\w+)", block))
            for _, into in re.findall(r'"(\w+)": "(\w+)"', pairs.group(1)):
                for name in sorted(configures):
                    if not re.search(rf'\bIN\w*\("{into}"', bodies(name, set())):
                        found.append(
                            f"{path.relative_to(REPO)}: `{symbol}` may work in place of "
                            f"`{into}`, and `{name}` binds no `{into}`"
                        )
    return found


def balanced(text, at):
    """The index of the bracket that closes the one at `text[at]`."""
    close = {"(": ")", "[": "]", "{": "}"}[text[at]]
    depth = 0
    for i in range(at, len(text)):
        depth += (text[i] == text[at]) - (text[i] == close)
        if depth == 0:
            return i
    return len(text)


def listed(text):
    """`text` split at the commas no bracket holds."""
    parts, depth, at = [], 0, 0
    for i, c in enumerate(text):
        depth += (c in "([{<") - (c in ")]}>")
        if c == "," and depth == 0:
            parts.append(text[at:i].strip())
            at = i + 1
    return [part for part in [*parts, text[at:].strip()] if part]


KERNEL_HEAD = re.compile(
    r"(?:__global__\s+(?:__launch_bounds__\s*\([^)]*\)\s*)?void"
    r"|\[\[\s*kernel\b[^\]]*\]\](?:\s*\[\[[^\]]*\]\])*\s+void)\s+(\w+)\s*\("
)


def kernel_bodies(text):
    """Each device entry of a unit: `(name, parameters, body)`."""
    text = re.sub(r"//[^\n]*|/\*.*?\*/", "", text, flags=re.S)
    for m in KERNEL_HEAD.finditer(text):
        close = balanced(text, m.end() - 1)
        opened = re.compile(r"\s*(?:\[\[[^{;]*)?\{").match(text, close + 1)
        if opened:
            at = opened.end() - 1
            yield m.group(1), listed(text[m.end() : close]), text[at : balanced(text, at)]


def read_first(name, body):
    """Whether a kernel reads through its pointer `name` before it writes
    through it, by index or by dereference, itself or by a pointer it makes of
    it: `None` where it does neither (handed to a function, or compared)."""
    names = {name}
    for m in re.finditer(r"[^;{}]+", body):
        stmt = m.group(0)
        alias = re.match(r"\s*(?:const\s+)?[\w:<>]+\s*\*\s*(?:\w+\s+)?(\w+)\s*=(?!=)(.*)", stmt, re.S)
        if alias and any(re.search(rf"(?<![\w.]){n}\b(?!\s*\[)", alias.group(2)) for n in names):
            names.add(alias.group(1))
            continue
        # The left of an assignment is reached after its right.
        side = re.match(r"(.*?[^=!<>+\-*/|&^])=(?!=)(.*)", stmt, re.S)
        left, right = side.groups() if side else ("", stmt)
        for n in names:
            if re.search(rf"(?<![\w.]){n}\s*\[", right):
                return True
        for n in names:
            if re.search(rf"(?<![\w.]){n}\s*\[|\*.*\b{n}\b", left):
                return False
    return None


def unwritten_reads(tree):
    """Outputs a manifest of `kernels/<tree>` binds where the kernel reads
    them before it writes them, that no other launch of the function writes
    and no `inplace` of the kernel's names."""
    found = []
    units = {}
    for path in (REPO / "kernels").rglob("*"):
        if path.suffix in (".cu", ".cuh", ".hip", ".metal"):
            units.setdefault(path.name, []).append(path)

    def entries(source):
        for path in units.get(pathlib.PurePosixPath(source).name, []):
            where = path.relative_to(REPO / "kernels").as_posix()
            if where in (source, f"{tree}/{source}") or where.endswith(f"/{source}"):
                yield from kernel_bodies(path.read_text())

    for path in sorted((REPO / "kernels" / tree).rglob("*.poem")):
        text = re.sub(r"(?m)#[^\n]*", "", path.read_text())
        declared = {}
        for block in re.findall(r"(?ms)^kernel\(\n(.*?)^\)", text):
            outs = re.findall(r'"(\w+)": "\w+"', "".join(re.findall(r"inplace = \{(.*?)\}", block)))
            for name in re.findall(r"configure = (\w+)", block):
                declared.setdefault(name, set()).update(outs)
        for name, body in manifest_functions(text).items():
            for m in re.finditer(r"\blaunch\(", body):
                call = body[m.end() : balanced(body, m.end() - 1)]
                source = re.search(r'source\s*=\s*"([^"]+)"', call)
                bound = re.search(r"\bargs\s*=\s*\[", call)
                entry = re.search(r"entry\s*=\s*([^\n]+)", call)
                if not (source and bound and entry):
                    continue
                args = listed(call[bound.end() : balanced(call, bound.end() - 1)])
                stated = re.findall(r'"([^"]+)"', entry.group(1)) or re.findall(r'"([^"]+)"', body)
                stated = [s.split("<")[0].split("::")[-1] for s in stated]
                for kernel, params, code in entries(source.group(1)):
                    suffixed = tree == "metal" and any(s.startswith(f"{kernel}_") for s in stated)
                    if not (kernel in stated or suffixed) or len(params) < len(args):
                        continue
                    for arg, param in zip(args, params):
                        out = re.match(r'OUT\w*\("(\w+)"', arg)
                        pointer = re.search(r"\*[^*]*?(\w+)\s*(?:\[\[.*)?$", param)
                        if not out or not pointer or out.group(1) in declared.get(name, ()):
                            continue
                        others = body[: m.start()] + body[m.end() + len(call) :]
                        written = re.search(
                            rf'OUT\w*\("{out.group(1)}"|blas_gemm\([^\n]*"{out.group(1)}"', others
                        )
                        if not written and read_first(pointer.group(1), code):
                            found.append(
                                f"{path.relative_to(REPO)}: `{name}` gives `{kernel}` its output "
                                f"`{out.group(1)}` alone, which it reads before it writes it"
                            )
    return sorted(set(found))


def unwindowed_live_rows():
    findings = []
    for path in sorted((REPO / "kernels" / "rocm").rglob("*.poem")):
        text = path.read_text()
        for m in re.finditer(r"\blaunch\(", text):
            launch = text[m.start() : balanced(text, m.end() - 1)]
            if re.search(r"\bLIVE_ROWS\b", launch) and not re.search(r"\bWINDOW\b", launch):
                line = text.count("\n", 0, m.start()) + 1
                findings.append(
                    f"{path.relative_to(REPO)}:{line}: a launch takes LIVE_ROWS and no WINDOW"
                )
    return findings


def host_mirror():
    tree, src = (REPO / d for d in MIRROR)
    # Tier-1 `.poem` manifests launch `.cu` units directly via NVRTC with no
    # Rust host module under `src/`.
    poem_owned = set()
    for poem_path in tree.rglob("*.poem"):
        group_dir = poem_path.parent.relative_to(tree).as_posix()
        for m in re.finditer(r'source\s*=\s*"([^"]+\.cu)"', poem_path.read_text()):
            src_rel = m.group(1)
            if src_rel.startswith("cuda/"):
                full = src_rel[len("cuda/"):]
            elif "/" in src_rel:
                full = src_rel
            else:
                full = f"{group_dir}/{src_rel}"
            poem_owned.add(pathlib.PurePosixPath(full).with_suffix("").as_posix())
    stems = set()
    for cu in tree.rglob("*.cu"):
        rel = cu.relative_to(tree).with_suffix("").as_posix()
        if rel in poem_owned:
            continue
        if rel.split("/")[0] in MIRROR_GROUPS:
            stems.add(TIER.sub("", rel))
    dirs = {d.relative_to(tree).as_posix() for d in tree.rglob("*") if d.is_dir()}

    def owner(stem):
        # a unit named after its directory is the directory module's, and
        # a group with no host submodules keeps its units in its root
        head, _, leaf = stem.rpartition("/")
        if head and head.rsplit("/", 1)[-1] == leaf:
            return head
        group = stem.split("/")[0]
        if not (src / group).is_dir() and (src / f"{group}.rs").is_file():
            return group
        return stem

    owners = {owner(s) for s in stems}
    findings = []
    for stem in sorted(stems):
        if not (src / f"{owner(stem)}.rs").is_file():
            findings.append(f"{MIRROR[0]}/{stem}.cu: no host module `src/{owner(stem)}.rs`")
    for rs in sorted(src.rglob("*.rs")):
        mod = rs.relative_to(src).with_suffix("").as_posix()
        if mod.split("/")[0] not in MIRROR_GROUPS or "/" not in mod:
            continue
        parts = mod.split("/")
        nested = any("/".join(parts[:i]) in owners for i in range(2, len(parts)))
        form = any(mod.startswith(o + "_") and "/" not in mod[len(o) + 1:] for o in owners)
        def host_only(m):
            f = src / f"{m}.rs"
            return f.is_file() and f.read_text().startswith("//! Host-only:")

        under_host = any(host_only("/".join(parts[:i])) for i in range(2, len(parts)))
        if mod in owners or nested or form or mod in dirs or host_only(mod) or under_host:
            continue
        findings.append(f"{MIRROR[1]}/{mod}.rs: owns no unit, nests under none, and says no "
                        "`//! Host-only:`")
    return findings


def main():
    findings = []
    for crate in CRATES:
        findings += unnamed_entries(crate)
        findings += misdirected_launches(crate)
        findings += stray_symbols(crate)
    for crate in METAL:
        findings += metal_unnamed_entries(crate)
        findings += metal_misdirected_launches(crate)
    findings += metal_headers()
    findings += slang_checks()
    findings += host_mirror()
    for tree in ("cuda", "rocm"):
        findings += inplace_inputs(tree)
    for tree in ("cuda", "rocm", "metal"):
        findings += unwritten_reads(tree)
    findings += unwindowed_live_rows()
    for f in findings:
        print(f)
    print(f"kernel-lint: {len(findings)} finding(s)", file=sys.stderr)
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
