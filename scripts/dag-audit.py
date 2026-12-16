#!/usr/bin/env python3
"""Verify the strictly acyclic workspace Cargo DAG and wire-type purity (Phase 1 gate).

Checks:
1. Zero cycles in the entire workspace normal-dependency graph (`cargo metadata`).
2. Strict architectural tier ordering (`leaf/comm` -> `engine` -> `backend-*/poem-compiler`
   -> `shard` -> `runtime` -> `worker`/`pie`): zero reverse dependencies.
3. Explicit clean-seam isolation:
   - `runtime` has zero direct or transitive dependency on `engine-*`, `backend-*`, `kernels-*`, `wgpu`, or `media/nvenc`.
   - `shard` has zero direct or transitive dependency on `engine-*`, `backend-*`, or `runtime`.
   - `comm` has zero direct or transitive dependency on `engine`, `shard`, `runtime`, `engine-*`, `backend-*`, or `kernels-*`.
   - `state` has zero direct or transitive dependency on `pie-poem-ir`, `comm`, `engine`, `shard`, or `runtime`.
   - `engine` has zero direct or transitive dependency on `shard`, `runtime`, `poem-compiler`, `engine-*`, `backend-*`, or `kernels-*`.
4. Wire purity on `crates/engine/src/wire.rs`: zero `dyn Any`, `dyn Fn`/`FnOnce`/`FnMut`,
   `&'static` borrows, or raw pointers (`*const`/`*mut`) inside any serialized `pub struct`/`pub enum`.
5. Zero vendor names (`openai`, `anthropic`, `gemini`, any case) in any file under
   `crates/` but the working files a PR does not carry (`SCRUBBED`), always enforced.
6. The v2 invariants, report-only until their tracks land (`--v2-strict` fails on them):
   - zero `driver`, `driver_args` or `ROUTES` in any `.poem`;
   - zero checkpoint mapping (`checkpoints`) in `models/**/*.poem`;
   - no `.poem` under `models/` but parameterized families (`models/<family>.poem` defining
     `def model(`) and `models/lib/`.

`--v2-only` runs the vendor-name gate and the v2 invariants alone (no `cargo`), and
prints their tally.
"""

import fnmatch
import json
import re
import subprocess
import sys
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Strictly ordered architectural tiers (higher tier may depend on lower tier, NEVER reverse).
TIERS = {
    # Tier 0: pure leaf & contract crates
    "daemon": 0,
    "ids": 0,
    "pie-dtype": 0,
    "units": 0,
    "state": 0,
    "pie-poem-ir": 0,
    "pie-poem-ir-macros": 0,
    "pie-eta-ir": 0,
    "ztensor": 0,
    "comm": 0,
    # Tier 1: runtime<->shard & cluster fabric wire contracts
    "engine": 1,
    "fabric": 1,
    # Tier 2: compiler & execution backends
    "eta-compiler": 2,
    "pie-poem-compiler": 2,
    "poem-compiler": 2,
    "backend-cpu": 2,
    "backend-cuda": 2,
    "backend-gpu": 2,
    "backend-metal": 2,
    "backend-vulkan": 2,
    "backend-wgpu": 2,
    "backend-xla": 2,
    "backend-cerebras": 2,
    # Tier 3: shard transport & multi-shard group
    "shard": 3,
    "pie-artifact": 3,
    # Tier 4: single-model replica runtime
    "runtime": 4,
    # Tier 5: role hosts & tuning libraries
    "controller": 5,
    "gateway": 5,
    "pool": 5,
    "server": 5,
    "tune": 5,
    # Tier 6: top-level pure binary crates (no library reverse-edges permitted)
    "pie": 6,
    "pie-server": 6,
    "pie-worker": 6,
    "pie-controller": 6,
    "pie-gateway": 6,
    "pie-pool": 6,
    "ztensor-cli": 6,
    "pie-tune": 6,
    "pie-doctor": 6,
    "pie-wafer": 6,
}


def load_workspace_graph():
    out = subprocess.run(
        ["cargo", "metadata", "--no-deps", "--format-version", "1"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    meta = json.loads(out.stdout)
    pkgs = {p["name"]: p for p in meta["packages"]}
    ws_names = set(pkgs.keys())
    graph = {name: set() for name in ws_names}
    for name, pkg in pkgs.items():
        for dep in pkg["dependencies"]:
            # Normal and build dependencies only (dev-dependencies are outside runtime DAG).
            kind = dep.get("kind")
            if kind == "dev":
                continue
            dep_name = dep["name"]
            if dep_name in ws_names:
                graph[name].add(dep_name)
    return graph, pkgs


def check_cycles(graph):
    indeg = {u: 0 for u in graph}
    for u, vs in graph.items():
        for v in vs:
            indeg[v] += 1
    q = deque(u for u, d in indeg.items() if d == 0)
    visited = 0
    while q:
        u = q.popleft()
        visited += 1
        for v in graph[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if visited != len(graph):
        stuck = sorted(u for u, d in indeg.items() if d > 0)
        return [f"workspace dependency cycle detected involving: {', '.join(stuck)}"]
    return []


def reachable(graph, start):
    seen = set()
    stack = list(graph.get(start, ()))
    while stack:
        cur = stack.pop()
        if cur not in seen:
            seen.add(cur)
            stack.extend(graph.get(cur, ()))
    return seen


def check_tiers_and_seams(graph, pkgs):
    problems = []

    # 1. Strict tier ordering (0 reverse dependencies).
    for u, vs in sorted(graph.items()):
        if u not in TIERS:
            continue
        tu = TIERS[u]
        for v in sorted(vs):
            if v not in TIERS:
                continue
            tv = TIERS[v]
            if tu < tv:
                problems.append(
                    f"reverse architectural dependency: `{u}` (tier {tu}) -> `{v}` (tier {tv})"
                )

    # 2. Explicit clean-seam isolation (transitive normal deps).
    backend_crates = {
        n for n in graph if n.startswith("engine-") or n.startswith("backend-")
    }
    kernel_crates = {
        n for n in graph if n.startswith("kernels-") and n != "kernels-ir"
    }

    rt_deps = reachable(graph, "runtime")
    for bad in sorted((rt_deps & backend_crates) | (rt_deps & kernel_crates)):
        problems.append(f"clean-seam violation: `runtime` transitively depends on `{bad}`")
    # Ensure `runtime` has no direct external `wgpu` dependency and does not enable `media/nvenc`.
    for dep in pkgs["runtime"]["dependencies"]:
        if dep.get("kind") != "dev":
            if dep["name"] == "wgpu":
                problems.append("clean-seam violation: `runtime` directly depends on `wgpu`")
            if dep["name"] == "media" and "nvenc" in dep.get("features", []):
                problems.append("clean-seam violation: `runtime` enables `media/nvenc`")
    for feat, edges in pkgs["runtime"]["features"].items():
        if any("media/nvenc" in e for e in edges):
            problems.append(
                f"clean-seam violation: `runtime` feature `{feat}` enables `media/nvenc`"
            )

    shard_deps = reachable(graph, "shard")
    for bad in sorted((shard_deps & backend_crates) | (shard_deps & {"runtime"})):
        problems.append(f"clean-seam violation: `shard` transitively depends on `{bad}`")

    comm_deps = reachable(graph, "comm")
    comm_forbidden = backend_crates | kernel_crates | {"engine", "shard", "runtime", "server"}
    for bad in sorted(comm_deps & comm_forbidden):
        problems.append(f"clean-seam violation: `comm` transitively depends on `{bad}`")

    state_deps = reachable(graph, "state")
    state_forbidden = {"pie-poem-ir", "comm", "engine", "shard", "runtime"}
    for bad in sorted(state_deps & state_forbidden):
        problems.append(f"clean-seam violation: `state` transitively depends on `{bad}`")

    engine_deps = reachable(graph, "engine")
    engine_forbidden = (
        backend_crates
        | kernel_crates
        | {"shard", "runtime", "server", "poem-compiler", "pie-poem-compiler", "eta-compiler"}
    )
    for bad in sorted(engine_deps & engine_forbidden):
        problems.append(f"clean-seam violation: `engine` transitively depends on `{bad}`")

    if "fabric" in graph:
        fabric_deps = reachable(graph, "fabric")
        fabric_forbidden = (
            backend_crates
            | kernel_crates
            | {"engine", "shard", "runtime", "controller", "gateway", "server"}
        )
        for bad in sorted(fabric_deps & fabric_forbidden):
            problems.append(f"clean-seam violation: `fabric` transitively depends on `{bad}`")

    daemon_forbidden = (
        backend_crates
        | kernel_crates
        | {
            "shard",
            "runtime",
            "server",
            "poem-compiler",
            "pie-poem-compiler",
            "eta-compiler",
            "tune",
        }
    )
    for daemon_bin in ("pie", "pie-controller", "pie-gateway", "pie-pool"):
        if daemon_bin in graph:
            deps = reachable(graph, daemon_bin)
            if daemon_bin == "pie":
                extra = {"engine", "pool", "controller", "gateway", "fabric"}
            elif daemon_bin != "pie-pool":
                extra = {"engine", "pool"}
            else:
                extra = set()
            forbidden = daemon_forbidden | extra
            for bad in sorted(deps & forbidden):
                problems.append(
                    f"clean-seam violation: `{daemon_bin}` transitively depends on `{bad}`"
                )

    if "ztensor-cli" in graph:
        zt_deps = reachable(graph, "ztensor-cli")
        zt_forbidden = (
            backend_crates
            | kernel_crates
            | {"server", "tune", "controller", "gateway", "pool"}
        )
        for bad in sorted(zt_deps & zt_forbidden):
            problems.append(
                f"clean-seam violation: `ztensor-cli` transitively depends on `{bad}`"
            )

    return problems


def check_workspace_layout(pkgs):
    """Enforce pure-lib `crates/*`, pure-bin `bin/*` & `tools/*`, and backend-only `kernels/*`."""
    problems = []
    lib_kinds = {"lib", "rlib", "dylib", "cdylib", "staticlib", "proc-macro"}

    for name, pkg in sorted(pkgs.items()):
        manifest = Path(pkg["manifest_path"]).resolve()
        try:
            rel = manifest.relative_to(ROOT)
        except ValueError:
            continue
        top = rel.parts[0] if rel.parts else ""
        for target in pkg.get("targets", []):
            kinds = set(target.get("kind", []))
            tname = target.get("name", "?")
            if top == "crates" and "bin" in kinds:
                problems.append(
                    f"layout violation: library crate `{name}` ({rel}) defines `[[bin]]` target `{tname}`"
                )
            if top in ("bin", "tools") and (kinds & lib_kinds):
                problems.append(
                    f"layout violation: binary crate `{name}` ({rel}) defines library target `{tname}` ({sorted(kinds & lib_kinds)})"
                )

    for banned in ("patterns", "include"):
        p = ROOT / "kernels" / banned
        if p.exists():
            problems.append(
                f"layout violation: shared directory `kernels/{banned}` must not exist (keep rules/includes backend-local)"
            )

    ls_out = subprocess.run(
        ["git", "ls-files", "-s"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    for line in ls_out.stdout.splitlines():
        meta, rel_path = line.split("\t", 1)
        if meta.split()[0] == "120000" and not (ROOT / rel_path).exists():
            problems.append(f"dangling tracked symlink: `{rel_path}`")

    return problems


def strip_comments(line):
    idx = line.find("//")
    return line[:idx] if idx != -1 else line


def check_wire_purity():
    wire_path = ROOT / "crates/engine/src/wire.rs"
    lines = wire_path.read_text(encoding="utf-8").splitlines()
    problems = []

    forbidden = [
        (re.compile(r"\bdyn\s+Any\b"), "Box<dyn Any> / dyn Any"),
        (re.compile(r"\bdyn\s+Fn(?:Once|Mut)?\b"), "closure trait object (dyn Fn*)"),
        (re.compile(r"&'static\b"), "&'static borrow"),
        (re.compile(r"\*(?:const|mut)\b"), "raw pointer (*const/*mut)"),
    ]

    in_test_mod = False
    in_wire_type = None
    brace_depth = 0
    seen_open_brace = False

    for lineno, raw in enumerate(lines, start=1):
        code = strip_comments(raw)
        if re.match(r"^\s*#\[cfg\(test\)\]", code):
            in_test_mod = True
        if in_test_mod:
            continue

        if in_wire_type is None:
            m = re.match(r"^\s*pub\s+(?:struct|enum)\s+([A-Za-z_][A-Za-z0-9_]*)", code)
            if m:
                in_wire_type = m.group(1)
                brace_depth = 0
                seen_open_brace = False

        if in_wire_type is not None:
            for rx, desc in forbidden:
                if rx.search(code):
                    problems.append(
                        f"wire purity violation in `{in_wire_type}` ({wire_path.relative_to(ROOT)}:{lineno}): {desc}"
                    )
            opens = code.count("{")
            closes = code.count("}")
            if opens > 0:
                seen_open_brace = True
            brace_depth += opens - closes
            # Tuple/unit structs terminate on `;` without braces.
            if (seen_open_brace and brace_depth <= 0) or (
                not seen_open_brace and ";" in code
            ):
                in_wire_type = None

    return problems


def check_wasm32_feature_leaks():
    """Verify browser/wasm32 graphs do not pull native networking/crypto/allocator crates."""
    forbidden = {
        "tokio-tungstenite",
        "rsa",
        "ring",
        "ssh-key",
        "reqwest",
        "libmimalloc-sys",
        "rustls",
        "tokio-rustls",
    }
    checks = [
        ("pie-browser+runtime", ["-p", "pie-browser", "-p", "runtime"]),
        ("pie-client(--no-default-features)", ["-p", "pie-client", "--no-default-features"]),
        ("server(--no-default-features)", ["-p", "server", "--no-default-features"]),
    ]
    problems = []
    for label, args in checks:
        out = subprocess.run(
            [
                "cargo",
                "tree",
                "--target",
                "wasm32-unknown-unknown",
                "-e",
                "normal",
                "--prefix",
                "none",
                *args,
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        found = set()
        for line in out.stdout.splitlines():
            parts = line.strip().split()
            if parts and parts[0] in forbidden:
                found.add(parts[0])
        for bad in sorted(found):
            problems.append(
                f"wasm32 feature-leak violation in `{label}`: native crate `{bad}` leaked into wasm32 graph"
            )
    return problems


def tracked(*pathspecs):
    out = subprocess.run(
        ["git", "ls-files", "-z", "--", *pathspecs],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return [p for p in out.stdout.split("\0") if p]


def text_lines(rel):
    """`rel`'s lines, or none for a binary or unreadable file."""
    try:
        data = (ROOT / rel).read_bytes()
    except OSError:
        return []
    if b"\0" in data[:8192]:
        return []
    return data.decode("utf-8", errors="replace").splitlines()


def poem_code(line):
    """A `.poem` line without its `#` comment (a `#` inside a string kept)."""
    quote = None
    for i, ch in enumerate(line):
        if quote:
            if ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
        elif ch == "#":
            return line[:i]
    return line


V2_VENDORS = re.compile(r"openai|anthropic|gemini", re.IGNORECASE)
V2_DRIVER = re.compile(r"\b(?:driver_args|driver|ROUTES)\b")
V2_CHECKPOINTS = re.compile(r"\bcheckpoints\b")
V2_FAMILY = re.compile(r"^def\s+model\s*\(", re.MULTILINE)


# The working files a PR does not carry (the scrub before it goes): recorded
# goldens and fixtures, the equivalence suites, and the tests that read them.
SCRUBBED = [
    "*/harness/*",
    "crates/poem-compiler/tests/fixtures/*",
    "crates/poem-compiler/tests/poem_compiler/equivalence/*",
    "crates/poem-compiler/tests/poem_compiler/pins/*",
    "crates/poem-compiler/tests/poem_compiler/every_encoder_family_serves_its_older_deployments/*",
    "crates/poem-compiler/tests/poem_compiler/*older_deployment*.rs",
    "crates/poem-compiler/tests/poem_compiler/*as_pinned.rs",
    "crates/backend-cpu/tests/backend_cpu/*.f32",
    "crates/backend-cpu/tests/backend_cpu/*.py",
    "crates/runtime/tests/fixtures/stills*",
    "crates/poem/tests/fixtures/smart_resize/*",
]
SCRUBBED_READER = re.compile(r"\bequivalence::|fixtures/(stills|smart_resize)|stills_paddleocr")


def scrubbed(rel, files):
    """Whether `rel` is a working file, or a test reading one (`files`, by name)."""
    if any(fnmatch.fnmatch(rel, g) for g in SCRUBBED):
        return True
    if not rel.endswith(".rs") or "/tests/" not in rel:
        return False
    text = "\n".join(text_lines(rel))
    return bool(SCRUBBED_READER.search(text)) or any(name in text for name in files)


def check_vendor_names():
    """Each file under `crates/` naming a vendor API, with its line count."""
    problems = []
    rels = tracked("crates")
    files = {
        Path(r).name
        for r in rels
        if any(fnmatch.fnmatch(r, g) for g in SCRUBBED) and not r.endswith((".rs", ".md"))
    }
    for rel in rels:
        if scrubbed(rel, files):
            continue
        hits = [n for n, line in enumerate(text_lines(rel), 1) if V2_VENDORS.search(line)]
        if hits:
            problems.append(
                f"vendor names in `{rel}`: {len(hits)} line(s), first at line {hits[0]}"
            )
    return problems


def check_v2_poem_drivers():
    """Each `.poem` line naming a driver, its arguments or a route table (comments too)."""
    problems = []
    for rel in tracked("*.poem"):
        for n, line in enumerate(text_lines(rel), 1):
            m = V2_DRIVER.search(line)
            if m:
                problems.append(f"`{m.group(0)}` in `{rel}:{n}`")
    return problems


def check_v2_poem_checkpoints():
    """Each `models/` `.poem` carrying checkpoint mapping code, with its line count."""
    problems = []
    for rel in tracked("models/*.poem"):
        hits = [
            n
            for n, line in enumerate(text_lines(rel), 1)
            if V2_CHECKPOINTS.search(poem_code(line))
        ]
        if hits:
            problems.append(
                f"checkpoint mapping in `{rel}`: {len(hits)} line(s), first at line {hits[0]}"
            )
    return problems


def check_v2_models_layout():
    """Each `.poem` under `models/` that is neither a family nor under `models/lib/`."""
    problems = []
    for rel in tracked("models/*.poem"):
        parts = Path(rel).parts
        if parts[1] == "lib":
            continue
        if len(parts) > 2:
            problems.append(f"`{rel}` sits outside `models/<family>.poem` and `models/lib/`")
        elif not V2_FAMILY.search("\n".join(text_lines(rel))):
            problems.append(f"`{rel}` is no family (defines no `def model(`)")
    return problems


V2_CHECKS = [
    ("poem-drivers", "driver/driver_args/ROUTES lines in .poem", check_v2_poem_drivers),
    ("poem-checkpoints", "models/ .poem with checkpoint mapping", check_v2_poem_checkpoints),
    ("models-layout", "models/ .poem neither a family nor in models/lib", check_v2_models_layout),
]


def run_v2():
    """Every v2 invariant's violations, printed, and how many each has."""
    tally = []
    for key, what, check in V2_CHECKS:
        found = check()
        for p in found:
            print(f"dag-audit v2 [{key}]: {p}", file=sys.stderr)
        tally.append((key, what, len(found)))
    for key, what, n in tally:
        print(f"dag-audit v2 [{key}]: {n} {what}")
    return sum(n for _, _, n in tally)


def main() -> int:
    args = set(sys.argv[1:])
    unknown = args - {"--v2-strict", "--v2-only"}
    if unknown:
        print(f"dag-audit: unknown argument(s) {sorted(unknown)}", file=sys.stderr)
        return 2
    strict = "--v2-strict" in args
    vendors = check_vendor_names()
    for p in vendors:
        print(f"dag-audit: {p}", file=sys.stderr)
    print(f"dag-audit: {len(vendors)} vendor-name files in crates/")
    v2 = run_v2()
    if v2 and not strict:
        print("dag-audit v2: report-only (`--v2-strict` fails on these)")
    if "--v2-only" in args:
        return 1 if vendors or (strict and v2) else 0
    graph, pkgs = load_workspace_graph()
    problems = list(vendors)
    problems.extend(check_cycles(graph))
    problems.extend(check_tiers_and_seams(graph, pkgs))
    problems.extend(check_workspace_layout(pkgs))
    problems.extend(check_wire_purity())
    problems.extend(check_wasm32_feature_leaks())

    for p in problems:
        print(f"dag-audit: {p}", file=sys.stderr)
    if not problems:
        print(
            f"dag-audit: {len(graph)} workspace crates strictly acyclic, "
            "0 reverse tier edges, clean-seam isolation, wire purity & wasm32 feature-leak gates verified"
        )
    return 1 if problems or (strict and v2) else 0


if __name__ == "__main__":
    sys.exit(main())
