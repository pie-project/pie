"""Compare actual Cargo dependencies with the reviewed architecture."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def require(ok, message):
    if not ok:
        sys.exit(message)


def inspect(*features):
    data = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--locked", "--offline", "--format-version=1", *features],
        cwd=ROOT,
    ))
    packages = {p["id"]: p for p in data["packages"]}
    names = {i: packages[i]["name"] for i in data["workspace_members"]}
    require(len(set(names.values())) == len(names) == 53, "Expected 53 distinct members")
    # metadata can include weak optional edges to another workspace member
    # even when its feature is off. Use Cargo's build tree for active imports.
    tree = subprocess.check_output(
        ["cargo", "tree", "--workspace", "--locked", "--offline", "--prefix", "depth",
         "--no-dedupe", "--depth", "1", *features], cwd=ROOT, text=True,
    )
    edges = {}
    for line in tree.splitlines():
        if not line:
            continue
        name = line[1:].split()[0]
        if line.startswith("0"):
            edges[name] = current = set()
        elif name != "spec-macros":
            current.add(name)
    for node in data["resolve"]["nodes"]:
        if node["id"] not in names:
            continue
        owner = names[node["id"]]
        package = packages[node["id"]]
        path = ROOT / "crates" / owner
        require(Path(package["manifest_path"]) == path / "Cargo.toml", f"Misplaced {owner}")
        require((path / "src/lib.rs").is_file(), f"Missing library for {owner}")
        require("draft" in node["features"], f"Missing draft feature in {owner}")
        if owner == "model":
            require(("poem" in node["features"]) == ("--all-features" in features),
                    "Direct model construction must build without the optional Poem frontend")
        for dep in package["dependencies"]:
            if dep["name"] == "spec-macros":
                dest = ROOT / "tools/spec-macros"
            else:
                require(dep["name"] in names.values(), f"Unreviewed dependency of {owner}: {dep['name']}")
                dest = ROOT / "crates" / dep["name"]
            require(dep["kind"] is None and dep.get("path") == str(dest),
                    f"Unexpected source or dependency kind for {owner} → {dep['name']}")
        enabled = edges[owner]
        expected = {d["name"] for d in package["dependencies"]
                    if d["name"] != "spec-macros" and (not d["optional"] or "--all-features" in features)}
        require(enabled == expected, f"{owner} feature mismatch: {enabled ^ expected}")
    require(set(edges) == set(names.values()), "Incomplete Cargo resolution")
    return edges


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, help="Trusted local checkout of pie-project/design")
    args = parser.parse_args()
    direct = inspect("--features", "draft")
    union = inspect("--all-features")
    for name, required in {
        "media": set(), "profile": {"target"},
        "model": {"dtype", "tensor", "tensor-ir", "weights"},
        "ztensor-compat": {"ztensor"}, "tokenizer": set(), "grammar": {"tokenizer"},
        "dtype": set(), "tensor": {"dtype"}, "ztensor": {"dtype"},
        "tensor-ir": {"dtype", "tensor"},
        "device": {"command", "program", "target", "tensor", "topology"},
        "validator": {"batch", "state", "tensor", "tensor-ir", "topology"},
        "program": {"command", "target", "tensor", "topology"},
        "kernel-codegen": {"kernel-ir", "target", "program", "profile"}, "command": {"tensor"},
    }.items():
        require(direct[name] == union[name] == required, f"Type boundary changed for {name}")
    require(direct["weights"] == {"command", "dtype", "tensor"} and
            union["weights"] == direct["weights"] | {"ztensor"},
            "Only the optional canonical reader may add ztensor to weights")
    # Guard optional and indirect imports even without the design checkout.
    def reachable(owner):
        reached = set()
        pending = list(union[owner])
        while pending:
            dep = pending.pop()
            if dep not in reached:
                reached.add(dep)
                pending.extend(union[dep])
        return reached

    for name, allowed in (("tokenizer", {"inferlet-host", "grammar"}), ("grammar", {"inferlet-host"})):
        require({owner for owner in union if name in union[owner]} == allowed,
                f"Unexpected text service dependency on {name}")
    require(not direct["inferlet-host"] & {"tokenizer", "grammar"},
            "Tensor-only hosts must build without text services")
    for owner in ("runtime", "compiler", "shard", "model", "state", "client", "inferlet", "weights"):
        require(not reachable(owner) & {"tokenizer", "grammar"}, f"{owner} imports text services")

    require({name for name in union if "media" in union[name]} == {"inferlet-host"}
            and "media" not in direct["inferlet-host"],
            "Only the optional host service can import media")

    consumers = {"compiler", "compiler-xla", "compiler-cerebras", "kernel-codegen"}
    for graph in (direct, union):
        require({n for n in graph if "profile" in graph[n]} == consumers,
                "Only physical optimizers may import performance data")
    require("profile" not in reachable("runtime"), "Scheduling must work without a profile")
    logical = direct["validator"]
    require(reachable("validator") <= logical | {"dtype"},
            "Independent validation must stay logical")
    kernels = {"kernel-ir", "kernel-lib", "kernel-codegen"}
    lowering = kernels | {"compiler-xla", "compiler-cerebras"}
    require(direct["compiler"] == logical | {"target", "program", "command", "profile"} and
            union["compiler"] - direct["compiler"] == lowering, "Lowering belongs to compiler")
    require(reachable("compiler") <= union["compiler"] | {"dtype"},
            "Compilation must stay independent of execution and validation")
    require("program" in direct["shard"] and not union["shard"] & (lowering | {"target", "profile"}),
            "Shard binds a program without choosing its implementation")
    for owner in ("device", "cuda", "metal", "xla", "cerebras", "cpu", "vulkan", "wgpu", "rocm"):
        require(not reachable(owner) & (lowering | {"batch", "compiler", "validator", "shard",
                                                   "runtime", "tensor-ir", "profile"}),
                f"{owner} must execute a program without planning or caller policy")
    require(reachable("model") == {"dtype", "tensor", "tensor-ir", "weights", "command", "ztensor"},
            "Model binding must stay independent of execution, imports and tokenizer services")
    require({n for n in union if "model" in union[n]} == {"server"},
            "Only the service imports a bound model within crates/")
    reached = reachable("weights")
    require(reached == {"command", "tensor", "dtype", "ztensor"},
            f"Standalone weights must remain device-independent: {sorted(reached)}")
    require({n for n in union if "compiler" in n} == {"compiler", "compiler-xla", "compiler-cerebras"},
            "Unexpected compiler extension")
    if args.design:
        checker = args.design / "tools/check_dependencies.py"
        approved = json.loads(subprocess.check_output([sys.executable, checker, "--json"]))
        require(set(union) == set(approved), f"Inventory mismatch: {set(union) ^ set(approved)}")
        for owner, row in approved.items():
            for key, actual in (("direct", direct[owner]), ("conditional", union[owner] - direct[owner])):
                diff = actual ^ set(row[key])
                require(not diff, f"{owner} {key} differs from design: {sorted(diff)}")
        print("Exact match with the design table, including its transitive isolation checks.")
    ordinary = sum(map(len, direct.values()))
    conditional = sum(map(len, union.values())) - ordinary
    require((ordinary, conditional) == (123, 18), "Dependency counts changed. Review against design.")
    print(f"{len(union)} crates, {ordinary} ordinary and {conditional} conditional imports.")


if __name__ == "__main__":
    main()
