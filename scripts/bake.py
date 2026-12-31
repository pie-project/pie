#!/usr/bin/env python3
"""bake.py DRIVER META: asks the driver file DRIVER its `passes` of a model of
the meta META, as a load does, and lays the memory it leaves into the file, so
that every instance starts from there.

Runs wasmtime's `wizer`, fetched once at this version into `target/tools` (a
build after that asks no network), or the wasmtime `$PIE_WASMTIME` names."""
import hashlib
import io
import json
import os
import pathlib
import platform
import subprocess
import sys
import tarfile
import urllib.request
import zipfile

VERSION = "49.0.2"  # as `crates/runtime` links it
RELEASE = "https://github.com/bytecodealliance/wasmtime/releases/download/v{0}/wasmtime-v{0}-{1}"
HASHES = {
    "x86_64-linux.tar.xz": "a4d6e9e3a5a60f527cf7793d674c48930c80c2e8977995b8a275cad3254b9322",
    "aarch64-linux.tar.xz": "ca14988c6da3d92512bd9c3bad6cbd06b1f5743b6911a9e709f1a6fa30637d7f",
    "aarch64-macos.tar.xz": "ea5a79261caa39819b863fd850879428cf90548353e1e5cf9bcbcc4e7addf2c1",
    "x86_64-macos.tar.xz": "b24513efff6a5dbeb196e2a01097ba632a8b0ea1563ba297ada26ceb3aa067d9",
    "aarch64-windows.zip": "e3a5cf6a18b9af5e922f5e3434711278311b58da010765d9bb5b7885a1bf2095",
    "x86_64-windows.zip": "c95a3925acde6398808baabe5ad13d0b1df02b004bc256c00cf8e2a36daccea8",
}


def wasmtime():
    named = os.environ.get("PIE_WASMTIME")
    if named:
        return named
    system = {"Darwin": "macos", "Windows": "windows"}.get(platform.system(), "linux")
    arch = {"arm64": "aarch64", "ARM64": "aarch64", "AMD64": "x86_64"}.get(platform.machine(), platform.machine())
    asset = f"{arch}-{system}.{'zip' if system == 'windows' else 'tar.xz'}"
    if asset not in HASHES:
        sys.exit(f"no wasmtime {VERSION} is known for {arch}-{system}: name one in PIE_WASMTIME")
    file = "wasmtime.exe" if system == "windows" else "wasmtime"
    held = pathlib.Path(__file__).resolve().parents[1] / "target/tools" / f"wasmtime-{VERSION}" / file
    if held.is_file():
        return held
    url = RELEASE.format(VERSION, asset)
    print(f"== wasmtime {VERSION}, once: {url}", file=sys.stderr)
    with urllib.request.urlopen(url) as answer:
        packed = answer.read()
    if hashlib.sha256(packed).hexdigest() != HASHES[asset]:
        sys.exit(f"{url} is not the file it was")
    inside = f"wasmtime-v{VERSION}-{arch}-{system}/{file}"
    if system == "windows":
        binary = zipfile.ZipFile(io.BytesIO(packed)).read(inside)
    else:
        binary = tarfile.open(fileobj=io.BytesIO(packed), mode="r:xz").extractfile(inside).read()
    held.parent.mkdir(parents=True, exist_ok=True)
    part = held.with_name(f"{file}.{os.getpid()}")
    part.write_bytes(binary)
    part.chmod(0o755)
    part.replace(held)
    return held


def bake(driver, meta):
    # Of the interfaces wasmtime gives a component, those of the terminal clash
    # with its stand-ins for the ones it does not know (pie's own): under a name
    # it does not know either, all are stand-ins, which trap where called.
    known, unknown = b"wasi:cli/terminal-", b"none:cli/terminal-"
    asked, baked = (driver.with_name(driver.name + end) for end in (".asked", ".baked"))
    try:
        asked.write_bytes(driver.read_bytes().replace(known, unknown))
        call = f'passes("{{}}", {json.dumps(meta)}, [])'
        said = subprocess.run(
            [wasmtime(), "wizer", "-S", "cli,p3", "-W", "component-model-async"]
            + ["-W", "unknown-imports-trap=y", "--keep-init-func=true"]
            + ["--init-func", call, "-o", baked, asked],
            stdout=subprocess.PIPE,
            text=True,
        )
        # (it ends well though the driver refuses)
        if said.returncode or not said.stdout.startswith("ok("):
            sys.exit(f"{driver} was not made ready: {said.stdout}")
        asked.write_bytes(baked.read_bytes().replace(unknown, known))
        asked.replace(driver)
    finally:
        asked.unlink(missing_ok=True)
        baked.unlink(missing_ok=True)


bake(pathlib.Path(sys.argv[1]), sys.argv[2])
