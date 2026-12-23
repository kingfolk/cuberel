#!/usr/bin/env python3
"""Collect the licenses of everything that is linked into the Python wheel.

    cargo fetch --locked && scripts/third_party_licenses.py

A wheel holds compiled code of a few hundred crates, whose licenses ask for
their text, and Apache 2.0 for NOTICE files, to go with it. This writes them
to python/THIRD-PARTY-LICENSES.txt, which maturin puts into the wheel, and fails
if a license is not one of those below.
"""
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "python/THIRD-PARTY-LICENSES.txt"
# The targets of .github/workflows/wheels.yml.
TARGETS = [
    "aarch64-apple-darwin",
    "x86_64-unknown-linux-gnu",
    "aarch64-unknown-linux-gnu",
]
# May be linked unchanged if the reader learns where the sources are.
SOURCES = {"MPL-2.0"}
# Each may be combined with the others in a binary under any terms, given its
# text. An expression needs one of its alternatives here.
ALLOWED = {
    "0BSD", "Apache-2.0", "Apache-2.0 WITH LLVM-exception", "BSD-2-Clause",
    "BSD-3-Clause", "BSL-1.0", "bzip2-1.0.6", "CC0-1.0", "CDLA-Permissive-2.0",
    "ISC", "MIT", "MIT-0", "Unicode-3.0", "Unlicense", "Zlib",
} | SOURCES  # fmt: skip
TEXTS = re.compile(r"^(licen[sc]e|copying|notice|copyright|unlicense)", re.I)


def allowed(expression):
    """Whether an SPDX expression can be met with ALLOWED."""
    expression = expression.replace("/", " OR ")
    tokens = re.findall(r"\(|\)|[^\s()]+", expression)
    words, i = [], 0
    while i < len(tokens):
        if tokens[i] == "WITH":
            words[-1] += " WITH " + tokens[i + 1]
            i += 1
        else:
            words.append(tokens[i])
        i += 1
    python = {"AND": "and", "OR": "or", "(": "(", ")": ")"}
    # Only names of licenses are left to become True or False.
    return eval(" ".join(python.get(w) or str(w in ALLOWED) for w in words))  # noqa: S307


def packages():
    """Everything the wheel of any target links, without build-only crates."""
    found = {}
    for target in TARGETS:
        command = ["cargo", "metadata", "--locked", "--offline", "--format-version", "1",
                   "--filter-platform", target, "--manifest-path", "python/Cargo.toml"]
        data = json.loads(subprocess.run(command, cwd=ROOT, check=True, stdout=subprocess.PIPE).stdout)
        by_id = {p["id"]: p for p in data["packages"]}
        nodes = {n["id"]: n for n in data["resolve"]["nodes"]}
        pending = [i for i, p in by_id.items() if p["name"] == "cuberel-python"]
        seen = set(pending)
        while pending:
            for dep in nodes[pending.pop()]["deps"]:
                normal = any(kind["kind"] is None for kind in dep["dep_kinds"])
                if normal and dep["pkg"] not in seen:
                    seen.add(dep["pkg"])
                    pending.append(dep["pkg"])
        found.update((i, by_id[i]) for i in seen if by_id[i]["source"])
    return sorted(found.values(), key=lambda p: (p["name"], p["version"]))


def texts(package):
    """The license files of a crate, or of the repository it is a part of."""
    folder = pathlib.Path(package["manifest_path"]).parent
    named = package.get("license_file")
    files = [folder / named] if named else []
    for place in [folder, *folder.parents[:3]]:
        files += sorted(p for p in place.iterdir() if p.is_file() and TEXTS.match(p.name))
        if files or place.name.startswith("index.crates.io"):
            break
    out = {}
    for file in files:
        text = file.read_text(errors="replace").replace("\r\n", "\n").strip()
        out[re.sub(r"[ \t]+\n", "\n", text)] = None
    return list(out)


def main():
    listed, shared, refused = [], {}, []
    for package in packages():
        name = f"{package['name']} {package['version']}"
        license = package["license"] or ""
        if not license or not allowed(license):
            refused.append(f"{name}: {license or 'no license'}")
        found = texts(package)
        for text in found:
            shared.setdefault(text, []).append(name)
        note = "" if found else ", no text in its sources"
        if license in SOURCES:
            url = f"https://crates.io/crates/{package['name']}/{package['version']}"
            note += f", unchanged, sources at {url}"
        listed.append(f"{name} ({license}{note}) {package['repository'] or ''}".rstrip())
    if refused:
        sys.exit("licenses to look at:\n" + "\n".join(refused))
    parts = [
        "The cuberel wheel contains compiled code of these packages:\n\n" + "\n".join(listed)
    ]
    for text, names in shared.items():
        parts.append("Of " + ", ".join(names) + ":\n\n" + text)
    result = ("\n\n" + "=" * 78 + "\n\n").join(parts) + "\n"
    OUT.write_text(result)
    print(f"{len(listed)} packages, {len(shared)} texts, {len(result) >> 10} KiB")


if __name__ == "__main__":
    main()
