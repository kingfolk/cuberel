#!/usr/bin/env python3
"""Verify diagnostic source/lock identity and bind it to the two built binaries."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tomllib

from prepare import BASE, PIN, source_digest


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(prepared, stock_repo, stock_binary, probe_binary, baseline=BASE):
    identity = json.loads((prepared / "identity.json").read_text())
    require(identity["runtime_revision"] == PIN and identity["harness_revision"] == baseline, "unexpected source revisions")
    require(source_digest(prepared / "cubecl") == identity["runtime_source_sha256"], "diagnostic runtime source changed")
    require(source_digest(prepared / "cuberel") == identity["harness_source_sha256"], "diagnostic harness source changed")
    # The stock sources that execute the query must still be the fixed baseline.
    subprocess.run(["git", "-C", str(stock_repo), "diff", "--exit-code", baseline, "--",
                    "src", "examples", "Cargo.toml", "Cargo.lock"], check=True, stdout=subprocess.PIPE)
    a = tomllib.loads((stock_repo / "Cargo.lock").read_text())
    b = tomllib.loads((prepared / "cuberel/Cargo.lock").read_text())
    def packages(doc):
        return {(p["name"], p["version"], p.get("source"), p.get("checksum")) for p in doc["package"]}
    original, diagnostic = packages(a), packages(b)
    changed_original, changed_diagnostic = original - diagnostic, diagnostic - original
    require(len(changed_original) == len(changed_diagnostic) == 21, "unexpected package graph difference")
    require({(n,v,c) for n,v,s,c in changed_original} == {(n,v,c) for n,v,s,c in changed_diagnostic}, "package versions changed")
    require(all(s == f"git+https://github.com/kingfolk/cubecl.git?rev={PIN}#{PIN}" for n,v,s,c in changed_original), "unexpected original sources")
    require(all(s is None and c is None for n,v,s,c in changed_diagnostic), "unexpected replacement sources")
    identity["lock_verification"] = {
        "same_package_names_versions": True,
        "registry_versions_and_checksums_unchanged": True,
        "cubecl_git_packages_replaced_with_paths": 21,
        "stock_lock_sha256": sha256(stock_repo / "Cargo.lock"),
        "probe_lock_sha256": sha256(prepared / "cuberel/Cargo.lock"),
    }
    identity["binaries"] = {k: {"path": str(p.resolve()), "sha256": sha256(p)}
                            for k,p in (("stock",stock_binary),("probe",probe_binary))}
    identity["environment"] = {}
    for command in (["rustc","--version","--verbose"], ["cargo","--version"], ["sw_vers"],
                    ["sysctl","-n","hw.model","hw.memsize","hw.ncpu","machdep.cpu.brand_string"]):
        identity["environment"][" ".join(command)] = subprocess.check_output(command,text=True).strip()
    target = prepared / "verified-build.json"
    target.write_text(json.dumps(identity,indent=2)+"\n")
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--stock-repo", required=True, type=Path)
    parser.add_argument("--stock-binary", required=True, type=Path)
    parser.add_argument("--probe-binary", required=True, type=Path)
    args = parser.parse_args()
    verify(args.prepared.resolve(),args.stock_repo.resolve(),args.stock_binary.resolve(),args.probe_binary.resolve())
