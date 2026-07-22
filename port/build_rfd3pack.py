#!/usr/bin/env python3
"""Build an RFD3Kit model pack (.rfd3pack) from RFdiffusion3 weights.

A .rfd3pack decouples code (RFD3Kit) from weights: a directory holding the RFD3 weights plus a
manifest that pins a format version + a sha256 per file. RFD3Kit validates the manifest + hashes
on load. Ship one inside the app bundle and/or drop a newer pack into Application Support.

Usage:
    python build_rfd3pack.py <rfd3_core.safetensors> <out_dir/RFD3.rfd3pack> [--version rfd3_latest]

The featurizer constant tables (atom14 dense templates, restype vocab, char/element encodings) are
compiled into RFD3Kit itself, not the pack — they are part of the featurization logic, not weights.
Only fp32 weights are emitted here; a bf16/int8 pack would additionally need the matching precision
path in the Swift engine (documented in RFD3Kit/README.md as a future variant)."""
import argparse, hashlib, json, os, shutil, sys


def sha256_hex(path, chunk=8 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", help="path to rfd3_core.safetensors")
    ap.add_argument("out", help="output pack directory, e.g. dist/RFD3.rfd3pack")
    ap.add_argument("--version", default="rfd3_latest", help="model/pack version tag")
    ap.add_argument("--name", default="RFdiffusion3")
    a = ap.parse_args()

    if not os.path.isfile(a.weights):
        sys.exit(f"weights not found: {a.weights}")
    os.makedirs(a.out, exist_ok=True)
    dst = os.path.join(a.out, "rfd3_core.safetensors")
    print(f"copying weights -> {dst} ({os.path.getsize(a.weights)/1e6:.0f} MB) …")
    shutil.copyfile(a.weights, dst)

    print("hashing …")
    files = {"rfd3_core.safetensors": sha256_hex(dst)}
    manifest = {"name": a.name, "version": a.version, "format": "1", "precision": "fp32", "files": files}
    with open(os.path.join(a.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"wrote {a.out}/manifest.json")
    print(json.dumps(manifest, indent=2))
    print(f"\nRFD3Kit: RFD3Model(packDirectory: URL(fileURLWithPath: \"{a.out}\"))")


if __name__ == "__main__":
    main()
