# RFD3Kit

On-device **de-novo protein binder design** as a self-contained Swift package (mlx-swift / Metal).
Given a target the host already has in memory, RFD3Kit featurizes it, runs the RFdiffusion3
all-atom EDM diffusion rollout, and returns a designed binder backbone + sequence as a PDB. No
Python, no PyTorch. Extracted from the validated RFD3 inference port — numerically faithful to the
RFdiffusion3 PyTorch reference (featurizer verified feat-by-feat vs AtomWorks; network verified by
golden-vector parity; fixed target held at drift 0.000 Å).

## Install into an Xcode app (e.g. RayMol)

RFD3Kit is a normal SPM package — add it the way RayMol already adds its local packages
(*File ▸ Add Package Dependencies… ▸ Add Local…* → this directory), or in `project.yml` / `Package.swift`:

```swift
.package(path: "../rfd3-ios/RFD3Kit")     // sibling-repo checkout
// target dependency: .product(name: "RFD3Kit", package: "RFD3Kit")
```

It pulls **mlx-swift** transitively (source-built, Metal kernels; SPM-cached after the first
resolve). Every `xcodebuild` for a host that includes it needs
`-skipPackagePluginValidation -skipMacroValidation` (mlx-swift's `CudaBuild` plugin).

## The model is a separate, installable `.rfd3pack`

Code and weights are decoupled. The model ships as `RFD3.rfd3pack` (built by
[`../port/build_rfd3pack.py`](../port/build_rfd3pack.py)): a versioned, sha256-checked bundle of the
RFD3 weights (~672 MB fp32) + a manifest. Ship it inside the app bundle as a default, and/or let
users drop a newer `.rfd3pack` into `~/Library/Application Support/RayMol/models/` — new models then
load without an app rebuild.

```bash
python port/build_rfd3pack.py checkpoints/rfd3_core.safetensors dist/RFD3.rfd3pack
```

The featurizer constant tables (atom14 dense templates, restype vocabulary, char/element encodings)
are compiled into RFD3Kit itself — they are part of the featurization logic, not weights.

## Usage

```swift
import RFD3Kit

let model = try RFD3Model(packDirectory: packURL)     // validates manifest + sha256, loads weights

// (a) auto-target from a PDB string the host can serialize from a selection:
var opts = RFD3Model.Options()
opts.binderLength = 60
opts.numTimesteps = 200                                // fewer = faster preview
opts.onProgress = { step, total in /* update a progress bar */ }
let out = try model.designBinder(targetPDB: pdbText, options: opts)

// (b) or pass the target's residues directly from RayMol's in-memory atoms:
let residues = selection.map { r in
    RFD3Model.Residue(resName: r.resName, chain: r.chainIndex, resSeq: r.resSeq,
                      atoms: r.atoms.map { .init(name: $0.name, xyz: $0.xyz) })
}
var o = RFD3Model.Options(); o.hotspots = [37, 40, 42]  // interface residues (indices into residues)
let out2 = try model.designBinder(target: residues, options: o)

out.pdb                 // chain A = target (fixed), chain B = designed binder — load back as an object
out.binderSequence      // designed 1-letter binder sequence
out.stats.interfaceMinA // interface / geometry metrics (see Stats)
out.stats.targetDriftMaxA // ~0.000 — the target is held fixed throughout
out.seconds
```

No MLX types cross the public surface (target in as `Residue`/PDB text, results out as `String`).
`designBinder(_:)` is synchronous and compute-heavy — **call it off the main thread**. A full-length
albumin-scale target (~640 tokens) is a few minutes at 200 steps on an A17/M-class GPU; small
epitope targets are seconds.

## What `Stats` reports

CA-based geometry + interface metrics — a screening aid, **not** a designability guarantee:
`binderCACAmeanA` / `backboneValidPct` (bond-length sanity), `radiusOfGyrationA`, `interfaceMinA`,
`contactsUnder8A`, `binderToHotspotMinA`, and `targetDriftMaxA` (should be ~0). Confirming a design
folds and binds still needs an inverse-folding + refold self-consistency pass (e.g. MPNNKit + Boltz).

## Performance & precision

The Swift engine already runs the attention-neighbour index build on the GPU (MLX), uses
`argPartition` top-k, and caps the MLX buffer cache — the same optimizations measured to give ~3.2×
on the Python reference (allocation-bound, not compute-bound). Weights ship fp32; **bf16 / int8**
packs (measured −14% / −7% per step, 3.5× smaller weights, quality preserved) are a documented future
variant that additionally needs the matching precision path wired into the Swift `linear()` — the
pack format already carries a `precision` field for it.

## Provenance

Ported from RosettaCommons `foundry/models/rfd3` (RFdiffusion3, 168 M params, AF3-style all-atom
diffusion). Validation, benchmarks, and the optimization campaign are logged in this repo's lab
notebook (`notes/`, entries M0–M5).
