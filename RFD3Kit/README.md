# RFD3Kit

On-device **de-novo protein binder design** as a self-contained Swift package (mlx-swift / Metal).
Given a target the host already has in memory, RFD3Kit featurizes it, runs the RFdiffusion3
all-atom EDM diffusion rollout, and returns a designed binder backbone + sequence as a PDB. No
Python, no PyTorch. Extracted from the validated RFD3 inference port — numerically faithful to the
RFdiffusion3 PyTorch reference (featurizer verified feat-by-feat vs AtomWorks; network verified by
golden-vector parity; fixed target held at drift 0.000 Å).

## Install into an Xcode app (e.g. RayMol)

RFD3Kit is a normal SPM package. **The manifest lives at the REPOSITORY ROOT, not in this
directory** — SPM has no subdirectory support for git dependencies, so a manifest under `RFD3Kit/`
could only ever be consumed as a local `.package(path:)`, which cannot be checked in. Depend on the
repo URL:

```swift
.package(url: "https://github.com/javierbq/rfd3-mlx.git", from: "0.1.3")
// target dependency: .product(name: "RFD3Kit", package: "rfd3-mlx")
```

⚠️ The `package:` identity is **`rfd3-mlx`** — SPM derives it from the last path component of the
URL, *not* from this manifest's `name: "RFD3Kit"`. (For a local `.package(path:)` it is the
directory name instead, e.g. `rfd3-ios`.) Writing `package: "RFD3Kit"` fails with
`unknown package 'RFD3Kit' in dependencies of target …`.

XcodeGen (`project.yml`), following the MPNNKit precedent:

```yaml
packages:
  rfd3-mlx:
    url: https://github.com/javierbq/rfd3-mlx.git
    from: 0.1.3
# then, on the target — macOS-only, mirroring MPNNKit:
#   - package: rfd3-mlx
#     product: RFD3Kit
#     platformFilter: [macOS]
```

Build and test from the repo root (`swift build`, `swift test`), not from this directory.

It pulls **mlx-swift** transitively (source-built, Metal kernels; SPM-cached after the first
resolve), pinned `exact: 0.31.6` — **the same pin MPNNKit and the Boltz MLX port carry**. `exact:`
has no consumer-side override, so all three must be bumped and re-tagged together or the host app
will not resolve at all. Every `xcodebuild` for a host that includes it needs
`-skipPackagePluginValidation -skipMacroValidation` (mlx-swift's `CudaBuild` plugin).

## The model is a separate, installable `.rfd3pack`

Code and weights are decoupled. The model ships as `RFD3.rfd3pack` (built by
[`../port/build_rfd3pack.py`](../port/build_rfd3pack.py)): a versioned, sha256-checked bundle of the
RFD3 weights (~672 MB fp32) + a manifest. Ship it inside the app bundle as a default, and/or let
users drop a newer `.rfd3pack` into `~/Library/Application Support/RayMol/models/` — new models then
load without an app rebuild.

```bash
# weights/rfd3_core.safetensors is produced by ../export_weights.py
python port/build_rfd3pack.py weights/rfd3_core.safetensors dist/RFD3.rfd3pack --expect-set shadow
```

Pack **format 2** carries required weight provenance, derived from the safetensors header rather
than a flag: which of the checkpoint's two nets the weights came from (`shadow` = the EMA copy that
upstream inference actually executes) plus the source checkpoint's sha256. Format-1 packs, whose
weight set is unknowable, are refused on load — deliberately, because 800 of 807 tensors differ
between the two sets. `--expect-set` aborts the build on a mismatch and is the CI gate.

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
opts.onProgress = { step, total in /* update a progress bar; total is numTimesteps - 1 */ }
opts.shouldCancel = { userPressedCancel }        // polled per step; throws .cancelled
opts.onStepDenoised = { step, coords in /* live view; call coords() only when keeping */ }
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

No MLX types cross the public surface *of the design path* (target in as `Residue`/PDB text,
results out as `String`). One exception, deliberately: `preflight` returns a `FeatSet`, whose
`feats` is `[String: MLXArray]`. A host that only wants the guard can discard it.

## Cancelling a design, and progress

`designBinder(_:)` is synchronous and compute-heavy — **call it off the main thread**.

Because it is synchronous there is no `Task` for a host to cancel, so `Options.shouldCancel` is
the only way to stop a design in progress. It is polled before setup, again after setup, and once
per diffusion step, and returning `true` throws `RFD3ModelError.cancelled` — a case of its own, so
a host can tell "the user stopped this" from "this failed" by matching rather than by reading a
message. Granularity is one diffusion step; setup is not interruptible internally, which is why it
is bracketed by two polls rather than one.

⚠️ `onProgress`'s `total` is **`numTimesteps - 1`**. The EDM schedule has `numTimesteps` sigma
levels and therefore one fewer transition between them. Drive a bar from the reported `total`, never
from `numTimesteps`, or it stops one step short of the end forever.

Both `RFD3ModelError` and `RFD3PackError` conform to `LocalizedError`, so `localizedDescription`
carries the real message — including the numbers in the size refusal, which are its whole value. A full-length
albumin-scale target (~640 tokens) is a few minutes at 200 steps on an A17/M-class GPU; small
epitope targets are seconds.

## Watching a design happen

`Options.onStepDenoised` streams the rollout to screen: once per step, 1-based, with the flat
`[L, 3]` coordinates behind a **lazy** closure. A host rendering a live view keeps roughly one step
in four, and calling the accessor is what costs — a skipped frame materialises nothing. Coordinates
are in the featurizer's translated frame, so add `FeatSet.origin` (from `preflight`) to place them
beside the target you supplied.

What it carries is **px0**, the denoiser's prediction of the *clean* structure at that step — not
the raw diffusion iterate. That distinction is the difference between a live view that draws and
one that does not. The iterate starts at the top of the noise schedule, `sigmaData`(16) ×
`sMax`(160) = 2560 Å: measured on a real design of a 24-residue binder (a ~35 Å backbone), its
state 1 spanned 153,687 Å, state 20 spanned 443 Å, state 30 still 65 Å, and only by state 50 was it
18.7 Å — off screen for half the rollout, and too spread out early on for PyMOL to even infer
bonds. px0 is protein-scale at *every* step (EDM output preconditioning scales the network output
by `sigmaData`, not by sigma; measured 35–39 Å across a whole rollout), so every frame a host keeps
is renderable and the design is watched wriggling into shape. There is deliberately no second hook
for the raw iterate.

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
