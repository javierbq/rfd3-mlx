"""Which RFD3 weight set to export — the single source of truth.

The checkpoint carries TWO complete nets: a raw `model.*` state dict and an EMA `shadow.*` copy.
Upstream's `foundry/training/EMA.py:62-67` dispatches on every call, with no Lightning callback
involved:

    def forward(self, *args, **kwargs):
        if self.training: return self.model(*args, **kwargs)
        else:             return self.shadow(*args, **kwargs)

`foundry/inference_engines/base.py:196` calls `.eval()` and nothing on the inference path calls
`.train()`, so **the shadow is what executes at inference**. `rfd3/engine.py:279` goes through
`trainer.validation_step` → `rfd3/trainer/rfd3.py:220` `model.forward(...)`, which is the EMA
wrapper — hence the trainer's own note at rfd3.py:219 that forward "passes to the EMA/shadow model
if the model is not training" applies to inference too.

Measured, not assumed: perturbing a weight in `ema.model` leaves the wrapper's output
BIT-IDENTICAL; the same perturbation in `ema.shadow` changes it. Forward-pre-hooks during a real
`engine.run()` fire on `ema.shadow` and never on `ema.model`.

WHY THIS MODULE EXISTS RATHER THAN A FIXED ATTRIBUTE LIST. Both `export_weights.py` and
`milestone0_oracle.py` previously searched `["module", "model", "ema_model", "shadow", ...]` for the
first attribute owning a `diffusion_module`. On a Fabric-wrapped EMA that resolves to `EMA.model`
— the RAW net — and breaks before `shadow` is considered. It exported 800 of 807 tensors from the
wrong set (median 4.5%, max 57.5% relative difference) while honestly reporting
`which: "model (raw)"`. Selecting the branch by NAME instead of by attribute order removes the
class of bug, and keeping it in one module keeps the exporter and the oracle from drifting apart —
if they disagree, the fixtures silently stop describing the weights.
"""
import os

VALID_WEIGHT_SETS = ("model", "shadow")
DEFAULT_WEIGHT_SET = "shadow"          # what inference actually runs

# Attribute names used by wrappers we may need to descend through to reach the EMA.
_WRAPPER_ATTRS = ("module", "_forward_module", "_original_module", "net", "_model")


class WeightSetError(RuntimeError):
    """Raised rather than silently exporting an unintended weight set."""


def resolve_weight_set(explicit=None):
    """Resolve the weight set from an explicit argument, then $RFD3_WEIGHT_SET, then the default.

    A typo raises instead of falling back — a silent default here is how the original bug
    survived for months.
    """
    value = explicit if explicit is not None else os.environ.get("RFD3_WEIGHT_SET",
                                                                 DEFAULT_WEIGHT_SET)
    if value not in VALID_WEIGHT_SETS:
        raise WeightSetError(
            f"unknown weight set {value!r}; expected one of {VALID_WEIGHT_SETS}. "
            f"'shadow' is the EMA copy that inference executes; 'model' is the raw net."
        )
    return value


def _is_ema(node):
    """An EMA wrapper holds both branches. Identified structurally so this works for the real
    `foundry.training.EMA` and for test doubles alike."""
    return hasattr(node, "model") and hasattr(node, "shadow")


def _find_ema(module, max_depth=6):
    """Descend known wrapper attributes looking for the EMA wrapper."""
    node, seen = module, 0
    while node is not None and seen < max_depth:
        if _is_ema(node):
            return node
        nxt = None
        for attr in _WRAPPER_ATTRS:
            candidate = getattr(node, attr, None)
            if candidate is not None and candidate is not node:
                nxt = candidate
                break
        node, seen = nxt, seen + 1
    return None


def select_core(module, weight_set=None):
    """Return `(core, which)` — the net whose `state_dict()` should be exported, and a label.

    `which` is recorded in the exported artifact so provenance travels with the weights and this
    question can never again be answered by guessing.
    """
    weight_set = resolve_weight_set(weight_set)

    ema = _find_ema(module)
    if ema is not None:
        core = getattr(ema, weight_set, None)
        if core is None or not hasattr(core, "diffusion_module"):
            raise WeightSetError(
                f"EMA wrapper found but its {weight_set!r} branch is missing or is not an RFD3 "
                f"net (got {type(core).__name__}). Refusing to fall back to the other branch — "
                f"that is exactly the bug this module exists to prevent."
            )
        return core, ("shadow (EMA)" if weight_set == "shadow" else "model (raw)")

    # No EMA wrapper: descend to whatever owns diffusion_module and say so explicitly, so a
    # checkpoint without EMA is never mislabelled as one weight set or the other.
    node = module
    for _ in range(len(_WRAPPER_ATTRS) + 1):
        if hasattr(node, "diffusion_module"):
            return node, "plain (no EMA wrapper)"
        nxt = None
        for attr in _WRAPPER_ATTRS:
            candidate = getattr(node, attr, None)
            if candidate is not None and candidate is not node:
                nxt = candidate
                break
        if nxt is None:
            break
        node = nxt

    raise WeightSetError(
        f"could not find a net owning `diffusion_module` under {type(module).__name__}; "
        f"attrs={[a for a in dir(module) if not a.startswith('_')][:30]}"
    )


def assert_expected(which, weight_set):
    """Hard gate for callers: fail loudly if the resolved branch is not the requested one."""
    expected = {"shadow": "shadow (EMA)", "model": "model (raw)"}[resolve_weight_set(weight_set)]
    if which != expected:
        raise WeightSetError(
            f"resolved weight set {which!r} but {expected!r} was requested — refusing to write a "
            f"mislabelled artifact."
        )
