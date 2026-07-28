"""Tests for rfd3_weight_set — selecting which RFD3 weight set is exported.

WHY THIS EXISTS. The checkpoint carries both a raw `model.*` net and an EMA `shadow.*` copy.
Upstream's `foundry.training.EMA.forward` dispatches unconditionally on `self.training`:

    if self.training: return self.model(...)
    else:             return self.shadow(...)

Inference puts the module in eval() and never leaves it, so THE SHADOW IS WHAT EXECUTES.
export_weights.py and milestone0_oracle.py both searched for the first attribute owning a
`diffusion_module` over the list ["module", "model", "ema_model", "shadow", ...]. On a
Fabric-wrapped EMA that resolves to `EMA.model` — the raw net — and breaks before `shadow` is
ever considered. The result exported 800 of 807 tensors from the wrong set (median 4.5%,
max 57.5% relative difference) while honestly reporting `which: "model (raw)"`.

Run:  .venv/bin/python -m unittest discover -s tests -v
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rfd3_weight_set import (  # noqa: E402
    WeightSetError,
    resolve_weight_set,
    select_core,
)


class FakeNet:
    """Stands in for the RFD3 net: identified by `diffusion_module`."""

    def __init__(self, tag):
        self.tag = tag
        self.diffusion_module = object()


class FakeEMA:
    """Mirrors foundry.training.EMA: holds both nets, dispatches on `training`."""

    def __init__(self):
        self.training = False
        self.model = FakeNet("raw")
        self.shadow = FakeNet("ema")


class FakeFabricModule:
    """Mirrors lightning.fabric.wrappers._FabricModule: wraps the real module."""

    def __init__(self, inner):
        self.module = inner


class SelectCoreTests(unittest.TestCase):

    def test_selects_shadow_through_a_fabric_wrapped_ema(self):
        core, which = select_core(FakeFabricModule(FakeEMA()), "shadow")
        self.assertEqual(core.tag, "ema")
        self.assertEqual(which, "shadow (EMA)")

    def test_selects_raw_model_when_explicitly_requested(self):
        core, which = select_core(FakeFabricModule(FakeEMA()), "model")
        self.assertEqual(core.tag, "raw")
        self.assertEqual(which, "model (raw)")

    def test_does_not_regress_to_the_attribute_ordering_bug(self):
        """The exact defect: asking for shadow must never return EMA.model just because
        `model` appears earlier in an attribute list and happens to own diffusion_module."""
        core, _ = select_core(FakeFabricModule(FakeEMA()), "shadow")
        self.assertNotEqual(core.tag, "raw", "selector fell back to the raw net")

    def test_finds_ema_when_it_is_the_top_level_module(self):
        core, which = select_core(FakeEMA(), "shadow")
        self.assertEqual(core.tag, "ema")
        self.assertEqual(which, "shadow (EMA)")

    def test_plain_module_without_ema_is_returned_as_is(self):
        net = FakeNet("plain")
        core, which = select_core(net, "shadow")
        self.assertIs(core, net)
        self.assertEqual(which, "plain (no EMA wrapper)")

    def test_raises_when_no_diffusion_module_can_be_found(self):
        class Nothing:
            pass

        with self.assertRaises(WeightSetError):
            select_core(Nothing(), "shadow")

    def test_raises_when_the_requested_branch_is_missing(self):
        class HalfEMA:
            def __init__(self):
                self.model = FakeNet("raw")
                self.shadow = None       # present but not a module

        with self.assertRaises(WeightSetError):
            select_core(HalfEMA(), "shadow")

    def test_rejects_an_unknown_weight_set(self):
        with self.assertRaises(WeightSetError):
            select_core(FakeEMA(), "ema_maybe")


class ResolveWeightSetTests(unittest.TestCase):

    def setUp(self):
        self._saved = os.environ.pop("RFD3_WEIGHT_SET", None)

    def tearDown(self):
        os.environ.pop("RFD3_WEIGHT_SET", None)
        if self._saved is not None:
            os.environ["RFD3_WEIGHT_SET"] = self._saved

    def test_defaults_to_shadow_because_that_is_what_inference_runs(self):
        self.assertEqual(resolve_weight_set(), "shadow")

    def test_environment_overrides_the_default(self):
        os.environ["RFD3_WEIGHT_SET"] = "model"
        self.assertEqual(resolve_weight_set(), "model")

    def test_explicit_argument_beats_the_environment(self):
        os.environ["RFD3_WEIGHT_SET"] = "model"
        self.assertEqual(resolve_weight_set("shadow"), "shadow")

    def test_rejects_a_typo_rather_than_silently_defaulting(self):
        os.environ["RFD3_WEIGHT_SET"] = "shdaow"
        with self.assertRaises(WeightSetError):
            resolve_weight_set()


if __name__ == "__main__":
    unittest.main()
