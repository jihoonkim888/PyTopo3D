"""Opt-in Apple silicon checks. Run with PYTORCH_ENABLE_MPS_FALLBACK=0."""

from dataclasses import replace
import sys

import numpy as np
import pytest

import pytopo3d as topo
from scripts.benchmark_scenarios import SCENARIOS, scenario


@pytest.mark.skipif(sys.platform != "darwin", reason="Apple GPU required")
@pytest.mark.parametrize("case", [*SCENARIOS, "projected_passive"])
def test_hybrid_matches_cpu(case):
    torch = pytest.importorskip("torch")
    if not torch.backends.mps.is_available() or not hasattr(torch.mps, "compile_shader"):
        pytest.skip("Requires MPS shader compilation")
    if case == "projected_passive":
        p, s = scenario("passive")
        s = replace(s, projection=True)
    else:
        p, s = scenario(case)
    s = replace(s, maxloop=3)
    ref = topo.optimize(p, replace(s, acceleration="cpu"))
    metal = topo.optimize(p, replace(s, acceleration="metal"))
    assert metal.execution.device == "metal"
    assert "Metal" in metal.info["solver"]
    assert metal.info["residual"] < 1e-7
    assert metal.info["compliance"] == pytest.approx(ref.info["compliance"], rel=1e-7)
    assert metal.info.get("cases", {}).keys() == ref.info.get("cases", {}).keys()
    for a, b in zip(ref.info.get("limits", []), metal.info.get("limits", []), strict=True):
        assert (a["name"], a["met"]) == (b["name"], b["met"])
        assert a["value"] == pytest.approx(b["value"], rel=1e-7)
    np.testing.assert_allclose(metal.density, ref.density, atol=1e-6, rtol=0)
