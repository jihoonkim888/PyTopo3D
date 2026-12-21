"""Check both live solver output and density arrays saved by earlier versions."""

import numpy as np
import pytest

import pytopo3d as topo


def test_saturated_density_roundtrip(tmp_path):
    p = topo.Problem(topo.Box(4, 4, 4), volume_fraction=1.0)
    p.fixed_dofs[:, 0, :, :] = True
    p.nodal_forces[2, -1, 2, 2] = -1.0
    states = []
    result = topo.optimize(p, callback=states.append)
    for rho in [result.density, *(s["density"] for s in states)]:
        assert rho.min() >= 0 and rho.max() <= 1
        np.testing.assert_allclose(rho, 1, atol=1e-12, rtol=0)
    assert result.info["stop_reason"] == "converged"
    report = topo.evaluate(p, result)
    assert report["physical"]["status"] == "solved"
    assert report["physical"]["gray_index"] >= 0
    assert result.export_stl(tmp_path / "block.stl").is_volume


def test_saved_roundoff_is_bounded_before_masks_and_export(tmp_path):
    p, _ = topo.benchmark("cantilever")
    p.excluded[1, 5, 2] = True
    rho = np.ones(p.domain.shape)
    rho[p.obstacle_mask] = -1e-12
    rho[p.solid_mask] = 1 + 1e-12
    raw = rho.copy()
    exact = np.clip(raw, 0, 1)
    report = topo.compare(p, {"old": rho, "exact": exact})
    assert report["old"]["physical"]["status"] == "solved"
    assert report["old"]["physical"]["compliance"] == pytest.approx(
        report["exact"]["physical"]["compliance"], rel=1e-10
    )
    old = topo.export_stl(p, rho, tmp_path / "old.stl")
    new = topo.export_stl(p, exact, tmp_path / "new.stl")
    np.testing.assert_array_equal(old.triangles, new.triangles)
    np.testing.assert_array_equal(rho, raw)


@pytest.mark.parametrize("value", [-1e-11, 1 + 1e-11, np.nan, np.inf])
def test_invalid_saved_density_remains_an_error(value, tmp_path):
    p, _ = topo.benchmark("cantilever")
    rho = np.ones(p.domain.shape)
    rho[1, 3, 1] = value
    with pytest.raises(ValueError, match="density"):
        topo.evaluate(p, rho)
    with pytest.raises(ValueError, match="density"):
        topo.export_stl(p, rho, tmp_path / "bad.stl")
    with pytest.raises(ValueError, match="density"):
        topo.assess_design(rho, volfrac=0.4)


@pytest.mark.parametrize("beta", [0, 4])
def test_filter_roundoff_is_bounded_before_projection(monkeypatch, beta):
    from pytopo3d.core import physical

    raw = np.array([[[-1e-17, np.nextafter(1.0, 2.0)]]])
    monkeypatch.setattr(physical, "apply_filter", lambda *a, **kw: raw.copy())
    density = physical.DensityMap(None, None, np.zeros_like(raw, dtype=bool), None, np)
    actual, derivative = density(np.zeros_like(raw), beta)
    expected, grad = physical.project(np.clip(raw, 0, 1), beta, np)
    np.testing.assert_array_equal(actual, expected)
    if beta:
        np.testing.assert_array_equal(derivative, grad)


def test_assessment_preserves_in_range_fields_and_exact_masks():
    p, settings = topo.benchmark("cantilever")
    result = topo.optimize(p, settings)
    original = result.density.copy()
    result.density.setflags(write=False)
    assert topo.evaluate(p, result)["physical"]["status"] == "solved"
    np.testing.assert_array_equal(result.density, original)
    assert result._signature() == result._stamp
    original[p.solid_mask] = 1 - 1e-13
    assert topo.evaluate(p, original)["physical"]["status"] == "invalid_design"


def test_full_volume_does_not_shrink_on_a_rounded_volume_estimate(monkeypatch):
    from pytopo3d.core.evaluator import ComplianceEvaluator
    from tests.test_nodal_physics import bar

    original = ComplianceEvaluator.evaluate

    def rounded(self, rho, penal, *args):
        c, dc, dv = original(self, rho, penal, *args)
        # Equal physical work per cell. Simulate one ulp of filter roundoff.
        return c, dc, np.full_like(dv, np.nextafter(1.0, 2.0))

    monkeypatch.setattr(ComplianceEvaluator, "evaluate", rounded)
    rho, info = topo.top3d(
        2, 1, 3, 1.0, 3.0, 9.5, 0.5, **bar(2, 1, 3, tension=1.0), return_info=True
    )
    np.testing.assert_allclose(rho, 1.0, rtol=0, atol=1e-12)
    assert info["compliance"] == pytest.approx(2 / 3, rel=1e-8)
