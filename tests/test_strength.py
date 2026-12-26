"""Stress of a finished design against the textbook, and what the summary says about it."""

import numpy as np
import pytest

import pytopo3d as topo

STEEL = topo.Material(210000.0, 0.3, density=7.85, strength=235.0)


def bar(*size, pitch=1.0, nu=0.3, **extra):
    p = topo.Problem(topo.Box(*(n * pitch for n in size), pitch=pitch), volume_fraction=1.0, material=topo.Material(1000.0, nu, **extra))
    p.fix(p.domain.faces("xmin"))
    return p


def test_a_pulled_bar_has_force_over_area_everywhere():
    p = bar(10, 3, 4, pitch=2.0, nu=0.0)
    p.force(p.domain.faces("xmax"), total=(96, 0, 0))
    np.testing.assert_allclose(topo.stress(p, np.ones(p.domain.shape)), 96 / (6 * 8), rtol=1e-6)


def test_a_bent_beam_reaches_the_textbook_stress_at_its_surface():
    """6 F l / (b h^2), read four heights away from the load and two from the clamp."""
    h, b, length = 8, 4, 48
    p = bar(length, b, h, nu=0.0)
    p.force(p.domain.faces("xmax"), total=(0, 0, -5))
    s = topo.stress(p, np.ones(p.domain.shape))
    at = 2 * h
    assert s[:, at, -1].mean() == pytest.approx(6 * 5 * (length - at) / (b * h**2), rel=0.02)
    # The middle carries shear alone, 3/2 of the mean on average. Von Mises counts it sqrt(3) times.
    assert s[:, at, h // 2].mean() == pytest.approx(np.sqrt(3) * 1.5 * 5 / (b * h), rel=0.05)


@pytest.mark.parametrize("m,low,high", [(4, -0.12, 0.0), (6, -0.02, 0.05), (10, 0.05, 0.16)])
def test_the_edge_of_a_hole(m, low, high):
    """Three times the stress far away, 3.14 for this width (Peterson). Quarter of a plate."""
    n = 5 * m
    y, x = np.mgrid[:n, :n] + 0.5
    p = topo.Problem(topo.Grid((np.hypot(x, y) > m)[..., None]), volume_fraction=1.0, material=topo.Material(1.0, 0.3))
    for axis in "xyz":
        p.fix(p.domain.faces(f"{axis}min"), axes=axis)
    p.force(p.domain.faces("xmax"), total=(n, 0, 0), preserve=False)
    top = topo.stress(p, p.domain.inside.astype(float))[:, :, 0].max()
    assert low < top / 3.14 - 1 < high


def test_stress_does_not_depend_on_the_modulus_or_the_solver():
    p = bar(8, 4, 5)
    p.force(p.domain.faces("xmax"), total=(1, 2, -3))
    design = np.ones(p.domain.shape)
    design[1:3, 3:5, 2] = 0
    first = topo.stress(p, design)
    p.material = topo.Material(5.0, 0.3)
    np.testing.assert_allclose(topo.stress(p, design, matrix_free=False), first, rtol=1e-5, atol=1e-7 * first.max())


def test_a_summary_with_a_safety_factor():
    p = topo.Problem(topo.Box(80, 20, 20, pitch=2.5), volume_fraction=0.5, material=STEEL)
    p.fix(p.domain.faces("xmin"))
    p.force(p.domain.faces("xmax"), total=(0, 0, -1000))
    summary = topo.summary(p, np.ones(p.domain.shape))
    new = summary["design"]
    # At two cells from the clamp the beam bends as 6 F l / (b h^2).
    assert new["largest_stress"] == pytest.approx(6 * 1000 * 72.5 / 20**3, rel=0.05)
    assert new["safety_factor"] == pytest.approx(235 / new["largest_stress"])
    assert new["weight_g"] == pytest.approx(32 * 7.85)  # from Material.density
    assert new["largest_stress_at"][0] == pytest.approx(7.5) and new["largest_stress_at"][2] in (0.0, 20.0)
    text = str(summary)
    assert "MPa" in text and "safety factor" in text and "within 2 cells" in text


def test_a_summary_without_a_strength_has_no_safety_factor():
    p = bar(8, 4, 4)
    p.force(p.domain.faces("xmax"), total=(0, 0, -1))
    summary = topo.summary(p, np.ones(p.domain.shape))
    assert "largest_stress" in summary["design"] and "safety" not in str(summary)


def test_a_plane_of_symmetry_has_no_edge():
    """The peak of a quarter plate lies on such a plane. A clamp has an edge and stays out."""
    y, x = np.mgrid[:20, :20] + 0.5
    p = topo.Problem(
        topo.Grid(np.repeat((np.hypot(x, y) > 4)[..., None], 3, 2)), volume_fraction=1.0,
        material=topo.Material(1000.0, 0.3, strength=10.0),
    )
    for axis in "xyz":
        p.fix(p.domain.faces(f"{axis}min"), axes=axis)
    p.force(p.domain.faces("xmax"), total=(60, 0, 0), preserve=False)
    full = p.domain.inside.astype(float)
    found = topo.summary(p, full)["design"]
    assert found["largest_stress"] == pytest.approx(topo.stress(p, full).max())
    assert found["safety_factor"] == pytest.approx(10 / found["largest_stress"])
    p.fix(p.domain.faces("ymin"))
    assert topo.summary(p, full)["design"]["largest_stress"] < 0.9 * topo.stress(p, full).max()


def test_a_clamped_half_has_the_stress_of_the_whole():
    """The peak lies within two cells of the middle plane. The clamp has an edge, the plane has not."""
    found = []
    for half in (False, True):
        y = np.arange(4 if half else 8) + (0 if half else -4) + 0.5
        cells = np.zeros((y.size, 14, 5))
        cells[:, :, 0] = 1
        cells[abs(y) < 1] = 1
        p = topo.Problem(topo.Box(28, 2 * y.size, 10, pitch=2), volume_fraction=1.0, material=STEEL)
        p.fix(p.domain.faces("xmin"))
        p.force(p.domain.faces("xmax", where=cells > 0), total=(0, 0, -50 if half else -100))
        if half:
            p.fix(p.domain.faces("ymin"), axes="y")
        found.append(topo.summary(p, cells)["design"])
    whole, half = found
    assert abs(whole["largest_stress_at"][1] - 8) == half["largest_stress_at"][1] <= 4
    for key in ("largest_stress", "safety_factor", "deflection"):
        assert half[key] == pytest.approx(whole[key], rel=1e-5)


def test_long_numbers_do_not_touch_in_the_table():
    from pytopo3d.finish import Summary

    values = dict(volume_cm3=17.3, largest_stress=373_582_987.0)
    text = str(Summary(title="bar", unit="m", stress_unit="per m²", design=values, original=values, notes=[]))
    assert "373,582,987 per m²  373,582,987 per m²" in text
    assert len({len(line) for line in text.splitlines() if "original" in line or "²" in line}) == 1


def test_every_case_has_its_stress():
    p = bar(12, 4, 4, strength=10.0)
    p.force(p.domain.faces("xmax"), total=(0, 0, -1), case="down")
    p.force(p.domain.faces("xmax"), total=(0, 2, 0), case="side")
    cases = topo.summary(p, np.ones(p.domain.shape))["design"]["cases"]
    assert cases["side"]["largest_stress"] == pytest.approx(2 * cases["down"]["largest_stress"], rel=1e-6)
    assert cases["side"]["safety_factor"] == pytest.approx(cases["down"]["safety_factor"] / 2, rel=1e-6)
    with pytest.raises(ValueError, match="one of the cases"):
        topo.stress(p, np.ones(p.domain.shape))
    assert topo.stress(p, np.ones(p.domain.shape), case="side").max() > 0


def test_a_broken_design_has_no_stress():
    p = bar(8, 4, 4)
    p.force(p.domain.faces("xmax"), total=(0, 0, -1))
    design = np.ones(p.domain.shape)
    design[:, 4] = 0
    with pytest.raises(ValueError, match="does not carry"):
        topo.stress(p, design)


def test_the_list_of_materials():
    assert {"PLA", "steel S235"} <= set(topo.materials)
    for material in topo.materials.values():
        assert material.density and material.strength and 0.2 < material.poisson_ratio < 0.4
        # Metals and plastics yield at 0.1% to 3% strain.
        assert 1e-3 < material.strength / material.young_modulus < 0.03
    with pytest.raises(TypeError):
        topo.materials["PLA"] = None


@pytest.mark.parametrize("bad", [{"density": 0}, {"strength": -1}, {"density": "heavy"}])
def test_material_values(bad):
    with pytest.raises(ValueError, match=next(iter(bad))):
        topo.Material(1000.0, 0.3, **bad)
