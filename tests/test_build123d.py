"""Parts drawn with build123d, which brings another build of the CAD kernel than CadQuery."""

import numpy as np
import pytest

import pytopo3d as topo

b = pytest.importorskip("build123d")

from pytopo3d.cad import read_solids, solid_volume  # noqa: E402


def test_a_part_goes_in_and_comes_back(tmp_path):
    part = topo.from_cad(b.Box(6, 4, 2), pitch=0.1, unit="cm")
    assert part.shape == (4, 6, 2)
    np.testing.assert_allclose(part.origin, [-0.3, -0.2, -0.1])
    assert part.faces("ymin").area == pytest.approx(0.12)
    assert part.part.is_volume and part.part.volume == pytest.approx(0.048)
    p = topo.Problem(topo.from_cad(b.Box(12, 6, 6) - b.Cylinder(2, 6), pitch=1.0), volume_fraction=0.5)
    p.fix(p.domain.faces("xmin"))
    p.force(p.domain.faces("xmax"), total=(0, 0, -1))
    mesh = topo.export_part(p, np.ones(p.domain.shape), tmp_path / "part.step")
    assert mesh.volume == pytest.approx(432 - 24 * np.pi, rel=2e-3)
    (solid,) = read_solids(tmp_path / "part.step")
    assert solid_volume(solid) == pytest.approx(432 - 24 * np.pi, rel=1e-6)
