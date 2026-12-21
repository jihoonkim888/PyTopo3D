"""Optional external numerical oracle. See docs/verification/independent-fem.md."""

import pytest

pytest.importorskip("skfem")

from scripts.verify_research_fem import check_hex, check_surface


@pytest.mark.parametrize("case", ["solid", "graded", "slot"])
def test_external_density_matches_independent_hex(case):
    row = check_hex(2.0, case)
    assert row["relative_error"] < 1e-8
    assert row["scikit_fem"]["loaded_area_mm2"] == pytest.approx(48)
    if case == "solid":
        refined = check_hex(1.0, case)
        assert refined["pytopo3d_N_mm"] > row["pytopo3d_N_mm"]


def test_tetrahedral_reanalysis_uses_exported_surface(tmp_path):
    pytest.importorskip("tetgen")
    data = check_surface(tmp_path / "slot.stl")
    coarse, fine = data["tetrahedra"]
    assert fine["elements"] == 8 * coarse["elements"]
    assert data["slot_cell_volume_mm3"] == pytest.approx(480)
    assert data["slot_stl_volume_mm3"] == pytest.approx(432)
    for row in (coarse, fine):
        assert row["fixed_area_mm2"] == pytest.approx(24)
        assert row["loaded_area_mm2"] == pytest.approx(24)
