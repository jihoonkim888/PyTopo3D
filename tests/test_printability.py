"""What a printer has to deal with: material in mid-air, closed hollows and thin places."""

import numpy as np
import pytest

import pytopo3d as topo
from pytopo3d.printing import thin_parts


def thin_share(cells, diameter, inside=None):
    inside = np.ones(cells.shape, bool) if inside is None else inside
    thin, full = thin_parts(cells.astype(float), inside, diameter)
    return thin.sum() / full.sum()


def problem(*size, pitch=1.0, unit="mm"):
    p = topo.Problem(topo.Box(*(n * pitch for n in size), pitch=pitch, unit=unit), volume_fraction=0.5)
    p.fix(p.domain.faces("xmin"))
    p.force(p.domain.faces("xmax"), total=(0, 0, -1))
    return p


def test_a_table_needs_supports_unless_it_is_turned_over():
    p = problem(12, 12, 8, pitch=5.0)
    table = np.zeros(p.domain.shape)
    table[:, :, 7] = 1
    for y in (0, 11):
        for x in (0, 11):
            table[y, x] = 1
    report = topo.printability(p, table)
    # The top reaches one cell beyond each leg.
    hanging = 144 - 4 * 3
    assert report["directions"]["+z"]["unsupported_cm2"] == pytest.approx(hanging * 0.25)
    assert report["directions"]["+z"]["support_cm3"] == pytest.approx(hanging * 7 * 0.125)
    assert report["directions"]["-z"] == {"unsupported_cm2": 0.0, "support_cm3": 0.0}
    assert report["directions"]["+x"]["support_cm3"] > 0
    assert report["hollows"] == 0 and "No closed hollows" in str(report)


def test_a_closed_hollow_is_found_and_an_open_one_is_not():
    p = problem(9, 9, 9, unit="cm")
    block = np.ones(p.domain.shape)
    block[3:6, 3:6, 3:6] = 0
    report = topo.printability(p, block)
    assert report["hollows"] == 1 and report["hollow_cm3"] == pytest.approx(27)
    assert "1 closed hollow of 27 cm³" in str(report)
    block[4, 4, :3] = 0
    assert topo.printability(p, block)["hollows"] == 0


def test_thin_places():
    wall = np.zeros((14, 14, 14), bool)
    wall[3:11, 3:11, 5:7] = True
    assert thin_share(wall, 3) == pytest.approx(1, abs=0.01) and thin_share(wall, 2) == 0
    block = np.zeros((14, 14, 14), bool)
    block[3:11, 3:11, 3:11] = True
    assert thin_share(block, 3) == 0  # corners do not count
    both = block.copy()
    both[6:8, 11:, 6:8] = True  # a bar of two by two cells on the block
    assert 0 < thin_share(both, 3) < 0.05
    p = problem(14, 14, 14, pitch=2.0)
    report = topo.printability(p, wall.astype(float), thickness=6)
    assert report["thin_share"] > 0.99 and "thinner than 6 mm" in str(report)


@pytest.mark.parametrize("asked", [3, 4, 6])
def test_short_necks_between_two_blocks(asked):
    for wide in (1, 2):
        for long in range(wide, 6):  # balls from both sides nearly meet in a shorter one
            cells = np.zeros((12, 16 + long, 12), bool)
            cells[2:10, :8, 2:10] = cells[2:10, 8 + long :, 2:10] = True
            blocks = thin_share(cells, asked)
            cells[5 : 5 + wide, 8 : 8 + long, 5 : 5 + wide] = True
            assert blocks == 0 and thin_share(cells, asked) > 0


@pytest.mark.parametrize("wide", range(1, 8))
def test_sheets_of_every_thickness(wide):
    """In the middle of the grid and on its face, against rules from two to eight cells."""
    for start in (0, 6):
        sheet = np.zeros((16, 16, 16), bool)
        sheet[:, :, start : start + wide] = True
        for asked in range(2, 9):
            assert (thin_share(sheet, asked) > 0.9) == (wide < asked)


def test_the_part_stands_on_the_plate_and_not_on_the_grid():
    p = problem(10, 6, 8)
    bar = np.zeros(p.domain.shape)
    bar[1:4, :, 3:6] = 1
    assert topo.printability(p, bar)["directions"]["+z"] == {"unsupported_cm2": 0.0, "support_cm3": 0.0}


def test_the_thickness_rule_leaves_no_thin_places():
    """The same bracket with and without min_thickness, measured on the finished cells."""
    p = topo.Problem(topo.Box(24, 8, 14), volume_fraction=0.3)
    p.fix(p.domain.faces("xmin"))
    tip = np.zeros(p.domain.shape, bool)
    tip[3:5, -1, 5:9] = True
    p.force(p.domain.faces("xmax", where=tip), total=(0, 0, -1))
    settings = topo.OptimizationSettings(rmin=1.5, projection=True, continuation_interval=10, maxloop=70)
    plain = topo.optimize(p, settings)
    p.min_thickness(3)
    thick = topo.optimize(p, settings)
    shares = [topo.printability(p, r.density, thickness=2.9)["thin_share"] for r in (plain, thick)]
    assert shares[0] > 0.1 and shares[1] < 0.01


def test_the_middle_of_a_half_model_is_no_surface():
    """A wall three cells thick is one and a half on each side of the middle."""
    whole, half = problem(12, 12, 12), problem(12, 6, 12)
    wall = np.zeros((12, 12, 12))
    wall[4:8] = 1
    assert topo.printability(whole, wall, thickness=4)["thin_share"] == 0
    assert topo.printability(half, wall[6:], thickness=4)["thin_share"] > 0.9
    half.fix(half.domain.faces("ymin"), axes="y")
    report = topo.printability(half, wall[6:], thickness=4)
    assert report["thin_share"] == 0 and report["middle_planes"] == ["y = 0 mm"] and "beyond y = 0 mm" in str(report)
    assert topo.printability(half, wall[6:], thickness=5)["thin_share"] > 0.9
    half.fix(half.domain.faces("ymin"))  # a wall holds in every direction, and the part ends there
    assert topo.printability(half, wall[6:], thickness=4)["thin_share"] > 0.9


@pytest.mark.parametrize("pitch", [0.7, 1.1, 1.4, 2.5])
def test_as_thick_as_asked_is_not_thin(pitch):
    p = topo.Problem(topo.Grid(np.ones((10, 10, 10), bool), pitch=pitch), volume_fraction=0.5)
    p.fix(p.domain.faces("xmin"))
    p.force(p.domain.faces("xmax"), total=(0, 0, -1), preserve=False)
    sheet = np.zeros((10, 10, 10))
    sheet[:, :, 4:7] = 1
    for asked, thin in ((round(3 * pitch, 6), 0), (3.2 * pitch, 1)):
        assert topo.printability(p, sheet, thickness=asked)["thin_share"] == pytest.approx(thin, abs=0.05)


def test_nothing_to_print():
    p = problem(4, 4, 4)
    with pytest.raises(ValueError, match="no material"):
        topo.printability(p, np.zeros(p.domain.shape))
