"""Analytical load-transfer controls in docs/verification/research-plan.md."""

import numpy as np
import pytest

import pytopo3d as topo

PITCHES = [2.0, 1.0, 0.5]


def _check_resultant(problem, about, force, moment):
    np.testing.assert_allclose(
        problem.resultant(about=about), [force, moment], rtol=1e-10, atol=1e-10
    )


@pytest.mark.parametrize("pitch", PITCHES)
def test_end_face_and_eight_node_cell_load(pitch):
    box = topo.Box(40, 10, 10, pitch=pitch, unit="mm")
    face = topo.Problem(box, volume_fraction=0.5)
    face.fix(box.faces("xmin"))
    face.force(box.faces("xmax"), total=[0, 0, -100])

    # Same total acting on the outermost layer via the original cell convention.
    n = round(10 / pitch)
    field = np.zeros((n, round(40 / pitch), n, 3))
    field[:, -1, :, 2] = -100 / n**2
    cell = topo.Problem.from_cells(box, volume_fraction=0.5, force_field=field)

    # Product trapezoidal weights integrate a uniform traction on a rectangle.
    widths = np.full(n + 1, pitch)
    widths[[0, -1]] /= 2
    nodal = -np.outer(widths, widths)  # -100 N over 100 mm²
    expected = np.zeros_like(face.nodal_forces)
    expected[:, -1, :, 2] = nodal
    np.testing.assert_allclose(face.nodal_forces, expected, rtol=1e-10)
    expected[:, -2:, :, 2] = nodal[:, None, :] / 2
    np.testing.assert_allclose(cell.nodal_forces, expected, rtol=1e-10)

    for problem, arm in ((face, 40), (cell, 40 - pitch / 2)):
        problem.validate()
        assert problem.fixed_dofs[:, 0].all()
        assert not problem.fixed_dofs[:, 1:].any()
        _check_resultant(problem, [0, 5, 5], [0, 0, -100], [0, 100 * arm, 0])


@pytest.mark.parametrize("pitch", PITCHES)
def test_inward_pressure_on_translated_asymmetric_patch(pitch):
    # Relative to the lower corner, load 4 < x < 12 and 2 < z < 4 at y = 6.
    box = topo.Box(18, 6, 8, pitch=pitch, unit="mm", origin=(-2.5, 11.25, -7.75))
    patch = np.zeros(box.shape, dtype=bool)
    patch[-1, round(4 / pitch) : round(12 / pitch), round(2 / pitch) : round(4 / pitch)] = True
    problem = topo.Problem(box, volume_fraction=0.5)
    problem.fix(box.faces("xmin"))
    surface = box.faces("ymax", where=patch)
    assert surface.area == pytest.approx(16)
    problem.pressure(surface, 2.5)
    problem.validate()
    np.testing.assert_array_equal(problem.solid_mask, patch)
    # The pressure acts at (5.5, 17.25, -4.75) mm in world coordinates.
    _check_resultant(problem, [0, 0, 0], [0, -40, 0], [-190, 0, -220])
    _check_resultant(problem, [-2.5, 14.25, -3.75], [0, -40, 0], [-40, 0, -320])


def test_three_component_load_on_asymmetric_cell():
    b = topo.Box(40, 10, 6, pitch=2)
    force = np.array([13.0, -17.0, -100.0])
    vector = np.zeros(b.shape + (3,))
    vector[1, -1, 2] = force
    p = topo.Problem.from_cells(b, volume_fraction=0.5, force_field=vector)
    expected = np.zeros_like(p.nodal_forces)
    expected[1:3, -2:, 2:4] = force / 8
    np.testing.assert_allclose(p.nodal_forces, expected)
    _check_resultant(p, (0, 0, 0), force, np.cross([39, 3, 5], force))
    q = topo.Problem(b, volume_fraction=0.5)
    q.fix(b.faces("xmin"))
    q.force(b.faces("xmax", where=vector[..., 0] != 0), total=force)
    expected[:, -2] = 0
    expected[:, -1] *= 2
    np.testing.assert_allclose(q.nodal_forces, expected)
    _check_resultant(q, (0, 0, 0), force, np.cross([40, 3, 5], force))
