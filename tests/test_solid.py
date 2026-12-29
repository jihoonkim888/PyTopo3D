"""The optimizer, its solid candidate and an exported mesh are separate objects."""

import json

import numpy as np
import pytest
import trimesh

import pytopo3d as topo
from pytopo3d.core.feasibility import buildable, pinches
from pytopo3d.core.printing import AXES, unsupported
from pytopo3d.verification import _verdict


def beam(pitch=1., fraction=1., *, preserve=True, total=-1., case=None):
    box = topo.Box(6, 2, 2, pitch=pitch)
    p = topo.Problem(box, volume_fraction=fraction, material=topo.Material(2000, 0.3))
    p.fix(box.faces("xmin"), preserve=preserve)
    p.force(box.faces("xmax"), total=(0, 0, total), case=case)
    return p


def box_file(tmp_path):
    mesh = trimesh.creation.box((6., 2., 2.))
    mesh.apply_translation((3, 1, 1))
    mesh.export(tmp_path / "part.stl")
    return tmp_path / "part.stl"


def test_preserve_mount_and_preflight(tmp_path):
    p = beam()
    assert p.solid_mask[:, 0].all()
    assert not beam(preserve=False).solid_mask[:, 0].any()
    assert not topo.preflight(p)["issues"]
    p.save(tmp_path / "p.json")
    assert topo.Problem.load(tmp_path / "p.json").fingerprint() == p.fingerprint()
    p.excluded[:, 3, :] = True
    check = topo.preflight(p)
    assert "no_common_body" in check["issues"] and "no_load_path" in check["issues"]
    result = topo.solid_design(p, p.solid_mask)
    assert result.density is None and result.report["status"] == "blocked_by_geometry"


@pytest.mark.parametrize("direction", ["+x", "-x", "+y", "-y", "+z", "-z"])
def test_a_reserved_patch_can_be_unreachable_through_an_earlier_layer(direction):
    d = topo.Box(6, 6, 6)
    p = topo.Problem(d, volume_fraction=1.)
    axis = AXES[direction[1]]
    p.fix(d.faces(direction[1] + "min"), preserve=True)
    p.force(d.faces(direction[1] + "max"), total=(0, 0, -1))
    p.self_supporting(direction)
    np.moveaxis(p.excluded, axis, 0)[2] = True
    assert not unsupported(~p.obstacle_mask, direction, p.obstacle_mask)[p.solid_mask].any()
    assert topo.preflight(p)["unreachable_reserved_cells"] == 36
    assert not unsupported(buildable(p), direction, p.obstacle_mask).any()


@pytest.mark.parametrize("up", [False, True])
def test_bridge_uses_faces_and_obeys_budget_and_keep(up):
    p = beam(fraction=0.75)
    if up:
        p.self_supporting("+z")
    p.excluded[0, 3, 0] = True
    rho = np.where(p.solid_mask, 1., 0.1)
    rho[0, 3, 0] = 0.
    original = rho.copy()
    candidate = topo.solid_design(p, rho)
    np.testing.assert_array_equal(original, rho)
    assert candidate.report["added_cells"] >= 4
    assert candidate.report["status"] == "grid_passed"
    assert candidate.density[p.solid_mask].all() and not candidate.density[p.obstacle_mask].any()
    assert candidate.density.sum() <= p.budget
    assert candidate.report["connectivity"]["components"] == 1
    assert candidate.report["connectivity"]["load_path"]
    if up:
        assert not unsupported(candidate.density, "+z", p.obstacle_mask).any()
    json.dumps(candidate.report, allow_nan=False)


def test_no_space_for_a_bridge_is_not_a_pass():
    p = beam(fraction=1/3)
    result = topo.solid_design(p, p.solid_mask)
    assert result.density is None and result.report["status"] == "blocked_by_geometry"
    assert result.report["preflight"]["minimum_bridge_cells"] == 4
    assert "insufficient_bridge_budget" in result.report["preflight"]["issues"]
    assert not result.report["attempts"]
    before = p.fingerprint()
    optimized = topo.optimize(p, topo.OptimizationSettings(use_gpu=False, maxloop=1))
    assert "insufficient_bridge_budget" in optimized.info["preflight"]["issues"]
    assert p.fingerprint() == before


def test_solid_limits_and_an_untouched_optimizer_result():
    p = beam(fraction=.7, case='down')
    p.force(p.domain.faces("xmax"), total=(0, 1, 0), case="extra")
    p.limit_displacement(1.)
    p.limit(lambda s: s.compliance("extra"), .5, name="work")
    r = topo.optimize(p, topo.OptimizationSettings(use_gpu=False, maxloop=2))
    before = r.density.copy()
    candidate = topo.solid_design(p, r)
    assert candidate.report["status"] == "grid_passed"
    assert all(i["value"] <= i["at_most"] for i in candidate.report["limits"])
    np.testing.assert_array_equal(r.density, before)
    assert "extra" in candidate.report["cases"]
    p.limit_displacement(1e-10)
    assert topo.solid_design(p, before).density is None
    with pytest.raises(ValueError, match="different problem"):
        topo.solid_design(p, r)


def test_reinforce_to_meet_displacement_and_respect_symmetry():
    p = beam(fraction=None)
    p.mirror("y")
    p.extrude("y")
    full = np.ones(p.domain.shape)
    cap = topo.summary(p, full)["design"]["largest_displacement"] * 1.001
    p.limit_displacement(cap)
    candidate = topo.solid_design(p, p.solid_mask.astype(float))
    assert candidate.density is not None
    assert candidate.report["attempts"][0]["status"] == "limits"
    assert candidate.report["limits"][0]["value"] <= cap
    np.testing.assert_array_equal(candidate.density[0], candidate.density[1])


def test_compare_saved_geometry_and_binary_limits_separately(tmp_path):
    p = beam()
    full = np.ones(p.domain.shape)
    cap = topo.summary(p, full)["design"]["largest_displacement"] * 1.01
    p.limit_displacement(cap)
    part = full.copy()
    part[0, 1:-1] = 0
    path = tmp_path / "thinner.stl"
    topo.export_stl(p, part, path)
    report = topo.evaluate(p, full, stl_path=path)
    assert report["limits"][-1]["met"]
    assert not report["stl_limits"][-1]["met"]
    assert report["stl_limits"] == topo.evaluate(p, path)["limits"]
    assert not topo.verification_summary(report, "converged")["limits_met"]


def test_enclosed_volume_checked_even_with_unchanged_cells(tmp_path):
    p = beam(fraction=1.)
    # Slightly lower the cap after sampling at the same centres.
    p.volume_fraction = .996
    report = topo.evaluate(p, box_file(tmp_path))
    assert not report["mesh_limits"][0]["met"]


def test_cell_faces_preserve_steps_axes_volume_and_origin(tmp_path):
    box = topo.Box(6, 2, 3, pitch=.5, origin=(6., -2., 4.))
    p = topo.Problem(box, volume_fraction=1.)
    p.fix(box.faces("xmin"))
    p.force(box.faces("xmax"), total=(0, 0, -1))
    field = np.ones(box.shape)
    field[:2, 2:6, -3:] = 0
    path = tmp_path / "steps.stl"
    mesh = topo.export_stl(p, field, path, cell_faces=True)
    np.testing.assert_allclose(mesh.bounds, box.bounds)
    assert mesh.volume == pytest.approx(field.sum() * .5**3)
    report = topo.evaluate(p, field, stl_path=path)
    assert report["stl"]["changed_cells"] == 0
    assert report["stl"]["mesh_volume"] == field.sum()
    with pytest.raises(FileExistsError):
        topo.export_stl(p, field, path, cell_faces=True)


@pytest.mark.parametrize("offset", [(1, 1, 0), (1, 1, 1)])
def test_cell_faces_reject_pinches_and_ambiguous_options(tmp_path, offset):
    p = beam()
    field = np.zeros(p.domain.shape)
    field[0, 0, 0] = field[offset] = 1
    path = tmp_path / "bad.stl"
    with pytest.raises(ValueError, match="Nonmanifold"):
        topo.export_stl(p, field, path, cell_faces=True)
    with pytest.raises(ValueError, match="incompatible"):
        topo.export_stl(p, field, path, cell_faces=True, smooth=True)
    with pytest.raises(ValueError, match="binary"):
        topo.export_stl(p, field * .9, path, cell_faces=True)
    assert not path.exists()


def test_repair_an_edge_inside_one_connected_body(tmp_path):
    p = beam()
    field = np.ones(p.domain.shape)
    field[0, 2, 0] = field[1, 2, 1] = 0.
    assert list(pinches(field.astype(bool)))
    candidate = topo.solid_design(p, field)
    assert candidate.report["original"]["components"] == 1
    assert candidate.report["added_cells"] == 1
    assert not list(pinches(candidate.density.astype(bool)))
    mesh = topo.export_stl(p, candidate.density, tmp_path / "edge.stl", cell_faces=True)
    assert mesh.volume == candidate.density.sum()


def test_pinches_are_symmetric_for_all_local_binary_patterns():
    for i in range(256):
        cells = np.unpackbits(np.uint8(i)).astype(bool).reshape(2, 2, 2)
        assert list(pinches(cells)) == list(pinches(~cells))


def test_same_frame_required_and_displacements_rechecked(tmp_path):
    path = box_file(tmp_path)
    for grids, error in [
        ([beam()], "at least two"),
        ([beam(), beam()], "decreasing"),
        ([beam(), beam(.5, total=-2.)], "changed"),
        ([beam(), beam(.5, .95)], "changed"),
    ]:
        with pytest.raises(ValueError, match=error):
            topo.mesh_study(path, grids)
    grids = [beam(), beam(.5)]
    for p in grids:
        p.limit_displacement(1.)
    result = topo.mesh_study(path, grids)
    assert result["status"] == "inconclusive"
    assert all(row["limits"][1]["margin"] > 0 for row in result["grids"])
    assert len(result["sha256"]) == 64
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("named", [False, True])
def test_refined_torque_retains_each_grid_without_certifying_equivalence(tmp_path, named):
    def loaded(h, torque=1.):
        b = topo.Box(6, 2, 2, pitch=h)
        p = topo.Problem(b, volume_fraction=1., material=topo.Material(2000, .3))
        p.fix(b.faces("xmin"), preserve=True)
        if named:
            p.force(b.faces("xmax"), total=(0, 0, -1), case="down")
        p.torque(b.faces("xmax"), (torque, 0, 0), case="all" if named else None)
        return p

    path = box_file(tmp_path)
    grids = [loaded(.5), loaded(.25)]
    saved = tmp_path / "torque.json"
    grids[1].save(saved)
    grids[1] = topo.Problem.load(saved)
    study = topo.mesh_study(path, grids, rtol=1)
    assert study["status"] == "inconclusive"
    assert study["unverified"] == ["torque_distribution"]
    assert all(row["cases"]["down" if named else "load"]["deflection"] > 0 for row in study["grids"])
    with pytest.raises(ValueError, match="changed"):
        topo.mesh_study(path, [grids[0], loaded(.25, -1.)])


def test_torque_cannot_mask_a_redistributed_force(tmp_path):
    grids = [beam(.5), beam(.25)]
    p = grids[1]
    face = p.domain.faces("xmax")
    # Concentrate the same resultant at the centre, keeping its moment.
    weights = face.weights * np.where((face.nodes[:, 1:] == 4).all(axis=1), 2., 1.)
    patch = topo.Surface(face.nodes, weights, face.normals, face.cells, pitch=.25)
    p.force(face, total=(0, 0, 1))
    p.force(patch, total=(0, 0, -1))
    for p in grids:
        p.torque(p.domain.faces("xmax"), (1, 0, 0))
    with pytest.raises(ValueError, match="load distribution changed"):
        topo.mesh_study(box_file(tmp_path), grids)


def test_common_and_case_torques_on_one_face(tmp_path):
    grids = []
    for h in (.5, .25):
        b = topo.Box(6, 2, 2, pitch=h)
        p = topo.Problem(b, volume_fraction=1.)
        p.fix(b.faces("xmin"))
        p.torque(b.faces("xmax"), (1, 0, 0), case="all")
        p.torque(b.faces("xmax"), (.3, 0, 0), case="turn")
        grids.append(p)
    study = topo.mesh_study(box_file(tmp_path), grids)
    assert study["status"] == "inconclusive"
    assert study["unverified"] == ["torque_distribution"]


@pytest.mark.parametrize("force", [(0, 1e6, 1e6), (1e6, 0, 5e5)])
def test_large_load_cancellation_on_refinement(tmp_path, force):
    mesh = trimesh.creation.box((1000., 1000., 1000.))
    mesh.apply_translation((500, 500, 500))
    path = tmp_path / "cube.stl"
    mesh.export(path)
    grids = []
    for n in (3, 6):
        b = topo.Box(1000, 1000, 1000, pitch=1000 / n)
        p = topo.Problem(b, volume_fraction=1.)
        p.fix(b.faces("xmin"))
        p.force(b.faces("xmax"), total=force)
        grids.append(p)
    study = topo.mesh_study(path, grids, rtol=1)
    if force[0] == 0:
        assert all(abs(p.resultant()[1][0]) < 1e-9 for p in grids)
        assert study["unverified"] == []
    else:
        assert study["unverified"] == ["resultant_roundoff"]
        assert study["status"] == "inconclusive"
    grids[1].force(grids[1].domain.faces("xmax"), total=tuple(-2 * x for x in force))
    with pytest.raises(ValueError, match="resultant or moment changed"):
        topo.mesh_study(path, grids)


def test_refined_custom_limit_keeps_values_and_requires_same_cap(tmp_path):
    def limited(h, cap=1.):
        p = beam(h)
        height = np.arange(p.fixed_dofs.shape[2]) * h
        lever = np.zeros(p.fixed_dofs.shape)
        lever[:, -1, :, 0] = height - height.mean()
        lever /= (lever[..., 0] * (height - height.mean())).sum()

        def tilt(state):
            slope = (lever * state.displacement()).sum()
            return slope**2, state.derivative(2 * slope * lever)

        p.limit(tilt, cap, name="tilt")
        return p

    path = box_file(tmp_path)
    study = topo.mesh_study(path, [limited(1.), limited(.5)], rtol=1)
    assert study["status"] == "inconclusive"
    assert study["unverified"] == ["custom_functions"]
    assert all(row["limits"][1]["name"] == "tilt" and row["limits"][1]["value"] > 0 for row in study["grids"])
    with pytest.raises(ValueError, match="changed"):
        topo.mesh_study(path, [limited(1.), limited(.5, .5)])


def test_support_pads_that_only_appear_connected_on_the_coarse_grid(tmp_path):
    grids = []
    for h in (1., .5):
        b = topo.Box(6, 2, 2, pitch=h)
        p = topo.Problem(b, volume_fraction=1.)
        x = (np.indices(b.shape)[1] + .5) * h
        p.fix(b.faces("zmin", where=(x < 2) | (x > 3)))
        p.force(b.faces("zmax"), total=(0, 0, -1))
        grids.append(p)
    study = topo.mesh_study(box_file(tmp_path), grids, rtol=1)
    assert study["status"] == "inconclusive"
    assert study["unverified"] == ["support_components"]
    assert all(row["cases"] for row in study["grids"])


def test_independent_assembly_on_a_small_grid(tmp_path):
    pytest.importorskip("skfem")
    problems = [beam(case="down"), beam(.5, case="down")]
    for p in problems:
        p.force(p.domain.faces("xmax"), total=(0, 1, 0), case="load_2")
        p.limit_displacement(.5, where=p.domain.faces("xmax"), direction="+y", case="load_2")
        p.limit_displacement(1., where="load")
        p.limit_displacement(2.)
    row = topo.mesh_study(box_file(tmp_path), problems, independent=True)["grids"][0]
    assert row["independent"]["load_2"]["passed"]
    assert len(row["independent"]["load_2"]["limits"]) == 3
    assert len(row["independent"]["down"]["limits"]) == 2


def test_mesh_cannot_pass_a_broken_mirror_rule(tmp_path):
    p, fine = beam(), beam(.5)
    for problem in (p, fine):
        problem.mirror("y")
    part = np.ones(p.domain.shape)
    part[0, 1, 1] = 0
    path = tmp_path / "asymmetric.stl"
    topo.export_stl(p, part, path, cell_faces=True)
    study = topo.mesh_study(path, [p, fine])
    assert study["status"] == "invalid_geometry"
    assert all("mirror_y" in r["flags"] for r in study["grids"])


def test_small_changes_across_a_bound_do_not_pass():
    def row(value):
        limit = dict(name="tip", value=value, at_most=1., met=True, margin=1. - value)
        return dict(cases={"case": dict(compliance=1., deflection=1., largest_displacement=value)},
                    sampled_volume=1., volume_error=0., limits=[limit])
    assert _verdict([row(.9999), row(1.0001)], .001) == "inconclusive"
    assert _verdict([row(.99), row(.9901)], .001) == "consistent"
    assert _verdict([row(1.01), row(1.0101)], .001) == "failed"


def test_mesh_checks_unconstrained_deflection_with_self_weight():
    # For unit weight per volume the measured deflection is work / volume.
    # Neither small change alone exceeds the spread limit, but their ratio does.
    def row(work, volume):
        response = dict(compliance=work, deflection=work / volume, largest_displacement=2.)
        return dict(cases={"gravity": response}, sampled_volume=volume, volume_error=volume - 1., limits=[])

    assert _verdict([row(1., 1.), row(1.0008, .9992)], .001) == "inconclusive"


def test_float32_volume_roundoff_cannot_decide_a_cap(tmp_path):
    grids = []
    for pitch in (.1, .05):
        box = topo.Box(.6, .2, .2, pitch=pitch)
        p = topo.Problem(box, volume_fraction=1., material=topo.Material(2000., 0.))
        p.fix(box.faces("xmin"))
        p.force(box.faces("xmax"), total=(1., 0, 0))
        grids.append(p)
    path = tmp_path / "decimal.stl"
    topo.export_stl(grids[0], np.ones(grids[0].domain.shape), path, cell_faces=True)
    study = topo.mesh_study(path, grids)
    for row in study["grids"]:
        mesh = row["limits"][-1]
        assert mesh["met"] and -1e-6 < mesh["margin"] < 0
    assert study["status"] == "inconclusive"


def test_thin_bridges_and_wrong_supports_are_not_accepted(tmp_path):
    p = beam(fraction=.55)
    p.min_thickness(2.)
    rho = p.solid_mask.astype(float)
    rho[0, 1:-1, 0] = 1.
    result = topo.solid_design(p, rho)
    assert result.density is None
    assert any(t["status"] == "thickness" for t in result.report["attempts"])
    fine = beam(.5)
    fine.fixed_dofs[1:-1, 0, 1:-1] = False
    with pytest.raises(ValueError, match="supports"):
        topo.mesh_study(box_file(tmp_path), [beam(), fine])


def test_repeated_missed_slot_is_not_a_convergence_result(tmp_path):
    # Both grids miss the same cut at their cell centres.
    box = trimesh.creation.box((6., 2., 2.))
    box.apply_translation((3., 1., 1.))
    slot = trimesh.creation.box((.44, 3., 2.))
    slot.apply_translation((2., 1., 1.1))
    path = tmp_path / "slot.stl"
    box.difference(slot, engine="manifold").export(path)
    ps = [beam(), beam(.5)]
    for p in ps:
        p.material = topo.Material(2000., 0.)
        p.nodal_forces[:] = p.nodal_forces[..., [2, 1, 0]]
    study = topo.mesh_study(path, ps)
    assert all(row["volume_error"] > .02 for row in study["grids"])
    assert study["status"] == "inconclusive"


def test_displacement_reserve_is_stricter_than_the_preserved_cap():
    p = beam(fraction=None)
    full = np.ones(p.domain.shape)
    value = topo.summary(p, full)["design"]["largest_displacement"]
    p.limit_displacement(1.01 * value)
    assert topo.solid_design(p, full).density is not None
    reserved = topo.solid_design(p, full, displacement_margin=.1)
    assert reserved.density is None
    limit = reserved.report["attempts"][0]["limits"][0]
    assert limit["met"] and limit["design_cap"] == .9 * limit["at_most"]
    assert limit["at_most"] == p._limits[0]["at_most"]


def test_changed_result_limits_are_rejected():
    p = beam()
    p.limit_displacement(5.)
    result = topo.optimize(p, topo.OptimizationSettings(maxloop=1, use_gpu=False))
    result.info["limits"][0]["met"] = not result.info["limits"][0]["met"]
    with pytest.raises(ValueError, match="changed"):
        topo.evaluate(p, result)


def test_external_field_with_a_passing_binary_can_still_fail():
    p = beam(fraction=None)
    full = np.ones(p.domain.shape)
    full_tip = topo.summary(p, full)["design"]["largest_displacement"]
    p.limit_displacement(1.005 * full_tip)
    rho = np.where(p.solid_mask, 1., .995)
    report = topo.evaluate(p, rho)
    assert report["limits"][0]["met"]
    assert set(report.failed_limits) == {"physical_limits"}
    assert not topo.verification_summary(report, "converged")["verified"]


def test_different_stl_cannot_erase_physical_limits_of_another_case(tmp_path):
    b = topo.Box(3, 3, 1)
    p = topo.Problem(b, volume_fraction=.5, material=topo.Material(2000, .3))
    p.fix(b.faces("xmin"))
    y = np.indices(b.shape)[0]
    for case, row in [("a", 0), ("b", 2)]:
        p.force(b.faces("xmax", where=y == row), total=(0, 0, -1), case=case, preserve=False)
    p.limit_displacement(1e6)
    rho = (y == 0).astype(float)
    path = tmp_path / "other.stl"
    topo.export_stl(p, (y == 2).astype(float), path, cell_faces=True)
    alone = topo.evaluate(p, rho, matrix_free=False)
    together = topo.evaluate(p, rho, stl_path=path, matrix_free=False)
    assert together["cases"]["a"]["stl"]["status"] == "disconnected"
    assert together["cases"]["b"]["binary"]["status"] == "disconnected"
    assert all(limit["value"] is None for limit in together["limits"])
    assert together["physical_limits"] == alone["physical_limits"]
    assert all(limit["value"] is not None for limit in together["physical_limits"])


def test_nonfinite_user_limits_cannot_pass():
    p = beam()
    p.limit(lambda s: (-np.inf, np.zeros(p.domain.shape)), 1., name="bad")
    with pytest.raises(ValueError, match="Nonfinite"):
        topo.solid_design(p, np.ones(p.domain.shape))


def test_weak_secondary_case_counts_in_verification():
    p = beam(case="primary")
    p.force(p.domain.faces("xmax"), total=(0, 0.1, 0), case="secondary")
    report = topo.evaluate(p, np.ones(p.domain.shape))
    report["cases"]["secondary"]["physical"] = {"status": "solve_failed", "compliance": None}
    assert not topo.verification_summary(report, "converged")["reanalysis_passed"]
    report["cases"]["secondary"]["binary"]["load_path"] = False
    assert not topo.verification_summary(report, "converged")["geometry_passed"]


def test_gravity_alone_needs_a_restraint_against_rotation():
    p = topo.Problem(topo.Box(4, 2, 2), volume_fraction=.25,
                     material=topo.Material(2000., .3, density=1.2))
    p.fixed_dofs[0, 0, :, :] = True
    p.fixed_dofs[1, 0, 2, :] = True
    p.gravity("-x")
    field = np.zeros(p.domain.shape)
    field[0, :, 0] = 1.
    report = topo.evaluate(p, field)
    assert report["binary"]["unanchored_cells"] == 4
    assert report["binary"]["status"] == "disconnected"
    assert "binary.unanchored_cells" in report["flags"]
    assert not topo.verification_summary(report, "converged")["verified"]
