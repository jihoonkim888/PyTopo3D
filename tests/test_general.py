"""Problems beyond one load and one volume: responses, gradients, goals and limits."""

import json
import warnings

import numpy as np
import pytest

import pytopo3d as topo
from pytopo3d.core.general import Model

STEEL = topo.Material(2000.0, 0.3, density=7.85)


def arm(volume_fraction=0.4, *, size=(16, 6, 6), pitch=2.0, material=topo.Material(2000.0, 0.3)):
    p = topo.Problem(topo.Box(*(n * pitch for n in size), pitch=pitch), volume_fraction=volume_fraction, material=material)
    p.fix(p.domain.faces("xmin"))
    return p


def two_loads(volume_fraction=0.4, **options):
    p = arm(volume_fraction, **options)
    p.force(p.domain.faces("xmax"), total=(0, 0, -10), case="down")
    p.force(p.domain.faces("xmax"), total=(0, 6, 0), case="side")
    return p


def quick(**options):
    return topo.OptimizationSettings(rmin=1.5, **options)


@pytest.mark.parametrize("ratio, expected", [(1.0, True), (1.01, False)])
def test_verification_checks_limits_even_below_screening_threshold(ratio, expected):
    problem = arm(None, size=(5, 3, 3), pitch=1.0)
    problem.force(problem.domain.faces("xmax"), total=(0, 0, -10))
    full = np.ones(problem.domain.shape)
    displacement = topo.summary(problem, full)["design"]["largest_displacement"]
    problem.limit_displacement(displacement / ratio)
    report = topo.evaluate(problem, full)
    assert report["flags"] == []
    assert report["limits"][0]["met"] is expected
    check = topo.verification_summary(report, "converged")
    assert check["geometry_passed"] and check["reanalysis_passed"]
    assert check["limits_met"] is expected
    assert check["verified"] is expected


@pytest.mark.parametrize("extra_limit", [False, True])
@pytest.mark.parametrize("ratio, expected", [(1.0005, True), (1.005, False)])
def test_volume_limit_is_independent_of_other_limits(extra_limit, ratio, expected):
    problem = arm(1 / ratio, size=(5, 3, 3), pitch=1.0)
    problem.force(problem.domain.faces("xmax"), total=(0, 0, -10))
    if extra_limit:
        problem.limit_displacement(1e6)
    field = np.full(problem.domain.shape, 0.99)
    field[problem.solid_mask] = 1.0
    report = topo.evaluate(problem, field)
    assert report["flags"] == []
    assert topo.verification_summary(report, "converged")["verified"] is expected
    assert report["physical_limits"][0]["met"]
    assert report["limits"][0]["name"] == "volume"
    assert report["limits"][0]["met"] is expected


def test_a_physical_limit_cannot_be_overruled_by_a_passing_binary_check():
    problem = arm(None, size=(5, 3, 3), pitch=1.0)
    problem.force(problem.domain.faces("xmax"), total=(0, 0, -10))
    full = np.ones(problem.domain.shape)
    upper = topo.summary(problem, full)["design"]["largest_displacement"] * 1.01
    problem.limit_displacement(upper)
    # A very slightly gray density passes the screens and becomes a full box at 0.5.
    field = full * 0.995
    field[problem.solid_mask] = 1.0
    limits = Model(problem, quick()).report(field, 3.0)[2]
    info = dict(stop_reason="converged", penal=3.0, projection_beta=0.0, limits=limits)
    design = topo.Result(problem, field, info, quick(), problem.fingerprint())
    report = topo.evaluate(problem, design)
    assert report["flags"] == []
    assert report["limits"][0]["met"] and not report["physical_limits"][0]["met"]
    assert not report["verification"]["verified"]


def test_disconnected_solid_is_not_verified_after_convergence():
    problem = arm(None, size=(5, 3, 3), pitch=1.0)
    problem.force(problem.domain.faces("xmax"), total=(0, 0, -10))
    cells = np.ones(problem.domain.shape)
    cells[:, 2, :] = 0
    report = topo.evaluate(problem, cells)
    check = topo.verification_summary(report, "converged")
    assert not check["geometry_passed"] and not check["verified"]


# Responses ------------------------------------------------------------------------


def check_gradient(problem, function, *, cases=8, power=3.0, matrix_free=True, tolerance=2e-6, use_gpu=False,
                   cuda_fused_cg=False):
    """A response of a random design against central differences."""
    model = Model(problem, topo.OptimizationSettings(
        rmin=1.0, matrix_free=matrix_free, use_gpu=use_gpu, cuda_fused_cg=cuda_fused_cg,
        cuda_solver_fallback=not cuda_fused_cg,
    ))
    from pytopo3d.core.general import State

    rng = np.random.default_rng(1)
    rho = np.where(problem.obstacle_mask, 0.0, rng.uniform(0.3, 1.0, problem.domain.shape))
    value = lambda r: function(State(model, r, power, {}))
    base, gradient = value(rho)
    gradient = np.broadcast_to(gradient, rho.shape)
    for i in map(tuple, rng.choice(np.argwhere(~problem.obstacle_mask), cases, replace=False)):
        up, down = rho.copy(), rho.copy()
        up[i] += 1e-4
        down[i] -= 1e-4
        slope = (value(up)[0] - value(down)[0]) / 2e-4
        assert gradient[i] == pytest.approx(slope, abs=tolerance * np.abs(gradient).max() + 1e-7 * abs(base))
    return base


@pytest.fixture(scope="module")
def small():
    p = arm(size=(6, 4, 5), material=STEEL)
    p.force(p.domain.faces("xmax"), total=(1, 2, -10))
    p.gravity("-z", acceleration=2e6)  # as heavy as the load
    return p


@pytest.mark.parametrize("matrix_free", [True, False])
def test_compliance_deflection_and_largest_displacement(small, matrix_free):
    check_gradient(small, lambda s: s.compliance(), matrix_free=matrix_free)
    check_gradient(small, lambda s: s.deflection(), matrix_free=matrix_free)
    check_gradient(small, lambda s: s.largest_displacement(), matrix_free=matrix_free, tolerance=1e-5)


@pytest.mark.parametrize("direction", [None, (0, 0, -1), (1.0, 2.0, 0.5)])
def test_displacement_of_a_surface(small, direction):
    side = small.domain.faces("ymax")
    small._limits.clear()
    small.limit_displacement(1.0, where=side, direction=direction)
    share, way = small._limits[0]["share"], small._limits[0].get("direction")
    small._limits.clear()
    assert share.sum() == pytest.approx(1)
    check_gradient(small, lambda s: s._surface_displacement(share, way))


def test_your_own_function_of_the_displacements(small):
    def stretch(state):
        """Sum of the fourth powers of all displacements, and their part in the density."""
        u = state.displacement()
        return (u**4).sum() + state.density.sum(), state.derivative(4 * u**3) + 1

    check_gradient(small, stretch)


def test_sag_is_the_mean_along_the_load():
    p = arm()
    p.force(p.domain.faces("xmax"), total=(0, 0, -10))
    model = Model(p, quick())
    from pytopo3d.core.general import State

    state = State(model, np.ones(p.domain.shape), 1.0, {})
    face = p.domain.faces("xmax")
    u = state.displacement()[tuple(face.nodes[:, [1, 0, 2]].T)]
    assert state.deflection()[0] == pytest.approx(-(face.weights / face.area) @ u[:, 2], rel=1e-9)
    assert state.compliance()[0] == pytest.approx(10 * state.deflection()[0], rel=1e-9)
    # The largest displacement is that of a corner of the end. The smooth one comes close.
    farthest = np.linalg.norm(state.displacement(), axis=-1).max()
    assert state._farthest() == farthest and 1 < state.largest_displacement()[0] / farthest < 1.6
    assert farthest == pytest.approx(topo.summary(p, np.ones(p.domain.shape))["design"]["largest_displacement"], rel=1e-6)


def test_what_a_function_gets_is_its_own():
    p = arm()
    p.force(p.domain.faces("xmax"), total=(0, 0, -10))
    from pytopo3d.core.general import State

    state = State(Model(p, quick()), np.ones(p.domain.shape), 3.0, {})
    before = state.compliance()[0]
    for field in (state.displacement(), state.forces(), state.density):
        field *= 0
    assert state.compliance()[0] == before and state.density.all()


# Loads ----------------------------------------------------------------------------


def test_own_weight_adds_up():
    p = arm(size=(6, 4, 5), pitch=5.0, material=STEEL)
    p.gravity("-y")
    f = p._own_weight(np.ones(p.domain.shape))
    # 120 cells of 0.125 cm³ steel weigh 117.75 g.
    np.testing.assert_allclose(f.sum(axis=(0, 1, 2)), [0, -0.11775 * 9.80665, 0], atol=1e-12)
    single = np.zeros(p.domain.shape)
    single[1, 2, 3] = 0.5
    corners = np.argwhere(p._own_weight(single)[..., 1])
    np.testing.assert_array_equal(corners.min(0), [1, 2, 3])
    np.testing.assert_array_equal(corners.max(0), [2, 3, 4])


@pytest.mark.parametrize("unit,scale", [("mm", 1.0), ("cm", 0.1), ("m", 0.001)])
def test_weight_does_not_depend_on_the_unit(unit, scale):
    p = topo.Problem(topo.Box(10 * scale, 10 * scale, 10 * scale, pitch=5 * scale, unit=unit), volume_fraction=0.5, material=STEEL)
    p.gravity()
    total = p._weight_per_volume * (10 * scale) ** 3
    np.testing.assert_allclose(total, [0, 0, -7.85e-3 * 9.80665], rtol=1e-12)


def test_a_slender_beam_sags_under_its_own_weight_as_in_the_textbook():
    """q L^4 / (8 E I) at the tip of a cantilever, plus shear. Eight cells over the height."""
    p = arm(1.0, size=(80, 4, 8), pitch=1.0, material=topo.Material(2000.0, 0.0, density=7.85))
    p.gravity(acceleration=1e4)
    model = Model(p, quick())
    from pytopo3d.core.general import State

    u = State(model, np.ones(p.domain.shape), 1.0, {}).displacement()
    q = -p._weight_per_volume[2] * 4 * 8
    bending, shear = q * 80**4 / (8 * 2000 * 4 * 8**3 / 12), q * 80**2 / 2 / (1000 * 4 * 8 * 5 / 6)
    assert -u[:, -1, 4, 2].mean() == pytest.approx(bending + shear, rel=0.01)


def test_torque_is_exact_and_twists_a_shaft_as_in_the_textbook():
    r, length = 8, 48
    y, x = np.mgrid[: 2 * r, : 2 * r] + 0.5
    disc = np.hypot(x - r, y - r) <= r
    p = topo.Problem(topo.Grid(np.repeat(disc[..., None], length, 2)), volume_fraction=1.0)
    p.fix(p.domain.faces("zmin"))
    p.torque(p.domain.faces("zmax"), (0, 0, 3.0))
    force, moment = p.resultant()
    np.testing.assert_allclose(force, 0, atol=1e-12)
    np.testing.assert_allclose(moment, [0, 0, 3], atol=1e-12)
    p.limit_displacement(1e9)
    from pytopo3d.core.general import State

    u = State(Model(p, quick()), np.where(p.domain.inside, 1.0, 0.0), 1.0, {}).displacement()
    # Rotation of two sections away from both ends, from the displacement at the rim.
    angle = lambda k: (u[r, 2 * r, k, 1] - u[r, 0, k, 1]) / (2 * r)
    twist = (angle(40) - angle(8)) / 32
    shear = 1 / (2 * 1.3)
    polar = (disc * ((x - r) ** 2 + (y - r) ** 2 + 1 / 6)).sum()
    assert twist == pytest.approx(3 / (shear * polar), rel=0.05)


def test_torque_about_any_axis():
    p = arm(size=(6, 4, 5))
    p.torque(p.domain.faces("xmax"), (3.0, -2.0, 1.0))
    centre = p.domain.faces("xmax").centroid
    force, moment = p.resultant(about=centre)
    np.testing.assert_allclose(force, 0, atol=1e-12)
    np.testing.assert_allclose(moment, [3, -2, 1], atol=1e-12)


def test_the_size_of_a_load():
    p = arm()
    tip = p.domain.faces("xmax")
    p.force(tip, total=(3, 0, 0), case="a")
    p.force(tip, total=(0, 4, 0), case="a")  # the same surface, so one force of 5
    p.force(p.domain.faces("zmax"), total=(0, 0, 2), case="a")
    p.pressure(tip, 0.5, case="b")
    assert p._load_size("a") == pytest.approx(7) and p._load_size("b") == pytest.approx(0.5 * 144)
    p.force(tip, total=(1, 0, 0), case="all")  # adds to the force on the same surface
    assert p._load_size("a") == pytest.approx(np.hypot(4, 4) + 2)
    p._load_cases["b"][:] = 0
    p._load_cases["b"][0, -1, 0] = [0, 0, 9]  # written by hand
    assert p._load_size("b") == pytest.approx(10)


def test_the_size_of_a_load_after_edits_and_from_a_file(tmp_path):
    p = arm()
    tip = p.domain.faces("xmax")
    p.force(tip, total=(0, 0, -10))
    p.nodal_forces[:] = 0
    p.force(tip, total=(0, 0, -20))
    assert p._load_size("load") == pytest.approx(20)
    p.nodal_forces *= 2
    p.force(tip, total=(0, 0, 10))
    assert p._load_size("load") == pytest.approx(50)  # it cannot know that the two overlap
    q = arm()
    q.force(q.domain.faces("xmax"), total=(3, 0, 0))
    q.force(q.domain.faces("xmax"), total=(0, 4, 0))
    q.save(tmp_path / "one.json")
    assert topo.Problem.load(tmp_path / "one.json")._load_size("load") == q._load_size("load") == pytest.approx(5)


def test_opposing_loads_on_one_surface_cancel():
    p, q = arm(), arm()
    for problem in (p, q):
        tip = problem.domain.faces("xmax")
        problem.pressure(tip, 1.0, case="b")
        problem.torque(tip, (5, 0, 0), case="t")
    p.nodal_forces[:] = 0
    p._load_cases.clear()
    p._applied.clear()
    p.pressure(tip, 2.0, case="all")
    p.pressure(tip, -1.0, case="b")
    assert p._load_size("b") == pytest.approx(q._load_size("b")) == pytest.approx(144)
    p.torque(tip, (10, 0, 0), case="t")
    p.pressure(tip, -2.0, case="t")
    p.torque(tip, (-5, 0, 0), case="t")
    assert p._load_size("t") == pytest.approx(q._load_size("t"))


def test_a_constant_load_on_the_same_surface_counts_once():
    """The motor pulls down on the arm that lifts. Both ways to write it are the same problem."""
    values = []
    for motor in ("all", "flight"):
        p = arm()
        tip = p.domain.faces("xmax")
        p.force(tip, total=(0, 0, 10), case="flight")
        p.force(tip, total=(0, 0, -4), case=motor)
        values.append(Model(p, quick()).report(np.ones(p.domain.shape), 1.0)[1]["flight"]["deflection"])
        assert values[-1] == pytest.approx(topo.summary(p, np.ones(p.domain.shape))["design"]["cases"]["flight"]["deflection"])
    assert values[0] == pytest.approx(values[1])


def test_cases_have_names_or_none_has():
    p = arm()
    tip = p.domain.faces("xmax")
    p.force(tip, total=(0, 0, 1))
    with pytest.raises(ValueError, match="no case"):
        p.force(tip, total=(0, 1, 0), case="side")
    p = arm()
    p.force(tip, total=(0, 0, 1), case="up")
    with pytest.raises(ValueError, match="name a case"):
        p.force(tip, total=(0, 1, 0))
    p.force(tip, total=(1, 0, 0), case="all")
    p.pressure(tip, 1.0, case="press")
    assert list(p.cases) == ["up", "press"]
    np.testing.assert_allclose(p.resultant(case="up")[0], [1, 0, 1])
    with pytest.raises(ValueError, match="one of the cases: up, press"):
        p.resultant()


def test_a_load_without_a_case_stays_one(tmp_path):
    """Also after another load that always acts, and in a file."""
    p = arm()
    tip = p.domain.faces("xmax")
    p.force(tip, total=(0, 0, 1))
    p.save(tmp_path / "beam.json")
    p.force(tip, total=(0, 0, 1), case="all")
    for problem in (p, topo.Problem.load(tmp_path / "beam.json")):
        with pytest.raises(ValueError, match="no case"):
            problem.force(problem.domain.faces("xmax"), total=(0, 1, 0), case="side")


# Goals and limits -------------------------------------------------------------------


def test_one_load_gives_the_design_of_the_classic_loop():
    """A limit that never matters sends the same problem through the other optimizer.

    Both can end in different local minima. In this case they do not.
    """
    p = arm(size=(30, 4, 15))
    p.force(p.domain.faces("xmax"), total=(0, 0, -10))
    classic = topo.optimize(p, quick())
    p.limit_displacement(1e6)
    general = topo.optimize(p, quick())
    assert classic.info.get("update") is None and general.info["update"] == "MMA"
    assert general.info["compliance"] == pytest.approx(classic.info["compliance"], rel=0.01)
    assert general.info["volume_fraction"] == pytest.approx(0.4, abs=1e-3)


@pytest.fixture(scope="module")
def worst():
    p = two_loads()
    return p, topo.optimize(p, quick())


def test_the_worst_case_ends_level(worst):
    p, result = worst
    moves = {k: c["deflection"] for k, c in result.info["cases"].items()}
    assert result.info["stop_reason"] in ("converged", "settled")
    assert moves["down"] == pytest.approx(moves["side"], rel=0.01)
    # No design for one of the loads alone does better in its worst case.
    for case in ("down", "side"):
        single = two_loads()
        single._load_cases = {case: single._load_cases[case]}
        rho = topo.optimize(single, quick()).density
        other = Model(p, quick()).report(rho, 3.0)[1]
        assert max(c["deflection"] for c in other.values()) > 1.05 * max(moves.values())


def test_the_sum_is_smaller_when_it_is_the_goal(worst):
    p, result = worst
    total = lambda r: sum(c["compliance"] for c in r.info["cases"].values())
    q = two_loads()
    q.combine_cases("sum")
    summed = topo.optimize(q, quick())
    assert summed.info["objective"] == pytest.approx(total(summed), rel=1e-9)
    assert total(summed) < total(result)
    q.combine_cases("sum", side=20)
    heavy = topo.optimize(q, quick())
    assert heavy.info["cases"]["side"]["compliance"] < summed.info["cases"]["side"]["compliance"]


def test_the_lightest_design_meets_both_limits(worst):
    p, result = worst
    moves = {k: c["deflection"] for k, c in result.info["cases"].items()}
    q = two_loads(None)
    q.limit_displacement(moves["down"], where="load", case="down")
    q.limit_displacement(moves["side"], where="load", case="side")
    light = topo.optimize(q, quick())
    for limit in light.info["limits"]:
        assert limit["met"] and limit["value"] == pytest.approx(limit["at_most"], rel=2e-3)
    # The stiffest design at 40% and the lightest at its displacement are the same task, up to local minima.
    assert light.info["objective"] == light.info["volume_fraction"] == pytest.approx(0.4, rel=0.06)


@pytest.mark.parametrize("sharp", [False, True])
def test_no_point_moves_further_than_the_limit(sharp):
    """Under a torque the mean along the load says little about the ends of the arm."""
    p = arm(None)
    tip = p.domain.faces("xmax")
    p.force(tip, total=(0, 0, -10), case="down")
    p.torque(tip, (40, 0, 0), case="turn")
    p.limit_displacement(0.3)
    light = topo.optimize(p, quick(projection=sharp, continuation_interval=15))
    largest = [case["largest_displacement"] for case in light.info["cases"].values()]
    # The thinned copy can hold back a design of few cells, which then stays below its limit.
    assert (0.7 if sharp else 0.997) * 0.3 < max(largest) <= 0.3 * 1.001
    assert [limit["value"] for limit in light.info["limits"]] == largest and all(li["met"] for li in light.info["limits"])
    assert light.info["cases"]["turn"]["deflection"] < 0.8 * light.info["cases"]["turn"]["largest_displacement"]


def test_a_light_design_does_not_leave_its_load_behind():
    """Neither printed upright nor with a load that reserves nothing."""
    space = topo.Box(40, 15, 30, pitch=2.5)
    end = np.zeros(space.shape, bool)
    end[:, -3:] = True
    for upright in (True, False):
        p = topo.Problem(space, material=topo.Material(2000.0, 0.3))
        p.fix(space.faces("xmin"))
        p.force(space.faces("zmax", where=end), total=(0, 0, -10), preserve=upright)
        full = topo.summary(p, np.ones(space.shape))["design"]["largest_displacement"]
        p.limit_displacement(5 * full)
        if upright:
            p.self_supporting("+z")
        result = topo.optimize(p, quick(projection=True, continuation_interval=15, maxloop=250))
        assert result.info["cases"]["load"]["deflection"] <= result.info["cases"]["load"]["largest_displacement"] <= 5.01 * full
        assert result.info["volume_fraction"] > 1.5 * p.solid_mask.mean()


def test_the_best_design_within_the_limits_comes_back():
    """A run that is cut off outside of its limits returns an earlier design that met them."""
    check_best_design(use_gpu=False)


def check_best_design(use_gpu):
    p = arm(None)
    p.force(p.domain.faces("xmax"), total=(0, 0, -10))
    p.limit_displacement(0.3, where="load")
    states = []
    full = topo.optimize(p, quick(maxloop=60, use_gpu=use_gpu), callback=lambda s: states.append(s))
    outside = [s["iteration"] for s in states if s["violation"] > 1e-3]
    met = [s["iteration"] for s in states if s["violation"] <= 1e-3]
    cut = next(n for n in outside if met and n > met[0])
    short = topo.optimize(p, quick(maxloop=cut, save_history=True, use_gpu=use_gpu))
    assert short.info["stop_reason"] == "maxloop" and short.info["iterations"] == cut
    best = min((s for s in states[:cut] if s["violation"] <= 1e-3), key=lambda s: s["objective"])
    assert short.info["returned_update"] == best["iteration"] < cut
    np.testing.assert_allclose(short.density, np.where(p.solid_mask, 1.0, best["density"]), atol=1e-9)
    np.testing.assert_array_equal(short.info["density_history"][-1], short.density)
    for name in ("objective", "compliance"):
        assert short.info[f"{name}_history"][-1] == pytest.approx(short.info[name], rel=1e-6)
    for name in ("iteration", "change", "stable_steps"):
        assert short.info[f"{name}_history"][-1] == best[name]
    assert short.info["limits"][0]["met"] and full.info["returned_update"] == full.info["iterations"]


def test_a_history_ends_with_the_result_and_changes_nothing():
    for rule in ("self_supporting", "min_thickness"):
        p = arm(0.3, size=(12, 4, 8))
        p.force(p.domain.faces("xmax"), total=(0, 0, -10))
        getattr(p, rule)(*(("+z",) if rule == "self_supporting" else (4,)))
        kept, plain = (
            topo.optimize(p, quick(projection=True, continuation_interval=8, maxloop=60, save_history=s)) for s in (True, False)
        )
        np.testing.assert_array_equal(kept.density, plain.density)
        np.testing.assert_array_equal(kept.info["density_history"][-1], kept.density)
        assert kept.info["objective_history"][-1] == pytest.approx(kept.info["objective"], rel=1e-9)


@pytest.mark.parametrize("beta", [None, 4.0])
def test_the_limits_count_for_the_design_that_comes_back(beta):
    """A deck that hardly anything carries gives way while the solver looks. The result has all of it."""
    p = topo.Problem(topo.Box(8, 4, 6), material=STEEL)
    p.fix(p.domain.faces("zmin"))
    p.preserve(p.domain.faces("zmax"))
    p.gravity()
    p.self_supporting("+z")
    p.limit_displacement(1e-6)
    model = Model(p, quick(projection=beta is not None))
    x = np.where(model.shaping.free, np.random.default_rng(0).uniform(0.3, 0.6, p.domain.shape), 0.0)
    now = model(x, beta, 3.0)
    assert (now.rho[p.solid_mask] < 0.99).any()
    limit = model.report(model.shaping.finish(now.rho), 3.0)[2][0]
    assert now.violation == pytest.approx(limit["value"] / limit["at_most"] - 1, rel=1e-5)


def test_a_design_between_two_exact_looks_comes_back_too():
    """With a projection the loop only estimates four of five updates. One of them may be the one."""
    check_intermediate_design(use_gpu=False)


def check_intermediate_design(use_gpu):
    p = topo.Problem(topo.Box(1, 1, 1), volume_fraction=0.3)
    p.fix(p.domain.faces("xmin"))
    for case in ("a", "b"):
        p.force(p.domain.faces("xmax"), total=(1, 0, 0), case=case, preserve=False)
    full = Model(p, topo.OptimizationSettings(rmin=1)).report(np.ones((1, 1, 1)), 1.0)[1]["a"]["deflection"]
    p.limit_displacement(20 * full, where="load")
    info = topo.optimize(p, topo.OptimizationSettings(
        rmin=1, penal=1, projection=True, projection_beta=8, beta_continuation=False, penal_continuation=False, maxloop=2,
        use_gpu=use_gpu,
    ), initial_guess=np.full((1, 1, 1), 0.3)).info
    assert info["returned_update"] == 1 and all(limit["met"] for limit in info["limits"])


def test_the_estimate_of_a_design_does_not_lag_behind_its_bound():
    """The bound of the thinned copy can move in small steps. Where the design itself is does not depend on them."""
    p = arm(None)
    p.force(p.domain.faces("xmax"), total=(0, 0, -10))
    p.limit_displacement(0.3)
    model = Model(p, quick(projection=True))
    model.limits[0].pace = 0.05
    x = np.where(model.shaping.free, 0.6, 0.0)
    measured = model(x, 8.0, 3.0).violation
    assert model(x, 8.0, 3.0, fresh=False).violation == pytest.approx(measured, rel=1e-6)


def within(problem, settings, states):
    """Whether the design of each state meets all limits, measured apart from the run."""
    model = Model(problem, settings)
    limits = [model.report(model.shaping.finish(s["density"]), s["penal"])[2] for s in states]
    return [all(limit["met"] for limit in of_one) for of_one in limits]


@pytest.mark.parametrize(("size", "room", "sharp", "cuts"), [
    ((10, 3, 8), 5, True, (17, 21, 26)),  # one that met the limit did not seem to
    ((10, 4, 8), 3, False, (17, 21, 26)),  # one that only seemed to meet it is lighter
    ((8, 3, 8), 2, False, (35, 40)),  # one that only seems to meet it is lighter by less than 0.1%
])
def test_a_run_that_is_cut_off_keeps_a_design_that_met_the_limits(size, room, sharp, cuts):
    """Between two comparisons the loop only estimates where a design is. Only the design itself counts."""
    check_cut_off(size, room, sharp, cuts, use_gpu=False)


def check_cut_off(size, room, sharp, cuts, *, use_gpu):
    box = topo.Box(*size)
    p = topo.Problem(box, material=topo.Material(2000.0, 0.3))
    p.fix(box.faces("xmin"))
    p.force(box.faces("xmax"), total=(0, 0, -10))
    p.limit_displacement(room * topo.summary(p, np.ones(box.shape))["design"]["largest_displacement"])
    if not sharp:
        p.self_supporting("+z")  # all else as it is by default
    settings = dict(projection=True, projection_beta=8.0, beta_continuation=False) if sharp else {}

    def run(n, **options):
        cfg = topo.OptimizationSettings(maxloop=n, use_gpu=use_gpu, **settings)
        return topo.optimize(p, cfg, **options)

    states = []
    run(cuts[0], callback=states.append)
    assert any(within(p, topo.OptimizationSettings(**settings), states[:-1]))
    for n in cuts:
        assert run(n).info["limits"][0]["met"]


def test_a_light_design_that_only_seems_to_miss_a_limit_counts():
    """The estimate is off by a few tenths of a percent. That must not cost a run its lightest design."""
    box = topo.Box(14, 3, 12)
    end = box.faces("zmax", where=np.indices(box.shape)[1] >= 11)
    p = topo.Problem(box, material=topo.Material(2000.0, 0.3))
    p.fix(box.faces("xmin"))
    p.force(end, total=(0, 0, -10), case="down")
    p.force(end, total=(0, 6, 0), case="side")
    for name, case in topo.summary(p, np.ones(box.shape))["design"]["cases"].items():
        p.limit_displacement(3 * case["largest_displacement"], case=name)
    p.self_supporting("+z")
    settings, states = topo.OptimizationSettings(maxloop=30), []
    info = topo.optimize(p, settings, callback=states.append).info
    met = within(p, settings, states)
    assert not met[-1] and all(limit["met"] for limit in info["limits"])
    assert info["objective"] <= 1.01 * min(s["objective"] for s, ok in zip(states, met) if ok)


def test_forces_that_cancel_move_nothing():
    """The first design hangs in balance. Its derivative is zero, not undefined."""
    p = topo.Problem(topo.Box(1, 1, 1), volume_fraction=0.5, material=STEEL)
    p.fix(p.domain.faces("zmin"))
    p.gravity()
    weight = -p._own_weight(np.ones((1, 1, 1)))[..., 2].sum()
    p.force(p.domain.faces("zmax"), total=(0, 0, weight / 4), preserve=False)
    p.limit_displacement(1)
    assert topo.optimize(p, topo.OptimizationSettings(rmin=1, maxloop=2)).info["limits"][1]["met"]
    state = Model(p, topo.OptimizationSettings(rmin=1))(np.full((1, 1, 1), 0.5), None, 3.0).state
    assert not state.derivative(np.zeros(p.fixed_dofs.shape)).any()


def test_nothing_but_its_own_weight():
    """An even start has no solid cell yet, so a limit looks at every place."""
    p = arm(0.4, material=STEEL)
    p.gravity()
    p.limit_displacement(1.0)
    assert topo.optimize(p, quick(maxloop=3)).info["limits"][1]["value"] > 0
    p.volume_fraction = None
    with pytest.raises(ValueError, match="the lightest design is an empty one"):
        topo.optimize(p, quick(maxloop=3))
    p.preserve(p.domain.faces("zmax"))
    assert topo.optimize(p, quick(maxloop=3)).density[p.solid_mask].all()


def test_a_face_between_two_planes_of_the_grid_does_not_forbid_a_limit():
    """Its load pulls on the nodes behind it, and no node moves as far as the face itself."""
    p = arm(None, size=(4, 2, 2), pitch=1.0)
    end = p.domain.faces("xmax")
    behind = end.nodes - [1, 0, 0]
    face = topo.Surface(
        np.vstack([end.nodes, behind]), np.concatenate([1.4 * end.weights, -0.4 * end.weights]),
        np.vstack([end.normals] * 2), end.cells,
    )
    p.force(face, total=(10, 0, 0))
    full = Model(p, quick()).report(np.ones(p.domain.shape), 3.0)[1]["load"]
    assert full["deflection"] > 1.06 * full["largest_displacement"]
    p.limit_displacement(1.05 * full["largest_displacement"])
    assert topo.optimize(p, quick(maxloop=3)).info["stop_reason"] == "maxloop"


def test_a_limited_surface_stays_in_the_design():
    p = arm(None)
    p.force(p.domain.faces("xmax"), total=(0, 0, -10))
    lamp = p.domain.faces("zmax", where=np.indices(p.domain.shape)[1] >= 13)
    p.limit_displacement(1.0, where=lamp)
    assert p.solid_mask[lamp.cells].all()
    free = arm(None)
    free.limit_displacement(1.0, where=lamp, preserve=False)
    assert not free.solid_mask.any()


def test_a_surface_can_move_less_with_less_material():
    """The full part is the stiffest along the load, not everywhere. The run has to try."""
    p = arm(None)
    p.force(p.domain.faces("xmax"), total=(0, 0, -10))
    lamp = p.domain.faces("zmax", where=np.indices(p.domain.shape)[1] >= 13)
    full = Model(p, quick())
    from pytopo3d.core.general import State

    p.limit_displacement(1.0, where=lamp)
    here = State(full, np.ones(p.domain.shape), 3.0, {})._surface_displacement(p._limits[0]["share"])[0]
    p._limits[0]["at_most"] = 0.9 * here
    with pytest.warns(UserWarning, match="does not meet"):
        topo.optimize(p, quick(maxloop=2))


def test_a_limit_on_a_surface_holds():
    p = arm(0.4)
    p.force(p.domain.faces("xmax"), total=(0, 0, -10))
    free = topo.optimize(p, quick())
    middle = np.zeros(p.domain.shape, bool)
    middle[:, 7:9] = True
    top = p.domain.faces("zmax", where=middle)
    share = np.zeros(p.fixed_dofs.shape[:3])
    np.add.at(share, tuple(top.nodes[:, [1, 0, 2]].T), top.weights / top.area)
    from pytopo3d.core.general import State

    p.limit_displacement(1e6)
    before = State(Model(p, quick()), free.density, 3.0, {})._surface_displacement(share)[0]
    p._limits.clear()
    p.limit_displacement(0.8 * before, where=top)
    held = topo.optimize(p, quick())
    limit = next(limit for limit in held.info["limits"] if "surface" in limit["name"])
    assert limit["met"] and limit["value"] == pytest.approx(0.8 * before, rel=2e-3)


def test_an_own_goal_and_an_own_limit():
    """The textbook problem, written as two functions."""
    p = arm(size=(30, 4, 15))
    p.force(p.domain.faces("xmax"), total=(0, 0, -10))
    classic = topo.optimize(p, quick())
    q = arm(None, size=(30, 4, 15))
    q.force(q.domain.faces("xmax"), total=(0, 0, -10))
    n = q.domain.inside.size
    q.minimize(lambda s: s.compliance(), name="compliance")
    q.limit(lambda s: (s.density.mean(), np.full(s.density.shape, 1 / n)), 0.4, name="share of material")
    own = topo.optimize(q, quick())
    assert own.info["goal"] == "compliance" and own.info["limits"][0]["name"] == "share of material"
    assert own.info["objective"] == pytest.approx(classic.info["compliance"], rel=0.01)
    assert own.info["limits"][0]["value"] == pytest.approx(0.4, abs=1e-3)


def test_an_own_function_must_return_a_pair():
    p = arm()
    p.force(p.domain.faces("xmax"), total=(0, 0, -10))
    p.minimize(lambda s: 3.0, name="half")
    with pytest.raises(TypeError, match="its gradient"):
        topo.optimize(p, quick())


def test_limits_that_cannot_be_met():
    p = two_loads(None)
    p.limit_displacement(1e-6)
    with pytest.raises(ValueError, match="Even the full part deflects"):
        topo.optimize(p, quick())
    p = two_loads(0.3)
    p.limit_displacement(1.0, case="down")
    full = Model(p, quick()).report(np.ones(p.domain.shape), 3.0)[1]["down"]["deflection"]
    p._limits.clear()
    p.limit_displacement(1.2 * full, where="load", case="down")
    with pytest.warns(UserWarning, match="does not meet"):
        result = topo.optimize(p, quick(gain_steps=20))
    assert result.info["stop_reason"] == "infeasible"
    assert [limit["met"] for limit in result.info["limits"]].count(False) >= 1


def test_heavy_parts_can_use_less_than_the_budget():
    p = arm(0.9, material=STEEL)
    p.gravity(acceleration=1e8)
    p.force(p.domain.faces("xmax"), total=(0, 0, -1))
    result = topo.optimize(p, quick(maxloop=150))
    assert result.info["volume_fraction"] < 0.85


# Rules for the shape ------------------------------------------------------------------


def test_mirror_and_extrude():
    p = two_loads()
    p.mirror("z")
    p.mirror("y")
    assert p._mirrored == "yz"
    rho = topo.optimize(p, quick(maxloop=30)).density
    np.testing.assert_allclose(rho, rho[::-1], atol=1e-12)
    np.testing.assert_allclose(rho, rho[:, :, ::-1], atol=1e-12)
    q = arm()
    q.force(q.domain.faces("xmax"), total=(0, 0, -10))
    q.extrude("y")
    rho = topo.optimize(q, quick(maxloop=30)).density
    np.testing.assert_allclose(rho, np.broadcast_to(rho[:1], rho.shape), atol=1e-12)


def test_rules_need_a_matching_design_space():
    p = arm()
    p.force(p.domain.faces("xmax"), total=(0, 0, -10))
    hole = np.zeros(p.domain.shape, bool)
    hole[0, 3, 2] = True
    p.exclude(hole)
    p.mirror("y")
    with pytest.raises(ValueError, match="mirror y"):
        p.validate()
    p._mirrored = ""
    p.extrude("y")
    with pytest.raises(ValueError, match="extrude along y"):
        p.validate()


def test_reserved_cells_come_to_rest_on_the_design():
    """The loaded pad hangs in the air at the top. The design has to grow up to it."""
    from pytopo3d.core.printing import unsupported

    p = arm(0.3, size=(18, 5, 10))
    far = np.zeros(p.domain.shape, bool)
    far[:, -3:] = True
    p.force(p.domain.faces("zmax", where=far), total=(0, 0, -10))
    p.self_supporting("+z")
    p.min_thickness(4)
    result = topo.optimize(p, quick())
    assert (result.density[p.solid_mask] == 1).all()
    assert not unsupported(result.density >= 0.5).any()


def test_a_thick_pad_is_carried_up_to_its_edges():
    from pytopo3d.core.printing import unsupported

    p = arm(0.3, size=(20, 6, 12))
    pad = np.zeros(p.domain.shape, bool)
    pad[:, -6:, -3:] = True
    p.preserve(pad)
    p.force(p.domain.faces("zmax", where=pad), total=(0, 0, -10))
    p.self_supporting("+z")
    result = topo.optimize(p, quick(projection=True, continuation_interval=15))
    assert not unsupported(result.density >= 0.5).any()


def test_reserved_cells_that_nothing_carries_are_named():
    """A deck that takes nearly all of the material cannot rest on the design as well."""
    p = topo.Problem(topo.Box(16, 6, 8), volume_fraction=0.16)
    foot = np.zeros(p.domain.shape, bool)
    foot[:, :2, 0] = True
    p.fix(p.domain.faces("zmin", where=foot))
    p.force(p.domain.faces("zmax"), total=(0, 0, -1))
    p.self_supporting("+z")
    with pytest.warns(UserWarning, match="Nothing carries .* reserved cells"):
        result = topo.optimize(p, quick(maxloop=60))
    assert result.info["volume_fraction"] <= 0.16 * 1.002
    assert result.info["limits"][0]["met"] and (result.density[p.solid_mask] == 1).all()


@pytest.mark.parametrize("up", ["+z", "-z"])
def test_a_part_that_ends_inside_its_last_layer_prints_both_ways(up):
    """31 mm at a pitch of 3 mm take eleven cells, and the last one has no material."""
    inside = np.ones((4, 12, 7), bool)
    inside[:, :, -1] = False
    p = topo.Problem(topo.Grid(inside, pitch=2.0), volume_fraction=0.4, material=topo.Material(2000.0, 0.3))
    p.fix(p.domain.faces("xmin"))
    p.preserve(p.domain.faces("xmin"))
    p.force(p.domain.faces("xmax"), total=(0, 0, -10))
    plain = topo.optimize(p, quick(maxloop=30)).info["compliance"]
    p.self_supporting(up)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # none of the reserved cells hangs
        assert topo.optimize(p, quick(maxloop=60)).info["compliance"] < 1.3 * plain


def test_rules_fit_a_part_that_ends_inside_its_last_layer():
    inside = np.ones((7, 10, 6), bool)
    inside[-1] = False
    p = topo.Problem(topo.Grid(inside), volume_fraction=0.4)
    p.fix(p.domain.faces("xmin"))
    p.force(p.domain.faces("xmax"), total=(0, 0, -1))
    for rule in ("mirror", "extrude"):
        getattr(p, rule)("y")
        rho = topo.optimize(p, quick(maxloop=5)).density
        np.testing.assert_allclose(rho[:-1], np.flip(rho[:-1], 0), atol=1e-9)
    inside[0, 3, 3] = False
    p = topo.Problem(topo.Grid(inside), volume_fraction=0.4)
    p.fix(p.domain.faces("xmin"))
    p.force(p.domain.faces("xmax"), total=(0, 0, -1))
    p.mirror("y")
    with pytest.raises(ValueError, match="a pitch that divides its size"):
        p.validate()


def test_a_self_supporting_design_needs_no_supports():
    from pytopo3d.core.printing import support_cells

    p = arm(0.3, size=(18, 5, 10))
    p.force(p.domain.faces("xmax", where=np.arange(10) < 2 * np.ones((5, 18, 10))), total=(0, 0, -10))
    plain = topo.optimize(p, quick())
    p.self_supporting("+z")
    printable = topo.optimize(p, quick())
    needed = [int(support_cells(r.density >= 0.5).sum()) for r in (plain, printable)]
    assert needed[0] > 50 and needed[1] == 0


# Files and bookkeeping -------------------------------------------------------------------


def test_everything_survives_a_file(tmp_path):
    p = two_loads(None, material=topo.Material(2000.0, 0.3, density=1.2, strength=50.0))
    p.force(p.domain.faces("xmax"), total=(1, 0, 0), case="all")
    p.gravity()
    p.limit_displacement(0.5)
    p.limit_displacement(0.4, case="side", where=p.domain.faces("zmax"), direction="+y", preserve=False)
    p.combine_cases("sum", side=2)
    p.mirror("z")
    p.self_supporting("-x")
    p.min_thickness(4)
    p.save(tmp_path / "part.json")
    assert json.loads((tmp_path / "part.json").read_text())["schema"] == "pytopo3d.problem/2"
    q = topo.Problem.load(tmp_path / "part.json")
    assert q.fingerprint() == p.fingerprint() and q._extras() == p._extras()
    np.testing.assert_array_equal(q._limits[1]["share"], p._limits[1]["share"])
    assert q.material == p.material and q.cases.keys() == p.cases.keys()
    q.limit_displacement(0.3)
    assert q.fingerprint() != p.fingerprint()


def test_a_file_with_an_unknown_entry_is_refused(tmp_path):
    p = two_loads(None, material=topo.Material(2000.0, 0.3, density=1.2))
    p.limit_displacement(0.5)
    p.save(tmp_path / "part.json")
    text = (tmp_path / "part.json").read_text()

    def load(change):
        meta = json.loads(text)
        change(meta)
        (tmp_path / "part.json").write_text(json.dumps(meta))
        return topo.Problem.load(tmp_path / "part.json")

    for change, name in (
        (lambda m: m.update(contact=[1]), "entry 'contact' in the problem file"),
        (lambda m: m["rules"].update(draft=2.0), "entry 'draft' in the rules"),
        (lambda m: m["material"].update(yield_strain=0.1), "entry 'yield_strain' in the material"),
        (lambda m: m["rules"]["limits"][0].update(share_of=1), "entry 'share_of' in the limits"),
        (lambda m: m["rules"]["limits"][0].update(kind="stress"), "kind 'stress' in the limits"),
        (lambda m: m["rules"].update(combine="mean"), "combine 'mean' in the rules"),
    ):
        with pytest.raises(ValueError, match=f"Unknown {name}"):
            load(change)
    assert load(lambda m: None).fingerprint() == p.fingerprint()


def test_classic_problems_keep_their_file_and_fingerprint(tmp_path):
    """The number was recorded with version 0.6.0."""
    p = topo.Problem(topo.Box(4, 3, 2), volume_fraction=0.5)
    p.fix(p.domain.faces("xmin"))
    p.force(p.domain.faces("xmax"), total=(0, 0, -1))
    assert p.fingerprint() == CLASSIC
    p.save(tmp_path / "classic.json")
    assert json.loads((tmp_path / "classic.json").read_text())["schema"] == "pytopo3d.problem/1"


CLASSIC = "cb3308f3bd634423654d38bfa66931d8763ca0875562f93f4c9b521d461f7e2e"


def test_functions_from_one_factory_are_different():
    def factory(weight):
        return lambda s: (weight * s.density.sum(), weight + 0 * s.density)

    marks = []
    for weight in (1.0, 2.0, 1.0):
        p = arm()
        p.force(p.domain.faces("xmax"), total=(0, 0, -10))
        p.limit(factory(weight), 5.0, name="mass")
        marks.append(p.fingerprint())
    assert marks[0] == marks[2] != marks[1]


def test_functions_are_told_apart_by_all_that_they_use():
    import functools

    class Share:
        def __init__(self, most):
            self.most = most

        def __call__(self, state):
            return self.most, 0 * state.density

        value = __call__

    def plain(state, most):
        return most, 0 * state.density

    def holding(thing):
        def share(state):
            return thing.area, 0 * state.density

        return share

    def mark(function):
        p = arm()
        p.force(p.domain.faces("xmax"), total=(0, 0, -10))
        p.limit(function, 1.0, name="share")
        return p.fingerprint()

    typed = [{}, {}]
    exec("def share(state): return state.deflection()", typed[0])
    exec("def share(state): return state.compliance()", typed[1])
    pairs = [
        (Share(1.0), Share(2.0)), (Share(1.0).value, Share(2.0).value), (typed[0]["share"], typed[1]["share"]),
        (functools.partial(plain, most=1.0), functools.partial(plain, most=2.0)),
        (holding(arm().domain.faces("xmin")), holding(arm(size=(16, 5, 6)).domain.faces("xmin"))),
    ]
    marks = [mark(f) for pair in pairs for f in pair]
    assert len(set(marks)) == len(marks)
    assert mark(Share(1.0)) == marks[0] and mark(holding(arm().domain.faces("xmin"))) == marks[-2]


def test_own_functions_are_part_of_the_problem_but_not_of_its_file(tmp_path):
    p = arm()
    p.force(p.domain.faces("xmax"), total=(0, 0, -10))
    before = p.fingerprint()
    p.minimize(lambda s: s.compliance(), name="compliance")
    assert p.fingerprint() != before
    with pytest.raises(ValueError, match="cannot be saved"):
        p.save(tmp_path / "own.json")


def test_history_and_callback():
    states = []
    p = two_loads()
    result = topo.optimize(p, quick(save_history=True, history_frequency=5, maxloop=12), callback=states.append)
    assert [s["iteration"] for s in states] == list(range(13))
    assert result.info["iteration_history"] == [0, 5, 10, 12]
    np.testing.assert_array_equal(result.info["density_history"][-1], result.density)
    assert states[-1]["objective"] == pytest.approx(result.info["objective"], rel=1e-9)
    assert result.info["stop_reason"] == "maxloop"


def test_starting_from_a_design():
    p = two_loads()
    first = topo.optimize(p, quick())
    p._load_cases["side"] *= 1.1
    again = topo.optimize(p, quick(), initial_guess=first.filtered_density)
    assert again.info["iterations"] < first.info["iterations"]
    assert again.info["initial_guess"]["obstacle_intrusions"] == 0


@pytest.mark.parametrize("bad", [{"rmin": -2}, {"penal": 0.5}, {"tolx": -1}, {"gain_tolerance": 5}, {"maxloop": 0}, {"rmin": True}])
def test_settings_are_checked_as_in_the_first_loop(bad):
    with pytest.raises(ValueError, match=next(iter(bad))):
        topo.optimize(two_loads(), topo.OptimizationSettings(**bad))


def test_assembled_gpu_is_refused():
    with pytest.raises(ValueError, match="matrix-free"):
        topo.optimize(two_loads(), topo.OptimizationSettings(use_gpu=True, matrix_free=False))


def test_mma_never_silently_falls_back_to_cpu(monkeypatch):
    from pytopo3d.core import optimizer
    monkeypatch.setattr(optimizer, "HAS_CUPY", False)
    with pytest.raises(RuntimeError, match="CuPy"):
        topo.optimize(two_loads(), topo.OptimizationSettings(use_gpu=True))


@pytest.mark.parametrize(
    "act,match",
    [
        (lambda p: p.limit_displacement(-1), "at_most"),
        (lambda p: p.limit_displacement(1, direction="+x"), "surface"),
        (lambda p: p.combine_cases("mean"), "combine_cases"),
        (lambda p: p.mirror("w"), "axes"),
        (lambda p: p.extrude("xy"), "one axis"),
        (lambda p: p.self_supporting("up"), "Choose one of"),
        (lambda p: p.min_thickness(3), "two cells"),
        (lambda p: p.gravity(), "density"),
        (lambda p: p.minimize(3), "function"),
        (lambda p: p.torque(p.domain.faces("xmax"), (0, 0, 0)), "zero"),
        (lambda p: p.limit(max, 1, name="volume"), "built-in"),
        (lambda p: p.resultant(case="lift"), "one of the cases: load"),
    ],
)
def test_clear_errors(act, match):
    with pytest.raises((ValueError, TypeError), match=match):
        act(arm())


def test_nothing_to_aim_for():
    p = arm(None)
    p.force(p.domain.faces("xmax"), total=(0, 0, -10))
    with pytest.raises(ValueError, match="volume_fraction, or limits"):
        topo.optimize(p)
    # Looking at the full part needs no goal.
    full = np.ones(p.domain.shape)
    assert topo.summary(p, full)["design"]["deflection"] > 0 and topo.evaluate(p, full)["binary"]["status"] == "solved"
    p.limit_displacement(1, case="missing")
    with pytest.raises(ValueError, match="no load case"):
        topo.optimize(p)


def test_no_warning_in_a_plain_run(worst):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        topo.optimize(two_loads(), quick(maxloop=3))


# Everything that reads a problem ----------------------------------------------------------


@pytest.fixture(scope="module")
def solved():
    p = two_loads(0.5, material=topo.Material(2000.0, 0.3, density=1.24))
    p.limit_displacement(10, case="side")
    p.gravity()
    return p, topo.optimize(p, quick(projection=True, continuation_interval=15))


def test_a_report_covers_every_case(solved):
    p, result = solved
    report = topo.evaluate(p, result)
    assert set(report["cases"]) == {"down", "side"}
    for name, case in report["cases"].items():
        assert case["physical"]["compliance"] == pytest.approx(result.info["cases"][name]["compliance"], rel=1e-6)
        assert case["binary"]["status"] == "solved"
    assert report["physical"]["compliance"] == max(c["physical"]["compliance"] for c in report["cases"].values())
    assert [limit["name"] for limit in report["limits"]] == ["volume", "largest displacement, side"]
    assert report["verification"]["optimization"] == result.info["stop_reason"]


def test_a_report_says_when_solid_cells_break_a_limit(solved):
    p, result = solved
    p._limits[0]["at_most"] = 1e-6
    try:
        density = result.density.copy()
        report = topo.evaluate(p, density)
        assert "binary.limits" in report["flags"]
        assert not [limit for limit in report["limits"] if "side" in limit["name"]][0]["met"]
    finally:
        p._limits[0]["at_most"] = 10.0


def test_a_report_names_a_single_case_too():
    p = arm()
    p.force(p.domain.faces("xmax"), total=(0, 0, -10), case="only")
    assert set(topo.evaluate(p, np.ones(p.domain.shape))["cases"]) == {"only"}


def test_limits_of_a_design_that_falls_apart(solved):
    p, _ = solved
    broken = np.where(p.solid_mask, 1.0, 0.3)
    report = topo.evaluate(p, broken)
    assert report["binary"]["status"] == "disconnected" and "binary.limits" in report["flags"]
    assert all(limit["value"] is None and not limit["met"] for limit in report["limits"])


def test_the_assessment_works_out_a_weight():
    p = arm(0.5, material=topo.Material(1000.0, 0.3, density=2.0))
    p.gravity("-y")
    rho = np.full(p.domain.shape, 0.5)
    alone = dict(volfrac=0.5, fixed_dofs=p.fixed_dofs, young_modulus=1000.0, pitch=2.0, solid_mask=p.solid_mask)
    report = topo.assess_design(rho, body_force=(0, -2e-6 * 9.80665, 0), **alone)
    expected = topo.evaluate(p, rho)["physical"]["compliance"]
    assert report["physical"]["compliance"] == pytest.approx(expected, rel=1e-9) and expected > 0
    for bad, message in (((0, 0), "three"), ((0, 0, np.inf), "three")):
        with pytest.raises(ValueError, match=message):
            topo.assess_design(rho, body_force=bad, **alone)
    with pytest.raises(ValueError, match="nodal_forces"):
        topo.assess_design(rho, volfrac=0.5, body_force=(0, 0, -1), force_field=np.zeros((*rho.shape, 3)))


def test_own_weight_in_a_report_is_that_of_each_field():
    p = arm(0.5, material=STEEL)
    p.gravity(acceleration=1e6)
    half = np.full(p.domain.shape, 0.5)
    report = topo.evaluate(p, half, penal=1.0)
    # The cells at the threshold count as full. They are twice as heavy and twice as stiff.
    assert report["binary"]["compliance"] == pytest.approx(2 * report["physical"]["compliance"], rel=1e-6)


def test_an_stl_is_checked_against_the_limits(tmp_path):
    p = arm(None)
    p.force(p.domain.faces("xmax"), total=(0, 0, -10))
    p.limit_displacement(1e-6)
    full = topo.voxel_to_stl(np.ones(p.domain.shape), smooth_mesh=False)
    full.apply_scale(p.domain.pitch)
    full.export(tmp_path / "full.stl")
    report = topo.evaluate(p, tmp_path / "full.stl")
    assert report["flags"] == ["stl.limits"] and report["limits"][0]["value"] > 1e-6
    p._limits[0]["at_most"] = 1.0
    assert topo.evaluate(p, tmp_path / "full.stl")["flags"] == []


def test_gravity_follows_the_material():
    p = arm(0.5, material=topo.materials["PLA"])
    p.gravity()
    light = p._own_weight(np.ones(p.domain.shape)).sum()
    p.material = topo.materials["steel S235"]
    assert p._own_weight(np.ones(p.domain.shape)).sum() == pytest.approx(light * 7.85 / 1.24)


# A steel bar of 100 x 20 x 20 mm under 1 kN, four cells high. The textbook gives 0.119 mm.
FACTOR, SAG = 3.885155417547574, 0.11629072656536092


@pytest.mark.parametrize("unit,scale", [("mm", 1.0), ("cm", 0.1), ("m", 0.001)])
def test_listed_materials_fit_any_unit(unit, scale):
    box = topo.Box(100 * scale, 20 * scale, 20 * scale, pitch=5 * scale, unit=unit)
    p = topo.Problem(box, volume_fraction=1.0, material=topo.materials["steel S235"])
    p.fix(box.faces("xmin"))
    p.force(box.faces("xmax"), total=(0, 0, -1000))
    found = topo.summary(p, np.ones(box.shape))["design"]
    assert found["safety_factor"] == pytest.approx(FACTOR, rel=1e-6)
    assert found["deflection"] / scale == pytest.approx(SAG, rel=1e-6)
    assert found["weight_g"] == pytest.approx(314)


def test_cells_that_touch_at_an_edge_carry_and_at_a_corner_do_not():
    for shift, carried in ((0, True), (3, False)):
        p = arm(0.5, size=(12, 6, 6))
        design = np.zeros(p.domain.shape)
        design[:3, :6, :3] = 1
        design[shift : shift + 3, 6:, 3:] = 1
        p.force(p.domain.faces("xmax", where=design == 1), total=(0, 0, -10))
        summary = topo.summary(p, design)
        assert ("deflection" in summary["design"]) == carried
        assert ("touch only along an edge" in str(summary)) == carried
        assert ("does not carry" in str(summary)) != carried
    heavy = arm(0.5, material=STEEL)
    heavy.gravity()
    loose = np.zeros(heavy.domain.shape)
    loose[2, 5, 2] = loose[2, 9, 2] = 1
    assert "does not carry" in str(topo.summary(heavy, loose))


def test_loose_pieces_do_not_hide_the_result():
    """A crumb in the air has a weight that nothing carries. A saved part leaves it out."""
    p = arm(0.5, material=STEEL)
    p.force(p.domain.faces("xmax"), total=(0, 0, -10))
    p.gravity()
    design = np.ones(p.domain.shape)
    design[1:4, 8:11, 1:4] = 0
    whole = topo.summary(p, design)["design"]
    design[2, 9, 2] = 1
    with_crumb = topo.summary(p, design)["design"]
    assert with_crumb["deflection"] == pytest.approx(whole["deflection"], rel=1e-9)
    assert with_crumb["largest_stress"] == pytest.approx(whole["largest_stress"], rel=1e-9)
    assert topo.stress(p, design)[2, 9, 2] == topo.stress(p, np.where(design == 1, design, 0))[2, 9, 2]


def test_one_case_that_is_not_carried_leaves_the_others():
    p = arm(0.5)
    tip = p.domain.faces("xmax")
    p.force(tip, total=(0, 0, -10), case="down")
    far = np.zeros(p.domain.shape, bool)
    far[:, 12:14] = True
    p.force(p.domain.faces("zmax", where=far), total=(0, 0, -5), case="top")
    design = np.ones(p.domain.shape)
    design[:, 11:15, 3:] = 0
    design[:, 12:14, 5] = 1  # hangs in the air below the second load
    summary = topo.summary(p, design)
    assert summary["design"]["cases"]["down"]["deflection"] > 0 and summary["design"]["cases"]["top"] == {}
    assert "does not carry the load of top" in str(summary)
    assert topo.evaluate(p, design)["hardest_case"] == "top"


def test_no_sag_for_loads_that_pull_apart():
    p = arm(0.5)
    p.force(p.domain.faces("xmax"), total=(0, 0, -10))
    middle = np.zeros(p.domain.shape, bool)
    middle[:, 7:9] = True
    p.force(p.domain.faces("zmax", where=middle), total=(0, 0, 3))
    assert "deflection" not in topo.summary(p, np.ones(p.domain.shape))["design"]


def test_a_light_design_is_compared_with_its_own_volume():
    p = arm(None)
    p.force(p.domain.faces("xmax"), total=(0, 0, -10))
    p.limit_displacement(0.5, where="load")
    result = topo.optimize(p, quick(projection=True, continuation_interval=10, maxloop=80))
    report = topo.evaluate(p, result)
    assert "physical.volume" not in report["flags"]
    assert report["target_fraction"] == pytest.approx(result.info["volume_fraction"])


def test_a_summary_covers_every_case(solved):
    p, result = solved
    summary = topo.summary(p, result, g_per_cm3=1.24)
    assert set(summary["design"]["cases"]) == {"down", "side"}
    text = str(summary)
    # Sideways the weight points elsewhere than the load, so there is no deflection along one direction.
    assert text.index("\ndown\ndeflection under load") < text.index("\nside\nlargest displacement") < text.index("Displacements")
    assert "The largest stress, in case " in text
    one = arm(0.5)
    one.force(one.domain.faces("xmax"), total=(0, 0, -10))
    assert "cases" not in topo.summary(one, np.ones(one.domain.shape))["design"]


def test_too_little_volume_for_the_thickness_is_reported():
    for volume in (0.2, 0.4):  # one bar of 3 x 3 cells takes 33%
        p = arm(volume, size=(17, 3, 9))
        p.force(p.domain.faces("xmax"), total=(0, 0, -10))
        p.min_thickness(6)
        with pytest.warns(UserWarning, match="too small for branches of 6 mm"):
            topo.optimize(p, quick(continuation_interval=10))


def test_a_summary_says_that_a_run_was_cut_short():
    p = two_loads()
    result = topo.optimize(p, quick(maxloop=3))
    assert "stopped after 3 updates" in str(result.summary())
    assert "stopped after" not in str(topo.summary(p, result.density))


def test_a_picture_shows_the_loads_of_every_case(solved, tmp_path):
    p, result = solved
    drawing = topo.draw(p, result)
    assert "2 loads" in repr(drawing)
    drawing.save(tmp_path / "arm.png")
    r = two_loads()
    r.force(r.domain.faces("zmax"), total=(0, 0, -1), case="all")
    assert "3 loads" in repr(topo.draw(r))
    from pytopo3d.drawing.conditions import read

    for name, ways in (("down", [[0, 0, -1]]), ("side", [[0, 0, -1], [0, 1, 0]])):
        shown = read(r, name).loads
        found = np.unique(np.concatenate([load.directions for load in shown]).round(6), axis=0)
        np.testing.assert_array_equal(found, ways)
    assert repr(topo.draw(r, case="side")).count("case side: 2 loads") == 1
    with pytest.raises(ValueError, match="one of the cases"):
        topo.draw(r, case="up")
    r.minimize(lambda s: s.compliance(), name="work")
    assert "work in" in repr(topo.draw(r))
    q = arm(0.5, material=STEEL)
    q.gravity()
    assert "own weight" in repr(topo.draw(q))
