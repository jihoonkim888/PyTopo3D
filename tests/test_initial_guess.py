"""Starting from another design: the first state, its record and the limits of the input."""

import hashlib
import json
import warnings
from dataclasses import replace

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter
from scipy.optimize import brentq

import pytopo3d as topo
from pytopo3d.core import physical
from pytopo3d.core.optimizer import OptimizationError, _boundary, _evaluator
from pytopo3d.core.physical import DensityMap, project, unproject

GRID = dict(nelx=7, nely=5, nelz=3, penal=3.0, disp_thres=0.5)
SHAPE = (5, 7, 3)
SHARP = dict(projection=True, beta_continuation=False)


def masks():
    """One obstacle and one pad, both away from the default loaded edge."""
    obstacle, solid = np.zeros(SHAPE, bool), np.zeros(SHAPE, bool)
    obstacle[1:3, 3, 1] = True
    solid[4, 1:3, 2] = True
    return obstacle, solid


def solve(*args, **kwargs):
    """Return the density, info, every state and the package's warnings for this run."""
    states = []
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        rho, info = topo.top3d(*args, return_info=True, callback=states.append, **kwargs)
    notes = [str(w.message) for w in seen if w.category is UserWarning]
    return rho, info, states, [n for n in notes if not n.startswith("PyTopo3D 0.8.0 selects CPU or CUDA")]


def linear_filter(obstacle, solid, radius):
    """Dense F = M D^-1 H M from the cell centers, in C order."""
    centers = np.indices(solid.shape).reshape(3, -1).T
    H = np.maximum(0.0, radius - np.linalg.norm(centers[:, None] - centers[None], axis=2))
    rows = H @ (~solid).ravel()
    free = ~(obstacle | solid).ravel()
    return np.divide(H, rows[:, None], where=free[:, None], out=np.zeros_like(H)) * free


def first_density(guess, obstacle, solid, radius, volfrac, beta):
    """The documented steps, without the package's filter, projection or bisection."""
    F = linear_filter(obstacle, solid, radius)
    free = ~(obstacle | solid).ravel()
    d = guess.ravel() * free
    x = d.copy()
    for _ in range(20):
        x = np.clip(x + F.T @ (d - F @ x), 0, 1) * free
    budget = volfrac * (~obstacle).sum()
    x = (0.95 * x + 0.05 * (budget - solid.sum()) / free.sum()) * free

    def density(x):
        f = F @ x
        if beta:
            f = (np.tanh(beta / 2) + np.tanh(beta * (f - 0.5))) / (2 * np.tanh(beta / 2))
        return np.where(solid.ravel(), 1.0, f * ~obstacle.ravel())

    scale = 1.0
    if density(x).sum() > budget:
        scale = brentq(lambda s: density(s * x).sum() - budget, 0, 1, xtol=1e-15)
    return density(scale * x).reshape(guess.shape), scale


@pytest.mark.parametrize("beta", [0, 1, 16])
@pytest.mark.parametrize("volfrac,peak,scaled", [(0.35, 1.0, True), (0.6, 0.5, False)])
def test_first_state_against_dense_reference(beta, volfrac, peak, scaled):
    obstacle, pad = masks()
    solid = topo.resolve_solid_mask(SHAPE, solid_mask=pad, obstacle_mask=obstacle)
    guess = peak * np.random.default_rng(3).random(SHAPE) ** 0.5
    opts = dict(SHARP, projection_beta=beta) if beta else {}
    _, info, states, _ = solve(
        **GRID, volfrac=volfrac, rmin=2.3, maxloop=1, obstacle_mask=obstacle, solid_mask=pad,
        initial_guess=guess, **opts,
    )
    expected, scale = first_density(guess, obstacle, solid, 2.3, volfrac, beta)
    assert (scale < 1) == scaled
    np.testing.assert_allclose(states[0]["density"], expected, rtol=0, atol=1e-10)
    record = info["initial_guess"]
    assert record["scale"] == pytest.approx(scale, rel=1e-9)
    assert record["volume_fraction"] == pytest.approx(expected.sum() / (~obstacle).sum())
    assert record["input_volume_fraction"] == pytest.approx(guess[~obstacle].mean())


def test_matching_reduces_the_filter_residual():
    obstacle, pad = masks()
    _, _, ndof, force, free, _ = _boundary(7, 5, 3, obstacle, None, None, pad)
    ev, _ = _evaluator(SHAPE, 2.3, obstacle, pad, ndof, force, free, False)
    mapping = DensityMap(ev.H, ev.Hs, ev.obstacle_mask, pad, np)
    F = linear_filter(obstacle, pad, 2.3)
    rng = np.random.default_rng(5)
    # A reachable field has zero residual at its own design variables.
    layout = (F @ (rng.random(pad.size) > 0.5)).reshape(SHAPE)
    errors = []
    for steps in (0, 5, 20, 100):
        x = mapping.unfilter(layout, steps)
        assert x.min() >= 0 and x.max() <= 1 and not x[obstacle | pad].any()
        errors.append(np.linalg.norm(F @ x.ravel() - layout.ravel()))
    assert errors[0] > errors[1] > errors[2] > errors[3]
    assert errors[2] < 0.6 * errors[0]
    # The step length is safe while the squared norm of F stays below two.
    assert np.linalg.norm(F, 2) ** 2 < 1.2


@pytest.mark.parametrize("sharp", [{}, SHARP])
def test_values_on_masks_have_no_effect(sharp):
    obstacle, pad = masks()
    fixed = topo.resolve_solid_mask(SHAPE, solid_mask=pad, obstacle_mask=obstacle)
    case = dict(GRID, volfrac=0.4, rmin=1.9, maxloop=4, obstacle_mask=obstacle, solid_mask=pad, **sharp)
    rng = np.random.default_rng(8)
    guess = rng.random(SHAPE)
    runs = []
    for inside in (0.0, 1.0, rng.random(SHAPE)):
        changed = np.where(obstacle | fixed, inside, guess)
        rho, info, states, _ = solve(**case, initial_guess=changed)
        runs.append((rho, states))
        record = info["initial_guess"]
        assert record["obstacle_intrusions"] == np.count_nonzero(changed[obstacle])
        assert record["missing_solid_cells"] == np.count_nonzero(changed[fixed] != 1)
        assert not rho[obstacle].any() and (rho[fixed] == 1).all()
    for rho, states in runs[1:]:
        np.testing.assert_array_equal(states[0]["density"], runs[0][1][0]["density"])
        np.testing.assert_allclose(rho, runs[0][0], rtol=0, atol=1e-9)
        assert states[-1]["compliance"] == pytest.approx(runs[0][1][-1]["compliance"], rel=1e-9)


def test_state_zero_is_recorded_once_everywhere():
    p, settings = topo.benchmark("cantilever")
    settings = replace(settings, maxloop=3, save_history=True, history_frequency=2, **SHARP)
    guess = np.random.default_rng(2).random(p.domain.shape)
    states = []
    with pytest.warns(UserWarning, match="volume budget allows"):
        result = topo.optimize(p, settings, initial_guess=guess, callback=states.append)
    info, record, first = result.info, result.info["initial_guess"], states[0]
    np.testing.assert_array_equal(first["density"], info["density_history"][0])
    assert first["iteration"] == 0 and first["change"] is None
    assert first["volume_fraction"] == info["volume_history"][0] == record["volume_fraction"]
    assert first["compliance"] == info["compliance_history"][0]
    check = topo.evaluate(p, first["density"])
    assert check["physical"]["compliance"] == pytest.approx(first["compliance"], rel=1e-8)
    assert check["physical"]["volume_fraction"] == pytest.approx(record["volume_fraction"])
    # Identify the array that was passed, and count what evaluate() finds in it.
    assert record["sha256"] == hashlib.sha256(guess.tobytes()).hexdigest()
    raw = topo.evaluate(p, guess)["physical"]
    for key in ("obstacle_intrusions", "missing_solid_cells"):
        assert record[key] == raw[key]
    assert list(record) == ["sha256", "input_volume_fraction", "obstacle_intrusions",
                            "missing_solid_cells", "volume_fraction", "scale"]
    json.dumps({k: v for k, v in info.items() if k != "density_history"}, allow_nan=False)


@pytest.mark.parametrize("beta", [0, 1, 16])
def test_default_start_is_even(beta):
    # Without a filter or pads the even design holds the volume limit in every cell.
    opts = dict(SHARP, projection_beta=beta) if beta else {}
    case = dict(GRID, volfrac=0.4, rmin=1, maxloop=2, preserve_loads=False, **opts)
    a, info, states, notes = solve(**case)
    np.testing.assert_allclose(states[0]["density"], 0.4, rtol=0, atol=1e-12)
    assert info["initial_guess"] is None and not notes
    np.testing.assert_allclose(solve(**case, initial_guess=None)[0], a, rtol=0, atol=1e-9)


def test_array_layout_and_ownership():
    case = dict(GRID, volfrac=0.4, rmin=1.5, maxloop=2)
    guess = np.random.default_rng(4).random(SHAPE).astype(np.float32).astype(float)
    expected, _, states, _ = solve(**case, initial_guess=guess)
    first = states[0]["density"]
    padded = np.zeros((10, 7, 6))
    padded[::2, ::-1, 1::2] = guess
    frozen = guess.copy(order="F")
    frozen.setflags(write=False)
    for other in (frozen, padded[::2, ::-1, 1::2], guess.astype(np.float32), guess.tolist()):
        before = np.array(other)
        rho, info, states, _ = solve(**case, initial_guess=other)
        np.testing.assert_array_equal(states[0]["density"], first)
        np.testing.assert_allclose(rho, expected, rtol=0, atol=1e-9)
        np.testing.assert_array_equal(np.array(other), before)
        assert info["initial_guess"]["sha256"] == hashlib.sha256(before.tobytes()).hexdigest()
    cells = guess > 0.5
    a, b = (solve(**case, initial_guess=c)[2] for c in (cells, cells.astype(float)))
    np.testing.assert_array_equal(a[0]["density"], b[0]["density"])


def test_reject_invalid_guess():
    good = np.full(SHAPE, 0.4)
    case = dict(GRID, volfrac=0.4, rmin=1.5)
    for bad in (good.swapaxes(0, 1), good[..., 0], 0.4):
        with pytest.raises(ValueError, match=r"initial_guess.*\(5, 7, 3\)"):
            topo.top3d(**case, initial_guess=bad)
    for value in (np.nan, np.inf, -0.01, 1.01):
        bad = good.copy()
        bad[1, 2, 0] = value
        with pytest.raises(ValueError, match="density"):
            topo.top3d(**case, initial_guess=bad)
    with pytest.raises(ValueError, match="density"):
        topo.top3d(**case, initial_guess=good.astype(str))
    p, settings = topo.benchmark("mbb")
    with pytest.raises(TypeError, match="filtered_density"):
        topo.optimize(p, initial_guess=topo.optimize(p, replace(settings, maxloop=1)))


def test_full_budget():
    rho, info, states, notes = solve(
        **GRID, volfrac=1.0, rmin=1.8, initial_guess=np.random.default_rng(1).random(SHAPE)
    )
    assert info["stop_reason"] == "converged" and not notes
    assert info["initial_guess"]["scale"] == 1
    assert states[0]["volume_fraction"] < 0.7
    np.testing.assert_allclose(rho, 1.0, rtol=0, atol=1e-12)


@pytest.mark.parametrize("left", [0.0, 2e-12, 1e-3, 0.5])
def test_budget_left_beside_prescribed_cells(left):
    # The default load keeps five of the 105 cells.
    case = dict(GRID, volfrac=(5 + left) / 105, rmin=1.5, maxloop=2, initial_guess=np.ones(SHAPE))
    if left == 2e-12:
        with pytest.raises(OptimizationError, match="too little free material") as error:
            solve(**case)
        assert error.value.history["iterations"] == 0
        return
    rho, info, states, notes = solve(**case)
    assert rho.sum() <= 5 + left + 1e-9
    if left:
        assert "volume budget allows" in notes[0] and len(notes) == 1
        assert states[0]["density"].sum() == pytest.approx(5 + left)
        assert 0 < info["initial_guess"]["scale"] < 1
    else:
        # Nothing is free to move, so the run equals the one without a guess.
        assert info["fixed_design"] and info["iterations"] == 0
        assert info["initial_guess"] is None
        assert notes == ["Prescribed material uses the whole volume budget. "
                         "initial_guess has no effect."]
        np.testing.assert_array_equal(rho, solve(**dict(case, initial_guess=None))[0])


@pytest.mark.parametrize("name", ["unfilter", "__call__"])
def test_failure_before_state_zero(monkeypatch, name):
    def fail(*args):
        raise RuntimeError("filter failure")

    monkeypatch.setattr(DensityMap, name, fail)
    with pytest.raises(OptimizationError, match="state 0: filter failure") as error:
        solve(**GRID, volfrac=0.4, rmin=1.5, initial_guess=np.ones(SHAPE), save_history=True)
    assert error.value.history["stop_reason"] == "failed"
    assert error.value.history["density_history"] == []


@pytest.mark.parametrize("excess,warned", [(0.0199, False), (0.0201, True)])
def test_warn_when_the_first_state_exceeds_the_budget(excess, warned):
    # At rmin=1 the filter is the identity, so matching returns the array itself.
    even = (1 + excess - 0.05) * 0.4 / 0.95
    _, info, _, notes = solve(
        **GRID, volfrac=0.4, rmin=1, maxloop=1, preserve_loads=False,
        initial_guess=np.full(SHAPE, even),
    )
    assert info["initial_guess"]["scale"] == pytest.approx(1 / (1 + excess))
    assert info["initial_guess"]["volume_fraction"] == pytest.approx(0.4)
    assert len(notes) == warned and all("held 2.0% more free material" in n for n in notes)


def test_budget_boundaries_in_exact_arithmetic():
    # 25.5 cells against a budget of 25 is exactly 2%, which does not warn.
    even = np.full((4, 4, 4), 485 / 1216)
    assert (0.95 * even + 0.05 * 25 / 64).sum() == 25.5
    assert not solve(4, 4, 4, 25 / 64, 3, 1, 0.5, maxloop=1, preserve_loads=False,
                     initial_guess=even)[3]
    # One free cell of 1.8e-15 vanishes in a total of 104, but it can still grow.
    solid = np.ones(SHAPE, bool)
    solid[2, 3, 1] = False
    _, info, states, _ = solve(
        **GRID, volfrac=(104 + 1e-8) / 105, rmin=1, maxloop=1, preserve_loads=False,
        solid_mask=solid, initial_guess=np.zeros(SHAPE), **SHARP,
    )
    assert info["iterations"] == 1 and 0 < states[0]["density"][2, 3, 1] < 1e-14


@pytest.mark.parametrize("volfrac", [0.45, 0.6])
def test_warn_when_the_first_state_loses_half_of_the_material(volfrac):
    def kept(even):
        return project(0.95 * even + 0.05 * volfrac, 16, np)[0] / min(even, volfrac)

    limit = brentq(lambda v: kept(v) - 0.5, 0.3, 0.55)
    for even, warned in ((limit - 1e-3, True), (limit + 1e-3, False)):
        _, info, states, notes = solve(
            **GRID, volfrac=volfrac, rmin=1, maxloop=1, preserve_loads=False,
            initial_guess=np.full(SHAPE, even), **SHARP,
        )
        assert info["initial_guess"]["scale"] == 1
        assert states[0]["volume_fraction"] == pytest.approx(kept(even) * min(even, volfrac))
        assert len(notes) == warned and all("of the free material" in n for n in notes)


def test_prescribed_material_does_not_hide_a_lost_layout():
    # Pads take 71% of the budget. The rest of the guess lies below 0.5, so beta 16
    # removes it while the total volume stays above half of what was given.
    pad = np.zeros(SHAPE, bool)
    pad[:, :2] = True
    case = dict(GRID, volfrac=0.4, rmin=1.5, maxloop=1, preserve_loads=False, solid_mask=pad)
    guess = np.where(pad, 1.0, 0.3)
    _, info, _, notes = solve(**case, initial_guess=guess, **SHARP)
    record = info["initial_guess"]
    assert 0.5 < record["volume_fraction"] / 0.4 < 0.75
    assert len(notes) == 1 and "of the free material" in notes[0]
    assert float(notes[0].split("keeps ")[1].split("%")[0]) < 2
    # Without projection the same guess keeps all of it.
    assert not [n for n in solve(**case, initial_guess=guess)[3] if "keeps" in n]


def test_warnings_use_the_budget_left_beside_prescribed_material():
    # Pads fill 90 of 90.1 cells. Scaling the rest by 0.07 changes the total by 1.5%.
    pad = np.zeros(SHAPE, bool)
    pad[:, :6] = True
    case = dict(GRID, rmin=1, maxloop=1, preserve_loads=False)
    _, info, _, notes = solve(
        **case, volfrac=90.1 / 105, solid_mask=pad, initial_guess=np.where(pad, 1.0, 0.1)
    )
    assert info["initial_guess"]["scale"] == pytest.approx(0.1 / (15 * 0.95 * 0.1 + 0.005))
    assert len(notes) == 1 and "volume budget allows" in notes[0]
    # Pads fill 30 of 42 cells. State zero keeps 8.4 of 33.75 cells given, which is
    # a quarter of the guess but most of the 12 cells it may use.
    pad[:, 2:] = False
    _, _, states, notes = solve(
        **case, volfrac=0.4, solid_mask=pad, initial_guess=np.where(pad, 1.0, 0.45), **SHARP
    )
    assert 6 < states[0]["density"].sum() - 30 < 0.5 * 33.75 and not notes


@pytest.mark.parametrize("stages", [
    dict(projection=True), dict(penal_continuation=True), dict(projection=True, projection_beta=3.0)
])
def test_warn_when_no_update_reaches_the_final_stage(stages):
    last = 4 if "projection_beta" in stages else 8
    case = dict(GRID, volfrac=0.4, rmin=1.5, continuation_interval=2, **stages)
    guess = np.full(SHAPE, 0.3)  # Within the budget even with the pads added.
    for maxloop, warned in ((last, True), (last + 1, False)):
        _, info, _, notes = solve(**case, maxloop=maxloop, initial_guess=guess)
        assert info["iterations"] == maxloop and info["final_stage"]
        assert len(notes) == warned
        assert all(f"start at update {last}" in n and "beta_continuation" in n for n in notes)
    # The even start keeps its behavior, and a single stage has nothing to miss.
    assert not solve(**case, maxloop=1)[3]
    fixed = dict(case, beta_continuation=False, penal_continuation=False)
    assert not [n for n in solve(**fixed, maxloop=1, initial_guess=guess)[3] if "maxloop" in n]


def beam(fraction=0.4):
    box = topo.Box(12, 4, 6)
    p = topo.Problem(box, volume_fraction=fraction)
    p.fix(box.faces("xmin"))
    p.force(box.faces("xmax", where=np.indices(box.shape)[2] == 0), total=(0, 0, -1.0))
    return p, topo.OptimizationSettings(rmin=1.5, projection=True, continuation_interval=20)


def test_warnings_point_at_the_caller():
    p, settings = topo.benchmark("cantilever")
    full = np.ones(p.domain.shape)
    calls = (
        lambda: topo.optimize(p, replace(settings, maxloop=1), initial_guess=full),
        lambda: topo.top3d(4, 3, 2, 0.5, 3, 1.5, 0.5, maxloop=1, initial_guess=np.ones((3, 4, 2))),
    )
    for call in calls:
        with pytest.warns(UserWarning, match="volume budget allows") as seen:
            call()
        assert [w.filename for w in seen if "budget" in str(w.message)] == [__file__]


def degraded(rho):
    """The kinds of array another method returns, built from one finished design."""
    solid = (rho >= np.sort(rho.ravel())[-int(round(rho.sum()))]).astype(float)
    cut = solid.copy()
    cut[:, 5:7] = 0.0
    noise = gaussian_filter(solid, 0.7) + 0.15 * np.random.default_rng(1).normal(size=rho.shape)
    return dict(binary=solid, cut=cut, noise=np.clip(noise, 0, 1), blur=gaussian_filter(solid, 1.0))


@pytest.mark.parametrize("sharp", [False, True])
def test_refine_other_designs_in_ten_updates(sharp):
    # Measured gaps after ten updates are at most 0.4% from the design itself and
    # 6.2% from the others. Without mixing, the cut design never reconnects. Without
    # matching, state zero from the design itself is 43% or more above it.
    p, settings = beam()
    settings = replace(settings, projection=sharp)
    full = topo.optimize(p, settings)
    short = replace(settings, maxloop=10, beta_continuation=False)
    for name, guess in dict(degraded(full.density), own=full.filtered_density).items():
        states = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            refined = topo.optimize(p, short, initial_guess=guess, callback=states.append)
        gap = refined.info["compliance"] / full.info["compliance"] - 1
        assert gap < (0.02 if name == "own" else 0.10), name
        assert refined.info["volume_fraction"] <= 0.4 + 1e-9
        assert refined.info["connectivity"]["load_path"], name
        if name == "own":
            assert states[0]["compliance"] < 1.15 * full.info["compliance"]
        if name == "cut":
            whole = np.where(p.solid_mask, 1.0, guess)
            assert not topo.evaluate(p, whole)["binary"]["load_path"]
            assert (refined.density[:, 5:7] > 0.5).any()


def test_lighter_budget_from_an_earlier_result():
    p, settings = beam()
    earlier = topo.optimize(p, settings)
    lighter, _ = beam(0.3)
    final = replace(settings, beta_continuation=False)
    with pytest.warns(UserWarning, match="volume budget allows"):
        following = topo.optimize(lighter, final, initial_guess=earlier.filtered_density)
    assert following.info["stop_reason"] == "converged"
    assert following.info["volume_fraction"] <= 0.3 + 1e-9
    assert following.info["initial_guess"]["input_volume_fraction"] > 0.35
    # The start changes the answer. This one ends 6.6% above the even start, and
    # other small cantilevers end up to 10.6% below it.
    reference = topo.optimize(lighter, settings)
    assert following.info["compliance"] == pytest.approx(reference.info["compliance"], rel=0.1)


@pytest.mark.parametrize("maxloop,target,beta", [(1, 16, 1), (5, 16, 4), (30, 16, 16), (30, 3.5, 3.5)])
def test_filtered_density_undoes_the_returned_projection(monkeypatch, maxloop, target, beta):
    p, settings = topo.benchmark("cantilever")
    p.excluded[1, 5, 2] = True
    settings = replace(
        settings, projection=True, projection_beta=target, continuation_interval=2, maxloop=maxloop
    )
    fields = []
    original = physical.project

    def capture(filtered, *args):
        fields.append(filtered.copy())
        return original(filtered, *args)

    monkeypatch.setattr(physical, "project", capture)
    result = topo.optimize(p, settings)
    assert result.info["projection_beta"] == beta
    field, free = result.filtered_density, ~(p.solid_mask | p.obstacle_mask)
    np.testing.assert_allclose(field[free], fields[-1][free], rtol=0, atol=1e-9)
    assert (field[p.solid_mask] == 1).all() and not field[p.obstacle_mask].any()
    np.testing.assert_allclose(original(field, beta, np)[0], result.density, rtol=0, atol=1e-12)


@pytest.mark.parametrize("beta", [0, 1, 4.0, 16.0])
def test_unproject_keeps_ends_and_midpoint_and_returns_a_new_array(beta):
    rho = np.array([[[0.0, 1.0, 0.5, 1e-20, np.nextafter(1.0, 0.0), 1 + 1e-13]]])
    field = unproject(rho, beta)[0, 0]
    assert field[0] == 0 and field[1] == field[5] == 1 and field[2] == 0.5
    assert field.min() >= 0 and field.max() <= 1
    # Near zero the projection is a line through the origin.
    slope = beta / (np.sinh(beta)) if beta else 1.0
    assert field[3] == pytest.approx(1e-20 / slope, rel=1e-6, abs=0)
    np.testing.assert_array_equal(unproject(rho, np.float16(beta))[0, 0], field)
    field[:] = 7
    assert rho.max() < 2
    with pytest.raises(ValueError, match="density"):
        unproject(rho + 1, beta)


def test_filtered_density_rejects_a_changed_result():
    p, settings = topo.benchmark("cantilever")
    result = topo.optimize(p, replace(settings, maxloop=1, **SHARP))
    result.info["projection_beta"] = 0.0
    with pytest.raises(ValueError, match="Result changed"):
        result.filtered_density


def test_filtered_density_without_projection_is_a_copy():
    p, settings = topo.benchmark("mbb")
    result = topo.optimize(p, replace(settings, maxloop=2))
    field = result.filtered_density
    np.testing.assert_array_equal(field, result.density)
    field[:] = 0
    assert topo.evaluate(p, result)["physical"]["status"] == "solved"


def test_direct_solvers_agree_from_a_broken_start(monkeypatch):
    # Two loose halves are held only by the 1e-9 void stiffness, so roundoff in the
    # first solves separates the paths. Measured: 2.4e-6 at state zero, at most 2%
    # on the way and 1e-4 after ten updates.
    pytest.importorskip("pypardiso")
    from pytopo3d.utils import solver

    p, settings = beam()
    cut = degraded(topo.optimize(p, settings).density)["cut"]
    short = replace(settings, maxloop=10, tolx=0.0, beta_continuation=False, matrix_free=False)
    runs = []
    for name, function in (("PyPardiso", None), ("SciPy", solver.seq_solve)):
        if function:
            monkeypatch.setitem(solver.solvers, "cpu", function)
            monkeypatch.setitem(solver.solvers, "cpu_name", "SciPy spsolve (single-core)")
        states = []
        result = topo.optimize(p, short, initial_guess=cut, callback=states.append)
        assert name in result.info["solver"]
        assert result.info["connectivity"]["load_path"]
        runs.append(states)
    np.testing.assert_array_equal(runs[0][0]["density"], runs[1][0]["density"])
    assert runs[0][0]["compliance"] == pytest.approx(runs[1][0]["compliance"], rel=1e-4)
    assert runs[0][-1]["compliance"] == pytest.approx(runs[1][-1]["compliance"], rel=0.01)
