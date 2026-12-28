"""Validate all inputs but reserve the industrial and long runs for benchmarks."""

import json
import sys

import pytest

from scripts.benchmark_scenarios import SCENARIOS, main, run, scenario, verify
from scripts.compare_scenarios import compare, read


@pytest.mark.parametrize("name", SCENARIOS)
def test_benchmark_input(name):
    problem, settings = scenario(name)
    problem.validate()
    assert problem.fingerprint()
    assert settings.acceleration == 'auto' and settings.use_gpu is None


def test_fixed_budget_is_not_convergence():
    result = run("oc", updates=1)
    assert result["iterations"] == 1 and result["stop_reason"] == "maxloop"
    assert result["mode"] == "fixed" and result["elapsed_s"] > 0
    assert result["objective"] == result["compliance"]
    assert len(result["mask_sha256"]) == 64
    with pytest.raises(ValueError, match="full standard"):
        verify(result)


def test_full_check_distinguishes_control_cases_and_unexpected_failures():
    row = run("named")
    assert verify(row) == "limits and load path checked"
    for change in (dict(stop_reason="maxloop"), dict(limits_met=False), dict(load_path=False),
                   dict(residual=0.01), dict(case="infeasible"), dict(case="shape")):
        with pytest.raises(RuntimeError):
            verify({**row, **change})
    failed = dict(row, case="infeasible", stop_reason="infeasible", limits_met=False)
    assert verify(failed) == "expected infeasibility"


def test_multiple_loads_belong_to_one_design():
    result = run("loads", load_count=4, updates=1)
    assert result["update"] == "MMA" and len(result["cases"]) == 4
    assert result["analysis_counts"]["load"] == 4 * result["analysis_counts"]["preparations"]
    assert result["objective"] == max(c["deflection"] for c in result["cases"].values())


@pytest.mark.parametrize("case", ["mixed", "active"])
def test_mixed_minimax_keeps_distinct_loads_and_limits(case):
    row = run(case, updates=2)
    assert row["objective"] == max(case["deflection"] for case in row["cases"].values())
    assert len(row["cases"]) == 3 and len(row["limits"]) == 4
    assert row["analysis_counts"]["adjoint"] >= 3


def test_warmup_is_outside_the_iteration_budget_and_profile():
    cold = run("mixed", updates=3)
    warm = run("mixed", updates=3, warmup=True, profile=True)
    assert warm["warmup_updates"] == 2
    assert warm["profile"]["calls"]["update"] == warm["iterations"] == 3
    for key in ("problem_id", "settings", "objective", "mask_sha256", "analysis_counts"):
        assert cold[key] == warm[key]


def test_unmet_bound_is_distinct_from_a_failed_solve():
    with pytest.warns(UserWarning, match="does not meet"):
        result = run("infeasible", updates=1)
    assert result["status"] == "measured" and result["stop_reason"] == "maxloop"
    assert not result["limits_met"]


def test_independent_constraints_are_all_reported():
    result = run("constraints", constraint_count=2, updates=1)
    assert [li["name"] for li in result["limits"]] == ["volume", "tip_0_0", "tip_0_1"]
    assert result["analysis_counts"]["adjoint"] >= 2
    assert result["analysis_counts"]["preparations"] == result["analysis_counts"]["load"]


def test_recheck_separates_optimization_binary_and_stl_limits(tmp_path):
    row = run("surfaces", check=True)
    expected = [item["name"] for item in row["limits"]]
    for key in ("binary_limits", "stl_limits"):
        assert [item["name"] for item in row["recheck"][key]] == expected
    assert row["recheck"]["stl_evaluate_s"] > 0
    assert row["limits_met"] and not row["recheck"]["binary_limits"][0]["met"]
    row.update(trial=0, verification=verify(row))
    path = tmp_path / "run.jsonl"
    path.write_text(json.dumps(row))
    same = read(path)["surfaces", 0]
    assert compare(row, same)["speedup"] == 1
    with pytest.raises(ValueError, match="mask_sha256"):
        compare(row, dict(same, mask_sha256="different"))
    with pytest.raises(ValueError, match="objective"):
        compare(row, dict(same, objective=1.1 * row["objective"]))
    saved = same["recheck"]["stl_limits"][0]
    saved["met"] = not saved["met"]
    with pytest.raises(ValueError, match="stl_limits"):
        compare(row, same)
    path.write_text(json.dumps(row) + "\n" + json.dumps(row))
    with pytest.raises(ValueError, match="Duplicate"):
        read(path)


def test_stl_diagnostics_do_not_corrupt_json(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["benchmark_scenarios", "stl", "--updates", "1"])
    assert main() == 0
    result = json.loads(capsys.readouterr().out)
    assert result["case"] == "stl" and result["source_id"]


def test_profile_is_scoped_and_does_not_change_the_result():
    from pytopo3d.core._timing import current

    row = run("constraints", updates=2, constraint_count=2, profile=True)
    assert current.get() is None
    assert row["objective"] == run("constraints", updates=2, constraint_count=2)["objective"]
    profile = row["profile"]
    assert profile["calls"]["update"] == 2
    assert profile["calls"]["hierarchy"] == row["analysis_counts"]["preparations"]
    for kind in ("load", "adjoint"):
        rhs = [r for r in profile["rhs"] if r["kind"] == kind]
        assert all(r["case"] in row["cases"] for r in rhs)
        assert sum(r["solves"] for r in rhs) == row["analysis_counts"][kind]
        assert max(r["max_residual"] for r in rhs) <= 1e-4
    sizes = profile["max_array_bytes"]
    assert sizes["cached_starts"] >= sizes["load_fields"] > 0
    assert sizes["mma_coefficients"] == 2 * sizes["sensitivities"]


def test_assembled_reference_and_saved_part_are_separate():
    row = run("named", assembled=True, check=True, updates=5)
    assert "matrix-free" not in row["solver"]
    # MMA factors once with SuperLU. A single direct recheck may use PyPardiso.
    assert "SuperLU" in row["solver"]
    assert row["recheck"]["solver"].startswith(("SciPy", "PyPardiso"))
    assert row["recheck"]["status"]["physical"] == "solved"
    assert row["recheck"]["evaluate_s"] > 0
    assert "profile" not in row


def test_shape_rules_do_not_imply_a_connected_binary_part():
    # The last projection stage nearly detaches the stiff tip. Check the
    # full stopping rule and keep the failed part check visible.
    row = run("shape", check=True)
    assert row["iterations"] >= 200 and row["residual"] <= 1e-4
    assert not row["connectivity"]["load_path"]
    assert "binary.disconnected" in row["recheck"]["flags"]
    assert verify(row) == "expected disconnection"


def test_failed_solve_keeps_input_and_leaves_profiler(monkeypatch, capsys):
    import pytopo3d as topo
    from pytopo3d.core._timing import current

    def fail(problem, settings):
        raise MemoryError("insufficient memory")

    monkeypatch.setattr(topo, "optimize", fail)
    monkeypatch.setattr(sys, "argv", ["benchmark_scenarios", "named", "--profile", "--updates", "2"])
    assert main() == 1 and current.get() is None
    row = json.loads(capsys.readouterr().out)
    assert row["status"] == "failed" and row["exception"] == "MemoryError"
    assert row["problem_id"] and row["settings"]["maxloop"] == 2 and "profile" in row
