"""Golden-master regression test.

Locks the historical CPU density fields with load preservation disabled. The
fields come from the direct solver, and the default solver must reproduce them.
A change that silently alters those results trips this test. It does NOT certify the result is physically correct (that is the
MATLAB/paper cross-validation, a separate, larger effort) -- it only catches drift.

Comparison is structural (fraction of voxels that move materially) rather than strict
elementwise equality, so platform/BLAS noise does not cause false alarms while a real
algorithmic regression -- which moves the whole pattern -- still fails.

Regenerate intentionally after a *blessed* algorithm change:
    python tests/_generate_golden.py
"""

from pathlib import Path

import numpy as np
import pytest

from pytopo3d.core.optimizer import top3d

GOLDEN = Path(__file__).parent / "data" / "golden_small_case.npz"

# Tolerances: a genuine regression moves many voxels; BLAS noise moves a few boundary ones.
VOXEL_DELTA = 0.05          # a voxel "moved materially" if |Δdensity| exceeds this
MAX_FRAC_MOVED = 0.02       # at most 2% of voxels may move materially
MEAN_TOL = 5e-3             # mean density (= volume fraction) must match closely


@pytest.mark.skipif(
    not GOLDEN.exists(),
    reason="golden file missing -- run `python tests/_generate_golden.py`",
)
@pytest.mark.parametrize("matrix_free", [None, False])
def test_small_case_matches_golden(small_case, matrix_free):
    _check_golden(GOLDEN, small_case, matrix_free)


@pytest.mark.parametrize("matrix_free", [None, False])
def test_asymmetric_case_matches_golden(matrix_free):
    from tests.cases import ASYMMETRIC_CASE

    _check_golden(GOLDEN.with_name("golden_asymmetric_case.npz"), ASYMMETRIC_CASE, matrix_free)


def _check_golden(path, case, matrix_free):
    with np.load(path) as ref:
        ref_density = ref["density"]
        mean = float(ref["mean"])

    xPhys = top3d(**case, preserve_loads=False, matrix_free=matrix_free)

    assert xPhys.shape == ref_density.shape
    frac_moved = float(np.mean(np.abs(xPhys - ref_density) > VOXEL_DELTA))
    assert frac_moved <= MAX_FRAC_MOVED, (
        f"{frac_moved:.1%} of voxels moved by more than {VOXEL_DELTA} vs golden "
        f"(allowed {MAX_FRAC_MOVED:.0%}). If this change was intentional, regenerate "
        f"the golden file."
    )
    assert abs(float(xPhys.mean()) - mean) < MEAN_TOL
