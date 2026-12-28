"""Compare the direct and the matrix-free CPU solver on one machine.

The default times the evaluation of a design, mostly one solve, over grid shapes.
The densities change slightly each time, as during an optimization. PyPardiso would
otherwise reuse its last factorization. Fix the thread counts in the environment
before comparing machines. With --random the answers are compared instead, on small
problems with random grids, supports, loads, units and densities. Add --cuda
to compare matrix-free CUDA with matrix-free CPU. Run from a checkout with
the package installed.
"""

import argparse
import json
import logging
from time import perf_counter

import numpy as np

from pytopo3d.core.optimizer import _boundary, _evaluator

SHAPES = (
    (8, 6, 6), (13, 9, 9), (18, 12, 10), (24, 14, 13), (32, 16, 16),
    (125, 4, 2), (250, 3, 3), (270, 4, 4), (150, 7, 7), (400, 6, 6),
    (40, 25, 1), (60, 36, 1), (90, 48, 1), (120, 80, 1), (60, 40, 2),
)  # fmt: skip


def seconds(evaluator, densities):
    """Median time of an evaluation after the first, which starts from zero."""
    times = []
    for rho in densities:
        start = perf_counter()
        evaluator.evaluate(rho, 3.0)
        times.append(perf_counter() - start)
    return float(np.median(times[1:]))


def compare(shape, repeats):
    nx, ny, nz = shape
    mask, _, ndof, force, free, _ = _boundary(nx, ny, nz, None, None, None, None)
    y, x, z = np.indices(mask.shape)
    waves = np.sin(0.7 * x) * np.cos(0.5 * y) * np.sin(0.6 * z + 1)
    densities = [0.35 + 0.3 * waves + 0.002 * i * np.cos(x + i) for i in range(repeats + 1)]
    args = (mask.shape, 1.5, mask, None, ndof, force, free, False)
    direct, name = _evaluator(*args, matrix_free=False)
    new, _ = _evaluator(*args, matrix_free=True)
    return name, seconds(direct, densities), seconds(new, densities), new.system.iterations


def random_problem(rng, void):
    """Arguments of _evaluator and a density field, or None if the draw is no problem."""
    nx, ny, nz = rng.integers(1, 15, 3)
    fixed = np.zeros((ny + 1, nx + 1, nz + 1, 3), bool)
    kind = rng.choice(["clamp", "rollers", "nodes"])
    if kind == "clamp":
        fixed[:, 0] = True
    elif kind == "rollers":
        fixed[:, 0, :, 0] = fixed[0, :, :, 1] = fixed[:, :, 0, 2] = True
    else:
        nodes = rng.integers(0, fixed.shape[:3], (rng.integers(3, 8), 3))
        fixed[tuple(nodes.T)] = True
    forces = np.zeros(fixed.shape)
    entries = rng.integers(0, forces.shape, (rng.integers(1, 5), 4))
    forces[tuple(entries.T)] = rng.normal(size=len(entries)) * 10.0 ** rng.integers(-6, 7)
    try:
        mask, _, ndof, force, free, _ = _boundary(
            nx, ny, nz, None, None, None, None, nodal_forces=forces, fixed_dofs=fixed
        )
    except ValueError:  # too few supports or no load on a free component
        return None
    rho = rng.random(mask.shape)
    rho = (rho > rng.choice([0.3, 0.5])).astype(float) if void else 0.05 + 0.95 * rho
    args = (mask.shape, 1.5, mask, None, ndof, force, free, False)
    nu, modulus = rng.choice([0, 0.2, 0.3, 0.45]), 10.0 ** rng.integers(-3, 12)
    return args, {"poisson_ratio": nu, "young_modulus": modulus}, rho


def compare_random(count, seed, void):
    """Failures and largest relative differences over problems the direct solver can solve.

    A loaded piece may hang in void. The direct path then subtracts large rigid motions
    within its energies and keeps no digits of the sensitivities, so they are left out.
    """
    rng = np.random.default_rng(seed)
    done = failed = iterations = 0
    compliance, sensitivity = 0.0, None if void else 0.0
    while done < count:
        problem = random_problem(rng, void)
        if problem is None:
            continue
        args, material, rho = problem
        direct, new = (_evaluator(*args, matrix_free=m, **material)[0] for m in (False, True))
        try:
            c, dc, _ = direct.evaluate(rho, 3.0)
        except RuntimeError:
            continue
        done += 1
        try:
            c_new, dc_new, _ = new.evaluate(rho, 3.0)
        except RuntimeError:
            failed += 1
            continue
        compliance = max(compliance, abs(c_new / c - 1))
        if not void:
            sensitivity = max(sensitivity, np.abs(dc_new - dc).max() / np.abs(dc).max())
        iterations = max(iterations, new.system.iterations)
    return failed, compliance, sensitivity, iterations


def compare_cuda(count, seed, void, graph=False, kcycle=False):
    """Repeat the CPU draw sequence and count every failure on CPU-solvable inputs."""
    import cupy as cp

    rng = np.random.default_rng(seed)
    accepted = rejected = invalid = 0
    failures = []
    disagreements = []
    gradient_disagreements = []
    retries = 0
    compliance = sensitivity = residual = 0.0
    while accepted < count:
        problem = random_problem(rng, void)
        if problem is None:
            invalid += 1
            continue
        args, material, rho = problem
        try:
            ref, _ = _evaluator(*args, matrix_free=True, **material)
            value, gradient, _ = ref.evaluate(rho, 3.0)
        except RuntimeError:
            rejected += 1
            continue
        accepted += 1
        try:
            ev, _ = _evaluator(*args[:-1], True, matrix_free=True, cuda_kcycle=kcycle, **material)
            ev.system.use_graph = graph
            result, slope, _ = ev.evaluate(cp.asarray(rho), 3.0)
            if kcycle:
                retries += sum(ev.system.retries.values())
            if not np.isfinite(result) or not bool(cp.isfinite(slope).all()):
                raise ArithmeticError("Nonfinite response")
            if not 0 <= ev.residual <= 1e-4:
                raise ArithmeticError("Equilibrium residual exceeds the solver bound")
            residual = max(residual, ev.residual)
            compliance = max(compliance, abs(result / value - 1.0))
            if not np.isclose(result, value, rtol=1e-4, atol=1e-6):
                disagreements.append(dict(problem=accepted, cpu=value, cuda=result))
            if not void:
                error = np.abs(cp.asnumpy(slope) - gradient).max() / np.abs(gradient).max()
                sensitivity = max(sensitivity, float(error))
                if not error <= 1e-4:
                    gradient_disagreements.append(dict(problem=accepted, scaled_gradient=float(error)))
        except (RuntimeError, ArithmeticError, MemoryError) as exc:
            failures.append(dict(problem=accepted, error=str(exc)))
    return dict(seed=seed, binary=void, graph=graph, compared=accepted, invalid=invalid,
                kcycle=kcycle, cuda_retries=retries,
                cpu_failures=rejected, cuda_failures=failures, max_residual=residual,
                compliance_disagreements=disagreements,
                gradient_disagreements=gradient_disagreements,
                max_relative_compliance=compliance, max_scaled_gradient=None if void else sensitivity)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", type=int, nargs=3, action="append", metavar=("X", "Y", "Z"))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--random", type=int, metavar="COUNT", help="random problems to compare")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cuda", action="store_true", help="Compare matrix-free CUDA with CPU for --random")
    parser.add_argument("--graph", action="store_true", help="Use CUDA graphs in --cuda checks")
    parser.add_argument("--kcycle", action="store_true", help="Use the guarded single-load CUDA solver")
    options = parser.parse_args()
    if options.kcycle and not options.cuda:
        parser.error("--kcycle requires --cuda")
    logging.disable(logging.WARNING)
    if options.graph and not options.cuda:
        parser.error("--graph requires --cuda")
    if options.cuda:
        if not options.random or options.random < 1:
            parser.error("--cuda requires --random with a positive count")
        failed = False
        for void in (False, True):
            row = compare_cuda(options.random, options.seed, void, options.graph, options.kcycle)
            print(json.dumps(row, allow_nan=False), flush=True)
            failed |= bool(row["cuda_failures"] or row["compliance_disagreements"] or row["gradient_disagreements"])
        raise SystemExit(int(failed))
    if options.random:
        print("| Densities | Problems | Failed | Compliance | Sensitivity | Most CG |")
        print("|---|---:|---:|---:|---:|---:|")
        for void in (False, True):
            failed, c, dc, most = compare_random(options.random, options.seed, void)
            name, dc = ("0 or 1", "") if void else ("0.05 to 1", f"{dc:.1e}")
            print(f"| {name} | {options.random} | {failed} | {c:.1e} | {dc} | {most} |", flush=True)
        raise SystemExit
    print("| Grid | Cells | Direct (ms) | Matrix-free (ms) | CG | Direct solver |")
    print("|---|---:|---:|---:|---:|---|")
    for shape in options.shape or SHAPES:
        name, direct, new, iterations = compare(tuple(shape), options.repeats)
        print(
            f"| {' × '.join(map(str, shape))} | {np.prod(shape):,} "
            f"| {1e3 * direct:.0f} | {1e3 * new:.0f} | {iterations} | {name.split()[0]} |",
            flush=True,
        )
