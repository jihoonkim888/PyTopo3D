"""Refine a design from another method, then reuse a result for a lighter part."""

from dataclasses import replace

import numpy as np

import pytopo3d as topo


def cantilever(volume_fraction):
    box = topo.Box(12, 4, 6)
    problem = topo.Problem(box, volume_fraction=volume_fraction)
    problem.fix(box.faces("xmin"))
    problem.force(box.faces("xmax", where=np.indices(box.shape)[2] == 0), total=(0, 0, -1))
    return problem


def stand_in(result):
    """A 0/1 prediction with a flaw: a finished design that is broken in two."""
    cells = (result.density >= 0.5).astype(float)
    cells[:, 5:7] = 0
    return cells


def show(problem, designs):
    """Evaluate every design on one problem, as supplied and cut at density 0.5."""
    reports = topo.compare(problem, designs)
    print(f"\n{'':16}{'updates':>8}{'compliance':>12}{'material':>10}{'at 0/1':>8}{'connected':>11}")
    for name, report in reports.items():
        design, field, solid = designs[name], report["physical"], report["binary"]
        updates = design.info["iterations"] if isinstance(design, topo.Result) else "-"
        # Without a load path there is no compliance at 0/1.
        cut = f"{solid['compliance']:.2f}" if solid["load_path"] else "-"
        print(
            f"{name:16}{updates:>8}{field['compliance']:12.4g}{field['volume_fraction']:10.3f}"
            f"{cut:>8}{'yes' if solid['load_path'] else 'no':>11}"
        )
    return reports


def run():
    problem = cantilever(0.4)
    settings = topo.OptimizationSettings(projection=True, continuation_interval=20)
    full = topo.optimize(problem, settings)

    # Replace this line by your own array in [y, x, z] order, for example
    # prediction = np.load("prediction.npy")
    prediction = stand_in(full)

    # Refine at the final settings. Keep the state before the first update.
    states = []
    short = replace(settings, maxloop=10, beta_continuation=False)
    refined = topo.optimize(problem, short, initial_guess=prediction, callback=states.append)

    # Evaluation needs full reserved cells and empty excluded cells. Work on a copy.
    checked = np.where(problem.solid_mask, 1.0, prediction)
    checked[problem.obstacle_mask] = 0
    refinement = show(
        problem,
        {
            "prediction": checked,
            "first state": states[0]["density"],
            "refined": refined,
            "full run": full,
        },
    )
    print("before the first update", refined.info["initial_guess"])

    # Start a lighter part from the finished design. Pass filtered_density, not
    # density, because the array is read before the projection. A warning reports
    # how far the start shrinks to the new budget. The start and the beta stages
    # both change the answer, so compare them.
    lighter = cantilever(0.3)
    final = replace(settings, beta_continuation=False)
    budget = show(
        lighter,
        {
            "final settings": topo.optimize(lighter, final, initial_guess=full.filtered_density),
            "all stages": topo.optimize(lighter, settings, initial_guess=full.filtered_density),
            "even start": topo.optimize(lighter, settings),
        },
    )
    return refined, refinement, budget


if __name__ == "__main__":
    run()
