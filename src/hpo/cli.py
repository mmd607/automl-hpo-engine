"""Benchmark the optimisers on functions with known optima and on real model tuning."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .optimizers import TPE, BayesOpt, Hyperband, RandomSearch
from .problems import BRANIN_MIN, HARTMANN6_MIN, GBMObjective, branin, branin_space, gbm_space, hartmann6, hartmann6_space


def run_one(name: str, space, f, budget: float, seed: int):
    """Run one optimiser with a fixed budget measured in full-fidelity evaluations."""
    t0 = time.time()
    if name == "random":
        h = RandomSearch(space, seed).run(f, int(budget))
    elif name == "tpe":
        h = TPE(space, seed).run(f, int(budget))
    elif name == "bayesopt-gp":
        h = BayesOpt(space, seed).run(f, int(budget))
    elif name == "hyperband":
        h = Hyperband(space, seed).run(f, budget)
    elif name == "bohb-lite":
        h = Hyperband(space, seed, sampler="tpe").run(f, budget)
    else:
        raise ValueError(name)
    return h, time.time() - t0


OPTIMISERS = ["random", "tpe", "bayesopt-gp", "hyperband", "bohb-lite"]


def trace_on_grid(h, grid):
    tr = h.incumbent_trace()
    cost = np.array([c for c, _ in tr])
    best = np.array([b for _, b in tr])
    out = []
    for g in grid:
        idx = np.searchsorted(cost, g, side="right") - 1
        out.append(best[idx] if idx >= 0 else np.inf)
    return np.array(out)


def benchmark(problem: str, budget: float, seeds: int, optimisers=OPTIMISERS, verbose=True):
    if problem == "branin":
        space, f, fmin = branin_space(), branin, BRANIN_MIN
    elif problem == "hartmann6":
        space, f, fmin = hartmann6_space(), hartmann6, HARTMANN6_MIN
    else:
        space, fmin = gbm_space(), None
    grid = np.linspace(1, budget, 40)
    curves, finals, times = {}, {}, {}
    for o in optimisers:
        runs, fin, tsec = [], [], []
        for s in range(seeds):
            obj = GBMObjective(seed=0) if problem == "gbm" else f
            h, secs = run_one(o, space, obj, budget, s)
            v = trace_on_grid(h, grid)
            runs.append(v - fmin if fmin is not None else v)
            fin.append(h.best_full() - fmin if fmin is not None else h.best_full())
            tsec.append(getattr(obj, "seconds", 0.0) if problem == "gbm" else secs)
        curves[o] = np.array(runs)
        finals[o] = np.array(fin)
        times[o] = float(np.mean(tsec))
        if verbose:
            print(f"  {problem:9s} {o:12s} final {'regret' if fmin is not None else 'val log-loss'} "
                  f"{np.median(fin):.4f} (median of {seeds}), {times[o]:.1f}s per run")
    table = pd.DataFrame({o: {"median": float(np.median(finals[o])), "mean": float(np.mean(finals[o])),
                              "q25": float(np.quantile(finals[o], 0.25)), "q75": float(np.quantile(finals[o], 0.75)),
                              "seconds_per_run": times[o]} for o in optimisers}).T
    return table.sort_values("median"), grid, curves


def plot(results: dict, out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 4.6))
    axes = np.atleast_1d(axes)
    for ax, (problem, (table, grid, curves)) in zip(axes, results.items()):
        for o, runs in curves.items():
            r = np.where(np.isfinite(runs), runs, np.nan)
            med = np.nanmedian(r, 0)
            ax.plot(grid, med, label=o, lw=2 if o in ("bayesopt-gp", "bohb-lite") else 1.3)
            ax.fill_between(grid, np.nanquantile(r, 0.25, 0), np.nanquantile(r, 0.75, 0), alpha=0.12)
        if problem != "gbm":
            ax.set_yscale("log")
            ax.set_ylabel("simple regret (best found - optimum)")
        else:
            ax.set_ylabel("best validation log-loss")
        ax.set(xlabel="budget spent (full-fidelity evaluations)", title=problem)
        ax.legend(fontsize=8)
    fig.tight_layout()
    path = out / "benchmark.png"
    fig.savefig(path, dpi=105)
    plt.close(fig)
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="hpo", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("benchmark")
    b.add_argument("--problems", default="branin,hartmann6,gbm")
    b.add_argument("--budget", type=float, default=50)
    b.add_argument("--gbm-budget", type=float, default=30)
    b.add_argument("--seeds", type=int, default=10)
    b.add_argument("--gbm-seeds", type=int, default=3)
    b.add_argument("--optimisers", default=",".join(OPTIMISERS))
    b.add_argument("--out", type=Path, default=Path("outputs"))
    b.add_argument("--no-plot", action="store_true")
    a = ap.parse_args(argv)
    opts = [o for o in a.optimisers.split(",") if o]
    results = {}
    for p in [p for p in a.problems.split(",") if p]:
        budget, seeds = (a.gbm_budget, a.gbm_seeds) if p == "gbm" else (a.budget, a.seeds)
        results[p] = benchmark(p, budget, seeds, opts)
    a.out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for p, (table, _, _) in results.items():
        print(f"\n{p}:")
        print(table.round(4).to_string())
        summary[p] = table.round(5).to_dict(orient="index")
    (a.out / "results.json").write_text(json.dumps(summary, indent=2))
    if not a.no_plot:
        print(f"Plot: {plot(results, a.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
