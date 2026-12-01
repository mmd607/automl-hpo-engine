import math

import numpy as np
import pytest

from hpo.cli import main, trace_on_grid
from hpo.gp import GP, expected_improvement
from hpo.optimizers import TPE, BayesOpt, History, Hyperband, RandomSearch, Trial, hyperband_brackets
from hpo.problems import BRANIN_MIN, HARTMANN6_MIN, branin, branin_space, hartmann6, hartmann6_space
from hpo.space import Categorical, Float, Int, Space


def test_space_roundtrip_mixed_types():
    sp = Space({"lr": Float(1e-4, 1, log=True), "depth": Int(2, 12), "leaves": Int(4, 256, log=True),
                "act": Categorical(("relu", "tanh", "gelu"))})
    rng = np.random.default_rng(0)
    for u in rng.random((200, 4)):
        cfg = sp.from_unit(u)
        assert 1e-4 <= cfg["lr"] <= 1 and 2 <= cfg["depth"] <= 12 and 4 <= cfg["leaves"] <= 256
        assert sp.from_unit(sp.to_unit(cfg)) == cfg  # stable round trip


def test_int_values_are_all_reachable_and_balanced():
    p = Int(1, 4)
    vals = [p.from_unit(u) for u in np.linspace(0, 1, 4001)]
    counts = np.bincount(vals)[1:]
    assert len(counts) == 4 and counts.min() > 0.2 * len(vals)


def test_known_optima():
    assert branin({"x1": math.pi, "x2": 2.275}) == pytest.approx(BRANIN_MIN, abs=1e-5)
    xs = [0.20169, 0.150011, 0.476874, 0.275332, 0.311652, 0.6573]
    assert hartmann6({f"x{i}": v for i, v in enumerate(xs)}) == pytest.approx(HARTMANN6_MIN, abs=1e-4)
    # low fidelity is biased, full fidelity is exact
    assert branin({"x1": 1.0, "x2": 2.0}, 0.2) != branin({"x1": 1.0, "x2": 2.0}, 1.0)


def test_gp_interpolates_and_is_uncertain_far_away():
    rng = np.random.default_rng(0)
    X = rng.random((15, 2))
    y = np.sin(6 * X[:, 0]) + X[:, 1]
    gp = GP(seed=0).fit(X, y)
    mu, sd = gp.predict(X)
    assert np.abs(mu - y).max() < 0.05
    _, sd_far = gp.predict(np.array([[5.0, 5.0]]))
    assert sd_far[0] > 5 * sd.mean()


def test_expected_improvement_properties():
    assert expected_improvement(np.array([1.0]), np.array([1e-9]), best=0.0)[0] == pytest.approx(0, abs=1e-6)
    hi = expected_improvement(np.array([0.0]), np.array([1.0]), best=0.0)
    lo = expected_improvement(np.array([0.0]), np.array([0.1]), best=0.0)
    assert hi[0] > lo[0] > 0  # more uncertainty -> more expected improvement


def test_hyperband_brackets_match_paper():
    # max/min budget ratio 27, eta 3 -> s_max = 3, four brackets (Li et al. 2017, Alg. 1)
    b = hyperband_brackets(1.0, 1 / 27, 3)
    assert len(b) == 4
    assert [n for n, _ in b[0]] == [27, 9, 3, 1]
    assert [r for _, r in b[0]] == pytest.approx([1 / 27, 1 / 9, 1 / 3, 1.0])
    assert b[-1] == [(4, 1.0)]  # the last bracket is plain random search at full budget
    assert all(rungs[-1][1] == pytest.approx(1.0) for rungs in b)


def test_hyperband_respects_budget_and_promotes_best():
    calls = []

    def f(cfg, budget):
        calls.append(budget)
        return (cfg["x1"] - 2) ** 2 + (cfg["x2"] - 7) ** 2

    h = Hyperband(branin_space(), seed=0).run(f, 10)
    assert h.cost[-1] <= 10 + 1e-9
    assert any(b == 1.0 for b in calls) and min(calls) < 0.05


def test_history_incumbent_trace():
    h = History()
    for v, b in ((5, 1.0), (1, 0.1), (3, 1.0), (4, 1.0)):
        h.add(Trial({}, np.zeros(1), v, b))
    assert [x for _, x in h.incumbent_trace()] == [5, 5, 3, 3]  # low-fidelity values never count
    assert trace_on_grid(h, [0.5, 2.0, 3.1]).tolist() == [math.inf, 5, 3]


@pytest.mark.parametrize("O", [RandomSearch, TPE, BayesOpt])
def test_optimisers_improve_on_branin(O):
    h = O(branin_space(), seed=1).run(branin, 25)
    first5 = min(t.value for t in h.trials[:5])
    assert h.best_full() <= first5


def test_bayesopt_beats_random_on_hartmann6():
    # 40 trials x 5 seeds: with 30 x 3 the margin was small enough to flip across platforms / scipy versions.
    bo = np.median([BayesOpt(hartmann6_space(), seed=s).run(hartmann6, 40).best_full() for s in range(5)])
    rs = np.median([RandomSearch(hartmann6_space(), seed=s).run(hartmann6, 40).best_full() for s in range(5)])
    assert bo < rs


def test_tpe_beats_random_on_branin():
    # Regression guard: clipping candidates to the cube edges once made TPE worse than random search.
    tpe = np.median([TPE(branin_space(), seed=s).run(branin, 50).best_full() for s in range(10)])
    rs = np.median([RandomSearch(branin_space(), seed=s).run(branin, 50).best_full() for s in range(10)])
    assert tpe < rs


def test_tpe_candidates_stay_in_unit_cube():
    rng = np.random.default_rng(0)
    U, y = rng.random((30, 3)), rng.random(30)
    U[:5] = 0.0  # best points sit on the boundary
    y[:5] = -1.0
    t = TPE(Space({k: Float(0, 1) for k in "abc"}), seed=0)
    for _ in range(20):
        u = t.suggest(U, y)
        assert np.all((u >= 0) & (u <= 1))


def test_cli_smoke(tmp_path):
    assert main(["benchmark", "--problems", "branin", "--budget", "8", "--seeds", "1",
                 "--optimisers", "random,hyperband", "--out", str(tmp_path), "--no-plot"]) == 0
    assert (tmp_path / "results.json").exists()
