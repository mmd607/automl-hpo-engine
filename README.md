# AutoML HPO Engine: Bayesian optimisation, TPE and Hyperband from scratch

Hyper-parameter optimisation (HPO) decides how good a model gets for a given compute bill. This project implements the four main families of HPO **from scratch in numpy/scipy**, behind one interface, and benchmarks them honestly:

| Optimiser | Idea | Implementation |
|---|---|---|
| **Random search** | baseline | uniform in the unit cube |
| **Bayesian optimisation (GP)** | model the objective, ask where improvement is likely | Gaussian process with **Matérn-5/2 ARD kernel**, hyper-parameters by **marginal likelihood** (L-BFGS, random restarts), **Expected Improvement** maximised by global + local candidates then L-BFGS-B polish |
| **TPE** | model *good* vs *bad* configurations instead of the objective | Parzen estimators l(x)/g(x) (Bergstra et al. 2011), Scott bandwidths with a floor, a uniform prior component, candidates drawn from **truncated** kernels |
| **Hyperband** | spend little on bad configs, early-stop by budget | successive halving over brackets, η = 3 (Li et al. 2017) |
| **BOHB-lite** | Hyperband, but new configs come from TPE | TPE fitted on the largest budget with enough observations, ⅓ random draws kept (Falkner et al. 2018) |

The **search space** supports log-scaled floats, integers (each integer owns an equal slice of the unit interval, so all values are reachable and balanced) and categoricals. Every optimiser works in the unit cube and snaps back through the space.

![Benchmark](docs/benchmark.png)

## Benchmark

There are three problems:

- **Branin** (2-D) and **Hartmann-6** (6-D) have known global optima, so we can measure the true **simple regret** (best found − optimum).
- Each has a cheap **low-fidelity** version: a biased, correlated approximation, like training for fewer epochs. Hyperband and BOHB use it.
- **Real model tuning** tunes a HistGradientBoosting classifier over 5 hyper-parameters on a 10k-row dataset with 40 features. The score is validation log-loss. The fidelity is the number of boosting rounds.

All methods get the same budget, measured in **full-fidelity evaluations**: 50 for the synthetic problems and 30 for GBM. Hyperband pays a fraction for a cheap evaluation.

**Simple regret after 50 evaluations (median over 10 seeds, [IQR]):**

| Optimiser | Branin | Hartmann-6 |
|---|---|---|
| **Bayesian optimisation (GP)** | **0.0001** [0.0001, 0.0002] | **0.013** [0.006, 0.101] |
| TPE | 0.012 [0.006, 0.034] | 0.52 [0.31, 0.72] |
| BOHB-lite | 0.039 [0.007, 0.071] | 0.32 [0.27, 0.38] |
| Hyperband | 0.35 [0.12, 0.50] | 1.07 [0.99, 1.25] |
| Random search | 0.84 [0.53, 1.34] | 1.53 [1.13, 1.77] |

**GBM tuning: best validation log-loss after 30 evaluations (median of 3 seeds):**

| Optimiser | Log-loss (median) | IQR |
|---|---|---|
| **TPE** | **0.3064** | [0.306, 0.322] |
| **Bayesian optimisation (GP)** | **0.3066** | [0.306, 0.308] |
| Hyperband | 0.3132 | [0.310, 0.319] |
| BOHB-lite | 0.3146 | [0.312, 0.327] |
| Random search | 0.3198 | [0.317, 0.325] |

## What the numbers show

- **GP-based Bayesian optimisation is the most sample-efficient by a wide margin on smooth problems.** It gets 4 orders of magnitude lower regret than random search on Branin, and 100× lower on Hartmann-6. The price is compute in the optimiser itself: a GP refit with restarts on every trial takes 30–60 s per run here, against milliseconds for TPE. That only pays off when each evaluation is expensive, which is exactly the HPO setting.
- **On real model tuning, model-based methods beat random search by about 4% log-loss** (0.306 vs 0.320). TPE and the GP tie. Real HPO landscapes are flatter and noisier than test functions, so the gap between methods narrows. Three seeds cannot separate TPE from the GP.
- **Multi-fidelity helps most when evaluations are expensive and low budgets rank configurations well.** Hyperband beats random everywhere. BOHB-lite beats Hyperband on both synthetic problems, and beats TPE on Hartmann-6, because cheap evaluations let it screen many more configurations. On GBM, though, ~7 boosting rounds (the lowest rung) is a poor proxy for 200 at learning rates of 1e-3 to 0.5, so early stopping sometimes kills the eventual winner.
- **A bug story worth telling.** The first version of TPE was *worse than random search* (Branin regret 1.89 vs 0.84). Candidates were drawn around good points and then **clipped** to the unit cube, so many piled up on the boundary. There, the uniform prior term makes l(x)/g(x) ≈ n_bad/n_good no matter how good the region is, and the acquisition kept picking corners. Sampling from **truncated** kernels fixed it (regret 1.89 → 0.012). The bandwidth floor (0.1), candidate count (24) and γ (0.15) were then chosen on these two test functions. GBM was not used for that choice. A regression test now asserts TPE beats random.

## Quick start

```bash
pip install -e ".[dev]"
hpo benchmark --out outputs                                   # full run, ~2 h on CPU (GBM tuning dominates)
hpo benchmark --problems branin,hartmann6 --seeds 5           # synthetic only, a few minutes
hpo benchmark --problems branin --optimisers random,tpe,bohb-lite --budget 30
pytest                                                        # 15 tests
```

The tests check:

- the search space round-trips mixed types, and every integer value is reachable and balanced,
- the known optima,
- the GP interpolates data and is uncertain far from it, and EI behaves correctly,
- Hyperband brackets match the paper (27/9/3/1 configurations), respect the budget and promote the best configuration,
- TPE candidates stay inside the cube, and **TPE and the GP beat random search**,
- the CLI runs end to end.

Using it on your own objective:

```python
from hpo.space import Space, Float, Int, Categorical
from hpo.optimizers import BayesOpt

space = Space({"lr": Float(1e-4, 1e-1, log=True), "depth": Int(2, 12), "act": Categorical(("relu", "gelu"))})
def objective(cfg, budget=1.0):          # value to MINIMISE; budget in (0, 1] for multi-fidelity methods
    return train_and_validate(**cfg)

history = BayesOpt(space, seed=0).run(objective, n_trials=40)
best = min(history.trials, key=lambda t: t.value).config
```

## Layout

```
src/hpo/
  space.py       Float / Int / Categorical (log scales), unit-cube mapping
  gp.py          Matérn-5/2 ARD Gaussian process, marginal-likelihood fitting, Expected Improvement
  optimizers.py  RandomSearch, BayesOpt, TPE, Hyperband (+ BOHB-lite sampler), History / incumbent traces
  problems.py    Branin, Hartmann-6 (with low-fidelity variants), GBM tuning objective
  cli.py         `hpo benchmark`: anytime curves on a common budget grid, tables, figure
docs/            figure + results.json from the reference run
```

## License

MIT
