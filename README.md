# REAP: Recursive Bayesian Inference Without Uncertainty Collapse

Code for **Recursive Bayesian Inference Without Uncertainty Collapse**. The repository provides `scikit-learn`-compatible learners for fixed-power **REAP**, hierarchical **rREAP** (capped normalized power priors), and the five manuscript baseline comparators. The optional sixth comparator, `SandwichTempered`, is disabled by default (`include_sandwich=False`). The repository also includes an optional compiled C11 acceleration backend (`backend="auto"` with automatic Numba fallback), unit tests, and full replication scripts.

## 1. Repository Structure

```text
REAP/
├── methods.py            # scikit-learn learners for REAP, rREAP, and all comparators (--verify CLI)
├── _reap_fast.c          # Portable C11 fused GLM Laplace + collapsed HMC kernels
├── _c_backend.py         # Auto-build/load wrapper with transparent Numba fallback
├── run_studies.py        # Unified CLI (--quick, --sim, --nig, --sensitivity, --real, --benchmark, --all)
├── build_paper_assets.py # Decoupled verification and publication figure builder
├── tests/
│   └── test_reap.py      # Unit, scikit-learn API, and C-vs-Numba parity tests
├── requirements.txt
├── LICENSE               # MIT License
└── .gitignore
```

## 2. Quick Start

Install dependencies (`Python >= 3.10`; a C11 compiler such as `gcc` or `clang` is optional and used automatically when available):

```bash
pip install -r requirements.txt
python methods.py --verify
```

Fit **REAP**, **rREAP**, and all benchmark learners uniformly through the `scikit-learn` `BaseEstimator` interface:

```python
import numpy as np
from methods import GLMREAP, make_benchmark_learners

rng = np.random.default_rng(0)
X_r, y_r = rng.normal(size=(150, 4)), rng.binomial(1, 0.5, size=150)
X_s, y_s = rng.normal(size=(600, 4)), rng.binomial(1, 0.5, size=600)

learners = make_benchmark_learners(GLMREAP(family="logistic", c=2, backend="auto"))
for name, est in learners.items():
    est.fit(X_r, y_r, X_s=X_s, y_s=y_s, N_prev=225.0)
    print(f"{name:14s}  alpha_eff={est.alpha_eff_:.3f}  pred_mean={est.predict(X_r).mean():.3f}")
```

The same API applies to `GaussianREAP`, `GaussianRobustREAP`, `NIGRegressionREAP`, `NIGRegressionRobustREAP`, `GLMREAP`, `GLMRobustREAP`, and the standalone baseline wrappers `CurrentRealOnly`, `GoldenRatioPower`, `StaticPowerPrior`, `UncappedNPP`, `NaivePool`, and `SandwichTempered`.

## 3. Reproducing Simulations, Real Data, and Figures

All scripts write outputs to `results/` and `figures/` (excluded by `.gitignore`):

```bash
# Fast end-to-end smoke test across Gaussian, NIW, GLM, and bias regimes (< 15 s)
python run_studies.py --quick

# Run full R = 2,000 ADEMP simulation suite (Studies 1A-3B + 20 HMC audits)
python run_studies.py --sim

# Run supplementary R = 2,000 closed-form NIG linear regression study (Study S.1 / Table S.7)
python run_studies.py --nig

# Run quadrature and importance-reweighting sensitivity checks
python run_studies.py --sensitivity

# Run 50-split Wisconsin Breast Cancer (200 HMC fits) and Diabetes benchmarks
python run_studies.py --real

# Run all studies, verify diagnostics, and regenerate all publication figures
python run_studies.py --all
python build_paper_assets.py

# Run C11 vs. Numba kernel benchmark and unit test suite
python run_studies.py --benchmark
pytest tests/test_reap.py -q
```

## 4. Citation, Contact, and License

```bibtex
@article{zhang2026reap,
  title   = {Recursive Bayesian Inference Without Uncertainty Collapse},
  author  = {Zhang, Hengtao and Wu, Yuanshan},
  journal = {Manuscript submitted to Bayesian Analysis},
  year    = {2026}
}
```

**Authors:** Hengtao Zhang (Guangdong Ocean University) and Yuanshan Wu (corresponding author, `wu@zuel.edu.cn`, Zhongnan University of Economics and Law).

Released under the [MIT License](LICENSE). For questions or issue reports, open a GitHub issue in this repository.
