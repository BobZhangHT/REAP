import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest
from numpy.linalg import inv, solve
from numpy.testing import assert_allclose as equal
from scipy.optimize import approx_fprime
from sklearn.base import clone

from methods import (
    GLMREAP,
    CurrentRealOnly,
    GaussianREAP,
    GaussianRobustREAP,
    GLMRobustREAP,
    GoldenRatioPower,
    NaivePool,
    NIGRegressionREAP,
    NIGRegressionRobustREAP,
    SandwichTempered,
    StaticPowerPrior,
    UncappedNPP,
    fixed_power_rho_and_cov,
    glm_terms,
    laplace_path,
    make_benchmark_learners,
    reap_ess_schedule,
    stationary_ess_ratio,
)
from run_studies import linear_scores, location, theorem3_asymptote

rng = np.random.default_rng(431)
X, S = rng.normal(size=(80, 4)), rng.normal(size=(150, 4))
y, z = rng.normal(size=80), rng.normal(size=150)
kw = {"X_s": S, "N_prev": 120}


def test_theorem3_asymptote():
    constant = theorem3_asymptote()
    assert constant > 0
    equal(theorem3_asymptote(k=0.5), 2 * constant, rtol=1e-12)
    # At zero prior precision the kernel is Gamma(a+d/2, rate=bias_norm**2/2).
    equal(theorem3_asymptote(h0=0), 7.0, rtol=1e-12)


@pytest.mark.parametrize("c", [1, 2])
def test_calibration(c):
    equal(stationary_ess_ratio(1, c)[0], (1 + np.sqrt(5)) / 2 if c == 1 else np.sqrt(2))
    for k in [0.01, 0.25, 1, 3]:
        x, a = stationary_ess_ratio(k, c)
        equal(fixed_power_rho_and_cov(a, k, c), [1, 0.95])
        equal(x, 1 + a / k)
    prev = 37
    for a, l, N in reap_ess_schedule([37, 80, 20], [150, 60], c)[1:]:
        n = N - l
        equal((n + l * l * (c / prev + a / l)) / N**2, 1 / N)
        prev = N
    V = np.eye(4) + 0.2
    mod = GaussianREAP(V, c).fit(X, **kw)
    equal(mod.cov_, V / mod.n_eff_)
    equal(mod.mean_, (X.sum(0) + mod.alpha_eff_ * S.sum(0)) / mod.n_eff_)


def test_niw():
    fit = GaussianREAP().fit(X, **kw)
    D = X - fit.mean_
    E = S - fit.mean_
    equal(fit.psi_[0], D.T @ D + fit.alpha_eff_ * E.T @ E)
    equal(fit.sigma_mean_, fit.psi_[0] / (fit.n_eff_ - 6))
    equal(fit.df_, fit.n_eff_ - 4)
    # Exact expectation over symmetric sigma points with nonzero generator bias.
    n, m, l = 80, 150, 40
    C = np.diag([1, 2, 3, 4])
    D = np.eye(4) / n + C / m + np.eye(4) / 120
    pts = np.vstack([np.linalg.cholesky(D), -np.linalg.cholesky(D)]) * 2 + 0.1
    equal(n * l / (n + l) * pts.T @ pts / 8, n * l / (n + l) * (D + 0.01))


@pytest.mark.parametrize(
    "cls,args,extra",
    [
        (GaussianRobustREAP, (), {"sigma_known": np.eye(4)}),
        (GaussianRobustREAP, (), {}),
        (NIGRegressionRobustREAP, (y,), {}),
    ],
)
def test_grid(cls, args, extra):
    def fit(q):
        return cls(n_quad=q, **extra).fit(
            X, *args, **kw, **({"y_s": z} if args else {})
        )

    a, b = fit(48), fit(96)
    for field in ["alpha_eff_", "mean_", "cov_"]:
        equal(getattr(a, field), getattr(b, field), rtol=0, atol=1e-8)
    assert a.alpha_eff_ < a.cap_
    if extra:
        assert np.linalg.eigvalsh((0.01 + a.n_eff_) * np.eye(4) - inv(a.cov_)).min() > 0


def test_bias():
    vals = [
        GaussianRobustREAP(1)
        .fit(np.zeros((n, 2)), X_s=np.ones((n, 2)), N_prev=n)
        .alpha_eff_
        for n in [100, 1000, 10000]
    ]
    assert vals[2] < vals[1] / 8 < vals[0] / 64


def test_nig():
    a = NIGRegressionREAP().fit(X, y, y_s=z, power=0, **kw)
    equal(a.log_C_, 0, atol=1e-14)
    P = X.T @ X + np.eye(4)
    equal(a.mean_, solve(P, X.T @ y))
    equal(a.scale_, 1 + ((y - X @ a.mean_) @ (y - X @ a.mean_) + a.mean_ @ a.mean_) / 2)
    equal(a.cov_, inv(P) * a.scale_[0] / 41)


@pytest.mark.parametrize("family", ["logistic", "poisson"])
@pytest.mark.parametrize("cls", [GLMREAP, GLMRobustREAP])
def test_glm(cls, family):
    b = np.arange(4) * 0.1
    r = (y > 0).astype(float)
    fun = lambda v: glm_terms(v, X, r, family == "logistic")
    _l, g, H = fun(b)
    equal(approx_fprime(b, lambda v: fun(v)[0], 1e-7), g, atol=2e-5)
    equal(approx_fprime(b, lambda v: fun(v)[1], 1e-7), -H, atol=2e-5)
    a = clone(cls(family)).set_params(method="hmc").fit(X, r, y_s=z > 0, **kw)
    d = a.diagnostics_
    assert d["rhat"] <= 1.01 and min(d["bulk"], d["tail"]) >= 400
    assert a.predict(X).shape == (80,)
    assert a.credible_contains(a.mean_)


@pytest.mark.parametrize(
    "cls",
    [
        CurrentRealOnly,
        StaticPowerPrior,
        NaivePool,
        UncappedNPP,
        GoldenRatioPower,
        SandwichTempered,
    ],
)
def test_api(cls):
    a = clone(cls(GaussianREAP(1))).fit(X, **kw)
    assert a.get_params()["estimator__c"] == 1
    assert a.predict(X).shape == X.shape
    assert a.credible_contains(a.mean_)


def test_predictive():
    from scipy.special import stdtr

    model = NIGRegressionREAP().fit(X, y)
    scores = linear_scores(model, S, z, 1)
    sd = np.sqrt(
        (1 + np.diag(S @ model.inv_prec_[0] @ S.T)) * model.scale_[0] / model.shape_[0]
    )
    u = (z - S @ model.mean_) / sd
    df = model.df_[0]
    # Finite differences of the Student CDF check the log density.
    equal(
        scores["ELPD"],
        np.log((stdtr(df, u + 1e-5) - stdtr(df, u - 1e-5)) / (2e-5 * sd)).mean(),
        atol=1e-8,
    )


def test_zero_log_C():
    _, _, Z = laplace_path(X, y, S, z, np.zeros(1), 0.5, True, False)
    equal(Z, 0, atol=1e-13)


@pytest.mark.parametrize(
    "mod,resp,synth", [(GLMREAP(), y > 0, z > 0), (NIGRegressionREAP(), y, z)]
)
def test_pooled(mod, resp, synth):
    model = SandwichTempered(mod).fit(X, resp, y_s=synth, **kw)
    assert np.isfinite(model.predict(X)).all()
    assert model.rate_ > 0


def test_c_backend_parity():
    import arviz_stats as az

    import _c_backend as native
    from methods import _chains_numba, _laplace_path_numba

    if not native.HAS_C_BACKEND:
        pytest.skip("C compiler unavailable")
    gen = np.random.default_rng(402)
    x, s = gen.normal(size=(100, 4)), gen.normal(size=(240, 4))
    beta = np.array([0.2, -0.35, 0.3, 0.15])
    for family in ("logistic", "poisson"):
        logistic = family == "logistic"

        def response(design, logistic=logistic):
            eta = design @ beta
            if logistic:
                return gen.binomial(1, 1 / (1 + np.exp(-eta))).astype(float)
            return gen.poisson(np.exp(eta)).astype(float)

        model = GLMRobustREAP(family, n_quad=32).fit(
            x, response(x), X_s=s, y_s=response(s), N_prev=len(x)
        )
        assert len(model.powers_) == 32
        for real in (True, False):
            args = (*model._args[:5], 0.5, logistic, real)
            for actual, expected in zip(
                native.laplace_path_c(*args), _laplace_path_numba(*args)
            ):
                equal(actual, expected, atol=1e-10, rtol=0)

        args = (
            *model._args,
            model.mean_,
            np.linalg.cholesky(model.cov_),
            134,
            500,
            1800,
        )
        chains, div = native.hmc_chains_c(*args)
        assert div == 0
        assert np.max(az.rhat(chains)) <= 1.01
        assert np.min(az.ess(chains, method="bulk")) >= 400
        assert np.min(az.ess(chains, method="tail", prob=0.05)) >= 400
        reference, _ = _chains_numba(*args)
        # Use posterior SD units for both coefficients and the sampled power.
        a, b = (v.reshape(-1, 5) for v in (chains, reference))
        sd = b.std(axis=0)
        equal((a.mean(0) - b.mean(0)) / sd, 0, atol=0.08)
        equal(np.cov((a / sd).T), np.cov((b / sd).T), rtol=0, atol=0.12)


def test_native_large_dimension_and_numba_fallback(monkeypatch):
    import _c_backend as native
    from methods import _laplace_path_numba

    gen = np.random.default_rng(65)
    x = gen.normal(size=(80, 65))
    args = (x, np.ones(80), x[:0], np.empty(0), np.array([0.0]), 2.0, True, True)
    expected = _laplace_path_numba(*args)
    for actual, ref in zip(laplace_path(*args), expected):
        equal(actual, ref, rtol=0, atol=1e-10)
    monkeypatch.setattr(native, "HAS_C_BACKEND", False)
    for actual, ref in zip(laplace_path(*args), expected):
        np.testing.assert_array_equal(actual, ref)


@pytest.mark.parametrize(
    "base,resp,synth",
    [
        (GaussianREAP(1), None, None),
        (GaussianREAP(), None, None),
        (NIGRegressionREAP(), y, z),
        (GLMREAP(), y > 0, z > 0),
        (GLMREAP("poisson"), y > 0, z > 0),
    ],
)
def test_factory(base, resp, synth):
    learners = make_benchmark_learners(base, True)
    assert list(learners) == [
        "REAP",
        "rREAP",
        "Current Real",
        "Golden Ratio",
        "Static Power",
        "Uncapped NPP",
        "Naive Pool",
        "Sandwich Tempered",
    ]
    assert list(make_benchmark_learners(base)) == list(learners)[:-1]
    for name, learner in learners.items():
        model = clone(learner)
        param = "estimator__c" if "estimator" in model.get_params() else "c"
        model.set_params(**{param: 2})
        assert model.get_params()[param] == 2
        assert model.fit(X, resp, y_s=synth, **kw) is model
        pred = model.predict(X)
        assert pred.shape == (X.shape if resp is None else y.shape)
        assert np.isfinite(pred).all() and model.credible_contains(model.mean_)
        if name == "Current Real":
            equal(model.mean_, clone(base).fit(X, resp).mean_)
        if name == "rREAP":
            assert 0 < model.alpha_eff_ < model.cap_


@pytest.mark.parametrize("cls", [GLMREAP, GLMRobustREAP])
@pytest.mark.parametrize("family", ["logistic", "poisson"])
@pytest.mark.parametrize("dim", [1, 4])
def test_backend_selection(cls, family, dim, monkeypatch):
    import _c_backend as native

    def fit(backend):
        return cls(family, backend=backend).fit(
            X[:, :dim], y > 0, X_s=S[:, :dim], y_s=z > 0, N_prev=120
        )

    ref = fit("numba")
    assert ref.backend_ == "numba"
    for backend in ["auto", "c"] if native.HAS_C_BACKEND else ["auto"]:
        model = fit(backend)
        assert model.backend_ == ("c" if native.HAS_C_BACKEND else "numba")
        for field in ("mean_", "cov_", "weights_", "log_C_"):
            equal(getattr(model, field), getattr(ref, field), rtol=0, atol=1e-10)
    monkeypatch.setattr(native, "HAS_C_BACKEND", False)
    assert fit("auto").backend_ == "numba"
    with pytest.raises(RuntimeError):
        fit("c")
    with pytest.raises(ValueError):
        fit("invalid")


def test_batched_location_matches_learners():
    gen = np.random.default_rng(731)
    x, s = gen.normal(size=(80, 5)), gen.normal(size=(150, 5))
    for name, model in make_benchmark_learners(GaussianREAP(1)).items():
        model.fit(x, X_s=s, N_prev=120)
        mu, (a, v, h, D) = location(
            name,
            x.mean(0, keepdims=True),
            s.mean(0, keepdims=True),
            80,
            150,
            model.cap_,
        )
        equal(mu[0], model.mean_, atol=1e-12)
        equal(a[0], model.alpha_eff_)
        equal(v[0] * np.eye(5) + h[0] * np.outer(D[0], D[0]), model.cov_, atol=1e-12)


@pytest.mark.parametrize("name", ["REAP", "rREAP", "Uncapped NPP"])
def test_nig_study_parity(name):
    import run_studies as studies

    gen = np.random.default_rng(113)
    real = studies._nig_batch(gen, 3, 100)
    synth = studies._nig_batch(gen, 3, 400)
    synth[1, :, -1] += 0.5
    test = studies._nig_batch(gen, 3, 100)
    powers, logw = studies._nig_grid(name, 200 / (200 + 2 * 400))
    fit = studies._nig_fit(
        real.transpose(0, 2, 1) @ real, synth.transpose(0, 2, 1) @ synth, powers, logw
    )
    mean, variance, weights, means, factors, rates, shape = fit
    scores = studies._nig_scores(fit, powers, test)
    for i, (r, s, te) in enumerate(zip(real, synth, test)):
        ref = (
            NIGRegressionREAP(c=2)
            if name == "REAP"
            else NIGRegressionRobustREAP(c=2, uncapped=name == "Uncapped NPP")
        )
        ref.fit(r[:, :-1], r[:, -1], X_s=s[:, :-1], y_s=s[:, -1], N_prev=200)
        for actual, expected in [
            (powers, ref.powers_),
            (weights[i], ref.weights_),
            (means[i], ref.means_),
            (shape, ref.shape_),
            (rates[i], ref.scale_),
            (factors[i] @ factors[i].transpose(0, 2, 1), ref.inv_prec_),
            (mean[i], ref.mean_),
            (variance[i], ref.variance_),
        ]:
            equal(actual, expected, rtol=0, atol=1e-10)
        truth = studies.NIG_TRUTH
        expected = [
            np.sum((ref.mean_ - truth) ** 2),
            ref.credible_contains(truth),
            linear_scores(ref, te[:, :-1], te[:, -1], 1)["PCov"],
            (ref.variance_ - 1) ** 2,
            ref.alpha_eff_,
        ]
        equal(scores[i], expected, rtol=0, atol=1e-10)
