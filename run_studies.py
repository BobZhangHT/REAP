"""Shared paired comparisons and predictive integration."""

import os

for key in [
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[key] = "1"
import argparse
import json
import time
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
from joblib import Parallel, delayed
from numba import njit
from scipy import special
from scipy.integrate import quad
from scipy.special import expit, gammaln, roots_hermitenorm
from scipy.stats import chi2, wishart
from scipy.stats import t as student_t
from sklearn.base import clone
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from threadpoolctl import threadpool_limits

import _c_backend as native
from methods import (
    GLMREAP,
    GaussianREAP,
    GLMRobustREAP,
    NIGRegressionREAP,
    _chains_numba,
    _laplace_path_numba,
    f,
    fixed_power_rho_and_cov,
    grid,
    importance_normalizers,
    inv,
    make_benchmark_learners,
    niw_log,
    reap_ess_step,
    sample_glm_hmc,
    softmax,
    solve,
    stationary_ess_ratio,
)

ROOT = Path(__file__).resolve().parent / "results"
SEED = 20261222
names = list(make_benchmark_learners(GaussianREAP()))


def models(family, c, subset=names):
    base = NIGRegressionREAP(c=c) if family == "linear" else GLMREAP(family, c)
    for name, learner in make_benchmark_learners(base).items():
        if name in subset:
            yield name, clone(learner)


def summary(rows):
    result = {}
    for name in rows[0]:
        items = [row[name] for row in rows]
        result[name] = summarize({k: [i[k] for i in items] for k in items[0]})
    return result


def summarize(metrics):
    out = {}
    for k, v in metrics.items():
        v = np.asarray(v, float)
        out[k] = float(v.mean())
        out[k + "_MCSE"] = float(v.std(ddof=1) / np.sqrt(len(v)))
    return out


def save(name, data, start):
    ROOT.mkdir(exist_ok=True)
    data.update(seed=SEED, seconds=time.perf_counter() - start)
    (ROOT / (name + ".json")).write_text(
        json.dumps(data, indent=2, allow_nan=False, default=float)
    )
    print(name, data["seconds"], flush=True)


def metrics(mu, V, truth, a):
    s = np.sqrt(np.diag(V))
    e = mu - truth
    return {
        "MSE": e @ e,
        "JCov": float(e @ np.linalg.solve(V, e) <= chi2.ppf(0.95, len(e))),
        "MCov": np.mean(abs(e) <= 1.959964 * s),
        "Width": 3.919928 * s.mean(),
        "alpha": a,
    }


nodes, w = roots_hermitenorm(40)
w /= np.sqrt(2 * np.pi)


def predictive(fit, X, y, draws=None):
    if draws is None:
        loc = fit.means_ @ X.T
        sd = np.sqrt(np.einsum("ij,qjk,ik->qi", X, fit.covs_, X))
        eta = (
            (loc[:, :, None] + sd[:, :, None] * nodes)
            .transpose(0, 2, 1)
            .reshape(-1, len(y))
        )
        weights = np.outer(fit.weights_, w).ravel()
    else:
        eta = draws @ X.T
        weights = np.full(len(eta), 1 / len(eta))
    if fit.family == "logistic":
        p = weights @ expit(eta)
        return {
            "ELPD": np.mean(np.log(np.maximum(np.where(y, p, 1 - p), 1e-300))),
            "Brier": np.mean((p - y) ** 2),
        }
    return {
        "ELPD": np.mean(
            np.logaddexp.reduce(
                y * eta - np.exp(eta) + np.log(weights[:, None]), axis=0
            )
            - gammaln(y + 1)
        )
    }


def reference(fit, X, y, seed, truth):
    chains, d = sample_glm_hmc(fit, seed=seed)
    flat = chains.reshape(-1, chains.shape[-1])
    B = flat[:, :-1]
    V = np.cov(B.T)
    pred = predictive(fit, X, y, B)
    d.update(
        cov_error=np.linalg.norm(V - fit.cov_),
        relative_cov_error=np.linalg.norm(V - fit.cov_) / np.linalg.norm(V),
        delta_ELPD=pred["ELPD"] - predictive(fit, X, y)["ELPD"],
    )
    return dict(**metrics(B.mean(0), V, truth, flat[:, -1].mean()), **pred), d


def diagnostics(ds):
    return {
        "fits": len(ds),
        "max_rhat": max(d["rhat"] for d in ds),
        "min_bulk": min(d["bulk"] for d in ds),
        "min_tail": min(d["tail"] for d in ds),
        "max_cov_error": max(d["cov_error"] for d in ds),
        "max_abs_delta_ELPD": max(abs(d["delta_ELPD"]) for d in ds),
        "retries": sum(len(d["attempts"]) - 1 for d in ds),
        "divergences": sum(d["divergences"] for d in ds),
        "failures": sum(
            d["rhat"] > 1.01 or min(d["bulk"], d["tail"]) < 400 for d in ds
        ),
    }


def glm_block(family, c, lam, start):
    from _c_backend import backend_info

    n = 150 if family == "logistic" else 100
    m = 4 * n
    truth = np.array([0.2, -0.35, 0.3, 0.15])
    logistic = family == "logistic"
    shifted = logistic and c == 1
    subset = names if lam == 1 else ["REAP", "rREAP", "Current Real", "Naive Pool"]
    rows = []
    checks = []
    for i in range(start, start + 25):
        rng = np.random.default_rng([SEED, 2, int(logistic), c, i])

        def batch(n, b, scale=1, rng=rng):
            X = rng.uniform(-np.sqrt(3), np.sqrt(3), (n, 4)) * scale
            eta = X @ b
            return X, rng.binomial(1, special.expit(eta)) if logistic else rng.poisson(
                np.exp(eta)
            )

        fit = GLMREAP(family, c).fit(*batch(n, truth))
        x = 1.0
        for t in range(1, 16):
            X, y = batch(n, truth)
            b = fit.mean_ if c == 1 else rng.multivariate_normal(fit.mean_, fit.cov_)
            S, z = batch(m, b, lam)
            kw = {"X_s": S, "y_s": z, "N_prev": fit.n_eff_}
            fit = GLMREAP(family, c).fit(X, y, **kw)
            if shifted:

                def gram(D, fit=fit):
                    p = special.expit(D @ fit.mean_)
                    return D.T @ ((p * (1 - p))[:, None] * D) / len(D)

                ratio = np.trace(solve(gram(X), gram(S))) / 4
                adj = x / (x + 4 * ratio)
                x = 1 + 4 * ratio * adj
        row = {}
        test = batch(200, truth)
        for name, mod in models(family, c, subset):
            model = fit if name == "REAP" else mod.fit(X, y, **kw)
            row[name] = metrics(model.mean_, model.cov_, truth, model.alpha_eff_)
            if lam == 1 and i < (3 if c == 1 else 2) and name in ["REAP", "rREAP"]:
                ref, d = reference(
                    model,
                    *test,
                    SEED + 1000 * int(logistic) + 100 * c + 10 * i + names.index(name),
                    truth,
                )
                checks.append(
                    dict(
                        **d,
                        family=family,
                        c=c,
                        index=i,
                        method=name,
                        hmc=ref,
                        backend=backend_info()["backend"],
                    )
                )
        if shifted:
            g = GLMREAP().fit(X, y, power=adj, **kw)
            row["Gram REAP"] = metrics(g.mean_, g.cov_, truth, adj)
        rows.append(row)
    return rows, checks


def study2():
    A, B, checks = {}, {}, []
    with Parallel(n_jobs=16, verbose=3) as parallel:
        for family, c, lam in [
            ("logistic", 1, 1),
            ("poisson", 1, 1),
            ("logistic", 2, 1),
            ("poisson", 2, 1),
            ("logistic", 1, 0.5),
            ("logistic", 1, 2),
        ]:
            blocks = parallel(
                delayed(glm_block)(family, c, lam, i) for i in range(0, 2000, 25)
            )
            rows = [r for group, _ in blocks for r in group]
            checks.extend(d for _, group in blocks for d in group)
            stats = summary(rows)
            if lam == 1:
                A[f"{family},c={c}"] = {k: v for k, v in stats.items() if k in names}
            if c == 1 and family == "logistic":
                B[str(lam)] = {
                    k: stats[k]
                    for k in [
                        "REAP",
                        "Gram REAP",
                        "rREAP",
                        "Current Real",
                        "Naive Pool",
                    ]
                }
            print(family, c, lam, stats["REAP"]["JCov"], flush=True)
    return {
        "study2A": A,
        "study2B": B,
        "hmc": checks,
        "diagnostics": diagnostics(checks),
    }


def phase(k, c):
    n = 100
    m = int(n / k)
    rng = np.random.default_rng([SEED, 11, m, c])
    noise = rng.standard_normal((61, 2000, 5))
    rows = []
    for a in [*np.arange(11) / 10, stationary_ess_ratio(k, c)[1]]:
        mu = noise[0] / np.sqrt(n)
        v = post = 1 / n
        w = n / (n + a * m)
        for t in range(1, 31):
            extra = 1 / m + (c - 1) * post
            mu = w * noise[t] / np.sqrt(n) + (1 - w) * (
                mu + np.sqrt(extra) * noise[t + 30]
            )
            v = w * w / n + (1 - w) ** 2 * (v + extra)
            post = w / n
        rho, coverage = fixed_power_rho_and_cov(a, k, c)
        loss = (mu**2).sum(1)
        rows.append(
            dict(
                alpha=a,
                rho=rho,
                stationary_JCov=coverage,
                stationary_MSE=5 * rho * post,
                exact_JCov=chi2.cdf(chi2.ppf(0.95, 5) * post / v, 5),
                exact_MSE=5 * v,
                **summarize({"MSE": loss, "JCov": loss <= post * chi2.ppf(0.95, 5)}),
            )
        )
    return rows


def location(name, r, s, n, m, cap, q_nodes=48):
    """Identity covariance. Mixture covariance is isotropic plus a rank-one term."""
    if name in ("rREAP", "Beta21", "Uncapped NPP"):
        u, L = grid(q_nodes, 2 if name == "Beta21" else 1, 1)
        A = u * (1 if name == "Uncapped NPP" else cap)
        p = 0.01 + m * A
        g = m * A / p
        delta = r[:, None, :] - s[:, None, :] * g[None, :, None]
        prec = n * p / (n + p)
        W = softmax(
            L + 2.5 * np.log(prec) - 0.5 * prec * np.sum(delta**2, axis=2), axis=1
        )
        q = m * A / (p + n)
        a = W @ A
        borrow = W @ q
        var = W @ (1 / (p + n))
        spread = np.maximum(0, W @ (q * q) - borrow**2)
        base = n * r / (n + 0.01)
    else:
        a = np.full(
            len(r),
            dict(zip(names, [cap, 0, 0, stationary_ess_ratio(n / m)[1], 0.5, 0, 1]))[
                name
            ],
        )
        borrow = m * a / (n + m * a)
        var = 1 / (n + m * a)
        spread = np.zeros(len(r))
        base = r
    D = s - base
    mu = base + borrow[:, None] * D
    return mu, (a, var, spread, D)


def location_stats(mu, parts):
    a, v, h, D = parts
    mse = (mu**2).sum(1)
    stat = (mse - h * (mu * D).sum(1) ** 2 / (v + h * (D**2).sum(1))) / v
    width = 3.919928 * np.sqrt(v[:, None] + h[:, None] * D**2).mean(1)
    return summarize(
        {"MSE": mse, "JCov": stat <= chi2.ppf(0.95, 5), "Width": width, "alpha": a}
    )


def persistent_bias_cell(n, bias_norm=0.5, k=0.25, c=1, T=20, R=2000, q_nodes=48):
    m = round(n / k)
    rng = np.random.default_rng([SEED, 31, n, m, c])
    real = rng.normal(size=(T + 1, R, 5)) / np.sqrt(n)
    noise = rng.normal(size=(T, R, 5)) / np.sqrt(m)
    noise[:, :, 0] += bias_norm
    result = {}
    for name in ("REAP", "rREAP", "Current Real", "Uncapped NPP", "Naive Pool"):
        mu, N = real[0], n
        for t in range(T):
            cap, _, N = reap_ess_step(N, n, m, c)
            mu, parts = location(name, real[t + 1], mu + noise[t], n, m, cap, q_nodes)
        row = location_stats(mu, parts)
        row.update(n_alpha=n * row["alpha"], n_alpha_MCSE=n * row["alpha_MCSE"])
        result[name] = row
    return result


def theorem3_asymptote(bias_norm=0.5, k=0.25, a=1.0, d=5, h0=0.01):
    if bias_norm <= 0:
        raise ValueError("Persistent bias requires a positive norm")
    split = 10 / bias_norm**2

    def moment(j):
        def integrand(s):
            p = h0 + s
            g = p ** (d / 2) * np.exp(-0.5 * s**2 * bias_norm**2 / p)
            return s ** (a + j - 1) * g

        return sum(
            quad(integrand, lo, hi, epsabs=1e-12, epsrel=1e-12)[0]
            for lo, hi in ((0, split), (split, np.inf))
        )

    return k * moment(1) / moment(0)


def study3a():
    ns = [50, 100, 200, 400, 800, 1600]
    cells = {str(n): persistent_bias_cell(n) for n in ns}
    ref = persistent_bias_cell(ns[-1], q_nodes=192)["rREAP"]
    last = cells[str(ns[-1])]["rREAP"]
    diffs = {
        key: abs(last[key] - ref[key]) for key in ("MSE", "JCov", "alpha", "n_alpha")
    }

    def slope(x):
        y = [cells[str(n)]["rREAP"]["alpha"] for n in x]
        return float(np.polyfit(np.log(x), np.log(y), 1)[0])

    result = {
        "bias_norm": 0.5,
        "k": 0.25,
        "c": 1,
        "T": 20,
        "R": 2000,
        "q_nodes": 48,
        "cells": cells,
        "C_th": theorem3_asymptote(),
        "slope_all": slope(ns),
        "slope_200_plus": slope(ns[2:]),
        "quadrature": {
            "n": ns[-1],
            "method": "rREAP",
            "q192": ref,
            "abs_diff": diffs,
            "max_abs_diff_q48_q192": max(diffs.values()),
        },
    }
    print("Study 3A     estimates (MCSE)")
    print(
        "   n Method          MSE                 JCov                Width               alpha               n_alpha"
    )
    for n, methods in cells.items():
        for method, row in methods.items():
            print(
                f"{n:>4} {method:<13}",
                " ".join(
                    f"{row[key]:.6g} ({row[key + '_MCSE']:.4g})".ljust(19)
                    for key in ("MSE", "JCov", "Width", "alpha", "n_alpha")
                ),
            )
    print("Theory k I1/I0 =", result["C_th"])
    print("OLS slopes (all, n >= 200)", result["slope_all"], result["slope_200_plus"])
    print("rREAP n=1600 Q=48 vs Q=192", diffs, "max =", max(diffs.values()))
    return result


def append_study3a():
    path = ROOT / "sim_results.json"
    data = json.loads(path.read_text())
    data["study3A"] = study3a()
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def bias(h, m=200, c=1, single=False):
    n, T = (100, 1) if single else (50, 20)
    rng = np.random.default_rng([SEED, 12 if single else 3, m, c, h])
    real = rng.normal(size=(T + 1, 2000, 5)) / np.sqrt(n)
    noise = rng.normal(size=(T, 2000, 5)) / np.sqrt(m)
    noise[:, :, 0] += h / np.sqrt(n)
    if c == 2:
        noise += rng.normal(size=noise.shape) / np.sqrt(n)
    methods = (
        ["REAP", "rREAP", "Current Real", "Naive Pool", "Uncapped NPP"]
        if single
        else names + ["Beta21"]
    )
    own, common = {}, {}
    for name in methods:
        mu = real[0]
        N = n
        for t in range(T):
            cap, _, N = reap_ess_step(N, n, m, c)
            s = mu + noise[t]
            mu, parts = location(name, real[t + 1], s, n, m, cap)
        if name == "REAP":
            shared = s
        own[name] = location_stats(mu, parts)
        common[name] = location_stats(*location(name, real[-1], shared, n, m, cap))
    return own if single else {"recursive": own, "common": common}


def outer(v):
    return v[..., None] * v[..., None, :]


def mv(M, v):
    return (M @ v[..., None])[..., 0]


def niw_cell(k, c, name):
    """Recursive NIW draws from Gaussian sufficient statistics and Bartlett factors."""
    n, m, d, R = 100, int(100 / k), 4, 2000
    I = np.eye(d)
    rng = np.random.default_rng([SEED, 13, m, c])
    robust = name in ("rREAP", "Uncapped NPP")
    k0, v0, P = (0.01, 6, I) if robust else (0, -1, 0)
    N = n
    g = gen = None
    for t in range(21):
        r = rng.normal(size=(R, d)) / np.sqrt(n)
        W = wishart.rvs(n - 1, I, size=R, random_state=rng)
        if t == 0:
            mu = n * r / (n + k0)
            U = P + W + n * k0 / (n + k0) * outer(r)
            F = np.full(R, n + v0, dtype=float)
            K = np.full(R, n + k0)
            C = U / (n + v0 - d - 1)
        else:
            cap, _, N = reap_ess_step(N, n, m, c)
            B = np.linalg.cholesky(gen)
            s = g + mv(B, rng.normal(size=(R, d))) / np.sqrt(m)
            S = (
                B
                @ wishart.rvs(m - 1, I, size=R, random_state=rng)
                @ B.transpose(0, 2, 1)
            )
            if robust:
                u, L = grid(48, 1, 1)
                A = u * (1 if name == "Uncapped NPP" else cap)
            else:
                A = np.array(
                    [
                        dict(
                            zip(
                                names,
                                [cap, 0, 0, stationary_ess_ratio(k)[1], 0.5, 0, 1],
                            )
                        )[name]
                    ]
                )
            l = m * A
            count = n + l
            K0 = k0 + count
            F0 = v0 + count
            means = (n * r[:, None] + l[:, None] * s[:, None]) / K0[:, None]
            Ps = (
                P
                + W[:, None]
                + A[:, None, None] * S[:, None]
                + (n * l / count)[:, None, None] * outer(r - s)[:, None]
                + (k0 * K0 / count)[:, None, None] * outer(means)
            )
            if robust:
                Q = (
                    P
                    + A[:, None, None] * S[:, None]
                    + (k0 * l / (k0 + l))[:, None, None] * outer(s)[:, None]
                )
                weights = softmax(
                    L + niw_log(K0, F0, Ps) - niw_log(k0 + l, v0 + l, Q), axis=1
                )
            else:
                weights = np.ones((R, 1))
            mu = np.einsum("ij,ijk->ik", weights, means)
            Sig = Ps / (F0 - d - 1)[:, None, None]
            C = np.einsum("ij,ijkl->ikl", weights, Sig)
            if t == 20:
                V = np.einsum(
                    "ij,ijkl->ikl",
                    weights,
                    Sig / K0[:, None, None] + outer(means - mu[:, None]),
                )
                loss = np.sum(mu**2, axis=1)
                q = np.sum(mu * mv(inv(V), mu), axis=1)
                cut = (
                    chi2.ppf(0.95, d)
                    if robust
                    else d * f.ppf(0.95, d, F0 - d + 1) * (F0 - d - 1) / (F0 - d + 1)
                )
                # Gaussian inverse-information Wald metric on vech, including mixture spread.
                i, j = np.tril_indices(d)
                E = Sig[:, :, i, j] - C[:, None, i, j]
                G = outer(E)
                for a, (ia, ja) in enumerate(zip(i, j)):
                    G[:, :, a, :] += (
                        Sig[:, :, ia, i] * Sig[:, :, ja, j]
                        + Sig[:, :, ia, j] * Sig[:, :, ja, i]
                    ) / (F0 - v0)[:, None]
                H = np.einsum("ij,ijkl->ikl", weights, G)
                e = (C - I)[:, i, j]
                stat = (e * mv(inv(H), e)).sum(1)
                return summarize(
                    {
                        "MSE": loss,
                        "JCov": q <= cut,
                        "CovMSE": ((C - I) ** 2).sum((1, 2)),
                        "CovJCov": stat <= chi2.ppf(0.95, len(i)),
                        "alpha": weights @ A,
                    }
                )
            if c == 2:
                idx = np.sum(weights.cumsum(1) < rng.random((R, 1)), axis=1)
                U = Ps[np.arange(R), idx]
                K, F = K0[idx], F0[idx]
                selected = means[np.arange(R), idx]
        g, gen = mu, C
        if c == 2:
            if t == 0:
                selected = mu
            # Inverse Wishart via inverse of a Wishart with scale U^{-1}.
            D = np.tril(rng.normal(size=(R, d, d)), -1)
            D[:, np.arange(d), np.arange(d)] = np.sqrt(
                rng.chisquare(F[:, None] - np.arange(d))
            )
            B = np.linalg.cholesky(inv(U)) @ D
            gen = inv(B @ B.transpose(0, 2, 1))
            g = selected + mv(
                np.linalg.cholesky(gen), rng.normal(size=(R, d))
            ) / np.sqrt(K[:, None])


def simulations():
    start = time.perf_counter()
    data = study2()
    data["R"] = 2000
    cells = [(k, c) for k in [0.25, 1] for c in [1, 2]]
    data["study1A"] = {f"k={k},c={c}": phase(k, c) for k, c in cells}
    with Parallel(n_jobs=14) as parallel:
        results = parallel(
            delayed(niw_cell)(k, c, name) for k, c in cells for name in names
        )
        data["study1B"] = {
            f"k={k},c={c}": dict(zip(names, results[i * 7 : i * 7 + 7]))
            for i, (k, c) in enumerate(cells)
        }
        hs = [0, 1, 2, 3, 4, 6, 8, 12]
        data["study3"] = dict(zip(map(str, hs), parallel(delayed(bias)(h) for h in hs)))
    data["study1C"] = {
        f"m={m},c={c}": bias(0, m, c, True)
        for m in [50, 100, 400, 1600, 6400]
        for c in [1, 2]
    }
    data["study3A"] = study3a()
    print(data["diagnostics"])
    save("sim_results", data, start)


# Supplementary Study S.1
NIG_TRUTH = np.array([0.5, -0.4, 0.3, -0.2, 0.25])
NIG_REGIMES = ("matched_c1", "matched_c2", "biased_c1")
NIG_METRICS = ("mse", "jcov", "pcov", "sig_mse", "alpha")


def _nig_grid(name, cap):
    if name in ("rREAP", "Uncapped NPP"):
        nodes, logw = grid(48, 1, 1)
        return (nodes * cap if name == "rREAP" else nodes), logw
    power = {
        "REAP": cap,
        "Current Real": 0.0,
        "Golden Ratio": stationary_ess_ratio(0.25, 1)[1],
        "Static Power": 0.5,
        "Naive Pool": 1.0,
    }[name]
    return np.array([power]), np.zeros(1)


@njit(nogil=True)
def _nig_components(real, synth, powers, shape, prior_shape):
    # Cholesky of the augmented [X,y] Gram matrix with prior diag(I,2b).
    # The final Schur complement is twice the updated inverse-gamma rate.
    r, q, d = len(real), len(powers), 5
    means = np.empty((r, q, d))
    factors = np.empty((r, q, d, d))
    rates = np.empty((r, q))
    evidence = np.zeros((r, q))
    L = np.zeros((6, 6))
    for i in range(r):
        for j in range(q):
            # Only mixtures need the synthetic-only normalizing constant.
            for full in range(int(q == 1), 2):
                logdet_half = 0.0
                for a in range(6):
                    for b in range(a + 1):
                        v = powers[j] * synth[i, a, b] + full * real[i, a, b]
                        if a == b:
                            v += 2.0 if a == d else 1.0
                        for k in range(b):
                            v -= L[a, k] * L[b, k]
                        if a == b:
                            L[a, b] = np.sqrt(v)
                            if a < d:
                                logdet_half += np.log(L[a, b])
                        else:
                            L[a, b] = v / L[b, b]
                rate = 0.5 * L[d, d] ** 2
                u = shape[j] if full else prior_shape[j]
                evidence[i, j] += (1 if full else -1) * (
                    -logdet_half - u * np.log(rate)
                )
            rates[i, j] = rate
            # Back solve for the mean and L^{-T}, a square root of inv_prec.
            for a in range(d - 1, -1, -1):
                v = L[d, a]
                for k in range(a + 1, d):
                    v -= L[k, a] * means[i, j, k]
                means[i, j, a] = v / L[a, a]
                for b in range(d):
                    v = 1.0 if a == b else 0.0
                    for k in range(a + 1, b + 1):
                        v -= L[k, a] * factors[i, j, k, b]
                    factors[i, j, a, b] = v / L[a, a]
    return means, factors, rates, evidence


def _nig_fit(real, synth, powers, logw):
    prior_shape = 2 + 400 * powers / 2
    shape = prior_shape + 100 / 2
    means, factors, rates, evidence = _nig_components(
        real, synth, powers, shape, prior_shape
    )
    # Terms depending on the real batch size alone cancel in the softmax.
    weights = softmax(evidence + logw + gammaln(shape) - gammaln(prior_shape), axis=1)
    mean = np.einsum("rq,rqd->rd", weights, means)
    variance = (weights * (rates / (shape - 1))).sum(axis=1)
    return mean, variance, weights, means, factors, rates, shape


def _nig_release(rng, fit, regime):
    mean, variance, weights, means, factors, rates, shape = fit
    if regime == "matched_c2":
        i = np.arange(len(mean))
        u = rng.random((len(i), 1))
        j = (weights[:, :-1].cumsum(axis=1) < u).sum(axis=1)
        variance = rates[i, j] / rng.gamma(shape[j])
        z = rng.standard_normal(mean.shape) * np.sqrt(variance[:, None])
        mean = means[i, j] + np.einsum("rij,rj->ri", factors[i, j], z)
    elif regime == "biased_c1":
        mean = mean.copy()
        mean[:, 0] += 0.5
    return mean, variance


def _nig_batch(rng, r, n, theta=NIG_TRUTH, variance=1.0):
    batch = np.empty((r, n, 6))
    batch[:, :, 0] = 1
    batch[:, :, 1:] = rng.standard_normal((r, n, 5))
    batch[:, :, 5] *= np.sqrt(np.asarray(variance).reshape(-1, 1))
    batch[:, :, 5] += np.einsum("...ni,...i->...n", batch[:, :, :5], theta)
    return batch


def _nig_scores(fit, powers, test):
    mean, variance, w, means, factors, rates, shape = fit
    delta = mean - NIG_TRUTH
    centered = means - mean[:, None]
    inv_prec = factors @ factors.swapaxes(-1, -2)
    cov = np.einsum("rq,rqij->rij", w * (rates / (shape - 1)), inv_prec)
    cov += np.einsum("rq,rqi,rqj->rij", w, centered, centered)
    distance = (delta * solve(cov, delta[..., None])[..., 0]).sum(axis=1)
    if len(powers) == 1:
        a = shape[0]
        cutoff = 5 * (a - 1) / a * f.ppf(0.95, 5, 2 * a)
    else:
        cutoff = chi2.ppf(0.95, 5)
    X, y = test[:, :, :5], test[:, :, 5]
    loc = means @ X.swapaxes(1, 2)
    leverage = np.einsum("rni,rqij,rnj->rqn", X, inv_prec, X)
    sd = np.sqrt((1 + leverage) * (rates / shape)[:, :, None])
    cdf = special.stdtr(2 * shape[:, None], (y[:, None] - loc) / sd)
    p = np.einsum("rq,rqn->rn", w, cdf)
    pcov = ((p >= 0.025) & (p <= 0.975)).mean(axis=1)
    return np.column_stack(
        (
            (delta**2).sum(axis=1),
            distance <= cutoff,
            pcov,
            (variance - 1) ** 2,
            w @ powers,
        )
    )


def _nig_block(regime, start, r, T):
    rng = np.random.default_rng([SEED, NIG_REGIMES.index(regime), start])
    c = 2 if regime == "matched_c2" else 1
    count = 100
    batch = _nig_batch(rng, r, 100)
    real = batch.swapaxes(1, 2) @ batch
    initial = _nig_fit(real, np.zeros_like(real), *_nig_grid("Current Real", 0))
    fits = dict.fromkeys(names, initial)
    test = _nig_batch(rng, r, 100)
    scores = {}
    for t in range(1, T + 1):
        cap, _, count = reap_ess_step(count, 100, 400, c)
        batch = _nig_batch(rng, r, 100)
        real = batch.swapaxes(1, 2) @ batch
        for name in names:
            if name == "Current Real":
                synth = np.zeros_like(real)
            else:
                S = _nig_batch(rng, r, 400, *_nig_release(rng, fits[name], regime))
                synth = S.swapaxes(1, 2) @ S
            powers, logw = _nig_grid(name, cap)
            fits[name] = _nig_fit(real, synth, powers, logw)
            if t == T:
                scores[name] = _nig_scores(fits[name], powers, test)
    return scores


def study_nig(R=2000, T=15, write=True):
    start = time.perf_counter()
    data = {
        "R": R,
        "T": T,
        "n": 100,
        "m": 400,
        "Q": 48,
        "theta": NIG_TRUTH.tolist(),
        "sigma2": 1.0,
    }
    with Parallel(n_jobs=min(12, os.cpu_count() or 1), backend="threading") as pool:
        for regime in NIG_REGIMES:
            blocks = pool(
                delayed(_nig_block)(regime, i, min(125, R - i), T)
                for i in range(0, R, 125)
            )
            data[regime] = {}
            for name in names:
                rows = np.concatenate([block[name] for block in blocks])
                if not np.isfinite(rows).all():
                    raise ValueError((regime, name))
                data[regime][name] = summarize(dict(zip(NIG_METRICS, rows.T)))
    if write:
        save("nig_sim_results", data, start)
    return data


def linear_scores(fit, X, y, scale):
    loc = fit.means_ @ X.T
    sd = np.sqrt(
        (1 + np.einsum("ij,qjk,ik->qi", X, fit.inv_prec_, X))
        * (fit.scale_ / fit.shape_)[:, None]
    )
    u = (y - loc) / sd
    df = fit.df_[:, None]
    p = fit.weights_ @ special.stdtr(df, u)
    density = fit.weights_ @ (
        np.exp(
            special.gammaln((df + 1) / 2)
            - special.gammaln(df / 2)
            - 0.5 * np.log(df * np.pi)
            - 0.5 * (df + 1) * np.log1p(u**2 / df)
        )
        / sd
    )
    return {
        "TestMSE": np.mean(((y - fit.predict(X)) * scale) ** 2),
        "ELPD": np.log(density / scale).mean(),
        "PCov": np.mean((p >= 0.025) & (p <= 0.975)),
    }


def synthesize(rng, fit, X, y, m, regime, clinical, seed):
    idx = rng.integers(len(X), size=m)
    S = X[idx].copy()
    if clinical:
        S[:, 1:] += rng.normal(0, 0.15, S[:, 1:].shape)
    if regime == "CART":
        tree = (DecisionTreeClassifier if clinical else DecisionTreeRegressor)(
            min_samples_leaf=4, random_state=seed
        ).fit(X, y)
        leaves = tree.apply(X)
        donors = np.array(
            [rng.choice(np.flatnonzero(leaves == leaf)) for leaf in tree.apply(S)]
        )
        if clinical:
            return S, y[donors]
        return S, tree.predict(S) + (y - tree.predict(X))[donors]
    b = fit.mean_.copy()
    direction = (-1.0) ** np.arange(len(b))
    if clinical:
        b = rng.multivariate_normal(b, fit.cov_) + 1.46 * direction / np.sqrt(len(b))
        return S, rng.binomial(1, special.expit(S @ b))
    if regime == "biased":
        b += np.r_[0.5, 0.15 * direction[1:]]
    return S, S @ b + rng.normal(0, np.sqrt(fit.variance_), m)


def split(i, clinical):
    D = load_breast_cancer() if clinical else load_diabetes()
    X = D.data[:, [0, 1, 4, 6, 7, 8, 9]] if clinical else D.data
    y = D.target.astype(float)
    n = int(0.75 * len(X))
    idx = np.random.default_rng([SEED, 4, int(clinical), i]).permutation(len(X))
    tr, te = idx[:n], idx[n:]
    X = (X - X[tr].mean(0)) / X[tr].std(0)
    X = np.column_stack([np.ones(len(X)), X])
    scale = 1
    if not clinical:
        scale = y[tr].std()
        y = (y - y[tr].mean()) / scale
    family, c, base = (
        ("logistic", 2, GLMREAP) if clinical else ("linear", 1, NIGRegressionREAP)
    )
    truth = base(c=c).fit(X[tr], y[tr]).mean_
    batches = np.array_split(tr, 16)
    results = {}
    checks = []
    for j, regime in enumerate(
        ["biased", "CART"] if clinical else ["matched", "biased", "CART"]
    ):
        rng = np.random.default_rng([SEED, 5, int(clinical), i, j])
        prev = batches[0]
        fit = base(c=c).fit(X[prev], y[prev])
        for step, current in enumerate(batches[1:], 1):
            m = 2 * len(current)
            S, z = synthesize(
                rng, fit, X[prev], y[prev], m, regime, clinical, SEED + i * 16 + step
            )
            kw = {"X_s": S, "y_s": z, "N_prev": fit.n_eff_}
            fit = base(c=c).fit(X[current], y[current], **kw)
            prev = current
        row = {}
        hmc = {}
        for name, model in models(family, c):
            mod = fit if name == "REAP" else model.fit(X[current], y[current], **kw)
            mod = getattr(mod, "model_", mod)
            scores = metrics(mod.mean_, mod.cov_, truth, mod.alpha_eff_)
            if clinical:
                scores.update(predictive(mod, X[te], y[te]))
            else:
                scores.update(linear_scores(mod, X[te], y[te], scale))
            row[name] = scores
            if (
                clinical
                and regime == "biased"
                and name in ["rREAP", "REAP", "Uncapped NPP", "Current Real"]
            ):
                hmc[name], diag = reference(
                    mod, X[te], y[te], SEED + 5000 + 10 * i + names.index(name), truth
                )
                checks.append(dict(**diag, split=i, method=name, backend=mod.backend_))
        results[regime] = row
        if hmc:
            results["biased_HMC"] = hmc
    return results, checks


def aggregate(rows):
    out = {}
    for regime in rows[0]:
        data = [r[regime] for r in rows]
        stats = summary(data)
        contrasts = {}
        for name in stats:
            if name == "rREAP":
                continue
            contrasts[name] = {}
            for key in data[0][name]:
                diff = np.array([r["rREAP"][key] - r[name][key] for r in data])
                half = (
                    student_t.ppf(0.975, len(data) - 1)
                    * diff.std(ddof=1)
                    / np.sqrt(len(data))
                )
                contrasts[name][key] = [
                    diff.mean(),
                    diff.mean() - half,
                    diff.mean() + half,
                ]
        out[regime] = {"summary": stats, "rREAP_minus_comparator_95_MC_CI": contrasts}
    return out


def real_data():
    start = time.perf_counter()
    data = {}
    with Parallel(n_jobs=8, verbose=5) as parallel:
        for clinical, key in [(True, "breast_cancer"), (False, "diabetes")]:
            blocks = parallel(delayed(split)(i, clinical) for i in range(50))
            rows = [row for row, _ in blocks]
            data[key] = aggregate(rows)
            data[key + "_splits"] = rows
            if clinical:
                ds = [d for _, checks in blocks for d in checks]
                data.update(hmc=ds, diagnostics=diagnostics(ds))
                print(data["diagnostics"], flush=True)
    save("real_data_results", data, start)


def quadrature():
    """Replay bias(0, 6400, c, single=True) on paired samples."""
    path = ROOT / "sim_results.json"
    archived = json.loads(path.read_text())["study1C"] if path.exists() else None
    n, m, R, d = 100, 6400, 2000, 5
    keys = ("MSE", "JCov", "Width", "alpha")
    methods = ("rREAP", "Uncapped NPP")
    cells = {}
    for c in (1, 2):
        rng = np.random.default_rng([SEED, 12, m, c, 0])
        previous, current = rng.normal(size=(2, R, d)) / np.sqrt(n)
        noise = rng.normal(size=(R, d)) / np.sqrt(m)
        if c == 2:
            noise += rng.normal(size=noise.shape) / np.sqrt(n)
        cap = reap_ess_step(n, n, m, c)[0]
        cell = f"m={m},c={c}"
        synthetic = previous + noise
        cells[cell] = {}
        for method in methods:
            scores = {}
            for q in (48, 192):
                fit = location(method, current, synthetic, n, m, cap, q_nodes=q)
                stats = location_stats(*fit)
                scores[q] = {k: float(stats[k]) for k in keys}
            if archived is not None:
                np.testing.assert_allclose(
                    list(scores[48].values()),
                    [archived[cell][method][k] for k in keys],
                    rtol=0,
                    atol=1e-13,
                )
            delta = {k: abs(scores[48][k] - scores[192][k]) for k in keys}
            cells[cell][method] = {
                "Q48": scores[48],
                "Q192": scores[192],
                "abs_delta": delta,
            }
            print(f"{cell} {method} JCov {scores[48]['JCov']} -> {scores[192]['JCov']}")
    maxima = {
        method: max(max(cell[method]["abs_delta"].values()) for cell in cells.values())
        for method in methods
    }
    return {
        "n": n,
        "d": d,
        "T": 1,
        "R": R,
        "cells": cells,
        "coverage_unchanged": all(
            fit["abs_delta"]["JCov"] == 0
            for cell in cells.values()
            for fit in cell.values()
        ),
        "max_abs_delta_by_method": maxima,
        "max_abs_delta": max(maxima.values()),
    }


def wisconsin_fit(i, method, backend):
    """Replay only the biased clinical branch of run_real_data.split."""
    data = load_breast_cancer()
    X = data.data[:, [0, 1, 4, 6, 7, 8, 9]]
    y = data.target.astype(float)
    idx = np.random.default_rng([SEED, 4, 1, i]).permutation(len(X))
    n = int(0.75 * len(X))
    tr, te = idx[:n], idx[n:]
    X = (X - X[tr].mean(0)) / X[tr].std(0)
    X = np.column_stack([np.ones(len(X)), X])
    batches = np.array_split(tr, 16)
    rng = np.random.default_rng([SEED, 5, 1, i, 0])
    prev = batches[0]
    fit = GLMREAP(c=2, backend=backend).fit(X[prev], y[prev])
    for step, current in enumerate(batches[1:], 1):
        m = 2 * len(current)
        S, z = synthesize(
            rng, fit, X[prev], y[prev], m, "biased", True, SEED + i * 16 + step
        )
        kw = {"X_s": S, "y_s": z, "N_prev": fit.n_eff_}
        if step < len(batches) - 1:
            fit = GLMREAP(c=2, backend=backend).fit(X[current], y[current], **kw)
        prev = current
    model = make_benchmark_learners(GLMREAP(c=2, backend=backend))[method]
    fit = model.fit(X[current], y[current], **kw)
    return getattr(fit, "model_", fit), X[te], y[te]


def reweight(i, method, record=None, baseline=None):
    backend = record.get("backend", "numba") if record else "auto"
    fit, X, y = wisconsin_fit(i, method, backend)
    seed = SEED + 5000 + 10 * i + names.index(method)
    chains, diag = sample_glm_hmc(fit, seed=seed)
    flat = chains.reshape(-1, chains.shape[-1])
    beta, alpha = flat[:, :-1], flat[:, -1]
    original = predictive(fit, X, y, beta)
    if record is not None:
        for key in ("seed", "draws", "warm", "importance_draws", "min_importance_ess"):
            np.testing.assert_allclose(diag[key], record[key], rtol=1e-11)
        for key in original:
            np.testing.assert_allclose(original[key], baseline[key], rtol=0, atol=1e-12)

    old, _ = importance_normalizers(fit, seed, per_component=2048)
    new, info = importance_normalizers(fit, seed, per_component=8192)
    if (diag["importance_draws"], info["importance_draws"]) != (16384, 65536):
        raise ValueError("Unexpected normalizer proposal budgets")
    # The joint density at each sampled power is proportional to 1/C(alpha).
    nodes = np.searchsorted(fit.powers_, alpha)
    np.testing.assert_array_equal(fit.powers_[nodes], alpha)
    weights = softmax((old - new)[nodes])
    p = weights @ expit(beta @ X.T)
    expanded = {
        "ELPD": np.mean(np.log(np.maximum(np.where(y, p, 1 - p), 1e-300))),
        "Brier": np.mean((p - y) ** 2),
    }
    return {
        "split": i,
        "seed": seed,
        "retained": len(flat),
        "original_ess": diag["min_importance_ess"],
        "expanded_ess": info["min_importance_ess"],
        "original": original,
        "expanded": expanded,
        "abs_delta": {k: abs(original[k] - expanded[k]) for k in original},
    }


def wisconsin():
    path = ROOT / "real_data_results.json"
    data = json.loads(path.read_text()) if path.exists() else None
    fits = {}
    for method, i in (("Uncapped NPP", 39), ("rREAP", 46)):
        if data is None:
            fits[method] = reweight(i, method)
        else:
            record = min(
                (r for r in data["hmc"] if r["method"] == method),
                key=lambda r: r["min_importance_ess"],
            )
            i = record["split"]
            baseline = data["breast_cancer_splits"][i]["biased_HMC"][method]
            fits[method] = reweight(i, method, record, baseline)
        print(f"{method} split {i} reweighted", flush=True)
    return {
        "fits": fits,
        "budgets": [16384, 65536],
        "original_min_ess": min(f["original_ess"] for f in fits.values()),
        "expanded_min_ess": min(f["expanded_ess"] for f in fits.values()),
        "max_abs_delta": {
            k: max(f["abs_delta"][k] for f in fits.values()) for k in ("ELPD", "Brier")
        },
    }


def sensitivity():
    ROOT.mkdir(exist_ok=True)
    q = quadrature()
    print(
        f"JCov unchanged = {q['coverage_unchanged']}, max absolute change across "
        f"MSE, JCov, Width and mean alpha = {q['max_abs_delta']:.8g}",
        flush=True,
    )
    w = wisconsin()
    print(
        f"Minimum importance ESS (16,384 -> 65,536 draws) "
        f"{w['original_min_ess']:.4f} -> {w['expanded_min_ess']:.4f}"
    )
    for metric, delta in w["max_abs_delta"].items():
        print(f"Max |Delta {metric}| = {delta:.9g}")

    checks = {
        "coverage": q["coverage_unchanged"],
        "quadrature": q["max_abs_delta"] <= 1.5e-10,
        "original_ess": w["original_min_ess"] >= 350.0,
        "expanded_ess": w["expanded_min_ess"] >= 3000.0,
        "ELPD": bool(w["max_abs_delta"]["ELPD"] <= 2.6e-5),
        "Brier": bool(w["max_abs_delta"]["Brier"] <= 4.0e-5),
    }
    summary = {"seed": SEED, "study1C": q, "wisconsin": w, "checks": checks}
    path = ROOT / "sensitivity_checks.json"
    path.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    failed = [key for key, passed in checks.items() if not passed]
    if failed:
        raise SystemExit("Failed checks: " + ", ".join(failed))
    print(f"All S1-1 checks passed. Saved {path}")


def compare(name, c, numba, args, number):
    samples = {c: [], numba: []}
    for fn in samples:
        fn(*args)
    for i in range(5):
        for fn in (c, numba) if i % 2 else (numba, c):
            start = perf_counter_ns()
            for _ in range(number):
                fn(*args)
            samples[fn].append((perf_counter_ns() - start) / number / 1e6)
    a, b = map(median, samples.values())
    print(f"{name} C {a:.6f} ms Numba {b:.6f} ms speedup {b / a:.6f}x", flush=True)


def benchmark():
    if not native.HAS_C_BACKEND:
        raise SystemExit("Benchmark requires an available C backend")
    print(native.backend_info(), flush=True)
    rng = np.random.default_rng(20261222)
    beta = np.array([0.2, -0.35, 0.3, 0.15])
    x, s = rng.normal(size=(150, 4)), rng.normal(size=(600, 4))
    for family in ("logistic", "poisson"):

        def sample(design, family=family):
            eta = design @ beta
            if family == "logistic":
                return rng.binomial(1, expit(eta))
            return rng.poisson(np.exp(eta))

        fit = GLMRobustREAP(family, n_quad=32).fit(
            x, sample(x), X_s=s, y_s=sample(s), N_prev=150
        )
        args = (*fit._args[:5], *fit._args[6:], True)
        for real in (True, False):
            inputs = (*args[:-1], real)
            errors = [
                np.max(np.abs(u - v))
                for u, v in zip(
                    native.laplace_path_c(*inputs), _laplace_path_numba(*inputs)
                )
            ]
            print(family, real, "max abs B,V,Z", *errors)
        compare(
            family + " laplace", native.laplace_path_c, _laplace_path_numba, args, 20
        )
        args = (*fit._args, fit.mean_, np.linalg.cholesky(fit.cov_), 134, 500, 1800)
        compare(family + " chains", native.hmc_chains_c, _chains_numba, args, 1)


def quick():
    study_nig(R=4, T=2, write=False)
    print("NIG: three regimes passed")
    rng = np.random.default_rng(SEED)
    for regime, base in (
        ("Gaussian", GaussianREAP(1)),
        ("NIW", GaussianREAP()),
        ("Logistic GLM", GLMREAP()),
        ("Bias", GaussianREAP(1)),
    ):
        X, S = rng.normal(size=(64, 4)), rng.normal(size=(128, 4))
        y = z = None
        if regime == "Bias":
            S[:, 0] += 1
        if regime == "Logistic GLM":
            y, z = rng.binomial(1, 0.5, len(X)), rng.binomial(1, 0.5, len(S))
        learners = make_benchmark_learners(base, include_sandwich=True)
        for name, learner in learners.items():
            fit = clone(learner).fit(X, y, X_s=S, y_s=z, N_prev=len(X))
            if not np.isfinite(fit.predict(X)).all() or not fit.credible_contains(
                fit.mean_
            ):
                raise ValueError((regime, name))
        print(f"{regime}: {len(learners)} learners passed")


def main():
    parser = argparse.ArgumentParser()
    tasks = {
        "quick": quick,
        "sim": simulations,
        "nig": study_nig,
        "real": real_data,
        "sensitivity": sensitivity,
        "benchmark": benchmark,
    }
    for name in [*tasks, "all"]:
        parser.add_argument("--" + name, action="store_true")
    flags = vars(parser.parse_args())
    if not any(flags.values()):
        parser.error("Select a study or --all")
    with threadpool_limits(limits=1):
        for name, task in tasks.items():
            if flags[name] or (
                flags["all"] and name in ("sim", "nig", "real", "sensitivity")
            ):
                task()


if __name__ == "__main__":
    # Import by module name so joblib workers can resolve SciPy ufuncs.
    import run_studies

    run_studies.main()
