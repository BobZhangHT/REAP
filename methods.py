"""Fresh-batch power posteriors. Pass X_s, y_s and N_prev by keyword.
N_prev is the deterministic public count. n_eff_ always advances this clock.
"""

from functools import lru_cache

import numpy as np
from numba import njit
from numpy.linalg import inv, slogdet, solve
from scipy.special import expit, gammaln, multigammaln, roots_legendre, softmax
from scipy.stats import chi2, f
from sklearn.base import BaseEstimator, clone

import _c_backend


def reap_ess_step(N_prev, n_t, m_t, c=1):
    if N_prev <= 0 or n_t <= 0 or m_t < 0 or c <= 0:
        raise ValueError("Invalid count or c")
    a = N_prev / (N_prev + c * m_t)
    return a, m_t * a, n_t + m_t * a


def reap_ess_schedule(n_seq, m_seq, c=1):
    """Rows (power, borrowed, public count), including generation zero."""
    if len(m_seq) != len(n_seq) - 1:
        raise ValueError("Include n0 only in n_seq")
    rows = [(0, 0, n_seq[0])]
    for n, m in zip(n_seq[1:], m_seq):
        rows.append(reap_ess_step(rows[-1][-1], n, m, c))
    return np.array(rows)


def stationary_ess_ratio(k, c=1):
    if k <= 0 or c <= 0:
        raise ValueError()
    b = k + 1 - c
    x = (
        (b + np.hypot(b, 2 * np.sqrt(k * c))) / (2 * k)
        if b >= 0
        else 2 * c / (np.hypot(b, 2 * np.sqrt(k * c)) - b)
    )
    return x, k * x / (k * x + c)


def fixed_power_rho_and_cov(alpha, k, c=1, d=5, gamma=0.05):
    w = k / (k + np.asarray(alpha))
    rho = (w * w + (1 - w) ** 2 * (k + (c - 1) * w)) / (w * w * (2 - w))
    return rho, chi2.cdf(chi2.ppf(1 - gamma, d) / rho, d)


@lru_cache(None)
def grid(q, a, b):
    """Square map resolves the near-zero conflict boundary."""
    if min(a, b) <= 0:
        raise ValueError()
    x, w = roots_legendre(q)
    u = ((1 + x) / 2) ** 2
    return u, np.log(w * (1 + x) / 2) + (a - 1) * np.log(u) + (b - 1) * np.log1p(-u)


def mat(p, d, default=0):
    return (
        np.eye(d) * (default if p is None else p)
        if p is None or np.ndim(p) < 2
        else np.asarray(p)
    )


def mixture(w, B, V):
    mean = w @ B
    D = B - mean
    return mean, np.einsum("i,ijk->jk", w, V) + (D.T * w) @ D


class _Fit(BaseEstimator):
    def _powers(self, n, m, N_prev, power):
        if m and N_prev is None:
            raise ValueError("Supply deterministic N_prev")
        if n == 0 and m and power is not None:
            self.cap_, self.n_eff_ = power, m * power
        else:
            self.cap_, _, self.n_eff_ = reap_ess_step(
                n if N_prev is None else N_prev, n, m, self.c
            )
        if m and hasattr(self, "uncapped"):
            u, l = grid(self.n_quad, self.beta_a, self.beta_b)
            return u * (1 if self.uncapped else self.cap_), l.copy()
        return np.array(
            [0.0 if not m else self.cap_ if power is None else float(power)]
        ), np.zeros(1)

    def _finish(self, A, L, B, V):
        self.powers_, self.weights_, self.means_, self.covs_ = A, softmax(L), B, V
        self.alpha_eff_ = self.weights_ @ A
        self.mean_, self.cov_ = mixture(self.weights_, B, V)
        self.n_features_in_ = len(self.mean_)
        return self

    def credible_contains(self, theta_true, alpha=0.05):
        z = np.asarray(theta_true) - self.mean_
        d = len(z)
        cut = chi2.ppf(1 - alpha, d)
        if hasattr(self, "df_") and len(self.df_) == 1:
            nu = self.df_[0]
            cut = d * f.ppf(1 - alpha, d, nu) * (nu - 2) / nu
        return bool(z @ solve(self.cov_, z) <= cut)

    def predict(self, X):
        return np.asarray(X) @ self.mean_


def niw_update(n, r, R, m, s, S, A, k0, v0, P, b):
    """R,S are centered sums of squares. Batch axis is the power grid."""
    l = m * A
    N = n + l
    K = k0 + N
    nu = v0 + N
    B = (n * r + l[:, None] * s + k0 * b) / K[:, None]
    D = B - b
    psi = (
        P
        + R
        + A[:, None, None] * S
        + (n * l / N)[:, None, None] * np.outer(r - s, r - s)
        + (k0 * K / N)[:, None, None] * D[:, :, None] * D[:, None, :]
    )
    return K, nu, B, psi


def niw_log(K, nu, P):
    d = P.shape[-1]
    return multigammaln(nu / 2, d) - nu * slogdet(P)[1] / 2 - d * np.log(K) / 2


class GaussianREAP(_Fit):
    def __init__(
        self,
        sigma_known=None,
        c=1,
        prior_mean=None,
        prior_prec=None,
        niw_kappa0=0.0,
        niw_nu0=-1.0,
        niw_psi0=None,
    ):
        self.sigma_known = sigma_known
        self.c = c
        self.prior_mean = prior_mean
        self.prior_prec = prior_prec
        self.niw_kappa0 = niw_kappa0
        self.niw_nu0 = niw_nu0
        self.niw_psi0 = niw_psi0

    def fit(self, X, y=None, *, X_s=None, y_s=None, N_prev=None, power=None):
        X = np.asarray(X)
        n, d = X.shape
        Y = np.empty((0, d)) if X_s is None else np.asarray(X_s)
        m = len(Y)
        A, L = self._powers(n, m, N_prev, power)
        r = X.mean(0) if n else np.zeros(d)
        s = Y.mean(0) if m else np.zeros(d)
        b = np.zeros(d) if self.prior_mean is None else np.asarray(self.prior_mean)
        robust = hasattr(self, "uncapped")
        if self.sigma_known is not None:
            H = inv(mat(self.sigma_known, d))
            P = mat(self.prior_prec, d, 0.01 if robust else 0)
            if robust:
                np.linalg.cholesky(P)

            def update(t):
                J = P + (m * A + t)[:, None, None] * H
                h = P @ b + (m * A[:, None] * s + t * r) @ H
                V = inv(J)
                B = np.einsum("ijk,ik->ij", V, h)
                return B, V, ((B * h).sum(1) - slogdet(J)[1]) / 2

            B, V, Z = update(n)
            if len(A) > 1:
                L += Z - update(0)[2]
            if hasattr(self, "df_"):
                del self.df_
        else:
            k, v, P = (
                (0.01, d + 2, np.eye(d))
                if robust
                else (self.niw_kappa0, self.niw_nu0, mat(self.niw_psi0, d))
            )
            S = (Y - s).T @ (Y - s)
            K, F, B, U = niw_update(n, r, (X - r).T @ (X - r), m, s, S, A, k, v, P, b)
            if np.any(F <= d + 1):
                raise ValueError("Undefined NIW covariance moment")
            if len(A) > 1:
                l = m * A
                Q = (
                    P
                    + A[:, None, None] * S
                    + (k * l / (k + l))[:, None, None] * np.outer(s - b, s - b)
                )
                L += niw_log(K, F, U) - niw_log(k + l, v + l, Q)
            self.kappa_, self.nu_, self.psi_, self.df_ = K, F, U, F - d + 1
            self.sigmas_ = U / (F - d - 1)[:, None, None]
            self.sigma_mean_ = np.einsum("i,ijk->jk", softmax(L), self.sigmas_)
            V = self.sigmas_ / K[:, None, None]
        return self._finish(A, L, B, V)

    def predict(self, X):
        return np.tile(self.mean_, (len(X), 1))


class GaussianRobustREAP(GaussianREAP):
    def __init__(
        self,
        sigma_known=None,
        c=1,
        prior_mean=None,
        prior_prec=None,
        beta_a=1.0,
        beta_b=1.0,
        n_quad=48,
        uncapped=False,
    ):
        super().__init__(sigma_known, c, prior_mean, prior_prec)
        self.beta_a = beta_a
        self.beta_b = beta_b
        self.n_quad = n_quad
        self.uncapped = uncapped


class NIGRegressionREAP(_Fit):
    """beta | variance ~ N(prior_mean, variance * inv(prior_prec))."""

    def __init__(self, c=1, prior_mean=None, prior_prec=1.0, shape=2.0, scale=1.0):
        self.c = c
        self.prior_mean = prior_mean
        self.prior_prec = prior_prec
        self.shape = shape
        self.scale = scale

    def fit(self, X, y, *, X_s=None, y_s=None, N_prev=None, power=None):
        X, y = np.asarray(X), np.asarray(y)
        n, d = X.shape
        S, z = (
            (np.empty((0, d)), np.empty(0))
            if X_s is None
            else (np.asarray(X_s), np.asarray(y_s))
        )
        m = len(z)
        A, L = self._powers(n, m, N_prev, power)
        P = mat(self.prior_prec, d)
        b = np.zeros(d) if self.prior_mean is None else np.asarray(self.prior_mean)

        def update(a, t):
            J = P + a[:, None, None] * (S.T @ S) + t * (X.T @ X)
            h = P @ b + a[:, None] * (S.T @ z) + t * (X.T @ y)
            V = inv(J)
            B = np.einsum("ijk,ik->ij", V, h)
            count = t * n + m * a
            u = self.shape + count / 2
            v = (
                self.scale
                + (b @ P @ b + a * (z @ z) + t * (y @ y) - (B * h).sum(1)) / 2
            )
            Z = (
                (slogdet(P)[1] - slogdet(J)[1] - count * np.log(2 * np.pi)) / 2
                + gammaln(u)
                - gammaln(self.shape)
                + self.shape * np.log(self.scale)
                - u * np.log(v)
            )
            return B, V, u, v, Z

        B, V, u, v, Z = update(A, 1)
        self.log_C_ = update(A, 0)[-1]
        self.shape_, self.scale_, self.df_, self.inv_prec_ = u, v, 2 * u, V
        self.variance_ = softmax(L + Z - self.log_C_) @ (v / (u - 1))
        return self._finish(A, L + Z - self.log_C_, B, V * (v / (u - 1))[:, None, None])


class NIGRegressionRobustREAP(NIGRegressionREAP):
    def __init__(
        self,
        c=1,
        prior_mean=None,
        prior_prec=1.0,
        shape=2.0,
        scale=1.0,
        beta_a=1.0,
        beta_b=1.0,
        n_quad=48,
        uncapped=False,
    ):
        super().__init__(c, prior_mean, prior_prec, shape, scale)
        self.beta_a = beta_a
        self.beta_b = beta_b
        self.n_quad = n_quad
        self.uncapped = uncapped


@njit(cache=True)
def glm_terms(b, X, y, logistic):
    """Log likelihood up to data constants, gradient and negative Hessian."""
    eta = X @ b
    mu = np.empty(len(y))
    w = np.empty(len(y))
    val = 0.0
    for i, e in enumerate(eta):
        if logistic:
            p = 1 / (1 + np.exp(-e))
            w[i] = p * (1 - p)
            val += y[i] * e - max(e, 0.0) - np.log1p(np.exp(-abs(e)))
        else:
            p = np.exp(e)
            w[i] = p
            val += y[i] * e - p
        mu[i] = y[i] - p
    return val, X.T @ mu, X.T @ (w[:, None] * X)


def _resolve_backend(backend):
    if backend not in ("auto", "c", "numba"):
        raise ValueError("backend must be auto, c or numba")
    if backend == "c" and not _c_backend.HAS_C_BACKEND:
        raise RuntimeError(
            f"C backend unavailable: {_c_backend.backend_info()['error']}"
        )
    return "numba" if backend == "numba" or not _c_backend.HAS_C_BACKEND else "c"


def laplace_path(X, y, S, z, A, p, logistic, real, backend="auto"):
    if _resolve_backend(backend) == "c":
        kernel = _c_backend.laplace_path_c
    elif X.shape[1] == 1:
        kernel = _scalar_path
    else:
        kernel = _laplace_path_numba
    return kernel(X, y, S, z, A, p, logistic, real)


@njit(cache=True)
def _scalar_path(X, y, S, z, A, p, logistic, real):
    """One coefficient needs only scalar Newton steps and a scalar determinant."""
    B = np.empty((len(A), 1))
    V = np.empty((len(A), 1, 1))
    Z = np.empty(len(A))
    b = 0.0
    for i, a in enumerate(A):
        old = -np.inf
        last = b
        for step in range(80):
            val, g, h = -p * b * b / 2, -p * b, p
            for D, t, w in ((S, z, a), (X, y, 1.0 if real else 0.0)):
                if not w:
                    continue
                for j in range(len(t)):
                    x = D[j, 0]
                    e = x * b
                    if logistic:
                        mu = 1 / (1 + np.exp(-e))
                        v = mu * (1 - mu)
                        val += w * (t[j] * e - max(e, 0.0) - np.log1p(np.exp(-abs(e))))
                    else:
                        v = mu = np.exp(e)
                        val += w * (t[j] * e - mu)
                    g += w * x * (t[j] - mu)
                    h += w * x * x * v
            if not np.isfinite(val) or val < old - 1e-10:
                b = (last + b) / 2
                continue
            last, old = b, val
            if g * g / h < 1e-13:
                break
            b += g / h
        else:
            raise RuntimeError("Newton failed")
        B[i, 0], V[i, 0, 0], Z[i] = b, 1 / h, val + np.log(p / h) / 2
    return B, V, Z


@njit(cache=True)
def _laplace_path_numba(X, y, S, z, A, p, logistic, real):
    d = X.shape[1]
    B = np.zeros((len(A), d))
    V = np.empty((len(A), d, d))
    Z = np.empty(len(A))
    b = np.zeros(d)
    for i, a in enumerate(A):
        old = -np.inf
        last = b.copy()
        for step in range(80):
            l, g, H = glm_terms(b, S, z, logistic)
            l *= a
            g *= a
            H *= a
            if real:
                t, h, J = glm_terms(b, X, y, logistic)
                l += t
                g += h
                H += J
            l -= p * (b @ b) / 2
            if not np.isfinite(l) or l < old - 1e-10:
                b = (last + b) * 0.5
                continue
            old = l
            last = b.copy()
            g -= p * b
            H += p * np.eye(d)
            delta = solve(H, g)
            if g @ delta < 1e-13:
                break
            b = b + delta
        else:
            raise RuntimeError("Newton failed")
        B[i] = b
        V[i] = inv(H)
        Z[i] = l + (d * np.log(p) - slogdet(H)[1]) / 2
    return B, V, Z


@njit(cache=True)
def score(b, X, y, logistic):
    e = X @ b
    l = 0.0
    for i, u in enumerate(e):
        if logistic:
            l += y[i] * u - max(u, 0.0) - np.log1p(np.exp(-abs(u)))
            e[i] = y[i] - 1 / (1 + np.exp(-u))
        else:
            p = np.exp(u)
            l += y[i] * u - p
            e[i] = y[i] - p
    return l, X.T @ e


@njit(cache=True)
def target(b, X, y, S, z, A, L, p, logistic):
    r, g = score(b, X, y, logistic)
    s, h = score(b, S, z, logistic)
    v = L + A * s
    top = v.max()
    w = np.exp(v - top)
    total = w.sum()
    w /= total
    return r - p * (b @ b) / 2 + top + np.log(total), g - p * b + (w @ A) * h, w


def _chains(X, y, S, z, A, L, p, logistic, mean, F, seed, warm, draws, backend="auto"):
    kernel = (
        _c_backend.hmc_chains_c if _resolve_backend(backend) == "c" else _chains_numba
    )
    return kernel(X, y, S, z, A, L, p, logistic, mean, F, seed, warm, draws)


@njit(cache=True)
def _chains_numba(X, y, S, z, A, L, p, logistic, mean, F, seed, warm, draws):
    np.random.seed(seed)
    d = len(mean)
    out = np.empty((4, draws, d + 1))
    div = 0
    for j in range(4):
        b = mean + F @ np.random.randn(d)
        lp, g, w = target(b, X, y, S, z, A, L, p, logistic)
        eps = 0.3
        avg = 0.0
        err = 0.0
        for t in range(1, warm + draws + 1):
            v = np.random.randn(d)
            energy = v @ v / 2 - lp
            q = b.copy()
            grad = g
            for step in range(np.random.randint(3, 9)):
                v = v + eps * 0.5 * (F.T @ grad)
                q = q + eps * (F @ v)
                new, grad, prob = target(q, X, y, S, z, A, L, p, logistic)
                v = v + eps * 0.5 * (F.T @ grad)
                if not np.isfinite(new):
                    break
            diff = energy + new - v @ v / 2
            accept = np.exp(min(0.0, diff)) if np.isfinite(diff) else 0.0
            if np.random.rand() < accept:
                b, lp, g, w = q, new, grad, prob
            if t <= warm:
                err += (0.85 - accept - err) / (t + 10)
                logeps = min(0.3, max(-6.0, np.log(3.0) - np.sqrt(t) * err / 0.05))
                avg += t ** (-0.75) * (logeps - avg)
                eps = np.exp(avg if t == warm else logeps)
            else:
                if diff < -1000 or not np.isfinite(diff):
                    div += 1
                out[j, t - warm - 1, :d] = b
                u = np.random.rand()
                idx = 0
                while idx < len(A) - 1 and u > w[idx]:
                    u -= w[idx]
                    idx += 1
                out[j, t - warm - 1, d] = A[idx]
    return out, div


def importance_normalizers(model, seed, per_component=2048):
    """Balance-heuristic importance sampling from synthetic-only Laplace proposals.

    Eight strata share likelihood evaluations across all quadrature nodes.
    A prior stratum protects the small-power boundary and proposal tails.
    """
    X, y, S, z, A, _, p, logistic = model._args
    knots = np.r_[0.0, A[np.linspace(1, len(A) - 1, 7, dtype=int)]]
    modes, V, _ = laplace_path(X, y, S, z, knots, p, logistic, False, model.backend_)
    rng = np.random.default_rng([seed, 901])
    d = len(model.mean_)
    draws = np.vstack(
        [
            b + rng.normal(size=(per_component, d)) @ np.linalg.cholesky(v).T
            for b, v in zip(modes, V)
        ]
    )
    logq = []
    for b, v in zip(modes, V):
        D = draws - b
        logq.append(-0.5 * (slogdet(v)[1] + ((D @ inv(v)) * D).sum(1)))
    baseline = (
        0.5 * (d * np.log(p) - p * (draws**2).sum(1))
        - np.logaddexp.reduce(logq, axis=0)
        + np.log(len(knots))
    )
    ll = np.empty(len(draws))
    for start in range(0, len(draws), 1024):
        sl = slice(start, start + 1024)
        eta = draws[sl] @ S.T
        ll[sl] = eta @ z - (np.logaddexp(0, eta) if logistic else np.exp(eta)).sum(1)
    logw = baseline[:, None] + ll[:, None] * A
    peak = logw.max(0)
    w = np.exp(logw - peak)
    ess = w.sum(0) ** 2 / (w * w).sum(0)
    logC = peak + np.log(w.mean(0))
    if not logistic:
        logC -= A * gammaln(z + 1).sum()
    return logC, {
        "min_importance_ess": float(ess.min()),
        "importance_draws": len(draws),
        "max_log_C_correction": float(abs(logC - model.log_C_).max()),
    }


def sample_glm_hmc(model, seed=123, draws=1800, warm=500):
    """Marginal HMC over theta with conditional grid draws of alpha.
    Uses independent importance estimates of synthetic log C at random-power nodes.
    """
    import arviz_stats as az

    args = list(model._args)
    info = {}
    if len(model.powers_) > 1:
        logC, info = importance_normalizers(model, seed)
        args[5] = args[5] + model.log_C_ - logC
    history = []
    for attempt in range(4):
        out, div = _chains(
            *args,
            model.mean_,
            np.linalg.cholesky(model.cov_),
            seed + attempt,
            warm,
            draws,
            backend=model.backend_,
        )
        vals = out if len(model.powers_) > 1 else out[:, :, :-1]
        diag = {
            "rhat": float(np.max(az.rhat(vals))),
            "bulk": float(np.min(az.ess(vals, method="bulk"))),
            "tail": float(np.min(az.ess(vals, method="tail", prob=0.05))),
            "divergences": div,
            "draws": draws,
            "warm": warm,
            "seed": seed + attempt,
        }
        history.append(diag.copy())
        if diag["rhat"] <= 1.01 and min(diag["bulk"], diag["tail"]) >= 400 and not div:
            break
        draws *= 2
        warm *= 2
    else:
        raise RuntimeError(history)
    diag.update(info)
    diag["attempts"] = history
    return out, diag


class GLMREAP(_Fit):
    def __init__(
        self, family="logistic", c=1, prior_prec=0.5, method="laplace", backend="auto"
    ):
        self.family = family
        self.c = c
        self.prior_prec = prior_prec
        self.method = method
        self.backend = backend

    def fit(self, X, y, *, X_s=None, y_s=None, N_prev=None, power=None, seed=123):
        if (
            self.family not in ("logistic", "poisson")
            or self.prior_prec <= 0
            or self.method not in ("laplace", "hmc")
        ):
            raise ValueError()
        if X_s is None:
            X_s, y_s = np.empty((0, np.shape(X)[1])), np.empty(0)
        X, y, S, z = [np.ascontiguousarray(v, dtype=float) for v in (X, y, X_s, y_s)]
        self.backend_ = _resolve_backend(self.backend)
        if (
            X.ndim != 2
            or not X.shape[1]
            or S.ndim != 2
            or S.shape[1] != X.shape[1]
            or y.shape != (len(X),)
            or z.shape != (len(S),)
        ):
            raise ValueError("Incompatible GLM batch dimensions")
        A, L = self._powers(len(y), len(z), N_prev, power)
        args = X, y, S, z, A, float(self.prior_prec), self.family == "logistic"
        B, V, Z = laplace_path(*args, True, self.backend_)
        self.log_C_ = (
            laplace_path(*args, False, self.backend_)[2] if len(A) > 1 else np.zeros(1)
        )
        if self.family == "poisson" and len(A) > 1:
            self.log_C_ -= A * gammaln(z + 1).sum()
            Z -= A * gammaln(z + 1).sum()
        self._finish(A, L + Z - self.log_C_, B, V)
        self._args = (
            X,
            y,
            S,
            z,
            A,
            L
            - self.log_C_
            - (A * gammaln(z + 1).sum() if self.family == "poisson" else 0),
            args[-2],
            args[-1],
        )
        for key in ("chains_", "diagnostics_"):
            if hasattr(self, key):
                delattr(self, key)
        if self.method == "hmc":
            self.chains_, self.diagnostics_ = sample_glm_hmc(self, seed)
            out = self.chains_.reshape(-1, len(self.mean_) + 1)
            self.mean_ = out[:, :-1].mean(0)
            self.alpha_eff_ = out[:, -1].mean()
            self.cov_ = np.atleast_2d(np.cov(out[:, :-1], rowvar=False))
        return self

    def predict(self, X):
        eta = super().predict(X)
        return expit(eta) if self.family == "logistic" else np.exp(eta)


class GLMRobustREAP(GLMREAP):
    def __init__(
        self,
        family="logistic",
        c=1,
        prior_prec=0.5,
        beta_a=1.0,
        beta_b=1.0,
        n_quad=32,
        uncapped=False,
        method="laplace",
        backend="auto",
    ):
        super().__init__(family, c, prior_prec, method, backend)
        self.beta_a = beta_a
        self.beta_b = beta_b
        self.n_quad = n_quad
        self.uncapped = uncapped


class _Baseline(_Fit):
    """Wrap a deterministic estimator, defaulting to Gaussian location."""

    def __init__(self, estimator=None):
        self.estimator = estimator

    def fit(self, X, y=None, *, X_s=None, y_s=None, N_prev=None):

        mod = clone(self.estimator) if self.estimator is not None else GaussianREAP()
        m = 0 if X_s is None else len(X_s)
        kw = {"X_s": X_s, "N_prev": len(X) if N_prev is None else N_prev}
        if isinstance(mod, GaussianREAP):
            y = None
        if y is not None:
            kw.update(y_s=y_s)
        a = self.power
        if a == "golden":
            a = stationary_ess_ratio(len(X) / m)[1] if m else 0
        if a == "npp":
            mod = _robust(mod, uncapped=True)
        elif a == "sandwich":
            Y = np.vstack((X, X_s)) if m else np.asarray(X)
            mod.fit(X, y, power=1, **kw)
            if y is None:
                H = (
                    inv(mat(mod.sigma_known, Y.shape[1]))
                    if mod.sigma_known is not None
                    else inv(mod.sigma_mean_)
                )
                scores = (Y - mod.mean_) @ H
            else:
                resp = np.r_[y, y_s] if m else y
                pred = mod.predict(Y)
                var = (
                    pred * (1 - pred)
                    if getattr(mod, "family", None) == "logistic"
                    else pred
                )
                if isinstance(mod, NIGRegressionREAP):
                    var = np.ones(len(Y)) / mod.variance_
                H = Y.T @ (var[:, None] * Y) / len(Y)
                scores = (resp - pred)[:, None] * Y / getattr(mod, "variance_", 1.0)
            J = scores.T @ scores / len(Y)
            rate = np.trace(H @ np.linalg.pinv(J) @ H) / np.trace(H)
            if not np.isfinite(rate) or rate <= 0:
                raise ValueError("Degenerate pooled score information")
            self.rate_ = rate
            # Power both batches equally, retaining the baseline prior once.
            kw = {"X_s": Y, "N_prev": len(Y), "power": rate}
            X = Y[:0]
            if y is not None:
                kw["y_s"] = resp
                y = resp[:0]
        else:
            kw["power"] = a
        for key in list(vars(self)):
            if key.endswith("_") and key != "rate_":
                delattr(self, key)
        self.model_ = mod.fit(X, y, **kw)
        self.__dict__.update({k: v for k, v in vars(mod).items() if k.endswith("_")})
        return self

    def predict(self, X):
        return self.model_.predict(X)


class CurrentRealOnly(_Baseline):
    power = 0


class NaivePool(_Baseline):
    power = 1


class StaticPowerPrior(_Baseline):
    power = 0.5


class GoldenRatioPower(_Baseline):
    power = "golden"


class UncappedNPP(_Baseline):
    power = "npp"


class SandwichTempered(_Baseline):
    power = "sandwich"


def _robust(base, uncapped=False):
    classes = {
        GaussianREAP: GaussianRobustREAP,
        GLMREAP: GLMRobustREAP,
        NIGRegressionREAP: NIGRegressionRobustREAP,
    }
    if type(base) not in classes:
        raise TypeError("Expected GaussianREAP, NIGRegressionREAP or GLMREAP")
    cls = classes[type(base)]
    params = clone(base).get_params(deep=False)
    return cls(
        uncapped=uncapped,
        **{k: v for k, v in params.items() if not k.startswith("niw_")},
    )


def make_benchmark_learners(
    base_estimator, include_sandwich=False
) -> dict[str, BaseEstimator]:
    """Independent estimators sharing the base family, c and applicable priors."""
    learners = {
        "REAP": clone(base_estimator),
        "rREAP": _robust(base_estimator),
        "Current Real": CurrentRealOnly(clone(base_estimator)),
        "Golden Ratio": GoldenRatioPower(clone(base_estimator)),
        "Static Power": StaticPowerPrior(clone(base_estimator)),
        "Uncapped NPP": UncappedNPP(clone(base_estimator)),
        "Naive Pool": NaivePool(clone(base_estimator)),
    }
    if include_sandwich:
        learners["Sandwich Tempered"] = SandwichTempered(clone(base_estimator))
    return learners


def verify():
    for c in (1, 2):
        for k in (0.25, 1, 4):
            _, a = stationary_ess_ratio(k, c)
            np.testing.assert_allclose(fixed_power_rho_and_cov(a, k, c), [1, 0.95])
    rng = np.random.default_rng(431)
    X, S = rng.normal(size=(32, 1)), rng.normal(size=(64, 1))
    y, z = (X[:, 0] > 0).astype(float), (S[:, 0] < 0).astype(float)
    kw = {"X_s": S, "y_s": z, "N_prev": len(X)}
    for learner in make_benchmark_learners(GLMREAP(), True).values():
        fit = clone(learner).fit(X, y, **kw)
        np.testing.assert_equal(np.isfinite(fit.predict(X)).all(), True)
    ref = GLMRobustREAP(backend="numba").fit(X, y, **kw)
    if _c_backend.HAS_C_BACKEND:
        native = GLMRobustREAP(backend="c").fit(X, y, **kw)
        for field in ("means_", "covs_", "log_C_", "weights_"):
            np.testing.assert_allclose(
                getattr(native, field), getattr(ref, field), atol=1e-10, rtol=0
            )
        print("C vs Numba parity passed")
    else:
        print("Numba fallback passed (C unavailable, parity skipped)")
    print("Calibration and clone/fit/predict passed for 8 learners")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true", required=True)
    parser.parse_args()
    verify()
