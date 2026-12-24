#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define REAP_API __declspec(dllexport)
#else
#define REAP_API
#endif

enum { DMAX = 64, QMAX = 192 };

static inline double dot(const double *x, const double *y, int d) {
    double sum = 0;
    for (int i = 0; i < d; ++i)
        sum += x[i] * y[i];
    return sum;
}

/* Accumulate into existing buffers. H == NULL for first derivatives only. */
static inline double terms(const double *x, const double *y, int n, int d, const double *b,
                           int logistic, double *restrict g, double *restrict H) {
    double ll = 0;
    for (int i = 0; i < n; ++i, x += d) {
        double e = dot(x, b, d), mu, w;
        if (logistic) {
            /* 1/(1+exp(-e)), scaled by exp(e) when e < 0. */
            double a = exp(-fabs(e));
            mu = (e >= 0 ? 1 : a) / (1 + a);
            w = mu * (1 - mu);
            ll += y[i] * e - (e >= 0 ? e : 0) - log1p(a);
        } else {
            if (H && e > 500)
                return -INFINITY;
            w = mu = exp(e);
            ll += y[i] * e - mu;
        }
        for (int j = 0; j < d; ++j) {
            g[j] += x[j] * (y[i] - mu);
            if (H) {
                double wx = w * x[j];
                for (int k = 0; k <= j; ++k)
                    H[j * d + k] += wx * x[k];
            }
        }
    }
    return ll;
}

static inline double evaluate(const double *x, const double *y, int n, int d, const double *b,
                              int logistic, double *restrict g, double *restrict H) {
    if (d == 4)
        return terms(x, y, n, 4, b, logistic, g, H);
    return terms(x, y, n, d, b, logistic, g, H);
}

/* Factor the lower triangle in place and solve LL' delta = g. */
static double solve(double *L, int d, const double *g, double *delta) {
    double logdet = 0;
    for (int i = 0; i < d; ++i) {
        double *r = L + i * d;
        for (int j = 0; j <= i; ++j) {
            double a = r[j] - dot(r, L + j * d, j);
            if (j == i) {
                if (!(a > 0))
                    return NAN;
                r[i] = sqrt(a);
                logdet += log(r[i]);
            } else
                r[j] = a / L[j * d + j];
        }
        delta[i] = (g[i] - dot(r, delta, i)) / r[i];
    }
    for (int i = d - 1; i >= 0; --i) {
        for (int j = i + 1; j < d; ++j)
            delta[i] -= L[j * d + i] * delta[j];
        delta[i] /= L[i * d + i];
    }
    return 2 * logdet;
}

static void inverse(double *L, double *V, int d) {
    /* Invert columns left to right, preserving the trailing submatrix. */
    for (int j = 0; j < d; ++j) {
        L[j * d + j] = 1 / L[j * d + j];
        for (int i = j + 1; i < d; ++i) {
            double s = 0;
            for (int k = j; k < i; ++k)
                s += L[i * d + k] * L[k * d + j];
            L[i * d + j] = -s / L[i * d + i];
        }
    }
    for (int i = 0; i < d; ++i)
        for (int j = 0; j <= i; ++j) {
            double s = 0;
            for (int k = i; k < d; ++k)
                s += L[k * d + i] * L[k * d + j];
            V[i * d + j] = V[j * d + i] = s;
        }
}

REAP_API int laplace_path_c(const double *X, const double *y, int n, const double *S,
                            const double *z, int m, int d, const double *A, int Q, double p,
                            int logistic, int use_real, double *B_out, double *V_out,
                            double *Z_out) {
    if (d < 1 || d > 46340 || !(p > 0))
        return 1;
    if ((size_t)d > SIZE_MAX / sizeof(double) / (d + 4))
        return 2;
    double local[DMAX * (DMAX + 4)];
    double *b = d <= DMAX ? local : malloc((size_t)d * (d + 4) * sizeof(double));
    if (!b)
        return 2;
    double *last = b + d, *g = last + d, *delta = g + d, *H = delta + d;
    size_t bytes = d * sizeof(double);
    memset(b, 0, bytes);
    int status = 0;
    for (int i = 0; i < Q; ++i) {
        double old = -INFINITY;
        memcpy(last, b, bytes);
        int step;
        for (step = 0; step < 80; ++step) {
            memset(g, 0, bytes);
            memset(H, 0, bytes * d);
            double ll = 0;
            if (m && A[i] != 0) {
                ll = A[i] * evaluate(S, z, m, d, b, logistic, g, H);
                for (int j = 0; j < d; ++j) {
                    g[j] *= A[i];
                    for (int k = 0; k <= j; ++k)
                        H[j * d + k] *= A[i];
                }
            }
            if (use_real && n)
                ll += evaluate(X, y, n, d, b, logistic, g, H);
            ll -= p * dot(b, b, d) / 2;
            if (!isfinite(ll) || ll < old - 1e-10) {
                for (int j = 0; j < d; ++j)
                    b[j] = (last[j] + b[j]) * 0.5;
                continue;
            }
            old = ll;
            memcpy(last, b, bytes);
            for (int j = 0; j < d; ++j) {
                g[j] -= p * b[j];
                H[j * d + j] += p;
            }
            double logdet = solve(H, d, g, delta);
            if (!isfinite(logdet)) {
                status = 3;
                break;
            }
            if (dot(g, delta, d) < 1e-13) {
                memcpy(B_out + (size_t)i * d, b, bytes);
                inverse(H, V_out + (size_t)i * d * d, d);
                Z_out[i] = ll + 0.5 * (d * log(p) - logdet);
                break;
            }
            for (int j = 0; j < d; ++j)
                b[j] += delta[j];
        }
        if (step == 80)
            status = 4;
        if (status)
            break;
    }
    if (b != local)
        free(b);
    return status;
}

typedef struct {
    uint64_t s[4];
    double spare;
    int ready;
} RNG;

static uint64_t splitmix64(uint64_t *seed) {
    uint64_t x = (*seed += UINT64_C(0x9e3779b97f4a7c15));
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}

static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

static uint64_t next64(RNG *r) {
    uint64_t *s = r->s, result = rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = rotl(s[3], 45);
    return result;
}

static double uniform(RNG *r) { return (next64(r) >> 11) * 0x1p-53; }

static double normal(RNG *r) {
    if (r->ready) {
        r->ready = 0;
        return r->spare;
    }
    double t = 6.283185307179586 * uniform(r), a = sqrt(-2 * log(1 - uniform(r)));
    r->spare = a * sin(t);
    r->ready = 1;
    return a * cos(t);
}

typedef struct {
    const double *X, *y, *S, *z, *A, *L;
    int n, m, d, Q, logistic;
    double p;
} Model;

static double target(const Model *model, const double *b, double *g, double *h, double *w) {
    int d = model->d;
    memset(g, 0, d * sizeof(double));
    memset(h, 0, d * sizeof(double));
    double r = evaluate(model->X, model->y, model->n, d, b, model->logistic, g, NULL);
    double s = evaluate(model->S, model->z, model->m, d, b, model->logistic, h, NULL);
    if (!isfinite(r) || !isfinite(s))
        return -INFINITY;
    double top = -INFINITY, total = 0, alpha = 0;
    for (int i = 0; i < model->Q; ++i) {
        w[i] = model->L[i] + model->A[i] * s;
        if (w[i] > top)
            top = w[i];
    }
    for (int i = 0; i < model->Q; ++i)
        total += (w[i] = exp(w[i] - top));
    for (int i = 0; i < model->Q; ++i) {
        w[i] /= total;
        alpha += w[i] * model->A[i];
    }
    for (int i = 0; i < d; ++i)
        g[i] += alpha * h[i] - model->p * b[i];
    return r - model->p * dot(b, b, d) / 2 + top + log(total);
}

static void kick(double *v, const double *F, const double *g, int d, double eps) {
    for (int i = 0; i < d; ++i) {
        double a = 0;
        for (int j = 0; j < d; ++j)
            a += F[j * d + i] * g[j];
        v[i] += eps * 0.5 * a;
    }
}

REAP_API int hmc_chains_c(const double *X, const double *y, int n, const double *S,
                          const double *z, int m, int d, const double *A,
                          const double *L_weights, int Q, double p, int logistic,
                          const double *mean, const double *F, uint64_t seed, int warm,
                          int draws, double *out, int *div_out) {
    if (d < 1 || d > 46340 || Q < 1)
        return 1;
    Model model = {X, y, S, z, A, L_weights, n, m, d, Q, logistic, p};
    RNG rng = {0};
    for (int i = 0; i < 4; ++i)
        rng.s[i] = splitmix64(&seed);
    double local[6 * DMAX + 2 * QMAX];
    if ((size_t)Q > (SIZE_MAX / sizeof(double) - 6 * (size_t)d) / 2)
        return 2;
    size_t count = 6 * (size_t)d + 2 * (size_t)Q;
    double *b =
        count <= sizeof(local) / sizeof(double) ? local : malloc(count * sizeof(double));
    if (!b)
        return 2;
    double *g = b + d, *q = g + d, *v = q + d, *grad = v + d, *h = grad + d;
    double *w = h + d, *prob = w + Q;
    size_t bytes = d * sizeof(double);
    *div_out = 0;
    for (int chain = 0; chain < 4; ++chain) {
        for (int i = 0; i < d; ++i)
            v[i] = normal(&rng);
        for (int i = 0; i < d; ++i)
            b[i] = mean[i] + dot(F + i * d, v, d);
        double lp = target(&model, b, g, h, w), eps = 0.3, avg = 0, err = 0;
        if (!isfinite(lp)) {
            if (b != local)
                free(b);
            return 5;
        }
        for (int t = 1; t <= warm + draws; ++t) {
            for (int i = 0; i < d; ++i)
                v[i] = normal(&rng);
            double energy = dot(v, v, d) / 2 - lp, proposal = -INFINITY;
            memcpy(q, b, bytes);
            memcpy(grad, g, bytes);
            int steps = 3 + (int)(6 * uniform(&rng));
            for (int step = 0; step < steps; ++step) {
                kick(v, F, grad, d, eps);
                for (int i = 0; i < d; ++i)
                    q[i] += eps * dot(F + i * d, v, d);
                proposal = target(&model, q, grad, h, prob);
                if (!isfinite(proposal))
                    break;
                kick(v, F, grad, d, eps);
            }
            double diff = energy + proposal - dot(v, v, d) / 2;
            double accept = isfinite(diff) ? exp(fmin(0, diff)) : 0;
            if (uniform(&rng) < accept) {
                memcpy(b, q, bytes);
                memcpy(g, grad, bytes);
                memcpy(w, prob, Q * sizeof(double));
                lp = proposal;
            }
            if (t <= warm) {
                err += (0.85 - accept - err) / (t + 10);
                double le = fmin(0.3, fmax(-6, log(3.0) - sqrt(t) * err / 0.05));
                avg += pow(t, -0.75) * (le - avg);
                eps = exp(t == warm ? avg : le);
            } else {
                if (diff < -1000 || !isfinite(diff))
                    ++*div_out;
                memcpy(out, b, bytes);
                double u = uniform(&rng);
                int idx = 0;
                while (idx < Q - 1 && u > w[idx])
                    u -= w[idx++];
                out[d] = A[idx];
                out += d + 1;
            }
        }
    }
    if (b != local)
        free(b);
    return 0;
}
