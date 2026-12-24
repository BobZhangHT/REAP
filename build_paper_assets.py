"""Regenerate manuscript Figures 2–5 from the archived estimates."""

import json
import math
import warnings
from itertools import combinations
from pathlib import Path
from types import MappingProxyType as frozen
from unittest.mock import patch

import matplotlib as mpl
from fontTools.ttLib.tables._h_e_a_d import table__h_e_a_d

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text
from PIL import Image
from methods import fixed_power_rho_and_cov, stationary_ess_ratio

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures"
QA = OUT / "fig_qa"
A, B, G, C, U, D, N = (
    "REAP",
    "rREAP",
    "Gram REAP",
    "Current Real",
    "Uncapped NPP",
    "Golden Ratio",
    "Naive Pool",
)
FIVE = (A, B, C, U, N)


def style(color, ls, marker, lw, z, hollow=False):
    return frozen(
        {
            "color": color,
            "ls": ls,
            "marker": marker,
            "lw": lw,
            "zorder": z,
            "mfc": "white" if hollow else color,
            "mew": 1.2 if hollow else 0.8,
            "ms": 5.6 if hollow else 3.9,
        }
    )


STYLE = frozen(
    {
        A: style("#0072B2", "-", "o", 2.1, 6),
        B: style("#009E73", "--", "s", 2, 5),
        G: style("#56B4E9", "-.", "D", 2, 5),
        C: style("#222222", ":", "^", 1.7, 4, True),
        U: style("#E69F00", (0, (5, 1.5, 1.2, 1.5)), "D", 1.8, 4, True),
        D: style("#CC79A7", (0, (4, 2.2)), "x", 1.6, 3),
        N: style("#D55E00", (0, (2, 1.4)), "v", 1.6, 3, True),
    }
)


def panels(height, left, right, bottom=0.24, top=0.87):
    fig, axes = plt.subplots(1, 2, figsize=(6.8, height), dpi=300)
    fig.subplots_adjust(left=0.093, right=0.975, bottom=bottom, top=top, wspace=0.31)
    for ax, title in zip(axes, ("(a) " + left, "(b) " + right)):
        ax.set_title(title, pad=7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(alpha=0.22, lw=0.6)
        ax.tick_params(length=3, pad=3)
    return fig, *axes


def ax_center(*axes):
    return 0.5 * (
        min(ax.get_position().x0 for ax in axes)
        + max(ax.get_position().x1 for ax in axes)
    )


COMPACT = {
    "cols": 3,
    "fontsize": 7.7,
    "columnspacing": 0.55,
    "handletextpad": 0.35,
    "handlelength": 1.55,
}


def legend(fig, handles, x=0.5, y=0.005, cols=None, loc="lower center", **kwargs):
    options = {"columnspacing": 0.9, "handletextpad": 0.45, "handlelength": 2.1}
    options.update(kwargs)
    fig.legend(
        handles=handles,
        loc=loc,
        bbox_to_anchor=(x, y),
        frameon=False,
        ncol=cols or len(handles),
        borderaxespad=0,
        **options,
    )


def keys(methods):
    return [Line2D([], [], label=m, **STYLE[m]) for m in methods]


def fills(first, second):
    return [
        Patch(facecolor=".32", label=first),
        Patch(facecolor=".92", edgecolor=".25", hatch="///", label=second),
    ]


def coverage(ax, limits):
    ax.set(ylim=limits, ylabel=r"95% joint coverage ($\rightarrow 0.95$)")
    ax.axhline(0.95, color=".45", ls="--", lw=0.9)


def log_ticks(ax, ticks):
    ax.set_xscale("log")
    ax.set_xticks(ticks, list(map(str, ticks)))
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())


def trajectories(ax, x, rows, methods):
    for m in methods:
        y = [r[m]["JCov"] for r in rows]
        err = [1.96 * r[m]["JCov_MCSE"] for r in rows]
        ax.errorbar(x, y, yerr=err, capsize=2, elinewidth=0.9, **STYLE[m])


def pointer(ax, xy, position, label, fontsize=8.2):
    ax.annotate(
        label,
        xy,
        xytext=position,
        ha="center",
        va="center",
        zorder=10,
        fontsize=fontsize,
        arrowprops={"arrowstyle": "->", "lw": 0.8, "shrinkB": 4, "color": ".2"},
    )


def phase():
    fig, a, b = panels(
        3.25,
        r"Stationary ESS gain $\eta^\star(k,c)$ (Thm. 1, $\uparrow$)",
        r"Study 1A phase diagram (Cor. 1, $\rightarrow 0.95$)",
        0.30,
    )
    log_ticks(a, [0.05, 0.1, 0.25, 0.5, 1, 2, 4])
    a.set_yticks(range(1, 6))
    a.set(
        xlim=(0.05, 4),
        ylim=(0.35, 5.2),
        xlabel=r"Real-to-synthetic ratio $k=n/m$",
        ylabel=r"Stationary ESS gain $\eta^\star$",
    )
    grid = np.geomspace(0.05, 4, 600)
    lines = []
    for c, m, ls, mark, name in [
        (1, A, "-", "o", "plug-in"),
        (2, N, "--", "s", "posterior draw"),
    ]:
        color = STYLE[m]["color"]
        (line,) = a.plot(
            grid,
            [stationary_ess_ratio(k, c)[0] for k in grid],
            color=color,
            ls=ls,
            lw=2.1 if c == 1 else 2,
            label=rf"$c={c}$ ({name})",
        )
        lines.append(line)
        value = stationary_ess_ratio(1, c)[0]
        a.plot(1, value, mark, color=color, ms=4.5)
        symbol = r"$\phi" if c == 1 else r"$\sqrt{2}"
        pointer(
            a,
            (1, value),
            (0.72, 3.36) if c == 1 else (0.48, 0.68),
            symbol + f"={value:.3f}$",
        )
    for y, label in [(2, "$c=2$ upper bound\n($\\eta=2$)"), (1, "Real only")]:
        a.axhline(y, color=".5", ls=":", lw=0.9)
        a.text(
            0.057,
            y + 0.055,
            label,
            va="bottom",
            color=".25",
            fontsize=7.2 if y == 2 else 8.2,
        )
    paired = {"loc": "upper center", "y": 0.125}
    legend(fig, lines, ax_center(a), cols=1, **paired)
    coverage(b, (0, 1.04))
    b.set(xlim=(0, 1), xlabel=r"Fixed power $\alpha$", ylabel="95% joint coverage")
    alpha = np.linspace(0, 1, 601)
    handles = []
    for k, c, m, ls in [
        (1, 1, A, "-"),
        (1, 2, B, "--"),
        (0.25, 1, U, "-."),
        (0.25, 2, N, ":"),
    ]:
        color = STYLE[m]["color"]
        rows = S["study1A"][f"k={k},c={c}"]
        b.plot(
            alpha,
            fixed_power_rho_and_cov(alpha, k, c, d=5)[1],
            color=color,
            ls=ls,
            lw=1.65,
        )
        kw = {
            "color": color,
            "marker": STYLE[m]["marker"],
            "mfc": STYLE[m]["mfc"],
            "ms": 4,
        }
        b.plot([r["alpha"] for r in rows], [r["JCov"] for r in rows], ls="none", **kw)
        b.plot(
            stationary_ess_ratio(k, c)[1],
            0.95,
            "*",
            color="black",
            mec="white",
            mew=0.45,
            ms=8,
            zorder=9,
        )
        handles.append(Line2D([], [], ls=ls, label=rf"$k={k},\,c={c}$", **kw))
    b.text(
        0.04,
        0.06,
        "Lines: Cor. 1 theory\nMarkers: Study 1A MC\n"
        "Stars: REAP $\\alpha_\\infty^\\star$ (0.95)\n"
        r"$\alpha > \alpha_\infty^\star$: undercoverage",
        transform=b.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.3,
        bbox={"fc": "white", "ec": ".78", "lw": 0.6, "pad": 2.5},
    )
    legend(fig, handles, ax_center(b), cols=2, **paired)
    return fig


def bars(ax, methods, pairs, scale):
    centers = [0, 0.91, 1.86, 3.01, 4.12, 5.05] if len(methods) == 6 else range(4)
    for i, m in zip(centers, methods):
        color = STYLE[m]["color"]
        for j, (data, metric) in enumerate(pairs):
            x = i + (j - 0.5) * 0.42
            v = data[m][metric]
            e = scale * data[m][metric + "_MCSE"]
            face = 0.75 + 0.25 * np.array(mpl.colors.to_rgb(color)) if j else color
            ax.bar(
                x,
                v,
                0.38,
                color=face,
                hatch="///" if j else None,
                edgecolor=color,
                lw=0.85,
                yerr=e,
                error_kw={"lw": 0.85, "capsize": 2},
            )
            if metric == "ELPD":
                ax.text(
                    x + 0.20 if not j else x,
                    v - e - 0.0008,
                    f"{v:.3f}".replace("-", "−"),
                    ha="right" if not j else "center",
                    va="top",
                    bbox={"fc": "white", "ec": "none", "pad": 0.2},
                )
            else:
                ax.text(
                    x,
                    v + e + 0.012,
                    f"{v:.2f}",
                    rotation=90,
                    ha="center",
                    va="bottom",
                    bbox={"fc": "white", "ec": "none", "pad": 0.1},
                )
    ax.set_xticks(centers, [m.replace(" ", "\n") for m in methods])
    ax.set_xlim(-0.54, len(methods) - 0.46)


def scaling():
    fig, a, b = panels(
        3.35,
        r"Zero-bias scaling (Study 1C, Thm. 4, $c=1$)",
        r"Joint NIW (Study 1B, Thm. 2, $c=2$)",
        0.285,
    )
    x = [50, 100, 400, 1600, 6400]
    rows = [S["study1C"][f"m={m},c=1"] for m in x]
    log_ticks(a, x)
    a.set_xlabel(r"Synthetic batch size $m$")
    coverage(a, (-0.03, 1.04))
    trajectories(a, x, rows, FIVE)
    pointer(a, (1600, 0.95), (2100, 0.74), "REAP & rREAP\navoid collapse")
    v = rows[-1][U]["JCov"]
    pointer(
        a, (x[-1], v), (1150, 0.265), f"Uncapped NPP\ncollapses ({v:.3f})", fontsize=7.4
    )
    coverage(b, (0, 1.15))
    b.lines[-1].set_zorder(0)
    data = S["study1B"]["k=0.25,c=2"]
    bars(b, (A, B, C, U, D, N), [(data, "JCov"), (data, "CovJCov")], 1.96)
    b.set_xlim(right=6.58)
    b.tick_params(axis="x", labelsize=7.5)
    b.text(
        6.50, 0.975, "Nominal 0.95", ha="right", va="bottom", color=".3", fontsize=7.6
    )
    b.text(
        5.55,
        0.62,
        "REAP hits 0.95\non mean & cov",
        ha="center",
        va="center",
        fontsize=7.3,
        bbox={"fc": "white", "ec": ".82", "lw": 0.6, "pad": 2.0},
    )

    paired = {"loc": "upper center", "y": 0.125}
    legend(fig, keys(FIVE), ax_center(a), **paired, **COMPACT)
    legend(fig, fills("Mean JCov", "Covariance JCov"), ax_center(b), **paired)
    return fig


def covariate_shift():
    fig, a = plt.subplots(figsize=(4.8, 3.2), dpi=300)
    fig.subplots_adjust(left=0.14, right=0.97, bottom=0.30, top=0.89)
    a.set_title("Logistic GLM covariate shift (Study 2B)", pad=7)
    a.spines[["top", "right"]].set_visible(False)
    a.set_axisbelow(True)
    a.grid(alpha=0.22, lw=0.6)
    rows = [S["study2B"][v] for v in ("0.5", "1", "2")]
    coverage(a, (0.2, 1.05))
    a.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    a.set_xticks(range(3), ["0.5", "1.0", "2.0"])
    a.set(xlabel=r"Synthetic covariate scale $a_X$", xlim=(-0.1, 2.36))
    methods = (G, A, B, C, N)
    trajectories(a, range(3), rows, methods)
    for m in (A, G):
        v = rows[-1][m]["JCov"]
        a.text(
            2.09,
            v,
            f"{v:.3f}",
            va="center",
            color="#00547c",
            bbox={"fc": "white", "ec": "none", "pad": 0.4},
        )
    legend(fig, keys(methods), ax_center(a), cols=3)
    return fig


def bias():
    fig, a, b = panels(
        3.35,
        "Fixed-bias decay (Study 3A, Thm. 3)",
        r"Local-to-strong bias (Study 3B, $n=50$)",
        0.285,
    )
    study = S["study3A"]
    x = sorted(map(int, study["cells"]))
    rows = [study["cells"][str(n)] for n in x]
    log_ticks(a, x)
    a.set(
        yscale="log",
        xlabel=r"Real batch size $n$",
        ylabel=r"Posterior mean power $\bar{\alpha}_T$",
        ylim=(0.003, 0.6),
    )
    for method in (A, B, U):
        y = [r[method]["alpha"] for r in rows]
        err = [1.96 * r[method]["alpha_MCSE"] for r in rows]
        opts = dict(STYLE[method])
        # Nest the square inside an open diamond when the estimates coincide.
        if method == U:
            opts.update(ms=8, mfc="none", lw=2.8)
        if method == B:
            opts.update(ms=3.2, lw=1.5)
        a.errorbar(x, y, yerr=err, capsize=2, elinewidth=0.9, **opts)
    (theory,) = a.plot(
        x,
        study["C_th"] / np.array(x),
        color=".12",
        ls=":",
        lw=1.25,
        zorder=7,
        label=r"Theory: $O(1/n)$",
    )
    a.text(
        0.10,
        0.85,
        f"REAP fixed at {rows[0][A]['alpha']:.3f} (JCov = 0)",
        transform=a.transAxes,
        va="top",
        fontsize=7.4,
        bbox={"fc": "white", "ec": "none", "pad": 1.0},
    )
    slope = f"{study['slope_all']:.3f}".replace("-", "\N{MINUS SIGN}")
    a.text(
        0.04,
        0.07,
        f"rREAP slope = {slope}\n(Thm. 3 theory: \N{MINUS SIGN}1.00)",
        transform=a.transAxes,
    )
    a.text(
        0.98,
        0.58,
        f"rREAP JCov = {rows[-1][B]['JCov']:.3f}\nat $n = 1600$",
        ha="right",
        transform=a.transAxes,
    )
    h = sorted(map(int, S["study3"]))
    rows = [S["study3"][str(i)]["recursive"] for i in h]
    coverage(b, (-0.03, 1.05))
    b.set(
        xlabel=r"Scaled bias magnitude $h$", xlim=(-0.3, 12.3), xticks=range(0, 13, 2)
    )
    trajectories(b, h, rows, FIVE)
    v, i = min((row[B]["JCov"], i) for i, row in zip(h, rows))
    pointer(b, (i, v), (6, 0.56), f"Local-bias min: {v:.3f}")
    v = rows[-1][B]["JCov"]
    pointer(b, (h[-1], v), (9.7, 0.74), f"rREAP recovers\nto {v:.3f}")
    b.text(
        7.5,
        0.08,
        "REAP collapses to 0",
        ha="center",
        va="bottom",
        fontsize=7.5,
        bbox={"fc": "white", "ec": "none", "pad": 1.0},
    )
    legend(fig, keys(FIVE) + [theory], ax_center(a, b), cols=3)
    return fig


def real():
    fig, a, b = panels(
        3.95,
        "Breast cancer, biased generator (50 splits)",
        "Diabetes, conditional NIG (50 splits)",
        0.215,
        0.81,
    )
    a.set(ylim=(-0.258, -0.202), ylabel=r"Held-out ELPD ($\uparrow$)")
    bc = R["breast_cancer"]
    hmc = bc["biased_HMC"]
    methods = (B, C, A, U)
    a.set_xticks(range(len(methods)), [m.replace(" ", "\n") for m in methods])
    a.set_xlim(-0.54, len(methods) - 0.46)
    a.xaxis.grid(False)
    for i, m in enumerate(methods):
        color = STYLE[m]["color"]
        for direction, data in [(1, hmc), (-1, bc["biased"])]:
            row = data["summary"][m]
            x = i - 0.14 * direction
            v, e = row["ELPD"], row["ELPD_MCSE"]
            a.errorbar(
                x,
                v,
                yerr=e,
                fmt="o",
                color=color,
                ms=6.5,
                mfc=color if direction > 0 else "white",
                mew=1.5,
                capsize=2.5,
                elinewidth=1.1,
            )
            a.annotate(
                f"{v:.3f}".replace("-", "−"),
                (x, v + direction * e),
                xytext=(0, 3 * direction),
                textcoords="offset points",
                ha="center",
                va="bottom" if direction > 0 else "top",
                weight="bold" if direction > 0 and m == B else "normal",
                bbox={"fc": "white", "ec": "none", "pad": 0.2},
            )
    a.text(
        0.5,
        -0.2263,
        "HMC beats Laplace\n(rREAP highest)",
        ha="center",
        va="center",
        fontsize=7.3,
        bbox={"fc": "white", "ec": ".82", "lw": 0.6, "pad": 1.8},
    )
    delta, lo, hi = hmc["rREAP_minus_comparator_95_MC_CI"][A]["ELPD"]
    a.set_title(a.get_title(), pad=29)
    b.set_title(b.get_title(), pad=29)
    a.text(
        0.5,
        1.035,
        f"rREAP − REAP (HMC): {delta:+.4f}\n95% CI: {lo:+.4f}, {hi:+.4f}",
        transform=a.transAxes,
        ha="center",
        va="bottom",
    )
    paired = {"loc": "upper center", "y": 0.105}
    legend(
        fig,
        [
            Line2D(
                [],
                [],
                ls="none",
                marker="o",
                color=".2",
                ms=6.5,
                mfc=face,
                mew=1.5,
                label=label,
            )
            for label, face in [("HMC", ".2"), ("Laplace", "white")]
        ],
        ax_center(a),
        **paired,
    )
    b.set(ylim=(3400, 7900), xlim=(-0.58, 2.5), ylabel=r"Test MSE ($\downarrow$)")
    regimes = ("matched", "biased", "CART")
    b.set_xticks(range(3), ["Matched", "Biased", "CART"])
    cr_mse = R["diabetes"]["matched"]["summary"][C]["TestMSE"]
    b.axhline(cr_mse, color=".45", ls=":", lw=1.0, zorder=1)
    pointer(b, (2.35, cr_mse), (2.05, 5850), f"{C}\n({cr_mse:,.0f})")
    b.text(
        0.02,
        0.94,
        "Below dotted line:\nimproves on Current Real",
        transform=b.transAxes,
        ha="left",
        va="top",
        fontsize=7.3,
        bbox={"fc": "white", "ec": ".82", "lw": 0.6, "pad": 2.0},
    )
    for i, regime in enumerate(regimes):
        data = R["diabetes"][regime]["summary"]
        winner = min(FIVE, key=lambda m: data[m]["TestMSE"])
        for j, m in enumerate(FIVE):
            x = i + 0.17 * (j - 2)
            v, e = data[m]["TestMSE"], data[m]["TestMSE_MCSE"]
            b.errorbar(x, v, yerr=e, capsize=2, elinewidth=1, **STYLE[m])
            if m == winner:
                below = regime == "biased"
                b.annotate(
                    f"{m}\n{v:,.0f}",
                    (x, v - e if below else v + e),
                    xytext=(0, -4 if below else 4),
                    textcoords="offset points",
                    ha="center",
                    va="top" if below else "bottom",
                    fontsize=7.3,
                    weight="bold",
                    bbox={"fc": "white", "ec": "none", "pad": 0.2},
                )
    legend(fig, keys(FIVE), ax_center(b), **paired, **COMPACT)
    return fig


# Some bundled Computer Modern fonts store Unix timestamps. Convert them
# in memory before subsetting, using the same epoch rule as fontTools.
_decode = table__h_e_a_d.decompile


def decode_header(self, data, font):
    buf = bytearray(data)
    for offset in (20, 28):
        stamp = int.from_bytes(buf[offset : offset + 8], "big")
        if stamp < 2082844800:
            buf[offset : offset + 8] = (stamp + 2082844800).to_bytes(8, "big")
    return _decode(self, bytes(buf), font)


def save(fig, name):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    legends = [leg.get_window_extent(renderer).transformed(inv) for leg in fig.legends]
    groups = [fig.axes] if len(legends) == 1 else [[ax] for ax in fig.axes]
    for box, axes in zip(legends, groups, strict=True):
        center = (box.x0 + box.x1) / 2
        target = ax_center(*axes)
        print(
            f"{name} (legend_center_x, subplot_center_x) = ({center:.9f}, {target:.9f})"
        )
        if not math.isclose(center, target, abs_tol=1e-9):
            raise ValueError((name, "off-center legend", box))
        if not (0 <= box.x0 < box.x1 <= 1 and 0 <= box.y0 < box.y1 <= 1):
            raise ValueError((name, "legend outside figure", box))
        for ax in axes:
            if box.y1 >= ax.xaxis.get_tightbbox(renderer).transformed(inv).y0:
                raise ValueError((name, "legend too close to x-axis", box))
    if len(legends) == 2:
        left, right = legends
        a, b = fig.axes
        if not math.isclose(left.y1, right.y1, abs_tol=1e-9):
            raise ValueError((name, "unequal legend tops", legends))
        if (
            right.x0 - left.x1 < 0.01
            or left.x1 >= b.get_position().x0
            or right.x0 <= a.get_position().x1
        ):
            raise ValueError((name, "insufficient legend separation", legends))
    boxes = [
        (t.get_text(), Text.get_window_extent(t, renderer))
        for t in fig.findobj(Text)
        if t.get_visible() and t.get_text().strip()
    ]
    errors = [(s, t) for (s, p), (t, q) in combinations(boxes, 2) if p.overlaps(q)]
    errors.extend(
        (s, "outside")
        for s, p in boxes
        if not fig.bbox.contains(*p.min) or not fig.bbox.contains(*p.max)
    )
    if errors:
        raise ValueError((name, errors))
    pdf = OUT / (name + ".pdf")
    color, gray = [
        QA / (name.split("_")[0] + suffix + ".png") for suffix in ("_color", "_gray")
    ]
    with patch.object(table__h_e_a_d, "decompile", decode_header):
        fig.savefig(pdf)
    rgb = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3])
    QA.mkdir(parents=True, exist_ok=True)
    rgb.save(color, dpi=(300, 300))
    rgb.convert("L", (0.299, 0.587, 0.114, 0)).save(gray, dpi=(300, 300))
    for path in (color, gray):
        with Image.open(path) as im:
            assert im.size == rgb.size and round(im.info["dpi"][0]) == 300
            im.verify()
    assert (
        pdf.read_bytes().startswith(b"%PDF")
        and b"/Subtype /Image" not in pdf.read_bytes()
    )
    print(pdf, color, gray, f"{len(boxes)} labels, 0 overlaps", sep="\n")
    plt.close(fig)


def read(path, count):
    data = json.loads(path.read_text())

    def visit(x):
        if isinstance(x, dict):
            for v in x.values():
                visit(v)
        elif isinstance(x, list):
            for v in x:
                visit(v)
        elif isinstance(x, float):
            assert math.isfinite(x)

    visit(data)
    ds = data["hmc"]
    if (
        len(ds) != count
        or len(
            {
                (
                    d.get("family"),
                    d.get("c"),
                    d.get("index", d.get("split")),
                    d["method"],
                )
                for d in ds
            }
        )
        != count
    ):
        raise ValueError("Missing or duplicate HMC records")
    diag = data["diagnostics"]
    for key, stat, field in [
        ("max_rhat", max, "rhat"),
        ("min_bulk", min, "bulk"),
        ("min_tail", min, "tail"),
        ("divergences", sum, "divergences"),
    ]:
        if diag[key] != stat(d[field] for d in ds):
            raise ValueError(f"Inconsistent HMC diagnostic {key}")
    for d in data["hmc"]:
        assert (
            d["rhat"] <= 1.01
            and min(d["bulk"], d["tail"]) >= 400
            and d["divergences"] == 0
        )
        if d["method"] in ["rREAP", "Uncapped NPP"]:
            assert d["min_importance_ess"] > 0
    print(
        path.name,
        data["seconds"],
        data["diagnostics"],
        min(d.get("min_importance_ess", math.inf) for d in data["hmc"]),
    )
    return data


def verify(root):
    s = read(root / "sim_results.json", 20)
    r = read(root / "real_data_results.json", 200)
    for key, n, m in [
        ("1A", 4, 12),
        ("1B", 4, 7),
        ("1C", 10, 5),
        ("2A", 4, 7),
        ("2B", 3, 5),
        ("3", 8, 2),
    ]:
        rows = s["study" + key]
        assert len(rows) == n and all(len(v) == m for v in rows.values())
        for cell, v in rows.items():
            if key == "1A":
                print(
                    key,
                    cell,
                    v[-1]["JCov"],
                    max(abs(a["JCov"] - a["exact_JCov"]) for a in v),
                )
            elif key == "3":
                for mode, d in v.items():
                    assert len(d) == 8
                    print(
                        key,
                        cell,
                        mode,
                        *[d[a]["JCov"] for a in ["REAP", "rREAP", "Uncapped NPP"]],
                    )
            else:
                print(
                    key,
                    cell,
                    {
                        a: round(d["JCov"], 3)
                        for a, d in v.items()
                        if a in ["REAP", "rREAP", "Gram REAP", "Uncapped NPP"]
                    },
                    v["REAP"].get("CovJCov", ""),
                )
    for app in ["breast_cancer", "diabetes"]:
        assert len(r[app + "_splits"]) == 50 and len(r[app]) == 3
        for regime, block in r[app].items():
            assert len(block["summary"]) == (4 if regime.endswith("HMC") else 7)
            for name in ["REAP", "rREAP", "Current Real", "Uncapped NPP"]:
                row = block["summary"][name]
                print(
                    app,
                    regime,
                    name,
                    *[
                        round(row[k], 5)
                        for k in ["ELPD", "Brier", "TestMSE", "PCov", "alpha"]
                        if k in row
                    ],
                )

    if s["R"] != 2000 or len(s["study3A"]["cells"]) != 6 or s["seed"] != r["seed"]:
        raise ValueError("Incomplete or incompatible studies")
    for n, cell in s["study3A"]["cells"].items():
        print("3A", n, "rREAP", cell["rREAP"]["n_alpha"], cell["rREAP"]["JCov"])
    path = root / "sensitivity_checks.json"
    if path.exists():
        sensitivity = json.loads(path.read_text())
        checks = sensitivity["checks"]
        if sensitivity["seed"] != s["seed"] or not checks or not all(checks.values()):
            raise ValueError(checks)
        print("Sensitivity", checks)
    return s, r


def main():
    global S, R
    S, R = verify(ROOT / "results")

    warnings.simplefilter("error")
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "cm",
            "pdf.fonttype": 42,
            "font.size": 8.2,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.2,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.3,
        }
    )
    OUT.mkdir(parents=True, exist_ok=True)
    for build, stem in [
        (phase, "fig2_phase_diagram"),
        (scaling, "fig3_uncapped_collapse_and_niw"),
        (bias, "fig4_bias_rejection"),
        (covariate_shift, "figS1_covariate_shift"),
        (real, "fig5_real_data"),
    ]:
        save(build(), stem)
    print("5 vector PDFs, 10 PNGs, 0 warnings")


if __name__ == "__main__":
    main()
