"""End-term figures (Plots 1 to 5, the sensitivity histogram and two checks), sized for 16:9 slides.

Each figure is drawn at the size it occupies on its slide (SIZE, in inches), so a 10.5 pt tick
label is 10.5 pt on the slide. Colours follow the entity in every figure and were checked with a
colour-blind validator on all pairs (brick, petrol, violet, gold). Each method also has its own
marker, so colour never carries identity alone. Points are medians of 5 repetitions; bars span
the min to the max.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator  # noqa: E402

INK = "#1E2A32"
INK_2 = "#5C6B75"
GRID = "#E7E7E7"
AXIS = "#C2C2C2"
BAND = "#E4E8EA"
STYLE = {   # colour, marker, label
    "ours": ("#B5452B", "o", "Ours: sensitivity, no repeats"),
    "coreset": ("#007A99", "s", "Coreset: sensitivity, i.i.d."),
    "uniform": ("#6A4CE2", "^", "Uniform"),
    "leverage": ("#B98500", "D", "Root ridge leverage"),
}
DODGE = {"ours": 1.0, "coreset": 0.965, "uniform": 1.035, "leverage": 0.93}
SIZE = {   # width, height in inches = the image's size on its slide (figure left, text right)
    "plot1": (7.4, 4.75), "plot1_both": (11.6, 4.3), "plot2": (7.4, 4.75), "hist": (7.4, 4.75),
    "plot3": (7.4, 4.75), "plot4": (7.4, 4.75), "plot5": (7.4, 4.75), "taylor": (6.6, 4.75),
    "time_acc": (7.4, 4.75),
}

plt.rcParams.update({
    "font.family": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 13,
    "axes.titlesize": 13, "axes.labelsize": 13.5, "xtick.labelsize": 12.5, "ytick.labelsize": 12.5,
    "legend.fontsize": 11.5, "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK_2,
    "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "figure.facecolor": "white",
    "savefig.facecolor": "white", "pdf.fonttype": 42, "ps.fonttype": 42, "lines.linewidth": 2.0,
})


def _minus(x: float, d: int = 2) -> str:
    return f"{x:.{d}f}".replace("-", "\u2212")


def _plain_log(ax, ticks, axis: str = "y"):
    """Log axis with plain decimal labels (0.01, 0.1, 1) instead of powers of ten."""
    a = ax.yaxis if axis == "y" else ax.xaxis
    a.set_major_locator(FixedLocator(ticks))
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_locator(NullLocator())
    a.set_minor_formatter(NullFormatter())


def _save(fig, out_dir: Path, name: str) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{name}.pdf", out_dir / f"{name}.png"]
    fig.savefig(paths[0])
    fig.savefig(paths[1], dpi=220)
    plt.close(fig)
    return paths


def _size_axis(ax, sizes, n_train=None):
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(sizes))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"))
    ax.set_xlim(sizes[0] * 0.8, sizes[-1] * 1.25)
    label = "Summary size m, rows (log scale)"
    if n_train:
        label += f"; n = {n_train:,}"
    ax.set_xlabel(label)


def _series(ax, agg: pd.DataFrame, method: str, col: str, scale: float = 1.0, lw: float = 2.0, label=None):
    colour, marker, name = STYLE[method]
    d = agg.xs(method, level="method")
    m = d.index.to_numpy(float) * DODGE[method]
    med = d[(col, "median")].to_numpy() * scale
    lo = d[(col, "min")].to_numpy() * scale
    hi = d[(col, "max")].to_numpy() * scale
    ax.errorbar(m, med, yerr=[med - lo, hi - med], color=colour, marker=marker, markersize=6.5, lw=lw,
                elinewidth=1.2, capsize=3, capthick=1.2, markeredgecolor="white", markeredgewidth=0.8,
                label=label or name, zorder=3)
    return m, med


def plot1_accuracy(agg, full: dict, sizes, n_train, se_pp: float, out_dir, m_star=None,
                   methods=("ours", "coreset", "leverage", "uniform")):
    """Plot 1: test accuracy against summary size, every approach plus uniform, chosen size marked.

    Also writes the two-panel version with test F1 (plot1_test_accuracy_f1) for the backup slides."""
    fig, ax = plt.subplots(figsize=SIZE["plot1"], layout="constrained")
    ref = 100 * full["accuracy"]
    ax.axhspan(ref - se_pp, ref + se_pp, color=BAND, lw=0, zorder=1)
    ax.axhline(ref, color=INK, lw=1.3, ls=(0, (5, 3)), zorder=2)
    ax.text(sizes[0] * 0.85, ref + se_pp + 0.3, f"full model {ref:.1f}% (band ±1 s.e.)", color=INK, fontsize=11.5,
            va="bottom")
    for meth in methods:
        _series(ax, agg, meth, "accuracy", 100)
    if m_star:
        ax.axvline(m_star, color=INK_2, lw=1.1, ls=(0, (1, 2)), zorder=1)
        ax.text(m_star * 1.06, ref - 5.5, f"chosen size\n{m_star:,} rows", color=INK, fontsize=11.5,
                ha="left", va="center")
    _size_axis(ax, sizes, n_train)
    ax.set_ylabel("Test accuracy (%)")
    ax.legend(loc="lower right")
    _save(fig, out_dir, "plot1_test_accuracy")
    with plt.rc_context({"font.size": 11.5, "axes.labelsize": 11.5, "xtick.labelsize": 10.5, "ytick.labelsize": 10.5}):
        return _plot1(agg, full, sizes, n_train, se_pp, out_dir, methods)


def _plot1(agg, full, sizes, n_train, se_pp, out_dir, methods):
    fig, axes = plt.subplots(1, 2, figsize=SIZE["plot1_both"], layout="constrained")
    for ax, col, title, key in [(axes[0], "accuracy", "Test accuracy (%)", "accuracy"),
                                (axes[1], "f1", "Test F1, class 'below 4.8' (%)", "f1")]:
        ref = 100 * full[key]
        ax.axhspan(ref - se_pp, ref + se_pp, color=BAND, lw=0, zorder=1)
        ax.axhline(ref, color=INK, lw=1.3, ls=(0, (5, 3)), zorder=2)
        ax.text(sizes[0] * 0.85, ref + se_pp + 0.3, f"full model {ref:.1f}% (band ±1 s.e.)",
                color=INK, fontsize=9.5, va="bottom")
        for meth in methods:
            _series(ax, agg, meth, col, 100)
        _size_axis(ax, sizes)
        ax.set_ylabel(title)
    axes[0].set_xlabel("Summary size m, rows (log scale)")
    axes[1].set_xlabel(f"Summary size m; n = {n_train:,}")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=4, handlelength=1.8, columnspacing=1.2, fontsize=9.5)
    return _save(fig, out_dir, "plot1_test_accuracy_f1")


def plot2_time(agg, t_full: float, sizes, n_train, out_dir, m_star=None):
    """Plot 2: T_full, our T_train and T_build + T_train, and uniform's T_build + T_train."""
    fig, ax = plt.subplots(figsize=SIZE["plot2"], layout="constrained")
    ax.axhline(1000 * t_full, color=INK, lw=1.6, ls=(0, (5, 3)), zorder=2)
    ax.text(sizes[0] * 0.85, 1000 * t_full * 1.07, f"T_full, full training set: {1000 * t_full:.0f} ms",
            color=INK, fontsize=10.5, va="bottom")
    colour, marker, _ = STYLE["ours"]
    _series(ax, agg, "ours", "total_seconds", 1000, label="Ours: T_build + T_train")
    d = agg.xs("ours", level="method")
    ax.plot(d.index * DODGE["ours"], 1000 * d[("train_seconds", "median")], color=colour, ls=(0, (2, 2)),
            marker=marker, markerfacecolor="white", markersize=7, lw=1.8, label="Ours: T_train only", zorder=3)
    _series(ax, agg, "uniform", "total_seconds", 1000, label="Uniform: T_build + T_train")
    if m_star:
        o_ms = 1000 * agg.loc[("ours", m_star), ("total_seconds", "median")]
        u_ms = 1000 * agg.loc[("uniform", m_star), ("total_seconds", "median")]
        ax.annotate(f"{o_ms:.0f} ms", xy=(m_star, o_ms), xytext=(m_star * 0.62, o_ms * 1.35), color=STYLE["ours"][0],
                    fontsize=12, fontweight="bold", arrowprops=dict(arrowstyle="-", color=STYLE["ours"][0], lw=1))
        ax.annotate(f"{u_ms:.0f} ms", xy=(m_star * DODGE["uniform"], u_ms), xytext=(m_star * 1.25, u_ms * 0.62),
                    color=STYLE["uniform"][0], fontsize=12, fontweight="bold",
                    arrowprops=dict(arrowstyle="-", color=STYLE["uniform"][0], lw=1))
    ax.set_yscale("log")
    _plain_log(ax, [10, 20, 50, 100, 200, 400])
    ax.set_ylim(9, 520)
    ax.set_ylabel("Wall-clock time (ms, log scale)")
    _size_axis(ax, sizes, n_train)
    ax.legend(loc="lower right")
    return _save(fig, out_dir, "plot2_time")


def sensitivity_histogram(s: np.ndarray, n: int, out_dir, S: float):
    """Histogram of s_i / S on a log x-axis, with the uniform probability 1/n marked.

    The top axis gives the same values as multiples of the uniform probability (n p_i).
    """
    q = s / s.sum()
    fig, ax = plt.subplots(figsize=SIZE["hist"], layout="constrained")
    bins = np.logspace(np.log10(q.min() * 0.95), np.log10(q.max() * 1.05), 60)
    counts, _, _ = ax.hist(q, bins=bins, color=STYLE["coreset"][0], edgecolor="white", linewidth=0.6, zorder=3)
    ax.set_xscale("log")
    top = counts.max() * 1.22
    ax.set_ylim(0, top)
    ax.axvline(1 / n, color=INK, lw=1.4, ls=(0, (5, 3)), zorder=4)
    ax.text(1 / n * 1.06, top * 0.95, "uniform 1/n", color=INK, fontsize=10.5, va="top")
    ax.text(0.98, 0.95, f"S = {S:.2f} (this run)", transform=ax.transAxes, color=INK, fontsize=11.5, ha="right", va="top")
    ax.set_xlabel("Sampling probability s_i / S (log scale)")
    ax.set_ylabel("Training rows")
    sec = ax.secondary_xaxis("top", functions=(lambda x: x * n, lambda x: x / n))
    sec.set_xlabel("Multiple of the uniform probability, n s_i / S", color=INK_2)
    sec.xaxis.set_major_locator(FixedLocator([0.5, 1, 2, 5]))
    sec.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    sec.xaxis.set_minor_locator(NullLocator())
    sec.tick_params(colors=AXIS, labelcolor=INK_2)
    return _save(fig, out_dir, "coreset_sensitivity_histogram")


def _gap_plot(agg, col, ylabel, sizes, n_train, out_dir, name, ticks, floor=None, floor_label=None,
              theory=False, slopes=None, legend_loc="lower left", figsize=(7.2, 4.25), arrow=None):
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    for meth in ("coreset", "uniform", "ours"):
        label = STYLE[meth][2]
        if slopes is not None:
            label += f"  (slope {_minus(slopes[meth]['slope'])})"
        _series(ax, agg, meth, col, label=label)
        if theory:
            d = agg.xs(meth, level="method")
            ax.plot(d.index * DODGE[meth], d[("predicted_gap", "median")], color=STYLE[meth][0], lw=1.2,
                    ls=(0, (1, 1.6)), zorder=2)
    ax.set_yscale("log")
    if floor is not None:
        ax.axhline(floor, color=INK, lw=1.4, ls=(0, (5, 3)), zorder=2)
        ax.text(sizes[0] * 0.85, floor * 1.1, floor_label, color=INK, fontsize=9.5, ha="left", va="bottom")
    _plain_log(ax, ticks)
    lo = min(agg[(col, "min")].min() * 0.8, floor * 0.8 if floor else np.inf)
    hi = agg[(col, "max")].max() * 1.35
    ax.set_ylim(lo, hi)
    if arrow:
        m_s, m_u = arrow
        g = agg.loc[("ours", m_s), (col, "median")]
        ax.annotate("", xy=(m_u, g), xytext=(m_s, g),
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.6, shrinkA=6, shrinkB=0))
        ax.text(m_s * 0.38, g * 0.45, f"uniform needs {m_u:,.0f} rows\nfor our gap at {m_s:,}", color=INK,
                fontsize=11.5, ha="left", va="top")
    handles, labels = ax.get_legend_handles_labels()
    if theory:
        handles.append(matplotlib.lines.Line2D([], [], color=INK_2, lw=1.2, ls=(0, (1, 1.6))))
        labels.append("first-order prediction")
    ax.legend(handles, labels, loc=legend_loc)
    ax.set_ylabel(ylabel)
    _size_axis(ax, sizes, n_train)
    return _save(fig, out_dir, name)


def plot3_train_gap(agg, sizes, n_train, out_dir, slopes, m_star=None, rows_match=None):
    return _gap_plot(agg, "train_gap", "Training gap  F(P, y*) / opt − 1  (log scale)", sizes, n_train,
                     out_dir, "plot3_train_gap", [0.003, 0.01, 0.03, 0.1, 0.3, 1, 3], theory=True, slopes=slopes,
                     figsize=SIZE["plot3"], arrow=(m_star, rows_match) if m_star and rows_match else None)


def plot4_test_gap(agg, sizes, n_train, out_dir, floor):
    return _gap_plot(agg, "test_gap", "Test gap, per-row means (log scale)", sizes, n_train,
                     out_dir, "plot4_test_gap", [0.02, 0.05, 0.1, 0.2, 0.5, 1, 2], floor=floor,
                     floor_label=f"reference: the full model's own test gap, {floor:.4f}", legend_loc="upper right",
                     figsize=SIZE["plot4"])


def plot5_param_diff(agg, sizes, n_train, out_dir, slopes):
    return _gap_plot(agg, "param_diff", "Model difference  ‖y* − x*‖ / ‖x*‖  (log scale)", sizes,
                     n_train, out_dir, "plot5_param_diff", [0.2, 0.3, 0.5, 1, 2, 3, 5], slopes=slopes,
                     figsize=SIZE["plot5"])


def taylor_check(runs: pd.DataFrame, out_dir):
    """Each run's training gap against 0.5 (y*-x*)' H (y*-x*) / opt: points near y = x mean the
    gap is quadratic in the parameter error, which is why Plot 5's slope is half of Plot 3's."""
    fig, ax = plt.subplots(figsize=SIZE["taylor"], layout="constrained")
    for meth in ("coreset", "uniform", "ours", "leverage"):
        d = runs[runs.method == meth]
        ax.scatter(d.quad_gap, d.train_gap, s=26, color=STYLE[meth][0], marker=STYLE[meth][1],
                   edgecolor="white", linewidth=0.5, label=STYLE[meth][2], zorder=3)
    lo = min(runs.quad_gap.min(), runs.train_gap.min()) * 0.8
    hi = max(runs.quad_gap.max(), runs.train_gap.max()) * 1.25
    ax.plot([lo, hi], [lo, hi], color=INK, lw=1.2, ls=(0, (5, 3)), zorder=2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    for axis in ("x", "y"):
        _plain_log(ax, [0.003, 0.01, 0.03, 0.1, 0.3, 1, 3], axis)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.text(hi * 0.5, hi * 0.08, "y = x", color=INK, fontsize=11, ha="left")
    ax.set_xlabel("½ (y*−x*)ᵀ H (y*−x*) / opt  (log scale)")
    ax.set_ylabel("Training gap (log scale)")
    ax.legend(loc="upper left")
    return _save(fig, out_dir, "check_taylor_gap")


def time_vs_accuracy(agg, full: dict, t_full: float, out_dir):
    """Accuracy reached against end-to-end time, one curve per method (sizes along each curve)."""
    fig, ax = plt.subplots(figsize=SIZE["time_acc"], layout="constrained")
    ax.axhline(100 * full["accuracy"], color=INK, lw=1.4, ls=(0, (5, 3)))
    ax.text(11, 100 * full["accuracy"] - 0.25, f"full model {100 * full['accuracy']:.1f}%", color=INK, fontsize=10.5,
            va="top")
    ax.axvline(1000 * t_full, color=INK_2, lw=1.0, ls=(0, (2, 2)))
    for meth in ("ours", "coreset", "leverage", "uniform"):
        d = agg.xs(meth, level="method")
        ax.plot(1000 * d[("total_seconds", "median")], 100 * d[("accuracy", "median")], color=STYLE[meth][0],
                marker=STYLE[meth][1], markersize=7, markeredgecolor="white", label=STYLE[meth][2])
    ax.set_xscale("log")
    _plain_log(ax, [10, 20, 50, 100, 200, 400], "x")
    ax.set_xlim(10, 450)
    ax.text(1000 * t_full * 0.97, ax.get_ylim()[0] + 0.3, "T_full", color=INK_2, fontsize=11, ha="right", va="bottom")
    ax.set_xlabel("End-to-end time T_build + T_train (ms, log scale)")
    ax.set_ylabel("Test accuracy (%)")
    ax.legend(loc="lower left", bbox_to_anchor=(0.2, 0.0))
    return _save(fig, out_dir, "check_time_vs_accuracy")
