"""Reproduce seven Stage 3A figures from the audited result CSVs."""

from __future__ import annotations

import argparse
from itertools import groupby
import json
from pathlib import Path
from statistics import geometric_mean, mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator, NullFormatter, PercentFormatter
import numpy as np
from PIL import Image, ImageChops

from stage3_evidence import Evidence
from stage3_evidence import (
    DISPLAY,
    HERE,
    METHODS,
    NAMES,
    STREAMS,
    TIMINGS,
    hash_file as digest,
    require,
    save_csv,
)

# Okabe-Ito colours with a dark neutral for text and reference marks.
BLUE, ORANGE, GREEN, VERMILION, PURPLE, SKY, BLACK = (
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#D55E00",
    "#CC79A7",
    "#56B4E9",
    "#25282D",
)
GRAY, LIGHT, PAPER = "#535D67", "#DFE5EA", "#FFFFFF"
TC = dict(zip(TIMINGS, (GRAY, BLUE, ORANGE, GREEN)))
SC = dict(zip(STREAMS, (BLUE, GREEN, VERMILION)))
MC = {"seq_ft": BLUE, "ewc": GREEN, "lwf": PURPLE, "paired": VERMILION, "shuffled": ORANGE, "grud": BLACK}
SHAPE = dict(zip(METHODS, ("o", "s", "^", "D", "P")))


def style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "text.color": BLACK,
            "axes.labelcolor": BLACK,
            "axes.titlecolor": BLACK,
            "xtick.color": GRAY,
            "ytick.color": GRAY,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#B9C3CB",
            "axes.linewidth": 0.75,
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.labelsize": 10.5,
            "axes.titlepad": 9,
            "xtick.labelsize": 10,
            "ytick.labelsize": 9.7,
            "legend.fontsize": 9.6,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": PAPER,
            "figure.facecolor": PAPER,
        }
    )


def base(size, title, subtitle, note="", left=0.06):
    fig = plt.figure(figsize=size)
    fig.text(left, 0.967, title, ha="left", va="top", fontsize=19, weight="bold", gid="heading")
    fig.text(left, 0.901, subtitle, ha="left", va="top", fontsize=10.6, color=GRAY, gid="subtitle")
    if note:
        fig.text(
            left,
            0.026,
            note,
            ha="left",
            va="bottom",
            fontsize=9,
            color=GRAY,
            linespacing=1.35,
            gid="footnote",
        )
    return fig


def panel(ax, title, code=None):
    label = f"{code}   {title}" if code else title
    ax.set_title(label, loc="left")


def clean(ax, x=True, y=True):
    ax.set_axisbelow(True)
    if x:
        ax.grid(axis="x", color=LIGHT, linewidth=0.65)
    if y:
        ax.grid(axis="y", color=LIGHT, linewidth=0.65)
    ax.tick_params(length=3, width=0.65)


def marker(color, name, shape="o", size=7, fill=True):
    return Line2D(
        [0],
        [0],
        color=color,
        marker=shape,
        markerfacecolor=color if fill else "white",
        markeredgecolor=color,
        linestyle="none",
        markersize=size,
        label=name,
    )


def linear_limits(values, pad=0.09, floor=0.014):
    low, high = min(values), max(values)
    margin = max((high - low) * pad, floor)
    return low - margin, high + margin


def forest(ax, rows, ys, colors, shapes=None, hollow=False, dot_size=5.7):
    if shapes is None:
        shapes = ["o"] * len(rows)
    for (est, lo, hi), y, color, shape in zip(rows, ys, colors, shapes, strict=True):
        require(lo <= hi, "Confidence limits are reversed")
        ax.hlines(y, lo, hi, color=color, linewidth=1.45)
        ax.vlines([lo, hi], y - 0.063, y + 0.063, color=color, linewidth=0.9)
        ax.plot(
            est,
            y,
            marker=shape,
            markersize=dot_size,
            linestyle="none",
            markeredgecolor=color,
            markerfacecolor="white" if hollow else color,
            zorder=4,
        )
    ax.axvline(0, color="#75838D", linewidth=0.9, linestyle=(0, (3, 3)), zorder=1)
    clean(ax, y=False)
    ax.tick_params(axis="y", length=0, pad=6)


def fig1(d):
    phase1 = d.rows("p1", "metrics_summary.csv", stream="p12", scope="post_update", stage=d.final["p12"])
    fact = [r for r in phase1 if r["timing"] in TIMINGS]
    nt = d.use(
        "Phase 1 timing count",
        d.calc(
            "count distinct timing", len({r["timing"] for r in fact}), *(d.number(r, "stage") for r in fact)
        ),
    )
    nm = d.use(
        "Phase 1 update-rule count",
        d.calc(
            "count distinct method", len({r["method"] for r in fact}), *(d.number(r, "stage") for r in fact)
        ),
    )
    contrast = d.row("p1", "bootstrap_contrasts.csv", stream="p12", contrast="sgfc_minus_ewc")
    nb = d.v(contrast, "replicates")
    cells = d.rows("val", "cell_ap.csv", stream="p12", scope="prior_macro")
    ncell = len([row for row in cells if len(row["configuration"]) == 3])
    factors = int(np.log2(ncell))
    d.use(
        "Transplant factorial factors",
        d.calc("log2(count of factorial configurations)", factors, *(d.number(r, "estimate") for r in cells)),
    )
    fig = base(
        (12.2, 5.65),
        "Study design and sealed test workflow",
        "Continual ICU prediction with frozen estimates and separate diagnostic stages",
        "The offline scorer joins labels to committed predictions. Later analyses reuse the holdout and remain descriptive.",
        left=0.046,
    )
    ax = fig.add_axes([0.045, 0.10, 0.91, 0.745])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    def card(x, y, w, h, color, title, body):
        p = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=.009,rounding_size=.017", facecolor=color, edgecolor="none"
        )
        ax.add_patch(p)
        ax.text(x + 0.020, y + h - 0.070, title, va="top", weight="bold", fontsize=13, gid=title)
        ax.text(x + 0.020, y + h - 0.174, body, va="top", fontsize=10.7, linespacing=1.48)

    x = (0.014, 0.353, 0.692)
    w, y, h = 0.288, 0.382, 0.519
    card(
        x[0],
        y,
        w,
        h,
        "#EAF3FB",
        "Phase 1  |  Confirmatory",
        f"{int(nt)} timing variants × {int(nm)} update rules\nTRAIN and VAL for model selection\nReciprocal source-domain rate swap",
    )
    card(
        x[1],
        y,
        w,
        h,
        "#FDF4DD",
        "Phase 2  |  Exploratory",
        "Part A  Realized SGFC penalty scale\nPart B  Value-contrast distillation\nOwn vs shuffled reference schedules",
    )
    card(
        x[2],
        y,
        w,
        h,
        "#E8F5EF",
        "Stage 2  |  Inference only",
        f"{2}³ factorial over head, non-rate SSM,\nand decay rates\nReciprocal $w_o$ controls",
    )
    require(factors == 3, "Unexpected transplant design")
    for i in (0, 1):
        ax.add_patch(
            FancyArrowPatch(
                (x[i] + w + 0.011, 0.642),
                (x[i + 1] - 0.012, 0.642),
                arrowstyle="-|>",
                mutation_scale=13,
                color=GRAY,
                linewidth=1.1,
            )
        )
    ax.text(0.014, 0.292, "Sealed test architecture", fontsize=12.5, weight="bold", va="center")
    lower = (
        (0.015, 0.271, "GPU export", "Scores and artifact receipts", "#EAF3FB"),
        (0.354, 0.271, "Paired CPU scoring", f"{int(nb):,} shared patient draws", "#E8F5EF"),
        (0.693, 0.271, "Local label vault", "Test outcomes kept offline", "#F5EBF2"),
    )
    for left, width, label, detail, color in lower:
        p = FancyBboxPatch(
            (left, 0.03),
            width,
            0.202,
            boxstyle="round,pad=.010,rounding_size=.018",
            facecolor=color,
            edgecolor="none",
        )
        ax.add_patch(p)
        ax.text(left + 0.016, 0.173, label, va="center", weight="bold", fontsize=11.8)
        ax.text(left + 0.016, 0.091, detail, va="center", fontsize=10)
    for left in (0.294, 0.632):
        start, end = (left, left + 0.047) if left < 0.5 else (left + 0.047, left)
        ax.add_patch(
            FancyArrowPatch(
                (start, 0.130), (end, 0.130), arrowstyle="-|>", mutation_scale=13, linewidth=1, color=GRAY
            )
        )
    return fig


def fig2(d):
    fig = base(
        (12.6, 8.15),
        "Benchmark performance and update cost",
        "Final-stage means across seeds. Each colored point represents a timing and update method.",
        "GRU-D uses a custom sequential Python loop. Update time includes early stopping and method overhead.\n"
        "The pooled reference uses joint training. Its AP is shown as a horizontal reference for compute.",
    )
    gs = fig.add_gridspec(2, 3, left=0.080, right=0.973, top=0.795, bottom=0.232, wspace=0.38, hspace=0.70)
    for i, stream in enumerate(STREAMS):
        ax, bottom = fig.add_subplot(gs[0, i]), fig.add_subplot(gs[1, i])
        ax.set_title(DISPLAY[stream], loc="center", weight="bold")
        xs, ys, times, macro = [], [], [], []
        pool_stream = ("p12" if stream == "p12" else "p19") + "_pooled"
        pooled = d.rows("p1", "metrics_summary.csv", stream=pool_stream, scope="pooled_domain")
        arrival = d.metrics(stream, "decoupled", "seq_ft", "post_update")["domain_id"]
        pool_new = next(d.number(r, "auprc_mean") for r in pooled if r["domain_id"] == arrival)
        pool_old = [d.number(r, "auprc_mean") for r in pooled if r["domain_id"] != arrival]
        pool_ret = d.calc("equal-domain mean of prior pooled AP", mean(v.value for v in pool_old), *pool_old)
        pooled_macro = d.v(
            d.metrics(pool_stream, "decoupled", "pooled", "pooled_macro"),
            "auprc_mean",
            f"{stream}.pooled macro AP",
        )
        ax.scatter(
            d.use(f"{stream}.pooled post AP", pool_new),
            d.use(f"{stream}.pooled retained AP", pool_ret),
            marker="*",
            color=BLACK,
            s=98,
            zorder=6,
        )
        for timing, method in [*((t, m) for t in TIMINGS for m in METHODS), ("grud", "grud")]:
            mark = "X" if method == "grud" else SHAPE[method]
            color = BLACK if method == "grud" else TC[timing]
            incoming = d.metrics(stream, timing, method, "post_update")
            retained = d.metrics(stream, timing, method, "retained_macro")
            label = f"{stream}.{timing}.{method}"
            a, b, k = (
                d.number(incoming, "auprc_mean"),
                d.number(retained, "auprc_mean"),
                d.number(retained, "n_domains"),
            )
            xf, yf = d.use(f"{label}.post AP", a), d.use(f"{label}.retained AP", b)
            m = d.use(
                f"{label}.all-domain AP",
                d.calc(
                    "(post AP + n_prior * retained AP) / (n_prior + 1)",
                    (a.value + k.value * b.value) / (k.value + 1),
                    a,
                    b,
                    k,
                ),
            )
            t = d.v(
                d.row("p1", "compute_summary.csv", stream=stream, timing=timing, method=method),
                "update_seconds_mean",
                f"{label}.update seconds",
            )
            xs.append(xf)
            ys.append(yf)
            times.append(t)
            macro.append(m)
            for axis, xx, yy in ((ax, xf, yf), (bottom, t, m)):
                axis.scatter(
                    xx,
                    yy,
                    marker=mark,
                    color=color,
                    edgecolor=PAPER,
                    linewidth=0.60,
                    s=53 if method == "grud" else 43,
                    alpha=0.95,
                    zorder=4,
                )
        ax.set_xlim(*linear_limits([*xs, pool_new.value], floor=0.007))
        ax.set_ylim(*linear_limits([*ys, pool_ret.value], floor=0.006))
        ax.set_xlabel("Post-update AP")
        if i == 0:
            ax.set_ylabel("Retained AP")
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        clean(ax)
        bottom.set_xscale("log")
        bottom.xaxis.set_minor_formatter(NullFormatter())
        bottom.set_xlim(min(times) * 0.77, max(times) * 1.35)
        bottom.axhline(pooled_macro, color=BLACK, linestyle=(0, (4, 3)), linewidth=1)
        bottom.set_ylim(*linear_limits([*macro, pooled_macro], floor=0.005))
        bottom.yaxis.set_major_locator(MaxNLocator(4))
        tick_vals = [v for v in (10, 20, 40, 80, 150, 300) if bottom.get_xlim()[0] < v < bottom.get_xlim()[1]]
        bottom.set_xticks(tick_vals, [str(v) for v in tick_vals])
        bottom.set_xlabel("Total update time (s, log scale)")
        if i == 0:
            bottom.set_ylabel("All-domain macro AP")
        clean(bottom)
    fig.text(0.060, 0.854, "a   Adaptation and retention", fontsize=12.4, weight="bold")
    fig.text(0.060, 0.466, "b   Compute comparison", fontsize=12.4, weight="bold")
    fig.legend(
        [marker(TC[t], NAMES[t]) for t in TIMINGS],
        [NAMES[t] for t in TIMINGS],
        loc="lower center",
        bbox_to_anchor=(0.52, 0.111),
        ncol=4,
        columnspacing=1.8,
    )
    rest = [marker(BLACK, NAMES[m], SHAPE[m]) for m in METHODS] + [
        marker(BLACK, "GRU-D", "X"),
        marker(BLACK, "Pooled", "*"),
    ]
    fig.legend(
        handles=rest, loc="lower center", bbox_to_anchor=(0.52, 0.069), ncol=len(rest), columnspacing=1.8
    )
    return fig


def fig3(d):
    p_holm = d.rows("add", "holm_phase1_bwt.csv")
    threshold = d.setting("primary_alpha")
    n_pass = sum(float(r["p_holm"]) < threshold.value for r in p_holm)
    count = d.use(
        "Holm rejections",
        d.calc("count p_Holm below alpha", n_pass, threshold, *(d.number(r, "p_holm") for r in p_holm)),
    )
    family = d.use(
        "Holm family size",
        d.calc("count paired BWT tests", len(p_holm), *(d.number(r, "p_holm") for r in p_holm)),
    )
    p1 = d.rows("p1", "rate_swap_summary.csv")
    swap_max = max((d.number(r, "delta_auprc_mean") for r in p1), key=lambda v: abs(v.value))
    max_text = d.fmt(
        "Maximum absolute mean theta-swap delta AP",
        d.calc(
            "maximum absolute mean over reciprocal swaps",
            abs(swap_max.value),
            *(d.number(r, "delta_auprc_mean") for r in p1),
        ),
        ".8f",
    )
    lr = d.fmt("Seq-FT learning-rate divisor", d.setting("seq_ft_lr_divisor"), ".0f")
    fig = base(
        (12.7, 6.15),
        "Confirmatory contrasts and decay-rate interventions",
        f"{int(count)}/{int(family)} SGFC − EWC BWT contrasts met the Holm threshold. Maximum absolute mean swap change was {max_text} AP.",
        f"Intervals at left are original paired 95% CIs. Holm p-values apply to the BWT family. "
        f"Seq-FT used a {lr}× lower learning rate and had no rate-swap arm.",
    )
    gs = fig.add_gridspec(
        1, 3, left=0.147, right=0.973, top=0.805, bottom=0.213, width_ratios=[4.45, 1.22, 4.02], wspace=0.30
    )
    ax, pax = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    panel(ax, "Final backward transfer", "a")
    panel(pax, "Bootstrap $p$")
    ys = [8.5, 7.5, 6.5, 5.5, 3.55, 2.55, 1.55, 0.55]
    y_names = [DISPLAY[s] for s in (*STREAMS, "reverse_p12")] * 2
    vals = []
    for contrast in ("sgfc_minus_ewc", "timing_by_update"):
        for stream in (*STREAMS, "reverse_p12"):
            r = d.row("p1", "bootstrap_contrasts.csv", stream=stream, contrast=contrast)
            vals.append(d.triple(r, f"{stream}.{contrast}"))
    forest(ax, vals, ys, [BLUE] * 4 + [VERMILION] * 4, ["o"] * 4 + ["s"] * 4)
    ax.set_ylim(-0.16, 9.7)
    ax.set_xlim(*linear_limits([0, *[x for row in vals for x in row]], pad=0.05, floor=0.003))
    ax.set_yticks(ys, y_names)
    ax.set_xlabel("BWT difference")
    ax.text(0.03, 9.24, "SGFC − EWC", transform=ax.get_yaxis_transform(), color=BLUE, weight="bold")
    ax.text(0.03, 4.46, "Timing × update", transform=ax.get_yaxis_transform(), color=VERMILION, weight="bold")
    pax.set_ylim(ax.get_ylim())
    pax.set_xlim(0, 1)
    pax.axis("off")
    for x, s in ((0.20, "Raw"), (0.77, "Holm")):
        pax.text(x, 9.22, s, color=GRAY, ha="center", fontsize=9.5)
    for stream, y in zip((*STREAMS, "reverse_p12"), ys[:4], strict=True):
        r = d.row("add", "holm_phase1_bwt.csv", stream=stream)
        for x, key in ((0.2, "p_two_sided_centered_bootstrap"), (0.77, "p_holm")):
            p = d.fmt(f"{stream}.{key}", d.number(r, key), ".3f")
            pax.text(x, y, p, ha="center", va="center", fontsize=9.7)
    pax.text(0.49, 2.53, "Original\nintervals only", ha="center", va="center", color=GRAY, fontsize=9)
    inner = gs[0, 2].subgridspec(2, 1, height_ratios=[6, 1], hspace=0.17)
    right = fig.add_subplot(inner[0, 0])
    rug = fig.add_subplot(inner[1, 0], sharex=right)
    panel(right, "Reciprocal rate swaps", "b")
    rms = []
    for r in p1:
        stream, method = r["stream"], r["receiver"]
        dr = d.row(
            "p1",
            "decay_drift_summary.csv",
            stream=stream,
            timing="decoupled",
            method=method,
            stage=d.final[stream],
            reference="source",
        )
        key = f"{stream}.{method}"
        x = d.v(dr, "rms_drift_mean", f"{key}.decay RMS")
        y = d.v(r, "delta_auprc_mean", f"{key}.rate swap mean AP") * 10000
        rms.append(x)
        right.scatter(
            x,
            y,
            marker="o" if method == "sgfc" else "s",
            color=SC[stream],
            facecolors=SC[stream] if method == "sgfc" else "white",
            linewidth=1.5,
            s=66,
            zorder=5,
        )
    right.set_xscale("log")
    right.axhline(0, color="#75838D", linestyle=(0, (3, 3)), linewidth=0.85)
    right.set_ylabel(r"Mean swap $\Delta$AP ($\times10^{-4}$)")
    right.tick_params(labelbottom=False)
    clean(right)
    for stream in STREAMS:
        dr = d.row(
            "p1",
            "decay_drift_summary.csv",
            stream=stream,
            timing="decoupled",
            method="seq_ft",
            stage=d.final[stream],
            reference="source",
        )
        x = d.v(dr, "rms_drift_mean", f"{stream}.Seq-FT decay RMS")
        rms.append(x)
        rug.plot(x, 0, "|", color=SC[stream], markersize=13, mew=2.3)
    rug.set_xlim(min(rms) * 0.74, max(rms) * 1.4)
    rug.set_ylim(-1, 1)
    rug.set_yticks([])
    ticks = [0.001, 0.003, 0.01, 0.03]
    rug.set_xticks(ticks, [f"{x:g}" for x in ticks])
    rug.spines["left"].set_visible(False)
    rug.set_xlabel("Decay-curve RMS drift (log scale)")
    right.legend(
        handles=[marker(SC[s], DISPLAY[s], size=5.5) for s in STREAMS],
        loc="upper left",
        ncol=1,
        fontsize=8.4,
        labelspacing=0.35,
        handletextpad=0.37,
    )
    rug.text(
        0.98, 0.78, "Seq-FT RMS", transform=rug.transAxes, ha="right", va="center", fontsize=9, color=GRAY
    )
    fig.legend(
        handles=[marker(BLACK, "SGFC receiver", "o"), marker(BLACK, "EWC receiver", "s", fill=False)],
        loc="lower right",
        bbox_to_anchor=(0.979, 0.072),
        ncol=2,
        fontsize=8.8,
    )
    return fig


def fig4(d):
    head_share = []
    for s in ("p12", "p19"):
        r = d.row("add", "parameter_counts.csv", dataset=s, timing="decoupled")
        share = d.ratio(
            d.number(r, "readout_parameters"),
            d.number(r, "adapter_update_trainable"),
            "head / adapter trainable",
        )
        head_share.append(d.use(f"{s}.head parameter share", share) * 100)
    theta_share = []
    for spl in ("val", "test"):
        theta = d.number(d.effect(spl, "p19_ba", "shapley", "T"), "estimate")
        gap = d.number(d.effect(spl, "p19_ba", "endpoint", "sgfc_minus_ewc"), "estimate")
        theta_share.append(
            abs(d.use(f"{spl}.B to A decay share", d.ratio(theta, gap, "decay Shapley / endpoint gap"))) * 100
        )
    fig = base(
        (14.2, 6.9),
        "Which components account for the retained AP gap?",
        f"The unpenalized head contains {max(head_share):.1f}% of adapter-update parameters. "
        f"Decay rates account for at most {max(theta_share):.1f}% of the B→A gap.",
        "Positive effects favor SGFC. Shapley values sum to the endpoint gap. "
        "The two $w_o$ controls are context-specific estimates.\n"
        "In panel b the lines are paired 95% intervals conditional on the fitted seeds. Open marks show individual seeds.",
    )
    gs = fig.add_gridspec(
        1, 2, left=0.135, right=0.970, top=0.805, bottom=0.268, width_ratios=(0.95, 1.10), wspace=0.51
    )
    ax, bx = (fig.add_subplot(gs[0, i]) for i in (0, 1))
    panel(ax, "Shapley attribution", "a")
    groups = [(spl, s) for spl in ("val", "test") for s in STREAMS]
    y = [6.15, 5.15, 4.15, 2.38, 1.38, 0.38]
    colors = (BLUE, ORANGE, GREEN)
    all_x = [0]
    for (split, stream), yy in zip(groups, y, strict=True):
        values = [
            d.v(d.effect(split, stream, "shapley", f), "estimate", f"{split}.{stream}.Shapley {f}")
            for f in "HPT"
        ]
        gap = d.v(
            d.effect(split, stream, "endpoint", "sgfc_minus_ewc"),
            "estimate",
            f"{split}.{stream}.retained gap",
        )
        require(abs(gap - sum(values)) < 1e-12, "Shapley values fail the sum identity")
        pos, neg = 0.0, 0.0
        for i, v in enumerate(values):
            base_value = pos if v >= 0 else neg
            ax.barh(yy, v, left=base_value, color=colors[i], height=0.54, linewidth=0, zorder=3)
            if v >= 0:
                pos += v
            else:
                neg += v
        ax.plot(
            gap, yy, "D", color=BLACK, markersize=5.2, markeredgecolor="white", markeredgewidth=0.55, zorder=5
        )
        all_x.extend((pos, neg, gap))
    ax.set_ylim(-0.17, 7.15)
    ax.set_xlim(*linear_limits(all_x, floor=0.003))
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.set_yticks(y, [DISPLAY[s] for _, s in groups])
    ax.tick_params(axis="y", length=0)
    ax.axvline(0, color=GRAY, linewidth=0.85, zorder=2)
    ax.text(0.02, 6.82, "VAL", transform=ax.get_yaxis_transform(), weight="bold", fontsize=10)
    ax.text(0.02, 3.08, "Descriptive test", transform=ax.get_yaxis_transform(), weight="bold", fontsize=10)
    ax.set_xlabel("Contribution to SGFC − EWC retained AP")
    clean(ax, y=False)
    panel(bx, "P19 B→A component effects", "b")
    terms = [("shapley", "H"), *(("main_effect", f) for f in "HPT"),
        ("w_o_control", "w_o_sgfc_in_ewc_context"),
        ("w_o_control", "w_o_sgfc_in_sgfc_context"),
    ]
    seeds = (11, 23, 47)
    seed_marks = ("o", "^", "D")
    row_y = np.arange(len(terms), 0, -1)
    pairs = []
    points = []
    for sp, color, mark, direction in (("val", BLUE, "o", 1), ("test", VERMILION, "s", -1)):
        rows = [d.effect(sp, "p19_ba", k, f) for k, f in terms]
        labels = [f"{sp}.B to A.{kind}.{term}" for kind, term in terms]
        values = [d.triple(r, label) for r, label in zip(rows, labels, strict=True)]
        pairs.extend(values)
        forest(
            bx,
            values,
            row_y + direction * 0.12,
            [color] * len(terms),
            [mark] * len(terms),
        )
        for j, seed in enumerate(seeds):
            seed_x = [d.v(r, f"seed_{seed}", f"{label}.seed {seed}") for r, label in zip(rows, labels, strict=True)]
            points.extend(seed_x)
            bx.plot(seed_x, row_y + direction * (0.23 + j * 0.067), linestyle="none", marker=seed_marks[j],
                    markersize=4.2, markerfacecolor="white", markeredgecolor=color, markeredgewidth=1.0, zorder=6)
    bx.set_yticks(
        row_y, ["Head (Shapley)", "Head (factorial)", "Non-rate SSM", "Decay rates", "$w_o$ in EWC", "$w_o$ in SGFC"]
    )
    bx.set_ylim(0.52, len(terms) + 0.54)
    bx.set_xlim(*linear_limits([0, *[x for row in pairs for x in row], *points], floor=0.0025))
    bx.set_xlabel("AP change with SGFC component")
    bx.xaxis.set_major_locator(MaxNLocator(5))
    fig.legend(
        handles=[Patch(color=c, label=n) for c, n in zip(colors, ("Head", "Non-rate SSM", "Decay rates"))]
        + [marker(BLACK, "Endpoint gap", "D", size=5)],
        loc="lower left",
        bbox_to_anchor=(0.113, 0.110),
        ncol=2,
        fontsize=9.4,
        columnspacing=1.3,
    )
    fig.legend(
        handles=[marker(BLUE, "VAL"), marker(VERMILION, "Descriptive test", "s")]
        + [marker(BLACK, f"Seed {seed}", shape, size=4.2, fill=False)
           for seed, shape in zip(seeds, seed_marks, strict=True)],
        loc="lower right",
        bbox_to_anchor=(0.976, 0.110),
        ncol=3,
        fontsize=9.4,
        columnspacing=1.3,
    )
    return fig


def get_scale(d):
    tab = d.rows("p2", "scale_matching.csv")
    arrivals = {}
    for (stream, stage), rr in groupby(tab, key=lambda r: (r["stream"], r["stage"])):
        rows = list(rr)
        series = {}
        for lam in sorted({float(r["lambda_cl"]) for r in rows}):
            subset = [r for r in rows if float(r["lambda_cl"]) == lam]
            require(
                len(subset) == 3
                and all(r["seed_finite"] == "True" and r["candidate_valid"] == "True" for r in subset),
                f"Unexpected lambda grid coverage: {stream}/{stage}/{lam}",
            )
            data = {}
            for field in ("early_relative", "best_relative", "sgfc_train_gradient_ratio"):
                points = [d.number(r, field) for r in subset]
                data[field] = d.calc(
                    "geometric mean over seeds", geometric_mean(p.value for p in points), *points
                )
            data["lambda"] = d.number(subset[0], "lambda_cl")
            data["matched"] = subset[0]["stage_matched"]
            data["selected"] = subset[0]["selected"]
            require(
                all(
                    r["stage_matched"] == data["matched"] and r["selected"] == data["selected"]
                    for r in subset
                ),
                "Ambiguous stage-level match",
            )
            series[lam] = data
        arrivals[stream, int(stage)] = series
    require(len(arrivals) == d.audits["p2"]["scale_total_stages"], "Unverified phase-2 arrival count")
    return arrivals


def fig5(d):
    arrivals = get_scale(d)
    factor_changes = []
    for (stream, stage), data in arrivals.items():
        lo, hi = next(iter(data.values())), next(reversed(data.values()))
        p, q = hi["sgfc_train_gradient_ratio"], lo["sgfc_train_gradient_ratio"]
        factor_changes.append(
            d.use(
                f"{stream}.stage {stage}.gradient fold change", d.ratio(p, q, "last / first probe magnitude")
            )
        )
    told = f"{min(factor_changes):.1f}–{max(factor_changes):.1f}"
    matches = sum(next(iter(s.values()))["matched"] == "True" for s in arrivals.values())
    nchecked = d.use(
        "arrivals searched",
        d.calc(
            "number of distinct stream stages in search",
            len(arrivals),
            *(next(iter(s.values()))["lambda"] for s in arrivals.values()),
        ),
    )
    nmatch = d.use(
        "arrivals meeting locked criterion",
        d.calc(
            "count stage_matched=True over distinct stream stages",
            matches,
            *(next(iter(s.values()))["lambda"] for s in arrivals.values()),
        ),
    )
    fig = base(
        (12.05, 6.2),
        "Penalty scale and gradient magnitude across λ",
        f"{int(nmatch)}/{int(nchecked)} arrivals matched EWC. The end-to-end increase in the gradient ratio ranged from {told}×.",
        "Solid and dashed traces at left use epochs 1–5 and the selected epoch, respectively. "
        "Right uses the selected-epoch TRAIN probe.\n"
        "The $O(1/\\lambda)$ penalty bound is conditional on stationarity and regularity. "
        "The observed grid is nonmonotone and gives no empirical rate estimate.",
    )
    ax, bx = fig.subplots(
        1, 2, gridspec_kw=dict(left=0.087, right=0.974, top=0.812, bottom=0.232, wspace=0.27)
    )
    panel(ax, "Realized penalty/BCE relative to EWC", "a")
    panel(bx, "Regularizer and BCE gradients", "b")
    colors = (BLUE, SKY, GREEN, VERMILION, PURPLE)
    marks = ("o", "s", "^", "D", "P")
    handles = []
    lows, highs = d.use("group match limits", (d.setting("match_low"), d.setting("match_high")))
    ax.axhspan(lows, highs, color="#E8F5EF", zorder=0)
    ax.axhline(1, color=GRAY, linewidth=0.82, linestyle=(0, (3, 3)))
    bx.axhline(1, color=GRAY, linewidth=0.82, linestyle=(0, (3, 3)))
    last_x = []
    for ((stream, stage), seq), col, mark in zip(arrivals.items(), colors, marks, strict=True):
        k = f"{stream}.stage {stage}"
        x = [d.use(f"{k}.lambda", r["lambda"]) for r in seq.values()]
        for axis, field, ls in (
            (ax, "early_relative", "-"),
            (ax, "best_relative", "--"),
            (bx, "sgfc_train_gradient_ratio", "-"),
        ):
            y = [d.use(f"{k}.{field}", r[field]) for r in seq.values()]
            axis.plot(
                x,
                y,
                linestyle=ls,
                color=col,
                marker=mark,
                markersize=4.6,
                linewidth=1.28,
                markerfacecolor=("white" if ls == "--" else col),
            )
        label = f"{DISPLAY[stream]} stage {stage}" if stream == "p12" else DISPLAY[stream]
        handles.append(marker(col, label, mark, size=5.9))
        last_x = x
    for axis in (ax, bx):
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xlim(min(last_x) * 0.72, max(last_x) * 1.40)
        axis.set_xticks(last_x, [f"$10^{{{int(round(np.log10(x)))}}}$" for x in last_x])
        axis.set_xlabel("SGFC penalty multiplier λ")
        clean(axis)
    ax.set_ylabel("Relative VAL penalty/BCE")
    bx.set_ylabel(r"$\|\nabla R_{\rm weighted}\|\,/\,\|\nabla \mathrm{BCE}\|$")
    ax.set_ylim(0.00096, 1.53)
    bx.set_ylim(0.003, 1.32)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.53, 0.114), ncol=5, columnspacing=1.28)
    return fig


def fig6(d):
    f2pre = d.phase2_contrast("p19_both", "four_component_final_ap", "lwf")
    f2sh = d.phase2_contrast("p19_both", "four_component_final_ap", "shuffled")
    gain = d.phase2_contrast("p19_ba", "post_update_ap", "lwf")
    g = d.fmt("Hospital A Paired versus LwF", d.number(gain, "estimate"), "+.5f")
    fig = base(
        (13.0, 7.0),
        "Exploratory distillation under hospital shift",
        "The P19 composite benefit versus LwF is inconclusive. Pairing improved the composite versus shuffled schedules.",
        f"Paired − LwF on incoming Hospital A was {g} AP. Cell intervals are descriptive. "
        "P12 is the secondary four-domain macro AP endpoint.",
    )
    gs = fig.add_gridspec(
        1, 2, left=0.207, right=0.973, top=0.809, bottom=0.175, wspace=0.54, width_ratios=(1.3, 1)
    )
    ax = fig.add_subplot(gs[0, 0])
    panel(ax, "Paired contrasts", "a")
    rows = [f2pre, f2sh]
    labs = ["Composite · LwF", "Composite · Shuffled"]
    for s, name in (("p19_ab", "A→B"), ("p19_ba", "B→A")):
        for metric, short in (("retained_ap", "retained"), ("post_update_ap", "incoming")):
            for arm in ("lwf", "shuffled"):
                rows.append(d.phase2_contrast(s, metric, arm))
                labs.append(f"{name} {short} · {NAMES[arm]}")
    for arm in ("lwf", "shuffled"):
        rows.append(d.phase2_contrast("p12", "final_all_domain_ap", arm))
        labs.append(f"P12 secondary · {NAMES[arm]}")
    ci = [d.triple(r, f"{r['stream']}.{r['metric']}.paired minus {r['reference']}") for r in rows]
    ypos = [12.85, 11.89, 10.35, 9.43, 8.51, 7.59, 6.43, 5.51, 4.59, 3.67, 2.16, 1.24]
    colors = [BLUE if r["reference"] == "lwf" else VERMILION for r in rows]
    forest(ax, ci, ypos, colors, ["o" if r["reference"] == "lwf" else "s" for r in rows])
    ax.set_ylim(0.62, 13.52)
    ax.set_yticks(ypos, labs, fontsize=9.55)
    ax.set_xlim(*linear_limits([0, *[v for row in ci for v in row]], floor=0.005))
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.set_xlabel("Difference in average precision")
    for ysep in (11.10, 6.99, 2.92):
        ax.axhline(ysep, color=LIGHT, linewidth=0.68)
    sub = gs[0, 1].subgridspec(2, 1, hspace=0.52)
    for i, s in enumerate(("p19_ab", "p19_ba")):
        p = fig.add_subplot(sub[i, 0])
        label = "retained A, incoming B" if i == 0 else "retained B, incoming A"
        panel(p, f"{DISPLAY[s]}  |  {label}", "b" if i == 0 else None)
        for j, method in enumerate(("paired", "shuffled", "lwf", "ewc", "seq_ft")):
            retained = d.metrics(s, "decoupled", method, "retained_macro", group="p2")
            post = d.metrics(s, "decoupled", method, "post_update", group="p2")
            a = d.v(retained, "auprc_mean", f"{s}.{method}.retained AP")
            b = d.v(post, "auprc_mean", f"{s}.{method}.incoming AP")
            yy = 4 - j
            p.plot([a, b], [yy, yy], color="#CFD8DE", linewidth=1.1, zorder=2)
            p.scatter(a, yy, color=GREEN, s=38, marker="s", zorder=5)
            p.scatter(b, yy, color=BLUE, s=43, marker="o", linewidth=0.55, edgecolors=PAPER, zorder=4)
        p.set_xlim(0.082, 0.217)
        p.set_ylim(-0.52, 4.52)
        p.set_yticks(range(4, -1, -1), [NAMES[m] for m in ("paired", "shuffled", "lwf", "ewc", "seq_ft")])
        p.set_xlabel("Average precision")
        p.xaxis.set_major_locator(MaxNLocator(4))
        clean(p, y=False)
        p.tick_params(axis="y", length=0, pad=5)
    fig.legend(
        handles=[marker(GREEN, "Retained AP", "s"), marker(BLUE, "Post-update AP")],
        loc="lower right",
        bbox_to_anchor=(0.977, 0.078),
        ncol=2,
        columnspacing=1.3,
    )
    return fig


def fig7(d):
    targets = [d.use("retrospective recall targets", d.setting(k)) for k in ("recall_low", "recall_high")]
    target_labels = [f"{x:.0%} recall" for x in targets]
    fig = base(
        (12.55, 7.95),
        "Prior-domain drift and retrospective alert workload",
        "Drift on prior-domain VAL is reported in logit units. Workload uses separately set test thresholds within each domain.",
        "Connected points follow each arm from the lower to the higher recall target. PPV is positive predictive value.\n"
        "Alerts and PPV summarize retrospective operating points. Clinical decision thresholds require prospective validation.",
    )
    outer = fig.add_gridspec(
        2, 1, left=0.083, right=0.976, top=0.816, bottom=0.22, height_ratios=(0.91, 1.12), hspace=0.85
    )
    ax = fig.add_subplot(outer[0, 0])
    panel(ax, "Prior-domain drift", "a")
    values = []
    for s in STREAMS:
        xy = []
        for method in ("paired", "shuffled"):
            row = d.row("add", "schedule_value_summary.csv", stream=s, method=method, is_final="True")
            original = d.rows("p2", "val_drift_summary.csv", stream=s, method=method, stage=d.final[s])
            for a, b in (
                ("prior_val_baseline_rms_mean", "b_rms_mean"),
                ("prior_val_value_rms_mean", "v_rms_mean"),
            ):
                require(
                    abs(float(row[a]) - mean(float(r[b]) for r in original)) < 1e-12,
                    f"Inconsistent VAL drift {s}/{method}",
                )
            x = d.v(row, "prior_val_baseline_rms_mean", f"{s}.{method}.schedule drift")
            y = d.v(row, "prior_val_value_rms_mean", f"{s}.{method}.value drift")
            xy.append((x, y))
        values.extend(xy)
        (x1, y1), (x2, y2) = xy
        ax.annotate(
            "",
            (x1, y1),
            (x2, y2),
            arrowprops=dict(arrowstyle="->", color=SC[s], lw=1.5, shrinkA=5, shrinkB=6),
        )
        ax.plot(x1, y1, marker="o", color=SC[s], linestyle="none", ms=8)
        ax.plot(
            x2,
            y2,
            marker="s",
            color=SC[s],
            markerfacecolor=PAPER,
            markeredgewidth=1.5,
            linestyle="none",
            ms=7,
        )
        anchor = (max(x1, x2), max(y1, y2))
        ax.annotate(
            DISPLAY[s],
            anchor,
            xytext=(10, 4),
            textcoords="offset points",
            color=SC[s],
            weight="bold",
            fontsize=9.6,
        )
    ax.set_xlim(min(v[0] for v in values) * 0.83, max(v[0] for v in values) * 1.19)
    ax.set_ylim(0, max(v[1] for v in values) * 1.20)
    ax.set_xlabel(r"Schedule baseline $b_f$ RMS drift")
    ax.set_ylabel(r"Value contrast $v_f$ RMS drift")
    clean(ax)
    ax.legend(
        handles=[marker(BLACK, "Paired"), marker(BLACK, "Shuffled", "s", fill=False)],
        loc="upper left",
        ncol=2,
    )
    fig.text(0.062, 0.504, "b   Alerts and precision at fixed recall", fontsize=12.4, weight="bold")
    gs = outer[1, 0].subgridspec(1, 3, wspace=0.31)
    arms = ("seq_ft", "ewc", "lwf", "paired", "shuffled", "grud")
    for i, s in enumerate(STREAMS):
        p = fig.add_subplot(gs[0, i])
        panel(p, DISPLAY[s])
        points = []
        for m in arms:
            xy = []
            timing = "grud" if m == "grud" else "decoupled"
            for recall in targets:
                row = d.row(
                    "add",
                    "clinical_workload_stream_macro.csv",
                    stream=s,
                    timing=timing,
                    method=m,
                    target_recall=recall,
                )
                prefix = f"{s}.{m}.recall {recall}"
                x = d.v(row, "alerts_per_100_mean", prefix + ".alerts per 100")
                y = d.v(row, "ppv_mean", prefix + ".PPV")
                xy.append((x, y))
                points.append((x, y))
            (x1, y1), (x2, y2) = xy
            p.plot([x1, x2], [y1, y2], color=MC[m], lw=1.15, alpha=0.85)
            p.scatter([x1], [y1], facecolors=PAPER, edgecolors=MC[m], s=45, zorder=5, linewidth=1.42)
            p.scatter([x2], [y2], color=MC[m], s=39, zorder=5, marker="s", edgecolors=PAPER, linewidth=0.4)
        p.set_xlim(*linear_limits([v[0] for v in points], floor=2.6))
        p.set_ylim((0.243, 0.590) if i == 0 else (0.075, 0.158))
        p.yaxis.set_major_formatter(PercentFormatter(1))
        p.xaxis.set_major_locator(MaxNLocator(4))
        p.yaxis.set_major_locator(MaxNLocator(5))
        p.set_xlabel("Alerts per 100 patients")
        if i == 0:
            p.set_ylabel("PPV")
        clean(p)
    fig.legend(
        handles=[marker(MC[m], NAMES[m], size=6) for m in arms],
        loc="lower center",
        bbox_to_anchor=(0.53, 0.125),
        ncol=len(arms),
        columnspacing=1.35,
    )
    fig.legend(
        handles=[marker(BLACK, target_labels[0], fill=False), marker(BLACK, target_labels[1], "s")],
        loc="lower center",
        bbox_to_anchor=(0.53, 0.090),
        ncol=2,
        columnspacing=1.5,
    )
    return fig


FIGURES = (
    ("fig01_governance", fig1),
    ("fig02_benchmark_compute", fig2),
    ("fig03_bwt_rate_swaps", fig3),
    ("fig04_transplant", fig4),
    ("fig05_kkt_penalty_scale", fig5),
    ("fig06_exploratory_distillation", fig6),
    ("fig07_drift_workload", fig7),
)


def verify_render(fig, path, name):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    tight = fig.get_tightbbox(renderer)
    padded = tight.padded(0.14).transformed(fig.dpi_scale_trans)
    items = []
    undrawn = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            drawn = set(axis._update_ticks()) if ax.axison and axis.get_visible() else set()
            for tick in axis.majorTicks + axis.minorTicks:
                if tick not in drawn:
                    undrawn.update((tick.label1, tick.label2))
    for a in fig.findobj(Text):
        if a in undrawn or not a.get_visible() or not a.get_text().strip():
            continue
        bb = a.get_window_extent(renderer)
        if bb.width == 0 or bb.height == 0:
            continue
        require(
            padded.x0 <= bb.x0 and padded.y0 <= bb.y0 and padded.x1 >= bb.x1 and padded.y1 >= bb.y1,
            f"{name}: text outside padded page: {a.get_text()}",
        )
        items.append((a, bb))
    collisions = []
    for i, (x, a) in enumerate(items):
        for y, b in items[i + 1 :]:
            w = min(a.x1, b.x1) - max(a.x0, b.x0)
            h = min(a.y1, b.y1) - max(a.y0, b.y0)
            if w > 4 and h > 4 and w * h / min(a.width * a.height, b.width * b.height) > 0.21:
                collisions.append(
                    [
                        x.get_text(),
                        y.get_text(),
                        round(w * h / min(a.width * a.height, b.width * b.height), 2),
                    ]
                )
    fig.savefig(path / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.14)
    fig.savefig(
        path / f"{name}.pdf",
        bbox_inches="tight",
        pad_inches=0.14,
        metadata={"CreationDate": None, "ModDate": None},
    )
    with Image.open(path / f"{name}.png") as image:
        width, height = image.size
        dpi = image.info.get("dpi", (0, 0))
        diff = ImageChops.difference(image.convert("RGB"), Image.new("RGB", image.size, "white")).getbbox()
        require(diff is not None and min(dpi) >= 299.9, f"{name}: PNG dimensions or DPI failed")
        margins = (diff[0], diff[1], width - diff[2], height - diff[3])
        require(min(margins) >= 31, f"{name}: foreground reaches an output edge")
    pdf = (path / f"{name}.pdf").read_bytes()
    require(
        pdf.startswith(b"%PDF-") and b"/Subtype /Image" not in pdf and b"/FontFile2" in pdf,
        f"{name}: PDF lacks embedded TrueType fonts or contains raster images",
    )
    return dict(
        figure=name,
        pixels=[width, height],
        dpi=list(dpi),
        blank_edge_pixels=list(margins),
        text_extents_checked=len(items),
        potential_overlaps=collisions,
        vector_pdf=True,
        png_sha256=digest(path / f"{name}.png"),
        pdf_sha256=digest(path / f"{name}.pdf"),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project_dir", type=Path, default=HERE.parent)
    parser.add_argument("--out_dir", type=Path)
    parser.add_argument("--figure", type=int, choices=range(1, len(FIGURES) + 1), help="Render one figure only")
    args = parser.parse_args(argv)
    kit = args.project_dir.resolve() / "manuscript_kit"
    path = (args.out_dir or (kit / "figures")).resolve()
    require(
        path.is_relative_to(kit) and not path.is_relative_to(kit / "addons"), "Render within manuscript_kit"
    )
    path.mkdir(parents=True, exist_ok=True)
    style()
    d = Evidence(args.project_dir.resolve())
    qa = []
    selected = FIGURES if args.figure is None else (FIGURES[args.figure - 1],)
    for name, make in selected:
        d.section = name
        report = verify_render(make(d), path, name)
        qa.append(report)
        plt.close("all")
        print(name, report["pixels"], "potential overlaps", json.dumps(report["potential_overlaps"]))
    d.verify_unchanged()
    prefix = "figure" if args.figure is None else selected[0][0]
    save_csv(path / f"{prefix}_number_lock.csv", d.numbers)
    (path / f"{prefix}_qa.json").write_text(
        json.dumps({"source_hashes": d.files, "qa": qa}, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
