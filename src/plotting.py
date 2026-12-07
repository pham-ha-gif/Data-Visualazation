"""Accessible, consistent charts for the Bank Marketing notebooks."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.metrics import roc_curve

from .config import COST_PER_CALL, MONTH_ORDER
from .stats_utils import crude_odds_ratio, gain_lift, group_rate, wilson_interval

COLORS = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "teal": "#009E73",
    "purple": "#CC79A7",
    "gray": "#777777",
    "light": "#D9DEE2",
    "dark": "#222222",
    "neutral": "#999999",
}
FIGURE_DPI = 180
BASE_STYLE = {"font.size": 10, "axes.titlesize": 12, "axes.labelsize": 10}


def _style() -> None:
    """Apply the shared chart style and readable minimum font sizes."""
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.0)
    plt.rcParams.update(BASE_STYLE)


def outcome_base(frame: pd.DataFrame) -> Figure:
    """Show the outcome distribution and answer how rare subscriptions are (RQ1/RQ2).

    Read the bar heights as call counts; labels also report share of all calls.
    """
    _style()
    counts = frame.subscribed.value_counts().reindex([0, 1], fill_value=0)
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=FIGURE_DPI)
    bars = ax.bar(
        ["Not subscribed", "Subscribed"],
        counts.values,
        color=[COLORS["blue"], COLORS["orange"]],
        label="Number of calls",
    )
    ax.bar_label(bars, labels=[f"{v:,} | {v / len(frame):.1%}" for v in counts], padding=6)
    ax.set(
        title="Nearly 9 in 10 calls did not result in a subscription",
        ylabel="Number of calls",
        xlabel="Outcome",
    )
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def group_rates(frame: pd.DataFrame) -> Figure:
    """Compare subscription rates across channel, job, and education (RQ1).

    Read each bar as a rate, whiskers as a 95% Wilson interval, and dashed line as overall rate.
    """
    _style()
    baseline = frame.subscribed.mean()
    fig, axes = plt.subplots(1, 3, figsize=(16, 7), dpi=FIGURE_DPI)
    for ax, col, title in zip(
        axes, ["contact", "job", "education"], ["Contact channel", "Job", "Education"]
    ):
        s = group_rate(frame, col, 100)
        y = np.arange(len(s))
        focus = np.zeros(len(s), dtype=bool)
        focus[np.argsort(-s.rate.to_numpy())[:2]] = True
        focus[np.argmin(s.rate.to_numpy())] = True
        colors = [
            (COLORS["orange"] if r >= baseline else COLORS["blue"]) if focus[i] else "#C9CDD1"
            for i, r in enumerate(s.rate)
        ]
        ax.barh(y, s.rate * 100, color=colors, height=0.68)
        ax.errorbar(
            s.rate * 100,
            y,
            xerr=np.vstack([(s.rate - s.lo) * 100, (s.hi - s.rate) * 100]),
            fmt="none",
            ecolor="#30363B",
            capsize=2,
            lw=1,
        )
        ax.axvline(baseline * 100, color=COLORS["gray"], ls="--", lw=1.2)
        ax.set_yticks(y, s[col].astype(str))
        ax.set_xlabel("Subscription rate (%)")
        ax.set_title(title, loc="left", weight="bold")
        ax.set_xlim(0, max(50, float(s.hi.max() * 100 + 9)))
        ax.spines[["top", "right"]].set_visible(False)
        for i, row in s.iterrows():
            ax.text(
                min(row.hi * 100 + 0.6, ax.get_xlim()[1] - 5),
                i,
                f"{row.rate:.1%} · n={row.n:,}",
                va="center",
                fontsize=9,
                weight="bold" if focus[i] else "normal",
                color="#20252A" if focus[i] else "#777",
            )
        ax.legend(
            handles=[
                Patch(color=COLORS["orange"], label="Above baseline"),
                Patch(color=COLORS["blue"], label="Below baseline"),
                Patch(color="#C9CDD1", label="Other groups"),
                Line2D([0], [0], color=COLORS["gray"], ls="--", label=f"Baseline {baseline:.1%}"),
            ],
            frameon=False,
            fontsize=9,
            loc="lower right",
        )
    ch = group_rate(frame, "contact").set_index("contact")
    ratio = ch.loc["cellular", "rate"] / ch.loc["telephone", "rate"]
    fig.suptitle(
        f"Cellular calls: {ch.loc['cellular', 'rate']:.1%} subscribed, {ratio:.1f} times the telephone rate",
        x=0.04,
        ha="left",
        fontsize=15,
        weight="bold",
    )
    fig.text(
        0.04,
        0.01,
        "Bar labels show the rate and n; intervals are 95% Wilson CIs. Descriptive associations, not causal effects.",
        fontsize=9,
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    return fig


def month_prior_outcome(frame: pd.DataFrame) -> Figure:
    """Show call volume and response rate by month and prior outcome (RQ2).

    Bars show group size, the line shows response rate, and whiskers show its interval.
    """
    _style()
    baseline = frame.subscribed.mean()
    month = group_rate(frame, "month")
    month["month"] = pd.Categorical(month.month, categories=MONTH_ORDER, ordered=True)
    month = month.sort_values("month").reset_index(drop=True)
    prior = group_rate(frame, "poutcome").sort_values("rate").reset_index(drop=True)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), dpi=FIGURE_DPI)
    for ax, summary, key, title in [
        (axes[0], month, "month", "Contact month"),
        (axes[1], prior, "poutcome", "Previous campaign outcome"),
    ]:
        x = np.arange(len(summary))
        ax.bar(x, summary.n, color=COLORS["light"])
        ax.set_ylabel("Number of calls")
        ax.set_xticks(x, summary[key].astype(str))
        ax2 = ax.twinx()
        ax2.plot(x, summary.rate * 100, color=COLORS["teal"], marker="o", lw=2.4)
        ax2.errorbar(
            x,
            summary.rate * 100,
            yerr=np.vstack([(summary.rate - summary.lo) * 100, (summary.hi - summary.rate) * 100]),
            fmt="none",
            ecolor=COLORS["teal"],
            capsize=2,
        )
        ax2.axhline(baseline * 100, color=COLORS["gray"], ls="--")
        ax2.set_ylabel("Subscription rate (%)")
        for xi, row in enumerate(summary.itertuples()):
            ax.text(xi, row.n, f"{row.n:,}", ha="center", va="bottom", fontsize=9, color="#596168")
        for _, row in summary.nlargest(2, "rate").iterrows():
            xi = list(summary[key]).index(row[key])
            ax2.annotate(
                f"{row.rate:.1%}",
                (xi, row.rate * 100),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                fontsize=9,
                weight="bold",
                color=COLORS["teal"],
            )
        ax.set_title(title, loc="left", weight="bold")
        ax.spines["top"].set_visible(False)
        ax2.spines["top"].set_visible(False)
    fig.legend(
        [Patch(color=COLORS["light"]), Line2D([0], [0], color=COLORS["teal"], marker="o")],
        ["Number of calls (left)", "Subscription rate (right)"],
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.89),
        ncol=2,
        fontsize=9,
    )
    may = month.loc[month.month.astype(str).eq("may")].iloc[0]
    mar = month.loc[month.month.astype(str).eq("mar")].iloc[0]
    fig.suptitle(
        f"May: {may.n / len(frame):.1%} of calls with a subscription rate of {may.rate:.1%}; March reaches {mar.rate:.1%}",
        x=0.04,
        ha="left",
        fontsize=14,
        weight="bold",
    )
    fig.text(
        0.04,
        0.01,
        "Bars show n; the line shows 95% Wilson CIs. Without year information, stable seasonality cannot be inferred.",
        fontsize=9,
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.84])
    return fig


def contribution(frame: pd.DataFrame) -> Figure:
    """Compare each category's call share with its subscription share (RQ1/RQ2).

    Points farther apart show where share of calls and share of subscriptions differ.
    """
    _style()
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=FIGURE_DPI)
    for ax, col, title in zip(
        axes.flat,
        ["month", "contact", "job", "poutcome"],
        ["By month", "By channel", "By job", "By previous campaign"],
    ):
        data = frame.groupby(col).subscribed.agg(n="size", yes="sum").reset_index()
        data = data[data.n >= 100].copy()
        data["call_share"] = data.n / len(frame)
        data["yes_share"] = data.yes / frame.subscribed.sum()
        data["gap_pp"] = (data.call_share - data.yes_share) * 100
        data = data.sort_values("gap_pp", ascending=False).head(6).sort_values("gap_pp")
        y = np.arange(len(data))
        for yi, (_, row) in zip(y, data.iterrows()):
            ax.plot(
                [row.call_share * 100, row.yes_share * 100],
                [yi, yi],
                color="#B8BEC4",
                lw=2,
                zorder=1,
            )
        ax.scatter(
            data.call_share * 100, y, color=COLORS["blue"], s=34, label="% of all calls", zorder=2
        )
        ax.scatter(
            data.yes_share * 100,
            y,
            color=COLORS["orange"],
            s=34,
            label="% of all subscriptions",
            zorder=3,
        )
        cci = [wilson_interval(int(v), len(frame)) for v in data.n]
        yci = [wilson_interval(int(v), int(frame.subscribed.sum())) for v in data.yes]
        ax.errorbar(
            data.call_share * 100,
            y,
            xerr=np.array(
                [
                    [(v - a) * 100 for v, (a, b) in zip(data.call_share, cci)],
                    [(b - v) * 100 for v, (a, b) in zip(data.call_share, cci)],
                ]
            ),
            fmt="none",
            ecolor=COLORS["blue"],
            capsize=1,
            lw=0.7,
        )
        ax.errorbar(
            data.yes_share * 100,
            y,
            xerr=np.array(
                [
                    [(v - a) * 100 for v, (a, b) in zip(data.yes_share, yci)],
                    [(b - v) * 100 for v, (a, b) in zip(data.yes_share, yci)],
                ]
            ),
            fmt="none",
            ecolor=COLORS["orange"],
            capsize=1,
            lw=0.7,
        )
        for x0, y0 in zip(data.call_share * 100, y):
            ax.annotate(
                f"{x0:.1f}%",
                (x0, y0),
                xytext=(0, -9),
                textcoords="offset points",
                ha="center",
                fontsize=9,
                color=COLORS["blue"],
            )
        for x0, y0 in zip(data.yes_share * 100, y):
            ax.annotate(
                f"{x0:.1f}%",
                (x0, y0),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                fontsize=9,
                color=COLORS["orange"],
            )
        ax.set_yticks(y, [f"{v} (n={n:,})" for v, n in zip(data[col], data.n)])
        ax.set_xlabel("Share (%)")
        ax.set_title(title, loc="left", weight="bold")
        ax.legend(frameon=False, fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "The gap between call share and subscription share can inform resource allocation",
        x=0.04,
        ha="left",
        fontsize=15,
        weight="bold",
    )
    fig.text(
        0.04,
        0.01,
        "Groups with n≥100; 95% Wilson CIs; historical data only, shown descriptively.",
        fontsize=9,
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.93])
    return fig


def contact_heatmap(frame: pd.DataFrame) -> Figure:
    """Compare subscription rates across contact channel and prior outcome (RQ2).

    Read each cell as a rate; blank cells have fewer than 100 calls.
    """
    _style()
    heat = frame.pivot_table(
        index="contact", columns="poutcome", values="subscribed", aggfunc="mean"
    )
    ns = frame.pivot_table(index="contact", columns="poutcome", values="subscribed", aggfunc="size")
    mask = ns < 100
    labels = heat.copy().astype(object)
    for r in heat.index:
        for c in heat.columns:
            if mask.loc[r, c] or pd.isna(heat.loc[r, c]):
                labels.loc[r, c] = ""
            else:
                group = frame[(frame.contact == r) & (frame.poutcome == c)]
                lo, hi = wilson_interval(int(group.subscribed.sum()), len(group))
                labels.loc[r, c] = (
                    f"{heat.loc[r, c]:.1%}\nn={len(group):,}\n95% CI {lo:.1%}–{hi:.1%}"
                )
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=FIGURE_DPI)
    sns.heatmap(
        heat * 100,
        mask=mask,
        annot=labels,
        fmt="",
        cmap="YlGnBu",
        linewidths=1,
        cbar_kws={"label": "Subscription rate (%)"},
        ax=ax,
    )
    ax.set(
        title="Rates by contact channel and previous campaign outcome",
        xlabel="Previous campaign outcome",
        ylabel="Contact channel",
    )
    fig.tight_layout()
    return fig


def cpa_scenario(frame: pd.DataFrame, cost_per_call: float = COST_PER_CALL) -> Figure:
    """Compare illustrative cost per subscription by contact channel (RQ1).

    Read shorter bars as lower assumed cost per subscription; this is a scenario, not measured spend.
    """
    _style()
    cpa = group_rate(frame, "contact", 100)
    cpa["CPA"] = cost_per_call / cpa.rate
    base_cpa = cost_per_call / frame.subscribed.mean()
    colors = [
        COLORS["orange"] if r >= frame.subscribed.mean() else COLORS["blue"] for r in cpa.rate
    ]
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=FIGURE_DPI)
    ax.barh(cpa.contact, cpa.CPA, color=colors, label="CPA by channel")
    ax.axvline(base_cpa, color=COLORS["gray"], ls="--", label=f"Overall CPA={base_cpa:.2f}")
    for i, row in cpa.reset_index(drop=True).iterrows():
        ax.text(
            row.CPA + 0.15,
            i,
            f"{row.CPA:.2f} · {row.rate:.1%} [{row.lo:.1%}–{row.hi:.1%}] · n={row.n:,}",
            va="center",
            fontsize=9,
        )
    ax.set_xlim(0, cpa.CPA.max() * 1.65)
    ax.set_xlabel("Scenario CPA (cost units)")
    ax.set_title(f"CPA assuming cost per call={cost_per_call:g}", loc="left", weight="bold")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def macro_correlation(raw: pd.DataFrame, macro: list[str]) -> Figure:
    """Show pairwise macroeconomic correlations before modeling (RQ3 validation).

    Strongly colored off-diagonal cells show predictor pairs that may overlap.
    """
    _style()
    fig, ax = plt.subplots(figsize=(7, 5), dpi=FIGURE_DPI)
    sns.heatmap(raw[macro].corr(), annot=True, fmt=".2f", center=0, cmap="vlag", square=True, ax=ax)
    ax.set_title("Strong correlations among macroeconomic indicators")
    fig.tight_layout()
    return fig


def forest_plot(odds: pd.DataFrame) -> Figure:
    """Show adjusted odds ratios and intervals from the logistic model (RQ3).

    Read each point relative to the dashed odds-ratio-one line; whiskers show intervals.
    """
    _style()
    data = odds.copy()

    def family(term: str) -> str:
        if term.startswith("contact_"):
            return "Channel"
        if term.startswith("month_"):
            return "Month"
        if term.startswith("poutcome_"):
            return "Previous campaign"
        if term.startswith(("job_", "marital_", "education_", "housing_", "loan_")):
            return "Customer"
        return "Frequency / economic indicators"

    data["Group"] = data.term.map(family)
    data["distance"] = np.abs(np.log(data.OR))
    order = ["Channel", "Month", "Previous campaign", "Customer", "Frequency / economic indicators"]
    data = data.nlargest(24, "distance").copy()
    data["order"] = pd.Categorical(data.Group, categories=order, ordered=True)
    data = data.sort_values(["order", "OR"])
    y = np.arange(len(data))
    colors = [
        (
            COLORS["neutral"]
            if r.lo <= 1 <= r.hi
            else (COLORS["orange"] if r.OR > 1 else COLORS["blue"])
        )
        for _, r in data.iterrows()
    ]
    fig, ax = plt.subplots(figsize=(10, 9), dpi=FIGURE_DPI)
    ax.errorbar(
        data.OR,
        y,
        xerr=np.vstack([data.OR - data.lo, data.hi - data.OR]),
        fmt="none",
        ecolor="#6D747A",
        capsize=2,
        lw=1,
    )
    ax.scatter(data.OR, y, c=colors, s=42, zorder=3)
    ax.axvline(1, color="#343A40", ls="--")
    ax.set_xscale("log")
    ax.set_yticks(y, [f"{g} | {t.replace('_', ' ')}" for g, t in zip(data.Group, data.term)])
    ax.set_xlabel("Odds ratio (log scale), CI 95% robust HC1")
    ax.set_title("Associations in the logistic regression model", loc="left", weight="bold")
    ax.legend(
        handles=[
            Line2D(
                [0], [0], marker="o", color="w", markerfacecolor=COLORS["orange"], label="OR > 1"
            ),
            Line2D([0], [0], marker="o", color="w", markerfacecolor=COLORS["blue"], label="OR < 1"),
            Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor=COLORS["neutral"],
                label="Interval includes 1",
            ),
        ],
        frameon=False,
        fontsize=9,
        loc="lower right",
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def crude_adjusted(comparison: pd.DataFrame) -> Figure:
    """Compare raw and adjusted odds ratios for selected pairs (RQ3).

    The dashed line marks equal odds; read the paired points to see changes after adjustment.
    """
    _style()
    y = np.arange(len(comparison))
    fig, ax = plt.subplots(figsize=(10, 5.4), dpi=FIGURE_DPI)
    ax.errorbar(
        comparison["Crude OR"],
        y + 0.12,
        xerr=np.vstack(
            [
                comparison["Crude OR"] - comparison["Crude lower"],
                comparison["Crude upper"] - comparison["Crude OR"],
            ]
        ),
        fmt="o",
        color=COLORS["blue"],
        capsize=3,
        label="Crude OR (95% CI)",
    )
    ax.errorbar(
        comparison["Adjusted OR"],
        y - 0.12,
        xerr=np.vstack(
            [
                comparison["Adjusted OR"] - comparison["Adjusted lower"],
                comparison["Adjusted upper"] - comparison["Adjusted OR"],
            ]
        ),
        fmt="o",
        color=COLORS["orange"],
        capsize=3,
        label="Adjusted OR (95% CI)",
    )
    ax.axvline(1, color=COLORS["gray"], ls="--")
    ax.set_xscale("log")
    ax.set_yticks(y, comparison.Comparison)
    ax.invert_yaxis()
    ax.set_xlabel("Odds ratio (same log scale; dashed line = OR 1)")
    ax.set_title("How much does adjustment change the OR?", loc="left", weight="bold")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def sigmoid_example(raw: pd.DataFrame) -> Figure:
    """Explain the sigmoid and a data-based crude odds example (RQ3).

    The left panel maps scores to probabilities; the right panel shows raw group counts and odds.
    """
    _style()
    counts = raw.groupby("contact").y.agg(n="size", yes=lambda s: s.eq("yes").sum())
    a = counts.loc["cellular"]
    b = counts.loc["telephone"]
    crude, _, _ = crude_odds_ratio(int(b.yes), int(b.n - b.yes), int(a.yes), int(a.n - a.yes))
    x = np.linspace(-8, 8, 300)
    sigmoid = 1 / (1 + np.exp(-x))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=FIGURE_DPI)
    axes[0].plot(x, sigmoid, color=COLORS["teal"], lw=3)
    axes[0].axhline(0.5, color=COLORS["gray"], ls="--")
    axes[0].axvline(0, color=COLORS["gray"], ls="--")
    axes[0].set(
        title="Sigmoid: beta_0 + beta_1 X -> probability",
        xlabel="Linear score",
        ylabel="Probability",
        ylim=(-0.03, 1.03),
    )
    axes[1].axis("off")
    axes[1].text(
        0.05,
        0.85,
        f"Cellular: {a.yes:,}/{a.n:,} subscribed\nTelephone: {b.yes:,}/{b.n:,} subscribed\n\nOdds = subscriptions / non-subscriptions\nCrude telephone/cellular OR = {crude:.2f}\n\nCrude OR does not hold other variables constant.",
        fontsize=12,
        va="top",
        bbox={"boxstyle": "round,pad=.7", "facecolor": "#F3F5F6", "edgecolor": "#D4D9DD"},
    )
    fig.tight_layout()
    return fig


def ranking_evaluation(y_true: np.ndarray, probabilities: np.ndarray) -> Figure:
    """Validate score ranking with ROC, cumulative gain, and lift (RQ3).

    ROC compares true and false positive rates; gain shows captured subscriptions;
    lift compares capture with random selection.
    """
    _style()
    fpr, tpr, _ = roc_curve(y_true, probabilities)
    gl = gain_lift(y_true, probabilities)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), dpi=FIGURE_DPI)
    axes[0].plot(fpr, tpr, color=COLORS["teal"], lw=2.4, label="Logistic score")
    axes[0].plot([0, 1], [0, 1], color=COLORS["gray"], ls="--", label="Random")
    axes[0].set(
        title="ROC on 20% test set", xlabel="False positive rate", ylabel="True positive rate"
    )
    axes[0].legend(frameon=False)
    axes[1].plot(
        gl.contact_fraction * 100,
        gl.gain * 100,
        color=COLORS["orange"],
        lw=2.4,
        label="Logistic score",
    )
    axes[1].plot([0, 100], [0, 100], color=COLORS["gray"], ls="--", label="Random selection")
    axes[1].set(
        title="Cumulative gain",
        xlabel="% of calls prioritized",
        ylabel="% of subscriptions captured",
        xlim=(0, 100),
        ylim=(0, 100),
    )
    axes[1].legend(frameon=False)
    for frac in [0.1, 0.2]:
        k = int(np.ceil(frac * len(gl)))
        val = gl.gain.iloc[k - 1]
        axes[1].scatter([frac * 100], [val * 100], color=COLORS["dark"])
        axes[1].annotate(
            f"{frac:.0%} → {val:.1%}",
            (frac * 100, val * 100),
            xytext=(6, 7),
            textcoords="offset points",
            fontsize=9,
        )
    axes[2].plot(gl.contact_fraction * 100, gl.lift, color=COLORS["blue"], lw=2.4)
    axes[2].axhline(1, color=COLORS["gray"], ls="--")
    axes[2].set(
        title="Cumulative lift",
        xlabel="% of calls prioritized",
        ylabel="Lift over random selection",
        xlim=(0, 100),
    )
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Ranking evaluation on the test set", x=0.04, ha="left", weight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    return fig
