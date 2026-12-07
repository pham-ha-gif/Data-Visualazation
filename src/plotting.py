"""Accessible, consistent charts for the Bank Marketing notebooks."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.metrics import roc_auc_score, roc_curve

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


def _label_group_rates(ax: plt.Axes, s: pd.DataFrame, focus: np.ndarray) -> None:
    """Add each group rate and sample size beside its bar.

    Returns:
        None.
    """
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


def _add_group_rate_legend(ax: plt.Axes, baseline: float) -> None:
    """Add the consistent color key and overall-rate reference label.

    Returns:
        None.
    """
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


def _draw_group_rate_panel(
    ax: plt.Axes, frame: pd.DataFrame, col: str, title: str, baseline: float
) -> None:
    """Question this chart panel answers: how does the rate differ in this group? RQ1; read bars as rates and whiskers as Wilson intervals.

    Args:
        ax: Matplotlib axes receiving this panel.
        frame: Full prepared data used for group rates.
        col: Category column represented in the panel.
        title: Human-readable panel heading.
        baseline: Overall subscription rate for reference.
    Returns:
        None.
    """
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
    _label_group_rates(ax, s, focus)
    _add_group_rate_legend(ax, baseline)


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
        _draw_group_rate_panel(ax, frame, col, title, baseline)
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


def _annotate_volume_rate_panel(
    ax: plt.Axes, ax2: plt.Axes, summary: pd.DataFrame, key: str
) -> None:
    """Label call counts and the two highest rate points in a panel.

    Returns:
        None.
    """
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


def _draw_volume_rate_panel(
    ax: plt.Axes, summary: pd.DataFrame, key: str, title: str, baseline: float
) -> None:
    """Question this panel answers: how do volume and response rate vary across categories? RQ2; bars show volume and the line shows rate.

    Args:
        ax: Matplotlib axes receiving this panel.
        summary: Category summary table.
        key: Column identifying the category labels.
        title: Human-readable panel heading.
        baseline: Overall subscription rate for reference.
    Returns:
        None.
    """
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
    _annotate_volume_rate_panel(ax, ax2, summary, key)
    ax.set_title(title, loc="left", weight="bold")
    ax.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)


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
        _draw_volume_rate_panel(ax, summary, key, title, baseline)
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


def _contribution_summary(frame: pd.DataFrame, col: str) -> pd.DataFrame:
    """Calculate each qualifying category's call share and subscription share.

    Args:
        frame: Data with category columns and a binary subscription outcome.
        col: Category to summarize.

    Returns:
        Six groups with the largest positive or negative share gaps.
    """
    data = frame.groupby(col).subscribed.agg(n="size", yes="sum").reset_index()
    data = data[data.n >= 100].copy()
    data["call_share"] = data.n / len(frame)
    data["yes_share"] = data.yes / frame.subscribed.sum()
    data["gap_pp"] = (data.call_share - data.yes_share) * 100
    return data.sort_values("gap_pp", ascending=False).head(6).sort_values("gap_pp")


def _draw_contribution_points(ax: plt.Axes, data: pd.DataFrame, y: np.ndarray) -> None:
    """Draw paired points and connectors for the two category shares.

    Args:
        ax: Axes that receive the comparison points.
        data: Category share summary.
        y: Vertical positions for the categories.

    Returns:
        None.
    """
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


def _draw_contribution_intervals(
    ax: plt.Axes, data: pd.DataFrame, frame: pd.DataFrame, y: np.ndarray
) -> None:
    """Add Wilson uncertainty intervals to call and subscription shares.

    Args:
        ax: Axes that receive the interval bars.
        data: Category share summary.
        frame: Full data, used to obtain the total call count.
        y: Vertical positions for the categories.

    Returns:
        None.
    """
    call_ci = [wilson_interval(int(value), len(frame)) for value in data.n]
    subscription_total = int(frame.subscribed.sum())
    subscription_ci = [wilson_interval(int(value), subscription_total) for value in data.yes]
    ax.errorbar(
        data.call_share * 100,
        y,
        xerr=np.array(
            [
                [(value - lower) * 100 for value, (lower, upper) in zip(data.call_share, call_ci)],
                [(upper - value) * 100 for value, (lower, upper) in zip(data.call_share, call_ci)],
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
                [
                    (value - lower) * 100
                    for value, (lower, upper) in zip(data.yes_share, subscription_ci)
                ],
                [
                    (upper - value) * 100
                    for value, (lower, upper) in zip(data.yes_share, subscription_ci)
                ],
            ]
        ),
        fmt="none",
        ecolor=COLORS["orange"],
        capsize=1,
        lw=0.7,
    )


def _annotate_contribution_points(ax: plt.Axes, data: pd.DataFrame, y: np.ndarray) -> None:
    """Label points with their corresponding shares.

    Args:
        ax: Axes containing the contribution points.
        data: Category share summary.
        y: Vertical positions for the categories.

    Returns:
        None.
    """
    for x_value, y_value in zip(data.call_share * 100, y):
        ax.annotate(
            f"{x_value:.1f}%",
            (x_value, y_value),
            xytext=(0, -9),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            color=COLORS["blue"],
        )
    for x_value, y_value in zip(data.yes_share * 100, y):
        ax.annotate(
            f"{x_value:.1f}%",
            (x_value, y_value),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            color=COLORS["orange"],
        )


def _draw_contribution_panel(
    ax: plt.Axes, data: pd.DataFrame, frame: pd.DataFrame, col: str, title: str
) -> None:
    """Draw and label one call-share versus subscription-share comparison.

    Args:
        ax: Axes for the category comparison.
        data: Category share summary.
        frame: Full data used for sample-size labels and intervals.
        col: Category name used for y-axis labels.
        title: Panel heading.

    Returns:
        None.
    """
    y = np.arange(len(data))
    _draw_contribution_points(ax, data, y)
    _draw_contribution_intervals(ax, data, frame, y)
    _annotate_contribution_points(ax, data, y)
    ax.set_yticks(y, [f"{value} (n={count:,})" for value, count in zip(data[col], data.n)])
    ax.set_xlabel("Share (%)")
    ax.set_title(title, loc="left", weight="bold")
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)


def contribution(frame: pd.DataFrame) -> Figure:
    """Compare each category's call share with its subscription share (RQ1/RQ2).

    Points farther apart show where share of calls and share of subscriptions differ.
    """
    _style()
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=FIGURE_DPI)
    categories = ["month", "contact", "job", "poutcome"]
    titles = ["By month", "By channel", "By job", "By previous campaign"]
    for ax, col, title in zip(axes.flat, categories, titles):
        data = _contribution_summary(frame, col)
        _draw_contribution_panel(ax, data, frame, col, title)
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
        "Groups with n >= 100; 95% Wilson CIs; historical data only, shown descriptively.",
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


def _forest_group(term: str) -> str:
    """Name the predictor family used to organize the forest plot.

    Args:
        term: Encoded model coefficient name.

    Returns:
        A readable family label.
    """
    if term.startswith("contact_"):
        return "Channel"
    if term.startswith("month_"):
        return "Month"
    if term.startswith("poutcome_"):
        return "Previous campaign"
    if term.startswith(("job_", "marital_", "education_", "housing_", "loan_")):
        return "Customer"
    return "Frequency / economic indicators"


def _forest_plot_data(odds: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """Order the most distant odds ratios and assign their plot colors.

    Args:
        odds: Coefficients transformed to odds ratios and confidence limits.

    Returns:
        Ordered rows, their y positions, and colors indicating interval direction.
    """
    data = odds.copy()
    data["Group"] = data.term.map(_forest_group)
    data["distance"] = np.abs(np.log(data.OR))
    order = ["Channel", "Month", "Previous campaign", "Customer", "Frequency / economic indicators"]
    data = data.nlargest(24, "distance").copy()
    data["order"] = pd.Categorical(data.Group, categories=order, ordered=True)
    data = data.sort_values(["order", "OR"])
    y = np.arange(len(data))
    colors = [
        (
            COLORS["neutral"]
            if row.lo <= 1 <= row.hi
            else (COLORS["orange"] if row.OR > 1 else COLORS["blue"])
        )
        for row in data.itertuples()
    ]
    return data, y, colors


def _draw_forest_points(ax: plt.Axes, data: pd.DataFrame, y: np.ndarray, colors: list[str]) -> None:
    """Draw odds-ratio points, intervals, and the equal-odds reference line.

    Args:
        ax: Axes that receive the forest marks.
        data: Ordered odds-ratio estimates.
        y: Vertical position for each estimate.
        colors: Point colors based on estimate and interval.

    Returns:
        None.
    """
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


def _format_forest_axes(ax: plt.Axes, data: pd.DataFrame, y: np.ndarray) -> None:
    """Add readable labels, title, and legend to the forest plot.

    Args:
        ax: Forest plot axes.
        data: Ordered estimates and predictor family labels.
        y: Vertical positions for each estimate.

    Returns:
        None.
    """
    ax.set_yticks(
        y, [f"{group} | {term.replace('_', ' ')}" for group, term in zip(data.Group, data.term)]
    )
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


def forest_plot(odds: pd.DataFrame) -> Figure:
    """Show adjusted odds ratios and intervals from the logistic model (RQ3).

    Read each point relative to the dashed odds-ratio-one line; whiskers show intervals.
    """
    _style()
    data, y, colors = _forest_plot_data(odds)
    fig, ax = plt.subplots(figsize=(10, 9), dpi=FIGURE_DPI)
    _draw_forest_points(ax, data, y, colors)
    _format_forest_axes(ax, data, y)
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


def _draw_roc_axis(ax: plt.Axes, fpr: np.ndarray, tpr: np.ndarray, auc: float) -> None:
    """Draw the ROC curve and random-ranking reference.

    Args:
        ax: Axes for the ROC chart.
        fpr: False-positive rates across score thresholds.
        tpr: True-positive rates across score thresholds.

    Returns:
        None.
    """
    ax.plot(fpr, tpr, color=COLORS["teal"], lw=2.4, label=f"AUC={auc:.3f}")
    ax.plot([0, 1], [0, 1], color=COLORS["gray"], ls="--", label="Random")
    ax.set(title="ROC on 20% test set", xlabel="False positive rate", ylabel="True positive rate")
    ax.legend(frameon=False)


def _draw_gain_axis(ax: plt.Axes, gains: pd.DataFrame) -> None:
    """Draw cumulative gain against random selection.

    Args:
        ax: Axes for the cumulative-gain chart.
        gains: Ranked contact fractions, gain values, and lift values.

    Returns:
        None.
    """
    ax.plot(
        gains.contact_fraction * 100,
        gains.gain * 100,
        color=COLORS["orange"],
        lw=2.4,
        label="Logistic score",
    )
    ax.plot([0, 100], [0, 100], color=COLORS["gray"], ls="--", label="Random selection")
    ax.set(
        title="Cumulative gain",
        xlabel="% of calls prioritized",
        ylabel="% of subscriptions captured",
        xlim=(0, 100),
        ylim=(0, 100),
    )
    ax.legend(frameon=False)
    for fraction in [0.1, 0.2]:
        index = int(np.ceil(fraction * len(gains)))
        value = gains.gain.iloc[index - 1]
        ax.scatter([fraction * 100], [value * 100], color=COLORS["dark"])
        ax.annotate(
            f"{fraction:.0%} -> {value:.1%}",
            (fraction * 100, value * 100),
            xytext=(6, 7),
            textcoords="offset points",
            fontsize=9,
        )


def _draw_lift_axis(ax: plt.Axes, gains: pd.DataFrame) -> None:
    """Draw cumulative lift and the random-selection reference.

    Args:
        ax: Axes for the lift chart.
        gains: Ranked contact fractions and lift values.

    Returns:
        None.
    """
    ax.plot(gains.contact_fraction * 100, gains.lift, color=COLORS["blue"], lw=2.4)
    ax.axhline(1, color=COLORS["gray"], ls="--")
    ax.set(
        title="Cumulative lift",
        xlabel="% of calls prioritized",
        ylabel="Lift over random selection",
        xlim=(0, 100),
    )


def ranking_evaluation(y_true: np.ndarray, probabilities: np.ndarray) -> Figure:
    """Validate score ranking with ROC, cumulative gain, and lift (RQ3).

    ROC compares true and false positive rates; gain shows captured subscriptions;
    lift compares capture with random selection.
    """
    _style()
    auc = float(roc_auc_score(y_true, probabilities))
    false_positive_rate, true_positive_rate, _ = roc_curve(y_true, probabilities)
    gains = gain_lift(y_true, probabilities)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), dpi=FIGURE_DPI)
    _draw_roc_axis(axes[0], false_positive_rate, true_positive_rate, auc)
    _draw_gain_axis(axes[1], gains)
    _draw_lift_axis(axes[2], gains)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Ranking evaluation on the test set", x=0.04, ha="left", weight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    return fig
