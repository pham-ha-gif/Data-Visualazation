"""Statistical summaries used by the Bank Marketing analysis."""

import numpy as np
import pandas as pd
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant

from .config import WILSON_Z


def wilson_interval(successes: int, total: int, z: float = WILSON_Z) -> tuple[float, float]:
    r"""Return a Wilson score interval for a binomial proportion.

    Args:
        successes: Number of positive outcomes.
        total: Number of observations.
        z: Normal quantile controlling the interval width.

    Returns:
        The lower and upper confidence limits, or NaNs when total is zero.

    Why this matters: The Wilson interval behaves better than a simple normal interval
    when rates are near zero or one, or when a group is small.

    Formula: Let $p = x/n$. The center is
    $(p + z^2/(2n))/(1 + z^2/n)$ and the half-width is
    $z\sqrt{p(1-p)/n + z^2/(4n^2)}/(1 + z^2/n)$.
    In plain English, the interval gives a plausible range for the underlying rate.
    """
    if total <= 0:
        return np.nan, np.nan
    p = successes / total
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    half = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return center - half, center + half


def group_rate(frame: pd.DataFrame, column: str, min_n: int = 1) -> pd.DataFrame:
    """Summarize outcome counts, rates, and Wilson intervals by category.

    Args:
        frame: Rows with a ``subscribed`` binary outcome.
        column: Category column used to form groups.
        min_n: Minimum group size to include.

    Returns:
        A DataFrame with group, n, yes, rate, lo, and hi columns.

    Why this matters: Counts show how much evidence supports each displayed rate.
    """
    out = (
        frame.groupby(column, dropna=False)["subscribed"]
        .agg(n="size", yes="sum", rate="mean")
        .reset_index()
    )
    out = out[out.n >= min_n].copy()
    ci = [wilson_interval(int(y), int(n)) for y, n in zip(out.yes, out.n)]
    out["lo"] = [v[0] for v in ci]
    out["hi"] = [v[1] for v in ci]
    return out.sort_values("rate").reset_index(drop=True)


def vif_table(frame: pd.DataFrame) -> pd.DataFrame:
    r"""Calculate variance inflation factors for numeric predictors.

    Args:
        frame: Numeric design matrix without a required intercept.

    Returns:
        Terms and their VIF values, sorted from largest to smallest.

    Why this matters: A high VIF warns that a predictor overlaps with other
    predictors, which can make individual model coefficients unstable.

    Formula: $\operatorname{VIF}_j = 1/(1 - R_j^2)$, where $R_j^2$ comes from predicting
    predictor $j$ with all other predictors. In plain English, VIF grows when
    the other columns explain most of a predictor's variation.
    """
    x = frame.astype(float).copy()
    x = x.loc[:, x.nunique(dropna=False) > 1]
    if x.shape[1] < 2:
        return pd.DataFrame({"term": x.columns, "VIF": [1.0] * x.shape[1]})
    z = (x - x.mean()) / x.std(ddof=0).replace(0, 1)
    design = add_constant(z, has_constant="add")
    vals = [variance_inflation_factor(design.to_numpy(), i) for i in range(1, design.shape[1])]
    return (
        pd.DataFrame({"term": z.columns, "VIF": vals})
        .sort_values("VIF", ascending=False)
        .reset_index(drop=True)
    )


def crude_odds_ratio(
    group_yes: int, group_no: int, ref_yes: int, ref_no: int
) -> tuple[float, float, float]:
    r"""Return an unadjusted 2-by-2 odds ratio and Wald confidence limits.

    Args:
        group_yes: Positive outcomes in the group of interest.
        group_no: Negative outcomes in the group of interest.
        ref_yes: Positive outcomes in the reference group.
        ref_no: Negative outcomes in the reference group.

    Returns:
        Odds ratio, lower 95% limit, and upper 95% limit; NaNs if a cell is zero.

    Why this matters: The 2-by-2 comparison shows the raw relationship before
    controlling for other features.

    Formula: $\operatorname{OR} = (a/b)/(c/d)$; $SE(\log OR) = \sqrt{1/a+1/b+1/c+1/d}$.
    Limits are $\exp(\log(OR) \pm 1.96 SE)$. In plain English, it compares the
    group's subscription odds with the reference group's odds.
    """
    cells = np.array([group_yes, group_no, ref_yes, ref_no], dtype=float)
    if np.any(cells <= 0):
        return np.nan, np.nan, np.nan
    odds_ratio = (group_yes / group_no) / (ref_yes / ref_no)
    se = np.sqrt(np.sum(1 / cells))
    return (
        odds_ratio,
        np.exp(np.log(odds_ratio) - WILSON_Z * se),
        np.exp(np.log(odds_ratio) + WILSON_Z * se),
    )


def gain_lift(y_true: np.ndarray, scores: np.ndarray) -> pd.DataFrame:
    r"""Calculate cumulative gain and lift after ranking observations by score.

    Args:
        y_true: Binary observed outcomes.
        scores: Predicted scores, where larger means higher priority.

    Returns:
        A DataFrame with contact_fraction, gain, and lift columns.

    Why this matters: Gain and lift show how many positive outcomes appear
    near the top of a ranked list compared with contacting at random.

    Formula: $\operatorname{gain}(k) = positives_{1:k}/positives_{all}$;
    $\operatorname{lift}(k) = \operatorname{gain}(k)/(k/N)$.
    In plain English, gain is the share of all subscriptions captured, and lift
    is that share divided by the fraction of customers contacted.
    """
    y = np.asarray(y_true, dtype=int)
    score = np.asarray(scores, dtype=float)
    if len(y) == 0:
        return pd.DataFrame(
            {
                "contact_fraction": np.array([], dtype=float),
                "gain": np.array([], dtype=float),
                "lift": np.array([], dtype=float),
            }
        )
    order = np.argsort(-score, kind="stable")
    ranked = y[order]
    contacted = np.arange(1, len(ranked) + 1) / len(ranked)
    positives = ranked.sum()
    gain = np.zeros(len(ranked), dtype=float) if positives == 0 else np.cumsum(ranked) / positives
    return pd.DataFrame({"contact_fraction": contacted, "gain": gain, "lift": gain / contacted})
