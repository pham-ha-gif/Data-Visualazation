"""Data preparation and logistic regression helpers for the analysis."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.model_selection import train_test_split

if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.config import (
        BASE_NUMERIC_FEATURES,
        CATEGORICAL_FEATURES,
        DURATION,
        MACRO_CANDIDATES,
        MAX_ITERATIONS,
        PROCESSED_DIR,
        RANDOM_STATE,
        RAW_CSV,
        ROBUST_COVARIANCE_TYPE,
        STANDARD_DEVIATIONS_DDOF,
        TARGET,
        TEST_SIZE,
        VIF_THRESHOLD,
    )
    from src.stats_utils import vif_table
else:
    from .config import (
        BASE_NUMERIC_FEATURES,
        CATEGORICAL_FEATURES,
        DURATION,
        MACRO_CANDIDATES,
        MAX_ITERATIONS,
        PROCESSED_DIR,
        RANDOM_STATE,
        RAW_CSV,
        ROBUST_COVARIANCE_TYPE,
        STANDARD_DEVIATIONS_DDOF,
        TARGET,
        TEST_SIZE,
        VIF_THRESHOLD,
    )
    from .stats_utils import vif_table


def read_raw(path: Path | str = RAW_CSV) -> pd.DataFrame:
    """Read the semicolon-delimited source dataset.

    Args:
        path: CSV location; defaults to the copy stored in the repository.

    Returns:
        The raw bank marketing table as a DataFrame.
    """
    return pd.read_csv(path, sep=";")


def build_target(frame: pd.DataFrame) -> pd.DataFrame:
    """Create a binary subscription target from the original yes/no label.

    Args:
        frame: Raw data containing the ``y`` column.

    Returns:
        A copied table with an integer ``subscribed`` target.
    """
    frame = frame.copy()
    frame[TARGET] = frame["y"].eq("yes").astype(int)
    return frame.drop(columns=["y", DURATION], errors="ignore")


def encode_pdays(frame: pd.DataFrame) -> pd.DataFrame:
    """Represent the no-prior-contact sentinel with a separate indicator.

    Args:
        frame: Table containing ``pdays``.

    Returns:
        A copy with ``previously_contacted`` and zero-filled sentinel values.
    """
    frame = frame.copy()
    frame["previously_contacted"] = frame["pdays"].ne(999).astype("int8")
    frame.loc[frame["pdays"].eq(999), "pdays"] = 0
    return frame


def merge_rare_education(frame: pd.DataFrame) -> pd.DataFrame:
    """Merge the single rare education label into the existing other category.

    Args:
        frame: Table containing ``education``.

    Returns:
        A copy with illiterate education recorded as other.
    """
    frame = frame.copy()
    frame["education"] = frame["education"].replace({"illiterate": "other"})
    return frame


def prepare_features(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply target creation and the documented pre-contact feature rules.

    Args:
        raw: Original bank marketing records.

    Returns:
        The prepared table and metadata describing its recoding rules.
    """
    frame = build_target(raw)
    frame = encode_pdays(frame)
    frame = merge_rare_education(frame)
    return frame, {
        "duration_dropped": True,
        "pdays_sentinel": 999,
        "illiterate_merged_into": "other",
    }


def drop_collinear_macros(frame: pd.DataFrame) -> tuple[list[str], pd.DataFrame]:
    """Iteratively remove macro predictors until each remaining VIF is acceptable.

    Args:
        frame: Prepared records containing candidate macroeconomic columns.

    Returns:
        Kept column names and a table of VIF values from each removal round.
    """
    macro = [column for column in MACRO_CANDIDATES if column in frame.columns]
    kept = macro.copy()
    history = []
    while len(kept) >= 2:
        vif = vif_table(frame[kept])
        history.append(vif.assign(round=len(history) + 1))
        if vif.VIF.max() <= VIF_THRESHOLD:
            break
        kept.remove(vif.iloc[0].term)
    table = pd.concat(history, ignore_index=True) if history else pd.DataFrame()
    return kept, table


def check_contact_history(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, bool]:
    """Check overlap among prior-contact indicators and campaign outcome.

    Args:
        frame: Prepared records with prior-contact fields.

    Returns:
        VIF tables before and after the optional flag removal, plus a drop flag.
    """
    history = frame[["pdays", "previous", "previously_contacted"]].copy()
    history_design = pd.concat(
        [
            history.astype(float),
            pd.get_dummies(frame["poutcome"], prefix="poutcome", drop_first=True, dtype=float),
        ],
        axis=1,
    )
    before = vif_table(history_design)
    flag_vif = before.loc[before.term.eq("previously_contacted"), "VIF"]
    drop_flag = bool(len(flag_vif) and float(flag_vif.iloc[0]) > VIF_THRESHOLD)
    after_design = history_design.drop(columns=["previously_contacted"] if drop_flag else [])
    return before, vif_table(after_design), drop_flag


def select_predictors(frame: pd.DataFrame) -> dict[str, Any]:
    """Select macro and contact-history predictors using the existing VIF rule.

    Args:
        frame: Prepared records.

    Returns:
        Selected columns, removal decisions, and VIF audit tables.
    """
    macro = [column for column in MACRO_CANDIDATES if column in frame.columns]
    macro_kept, macro_vif = drop_collinear_macros(frame)
    history_before, history_after, drop_flag = check_contact_history(frame)
    return {
        "macro_candidates": macro,
        "macro_kept": macro_kept,
        "macro_dropped": [column for column in macro if column not in macro_kept],
        "macro_vif": macro_vif,
        "history_vif_before": history_before,
        "history_vif_after": history_after,
        "drop_previously_contacted": drop_flag,
    }


def split_train_test(frame: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create the fixed stratified train and test datasets.

    Args:
        frame: Prepared records.
        features: Predictor column names to retain.

    Returns:
        Train and test frames in the original row order within each split.
    """
    train_idx, test_idx = train_test_split(
        np.arange(len(frame)),
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=frame[TARGET],
    )
    return (
        frame.iloc[train_idx][features + [TARGET]].copy(),
        frame.iloc[test_idx][features + [TARGET]].copy(),
    )


def standardise_with_train_stats(
    train: pd.DataFrame, test: pd.DataFrame, columns: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Scale numeric columns using means and sample deviations from train only.

    Args:
        train: Training rows.
        test: Held-out rows.
        columns: Numeric columns to standardise.

    Returns:
        Scaled train and test frames, then the means and standard deviations used.
    """
    means = train[columns].mean()
    stds = train[columns].std(ddof=STANDARD_DEVIATIONS_DDOF).replace(0, 1)
    train[columns] = train[columns].astype(float)
    test[columns] = test[columns].astype(float)
    train.loc[:, columns] = (train[columns] - means) / stds
    test.loc[:, columns] = (test[columns] - means) / stds
    return train, test, means, stds


def save_artifacts(
    output_dir: Path,
    train: pd.DataFrame,
    test: pd.DataFrame,
    selection: dict[str, Any],
    metadata: dict[str, Any],
) -> None:
    """Write prepared datasets, VIF audit tables, and metadata to disk.

    Args:
        output_dir: Destination directory.
        train: Processed training rows.
        test: Processed test rows.
        selection: Predictor decisions and VIF tables.
        metadata: JSON-serialisable preparation metadata.

    Returns:
        None.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(output_dir / "train.csv", index=False)
    test.to_csv(output_dir / "test.csv", index=False)
    selection["macro_vif"].to_csv(output_dir / "vif_macro.csv", index=False)
    selection["history_vif_before"].to_csv(output_dir / "vif_history_before.csv", index=False)
    selection["history_vif_after"].to_csv(output_dir / "vif_history_after.csv", index=False)
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, default=float), encoding="utf-8"
    )


def _category_order(frame: pd.DataFrame, categorical: list[str]) -> dict[str, list[str]]:
    """Build the saved category levels and stable reference ordering.

    Args:
        frame: Prepared records.
        categorical: Categorical feature names.

    Returns:
        Category labels in the order used for dummy coding.
    """
    category_order = {
        column: sorted(frame[column].dropna().astype(str).unique().tolist())
        for column in categorical
    }
    preferred_orders = {
        "contact": ["cellular", "telephone", "unknown"],
        "month": [
            "may",
            "apr",
            "aug",
            "dec",
            "jul",
            "jun",
            "mar",
            "nov",
            "oct",
            "sep",
            "jan",
            "feb",
        ],
        "poutcome": ["failure", "other", "success", "unknown", "nonexistent"],
    }
    for column, preferred in preferred_orders.items():
        if column in category_order:
            category_order[column] = [
                value for value in preferred if value in category_order[column]
            ]
    return category_order


def _build_metadata(
    frame: pd.DataFrame,
    rules: dict[str, Any],
    selection: dict[str, Any],
    categorical: list[str],
    primary_numeric: list[str],
    numeric_all: list[str],
    features: list[str],
    train: pd.DataFrame,
    test: pd.DataFrame,
    means: pd.Series,
    stds: pd.Series,
) -> dict[str, Any]:
    """Collect data rules, feature lists, split sizes, and scaling values.

    Args:
        frame: Full prepared data.
        rules: Recoding rules returned by feature preparation.
        selection: Predictor choices and VIF tables.
        categorical: Categorical model features.
        primary_numeric: Numeric features used in the primary fit.
        numeric_all: Numeric columns scaled for both primary and sensitivity fits.
        features: Full ordered model feature list.
        train: Scaled training rows.
        test: Scaled test rows.
        means: Training means used in scaling.
        stds: Training standard deviations used in scaling.

    Returns:
        JSON-compatible metadata needed to reproduce the model design.
    """
    category_order = _category_order(frame, categorical)
    return {
        **rules,
        **{key: value for key, value in selection.items() if not isinstance(value, pd.DataFrame)},
        "n_rows": int(len(frame)),
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "target": TARGET,
        "categorical_features": categorical,
        "numeric_features": primary_numeric,
        "scaled_numeric_columns": numeric_all,
        "model_features": features,
        "category_order": category_order,
        "train_means": means.to_dict(),
        "train_stds": stds.to_dict(),
        "reference_groups": {key: values[0] for key, values in category_order.items() if values},
    }


def process_and_save(
    raw_path: Path | str = RAW_CSV, output_dir: Path | str = PROCESSED_DIR
) -> dict[str, Any]:
    """Prepare the source data, select predictors, split, scale, and save artifacts.

    Args:
        raw_path: Source CSV path.
        output_dir: Destination for processed files.

    Returns:
        A dictionary containing metadata, audit tables, and prepared frames.
    """
    output_dir = Path(output_dir)
    raw = read_raw(raw_path)
    frame, rules = prepare_features(raw)
    selection = select_predictors(frame)
    categorical = [column for column in CATEGORICAL_FEATURES if column in frame.columns]
    numeric_all = [column for column in BASE_NUMERIC_FEATURES if column in frame.columns]
    numeric_all += selection["macro_kept"]
    primary_numeric = [
        column
        for column in numeric_all
        if not (column == "previously_contacted" and selection["drop_previously_contacted"])
    ]
    features = categorical + primary_numeric
    train, test = split_train_test(frame, features)
    if "previously_contacted" not in train:
        train["previously_contacted"] = frame.loc[train.index, "previously_contacted"]
        test["previously_contacted"] = frame.loc[test.index, "previously_contacted"]
    train, test, means, stds = standardise_with_train_stats(train, test, numeric_all)
    metadata = _build_metadata(
        frame,
        rules,
        selection,
        categorical,
        primary_numeric,
        numeric_all,
        features,
        train,
        test,
        means,
        stds,
    )
    save_artifacts(output_dir, train, test, selection, metadata)
    return {
        "metadata": metadata,
        **selection,
        "raw": raw,
        "frame": frame,
        "train": train,
        "test": test,
    }


def design_matrices(
    train: pd.DataFrame,
    test: pd.DataFrame,
    metadata: dict[str, Any],
    include_history_flag: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create aligned dummy-variable design matrices for model fitting.

    Args:
        train: Processed training table.
        test: Processed test table.
        metadata: Feature, category, and reference-group settings.
        include_history_flag: Include the audit-only contact flag for sensitivity.

    Returns:
        Training and test predictor matrices with an intercept.
    """
    features = list(metadata["model_features"])
    categorical = list(metadata["categorical_features"])
    if include_history_flag and "previously_contacted" not in features:
        features.append("previously_contacted")
    tr = train[features].copy()
    te = test[features].copy()
    for col in categorical:
        levels = metadata["category_order"][col]
        tr[col] = pd.Categorical(tr[col].astype(str), categories=levels)
        te[col] = pd.Categorical(te[col].astype(str), categories=levels)
    xtr = pd.get_dummies(tr, columns=categorical, drop_first=True, dtype=float)
    xte = pd.get_dummies(te, columns=categorical, drop_first=True, dtype=float)
    xte = xte.reindex(columns=xtr.columns, fill_value=0)
    return (
        sm.add_constant(xtr.astype(float), has_constant="add"),
        sm.add_constant(xte.astype(float), has_constant="add"),
    )


def fit_logit(
    train: pd.DataFrame,
    test: pd.DataFrame,
    metadata: dict[str, Any],
    include_history_flag: bool = False,
) -> tuple[Any, pd.DataFrame]:
    """Fit logistic regression with robust HC1 covariance estimates.

    Args:
        train: Training data containing target and predictors.
        test: Test data used to build an aligned predictor matrix.
        metadata: Preparation and model feature settings.
        include_history_flag: Fit the optional sensitivity model.

    Returns:
        The fitted statsmodels result and test design matrix.
    """
    xtr, xte = design_matrices(train, test, metadata, include_history_flag=include_history_flag)
    result = sm.Logit(train[metadata["target"]].astype(float), xtr).fit(
        disp=False, maxiter=MAX_ITERATIONS, cov_type=ROBUST_COVARIANCE_TYPE
    )
    return result, xte
