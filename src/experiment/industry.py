"""Industry code to contiguous id mapping.

The mapping is fit on the training split only: an industry that never appears in
train gets id 0 (``UNKNOWN_ID``) in valid/test/live, so the model never sees a
category it could not have learned an embedding (or a tree category) for.
"""

from __future__ import annotations

import pandas as pd

INDUSTRY_COL = "industry_sw"
INDUSTRY_ID_COL = "industry_id"
UNKNOWN_ID = 0


def build_industry_mapping(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    *,
    col: str = INDUSTRY_COL,
) -> tuple[dict[int, int], int, dict[str, dict[str, float]]]:
    """Return ``(ind_to_id, n_ids, coverage)`` fit on ``train_df`` only."""
    train_values = train_df[col].dropna().astype(int)
    if train_values.empty:
        return {}, 0, {}

    unique_ind = sorted(int(v) for v in train_values.unique())
    ind_to_id = {value: i + 1 for i, value in enumerate(unique_ind)}

    coverage: dict[str, dict[str, float]] = {}
    for name, df in (("train", train_df), ("valid", valid_df), ("test", test_df)):
        if df is None or col not in df.columns:
            continue
        values = df[col].dropna().astype(int)
        unseen = int((~values.isin(unique_ind)).sum())
        coverage[name] = {
            "rows": int(len(values)),
            "unseen": unseen,
            "unseen_ratio": (unseen / len(values)) if len(values) else 0.0,
        }
    return ind_to_id, len(unique_ind) + 1, coverage


def apply_industry_ids(
    df: pd.DataFrame,
    ind_to_id: dict[int, int],
    *,
    col: str = INDUSTRY_COL,
    out_col: str = INDUSTRY_ID_COL,
) -> pd.DataFrame:
    """Map ``col`` to ids in place; NaN and unseen industries become UNKNOWN_ID."""
    df[out_col] = (
        df[col].fillna(-1).astype(int).map(ind_to_id).fillna(UNKNOWN_ID).astype("int64")
    )
    return df


def describe_industry_coverage(
    model_name: str,
    coverage: dict[str, dict[str, float]],
) -> str:
    parts = [
        f"{name}={values['unseen']}/{values['rows']}({values['unseen_ratio']:.4%})"
        for name, values in coverage.items()
        if name != "train"
    ]
    return f"  [{model_name}] industries unseen in train → UNKNOWN: " + ", ".join(parts)
