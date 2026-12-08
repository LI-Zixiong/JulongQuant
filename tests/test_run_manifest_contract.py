"""run_manifest contract: data hash, ordered features, mapping, predictions."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from src.experiment.manifest import (
    add_industry_contract,
    add_prediction_contract,
    build_run_contract,
    file_sha256,
    fingerprint_parquet,
)


def _panel(tmp_path: Path) -> Path:
    path = tmp_path / "panel.parquet"
    pd.DataFrame(
        {
            "time": pd.to_datetime(["2024-01-02", "2024-01-02", "2024-01-03", "2024-01-03"]),
            "stock_id": ["000001", "000002", "000001", "000002"],
            "F001": [1.0, 2.0, 3.0, 4.0],
            "5d_next_raw": [0.01, 0.02, 0.03, 0.04],
        }
    ).to_parquet(path, index=False)
    return path


def test_file_sha256_matches_hashlib(tmp_path: Path) -> None:
    path = tmp_path / "blob.bin"
    path.write_bytes(b"julong")
    assert file_sha256(path) == hashlib.sha256(b"julong").hexdigest()


def test_fingerprint_parquet_reports_shape_and_span(tmp_path: Path) -> None:
    fp = fingerprint_parquet(_panel(tmp_path))
    assert fp["rows"] == 4
    assert fp["n_dates"] == 2
    assert fp["n_stocks"] == 2
    assert fp["date_min"].startswith("2024-01-02")
    assert fp["date_max"].startswith("2024-01-03")
    assert len(fp["sha256"]) == 64


def test_contract_keeps_feature_order_per_model(tmp_path: Path) -> None:
    contract = build_run_contract(
        data_path=_panel(tmp_path),
        features={"dlinear": ["F001", "5d_next_raw"], "lightgbm": ["5d_next_raw", "F001"]},
        strategy={"top_n": 50, "seed": 140503},
    )
    assert contract["features"]["dlinear"] == ["F001", "5d_next_raw"]
    assert contract["features"]["lightgbm"] == ["5d_next_raw", "F001"]
    assert contract["feature_counts"] == {"dlinear": 2, "lightgbm": 2}
    assert contract["data"]["rows"] == 4
    assert contract["strategy"]["top_n"] == 50


def test_contract_copies_feature_lists(tmp_path: Path) -> None:
    cols = ["F001"]
    contract = build_run_contract(data_path=_panel(tmp_path), features={"dlinear": cols}, strategy={})
    cols.append("F002")
    assert contract["features"]["dlinear"] == ["F001"]


def test_industry_contract_hashes_mapping(tmp_path: Path) -> None:
    path = tmp_path / "industry_mapping.json"
    path.write_text(json.dumps({"n_industries": 2, "ind_rank": 8, "id_to_code": {"1": "A", "2": "B"}}))
    contract = add_industry_contract({}, path)
    assert contract["industry_mapping"]["n_ids"] == 2
    assert contract["industry_mapping"]["ind_rank"] == 8
    assert len(contract["industry_mapping"]["sha256"]) == 64


def test_industry_contract_missing_file_is_explicit(tmp_path: Path) -> None:
    contract = add_industry_contract({}, tmp_path / "absent.json")
    assert contract["industry_mapping"]["exists"] is False


def test_prediction_contract_hashes_each_model(tmp_path: Path) -> None:
    pred = tmp_path / "predictions_test_dlinear.parquet"
    pd.DataFrame({"time": pd.to_datetime(["2024-01-02", "2024-01-03"]),
                  "stock_id": ["000001", "000001"], "y_pred": [0.1, 0.2]}).to_parquet(pred, index=False)
    contract = add_prediction_contract({}, {"dlinear": pred, "absent": tmp_path / "nope.parquet"})
    assert set(contract["predictions"]) == {"dlinear"}
    assert contract["predictions"]["dlinear"]["rows"] == 2
    assert len(contract["predictions"]["dlinear"]["sha256"]) == 64
