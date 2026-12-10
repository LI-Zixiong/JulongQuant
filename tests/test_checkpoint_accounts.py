"""Checkpoint tags must follow the strategy config, not a hardcoded list."""
from __future__ import annotations

import json

import pytest

from scripts.dataset import live_predict as lp


def _write(tmp_path, accounts):
    path = tmp_path / "strategy.json"
    path.write_text(json.dumps({"accounts": accounts}), encoding="utf-8")
    return path


def test_tags_follow_strategy_config(tmp_path, monkeypatch):
    path = _write(tmp_path, {
        "JLQ-4.1-Flash": {"models": ["cv_ridge", "gdcn"]},
        "JLQ-4.1-Pro": {"models": ["lgbm_new", "dlin_micro12", "cv_ridge", "gdcn"]},
    })
    monkeypatch.setenv("JULONG_STRATEGY_CONFIG", str(path))
    got = lp.checkpoint_accounts()
    assert got["flash"] == ("cv_ridge", "gdcn")
    assert got["pro"] == ("lgbm_new", "dlin_micro12", "cv_ridge", "gdcn")


def test_unknown_model_raises(tmp_path, monkeypatch):
    path = _write(tmp_path, {"JLQ-4.1-Pro": {"models": ["not_a_model"]}})
    monkeypatch.setenv("JULONG_STRATEGY_CONFIG", str(path))
    with pytest.raises(KeyError, match="not_a_model"):
        lp.checkpoint_accounts()


def test_account_without_models_raises(tmp_path, monkeypatch):
    path = _write(tmp_path, {"JLQ-4.1-Flash": {"models": []}})
    monkeypatch.setenv("JULONG_STRATEGY_CONFIG", str(path))
    with pytest.raises(ValueError, match="no models"):
        lp.checkpoint_accounts()
