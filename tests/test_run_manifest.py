from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from src.pipeline import run_manifest as RM
from src.pipeline.run_manifest import WebsiteStaleError, assert_website_fresh
from scripts.dataset import daily_update as DU


def _write_payload(website: Path, name: str, latest: str) -> None:
    website.mkdir(parents=True, exist_ok=True)
    payload = {"latest": {"date": latest, "nav": 1.0}, "data": []}
    (website / name).write_text(json.dumps(payload), encoding="utf-8")


@pytest.fixture()
def website(tmp_path: Path) -> Path:
    site = tmp_path / "website"
    for name in RM.WEBSITE_JSON:
        _write_payload(site, name, "2026-12-11")
    return site


def test_website_fresh_passes_when_all_files_match(website: Path) -> None:
    assert_website_fresh(website, pd.Timestamp("2026-12-11"))


def test_website_fresh_reports_each_stale_file(website: Path) -> None:
    _write_payload(website, "portfolio_pro_data.json", "2026-12-10")
    with pytest.raises(WebsiteStaleError) as exc:
        assert_website_fresh(website, pd.Timestamp("2026-12-11"))
    assert "portfolio_pro_data.json: latest 2026-12-10 != 2026-12-11" in str(exc.value)


def test_website_fresh_reports_missing_files(tmp_path: Path) -> None:
    with pytest.raises(WebsiteStaleError) as exc:
        assert_website_fresh(tmp_path / "empty", pd.Timestamp("2026-12-11"))
    assert "missing or unreadable" in str(exc.value)


def _fake_store() -> SimpleNamespace:
    return SimpleNamespace(
        root=Path("dataset/cache/live"),
        latest_date=lambda dataset: pd.Timestamp("2026-12-11"),
        pointer=lambda: SimpleNamespace(generation=72),
    )


def test_finalize_publish_writes_ok_manifest(website: Path, tmp_path: Path,
                                             monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_write(payload: dict, directory: Path | None = None) -> Path:
        captured.update(payload)
        return tmp_path / "run_manifest.json"

    monkeypatch.setattr(RM, "write_manifest", fake_write)
    monkeypatch.setattr(
        DU, "load_live_strategy",
        lambda: SimpleNamespace(outputs=SimpleNamespace(website_dir=str(website))),
    )
    path = DU._finalize_publish(
        _fake_store(), Path("dataset/output/experiment_888"),
        started_at=pd.Timestamp("2026-12-11T09:00:00Z").to_pydatetime(),
        coverage_info={"first_date": pd.Timestamp("2026-12-11"),
                       "last_date": pd.Timestamp("2026-12-11")},
        coverage_models=("cv_ridge", "gdcn"),
        postprocess_ok=True,
    )
    assert path.name == "run_manifest.json"
    assert captured["status"] == "ok"
    assert captured["store"]["generation"] == 72
    assert captured["coverage"]["gdcn"]["last_date"] == "2026-12-11"
    assert captured["website"]["portfolio_flash_data.json"]["as_of"] == "2026-12-11"


def test_finalize_publish_fails_on_stale_website(website: Path,
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    _write_payload(website, "portfolio_flash_data.json", "2026-12-10")
    captured: dict[str, object] = {}
    monkeypatch.setattr(
        RM, "write_manifest",
        lambda payload, directory=None: captured.update(payload) or Path("x.json"),
    )
    monkeypatch.setattr(
        DU, "load_live_strategy",
        lambda: SimpleNamespace(outputs=SimpleNamespace(website_dir=str(website))),
    )
    with pytest.raises(RuntimeError) as exc:
        DU._finalize_publish(
            _fake_store(), Path("dataset/output/experiment_888"),
            started_at=pd.Timestamp("2026-12-11T09:00:00Z").to_pydatetime(),
            coverage_info=None, coverage_models=(), postprocess_ok=True,
        )
    assert "stale" in str(exc.value)
    assert captured["status"] == "failed"
    assert "portfolio_flash_data.json" in str(captured["error"])


def test_finalize_publish_records_postprocess_error(website: Path,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}
    monkeypatch.setattr(
        RM, "write_manifest",
        lambda payload, directory=None: captured.update(payload) or Path("x.json"),
    )
    monkeypatch.setattr(
        DU, "load_live_strategy",
        lambda: SimpleNamespace(outputs=SimpleNamespace(website_dir=str(website))),
    )
    with pytest.raises(RuntimeError):
        DU._finalize_publish(
            _fake_store(), Path("dataset/output/experiment_888"),
            started_at=pd.Timestamp("2026-12-11T09:00:00Z").to_pydatetime(),
            coverage_info=None, coverage_models=(), postprocess_ok=False,
            error="ledger failed",
        )
    assert captured["status"] == "failed"
    assert captured["error"] == "ledger failed"
