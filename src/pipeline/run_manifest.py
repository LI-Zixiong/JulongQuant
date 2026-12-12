"""Provenance record and publish gate for one daily update.

A daily run touches the live store, model predictions, two ledgers and the
published website.  When one of those steps silently lags, consumers keep
serving yesterday's numbers without any signal.  This module records what the
run actually produced and refuses to call the publication healthy when the
website is behind the store watermark.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MANIFEST_DIR = PROJECT_ROOT / "reports" / "monitor"

WEBSITE_JSON = (
    "market_data.json",
    "portfolio_flash_data.json",
    "portfolio_pro_data.json",
)


class WebsiteStaleError(RuntimeError):
    """Published website data does not reach the latest committed trading day."""


def sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit(repo_root: Path = PROJECT_ROOT) -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, capture_output=True,
            text=True, check=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return out.stdout.strip() or "unknown"


def _read_json(path: Path) -> Mapping[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def website_as_of(path: Path) -> str | None:
    payload = _read_json(path)
    if not payload:
        return None
    latest = payload.get("latest")
    if isinstance(latest, Mapping) and latest.get("date"):
        return str(latest["date"])
    rows = payload.get("data")
    if isinstance(rows, Sequence) and rows:
        last = rows[-1]
        if isinstance(last, Mapping) and last.get("date"):
            return str(last["date"])
    return None


def website_state(website_dir: Path) -> dict[str, dict[str, Any]]:
    files: dict[str, dict[str, Any]] = {}
    for name in WEBSITE_JSON:
        path = website_dir / name
        files[name] = {
            "sha256": sha256_file(path),
            "as_of": website_as_of(path),
            "mtime": (datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
                      .isoformat() if path.exists() else None),
        }
    return files


def assert_website_fresh(website_dir: Path, expected_date: pd.Timestamp) -> None:
    expected = pd.Timestamp(expected_date).normalize()
    stale: list[str] = []
    for name, info in website_state(website_dir).items():
        as_of = info["as_of"]
        if as_of is None:
            stale.append(f"{name}: missing or unreadable")
            continue
        if pd.Timestamp(as_of).normalize() != expected:
            stale.append(f"{name}: latest {as_of} != {expected.date()}")
    if stale:
        raise WebsiteStaleError(
            "website data is stale after postprocess: " + "; ".join(stale)
            + ". Rerun the postprocess step before serving the page."
        )


def build_run_manifest(
    *,
    store_root: Path,
    exp_dir: Path,
    config_path: Path,
    website_dir: Path,
    expected_date: pd.Timestamp,
    started_at: datetime,
    finished_at: datetime,
    coverage: Mapping[str, Mapping[str, Any]],
    generation: int | None,
    watermarks: Mapping[str, Any],
    postprocess_ok: bool,
    error: str | None = None,
) -> dict[str, Any]:
    return {
        "end_date": pd.Timestamp(expected_date).strftime("%Y-%m-%d"),
        "started_at": started_at.astimezone(timezone.utc).isoformat(),
        "finished_at": finished_at.astimezone(timezone.utc).isoformat(),
        "commit": git_commit(),
        "config": {"path": str(config_path), "sha256": sha256_file(config_path)},
        "store": {"root": str(store_root), "generation": generation,
                  "watermarks": dict(watermarks)},
        "exp_dir": str(exp_dir),
        "coverage": {name: dict(info) for name, info in coverage.items()},
        "website": website_state(website_dir),
        "status": "ok" if postprocess_ok and error is None else "failed",
        "error": error,
    }


def write_manifest(payload: Mapping[str, Any], directory: Path = MANIFEST_DIR) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"run_manifest_{payload['end_date']}.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
    return path
