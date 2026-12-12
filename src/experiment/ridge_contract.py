"""Cv-Ridge 的部署契约：把权重、特征顺序、训练口径与数据指纹绑在一起。

线性模型的 checkpoint 就是一个系数向量，最容易出现"权重和特征顺序对不上、
换了面板没人发现"的静默漂移。这个模块生成契约，live 推理端做校验。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_ridge_contract(weights_path: Path, panel_path: Path) -> dict[str, object]:
    payload = json.loads(weights_path.read_text(encoding="utf-8"))
    features = tuple(payload["features"])
    coef = payload["coef"]
    if len(coef) != len(features):
        raise ValueError(
            f"coef length {len(coef)} != feature count {len(features)} in {weights_path}"
        )
    frame = pd.read_parquet(panel_path, columns=["time"])
    return {
        "model": "cv_ridge",
        "model_family": "ridge",
        "weights_file": weights_path.name,
        "weights_sha256": file_sha256(weights_path),
        "features": list(features),
        "n_features": len(features),
        "alpha": payload.get("alpha"),
        "train_start": payload.get("train_start"),
        "train_end": payload.get("train_end"),
        "train_rows": payload.get("train_rows"),
        "data_path": str(panel_path),
        "data_sha256": file_sha256(panel_path),
        "data_rows": int(len(frame)),
        "data_end": str(pd.read_parquet(panel_path, columns=["time"])["time"].max()),
    }


def write_ridge_contract(weights_path: Path, panel_path: Path, out_path: Path) -> dict[str, object]:
    contract = build_ridge_contract(weights_path, panel_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(contract, ensure_ascii=False, indent=2), encoding="utf-8")
    return contract


def validate_ridge_contract(weights_path: Path, contract_path: Path, columns: list[str]) -> dict[str, object]:
    payload = json.loads(weights_path.read_text(encoding="utf-8"))
    if not contract_path.exists():
        raise FileNotFoundError(
            f"missing ridge contract: {contract_path} (run temp/write_ridge_manifest.py)"
        )
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    if file_sha256(weights_path) != contract.get("weights_sha256"):
        raise ValueError("Ridge weights hash missing or mismatched")
    if tuple(payload["features"]) != tuple(contract["features"]):
        raise ValueError(
            "ridge weights feature order drifted from contract: "
            f"{len(payload['features'])} vs {len(contract['features'])}"
        )
    if len(payload["coef"]) != contract["n_features"]:
        raise ValueError(
            f"ridge coef length {len(payload['coef'])} != contract n_features {contract['n_features']}"
        )
    missing = [f for f in contract["features"] if f not in columns]
    if missing:
        raise ValueError(f"ridge features missing from prediction frame: {missing[:5]} (+{len(missing)-5})")
    return contract
