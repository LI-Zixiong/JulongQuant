"""V3 walk-forward driver: dynamic-IC gate matrix (4 arms x 3 seeds x 3 folds).

Restores the walk-forward scheduler at its official path and adapts it to the
V3 configuration.  The old `backup/run_walkforward.py` cannot be used as-is: it
points at the retired `factor_panel_1500_54_ind.parquet`, uses the 54/88-factor
set, trains four models, hard-codes one seed and knows nothing about the gate.

Matrix (approved 2026-09-12, reconciled with V2 section 16 A4):

    arm       model      gate   folds        seeds
    D101-N    dlinear    off    W1/W2/W3     3
    D101-G    dlinear    on     W1/W2/W3     3
    L101-N    lightgbm   off    W1/W2/W3     3
    L101-G    lightgbm   on     W1/W2/W3     3

    4 arms x 3 seeds x 3 folds = 36 fits
    = 12 driver invocations (one invocation = one (arm, seed) over 3 folds)

Not in this matrix (deliberately): the 79f arms (V2 A3, deferred), W=126, the 5d
gate, forms B/C, and any extra model.  Feature set is the 101f library for both
models so that the N/G pair differs **only** by the gate.

Everything else (hyperparameters, split, portfolio, costs, target) is taken
verbatim from the production configuration in `scripts.experiment.run_experiment`
so that "the model and the rest of the pipeline are unchanged" is literal.

Usage:
    # plan only, no training
    python -m scripts.experiment.run_walkforward --dry-run

    # one fit: D101-G, first seed, fold W1
    python -m scripts.experiment.run_walkforward --arm D101-G --folds W1 --seeds 140503

    # one driver invocation: one arm, all seeds, all folds
    python -m scripts.experiment.run_walkforward --arm D101-G
"""
from __future__ import annotations


import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


from src.experiment.config import DynamicICConfig, ExperimentConfig
from src.experiment.runner import run_experiment, scan_span

from scripts.experiment.run_experiment import build_config as build_base_config

# -- Pre-registered walk-forward windows (half-open [start, end)) ----------

from src.config.paths import CURRENT_PANEL_PATH, dynamic_ic_cache_dir, experiment_dir
WINDOWS = {
    "W1": {"train": ("2015-06-01", "2021-06-01"),
           "valid": ("2021-06-01", "2022-12-01"),
           "test":  ("2022-12-01", "2024-06-01")},
    "W2": {"train": ("2016-06-01", "2022-06-01"),
           "valid": ("2022-06-01", "2023-12-01"),
           "test":  ("2023-12-01", "2025-06-01")},
    "W3": {"train": ("2017-06-01", "2023-06-01"),
           "valid": ("2023-06-01", "2024-12-01"),
           "test":  ("2024-12-01", "2026-06-01")},
}

ARMS = {
    "D101-N": {"model": "dlinear",  "gate": False},
    "D101-G": {"model": "dlinear",  "gate": True},
    "L101-N": {"model": "lightgbm", "gate": False},
    "L101-G": {"model": "lightgbm", "gate": True},
}

# Frozen for this matrix.  Any change invalidates a partially completed matrix,
# so these are part of the experiment definition, not a runtime knob.
SEEDS = (140503, 1713627, 20240115)

PANEL = str(CURRENT_PANEL_PATH)
END_DATE = "2026-09-04"
OUT_ROOT = str(experiment_dir("experiment_dynic_v3"))
CACHE_DIR = str(dynamic_ic_cache_dir())

# The 101f library: every panel F column except these five structural ones.
EXCLUDED_FACTORS = (
    "F055IND",                 # categorical industry code
    "F020LIMITUP_RECENCY",     # limit-up/down family
    "F046LIMITUP20",
    "F047LIMITDN20",
    "F048LIMITSTREAKUP",
)
GATE_CANDIDATES = ("F004BETA", "F010VALUE", "F013REV5", "F017IVOL", "F085SP_TTM")


def load_101_factors(panel_path: str | Path = PANEL) -> tuple[str, ...]:
    """The 101 continuous factors, derived from the panel's own schema."""
    schema = pq.ParquetFile(panel_path).schema_arrow.names
    factors = tuple(
        c for c in schema if c.startswith("F") and c not in EXCLUDED_FACTORS
    )
    if len(factors) != 101:
        raise ValueError(
            f"expected the 101f library, derived {len(factors)} from {panel_path}. "
            f"panel F columns={sum(1 for c in schema if c.startswith('F'))}, "
            f"excluded={sorted(EXCLUDED_FACTORS)}"
        )
    absent = [c for c in GATE_CANDIDATES if c not in factors]
    if absent:
        raise ValueError(
            f"gate candidate(s) {absent} are not in the 101f library, so the "
            "N/G pair would not be a matched pair."
        )
    return factors


def build_window_config(
    arm: str,
    seed: int,
    window: str,
    *,
    factors: tuple[str, ...],
    panel_path: str = PANEL,
    out_root: str = OUT_ROOT,
    sealed_test: bool = False,
    smoke: bool = False,
    n_scan_min: int | None = None,
    n_scan_step: int | None = None,
    n_scan_max: int | None = None,
) -> ExperimentConfig:
    """One (arm, seed, fold) configuration, built on the production defaults.

    ``n_scan_min``/``n_scan_step`` override the tree-arm n-tree scan grid.  The
    production default (300..N by 100) is a 28-point sweep; a coarser step keeps
    the same two-stage coarse+refine protection at a fraction of the cost, but it
    changes the selected ``best_n``, so it is a *calibre* change that must be
    applied to both arms of a pair and declared in the report.
    """
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; known arms are {sorted(ARMS)}")
    if window not in WINDOWS:
        raise ValueError(f"unknown window {window!r}; known are {sorted(WINDOWS)}")

    spec = ARMS[arm]
    win = WINDOWS[window]
    test = win["test"]
    if sealed_test:
        # Zero-width test window: the runner then produces no test predictions,
        # no test backtest and no test metrics at all.
        test = (test[0], test[0])

    base = build_base_config()
    cfg = replace(
        base,
        data_path=panel_path,
        end_date=END_DATE,
        feature_cols=factors,
        # Both models get the full 101f library so the N/G pair differs only by
        # the gate (the production defaults are 79f for dlinear / 95f for lgbm).
        model_feature_cols={
            "dlinear": factors,
            "lightgbm": factors,
        },
        model_names=(spec["model"],),
        seed=seed,
        date_boundaries=(
            win["train"][0], win["train"][1],
            win["valid"][0], win["valid"][1],
            test[0], test[1],
        ),
        output_dir=f"{out_root}/{arm}/{window}/seed{seed}",
        # Inside the output dir so parallel runs can never collide on a report.
        report_path=f"{out_root}/{arm}/{window}/seed{seed}/report.md",
    )
    if spec["gate"]:
        cfg = replace(cfg, dynamic_ic=DynamicICConfig(
            enabled=True,
            panel_path=panel_path,
            candidates=GATE_CANDIDATES,
            cache_dir=CACHE_DIR,
        ))
    if smoke:
        params = {k: dict(v) for k, v in (cfg.model_params or {}).items()}
        if "dlinear" in params:
            params["dlinear"]["epochs"] = 1
        if "lightgbm" in params:
            params["lightgbm"]["n_estimators"] = 400
        cfg = replace(cfg, model_params=params, n_scan_min=200, n_scan_step=100)
    if n_scan_min is not None:
        cfg = replace(cfg, n_scan_min=int(n_scan_min))
    if n_scan_step is not None:
        cfg = replace(cfg, n_scan_step=int(n_scan_step))
    if n_scan_max is not None:
        cfg = replace(cfg, n_scan_max=int(n_scan_max))
    params = {k: dict(v) for k, v in (cfg.model_params or {}).items()}
    if "lightgbm" in params:
        top = resolve_scan_top(cfg)
        configured = params["lightgbm"].get("n_estimators")
        if configured != top:
            print(f"[plan] lightgbm n_estimators {configured} -> {top} "
                  f"(derived from the scan top: trees above it are never scored)")
            params["lightgbm"]["n_estimators"] = top
            cfg = replace(cfg, model_params=params)
    return cfg


def resolve_scan_top(cfg: ExperimentConfig) -> int:
    """Upper end of the scan grid, in trees, for the configured tree count.

    Delegates to :func:`src.experiment.runner.scan_span` so the driver and the
    runner share one definition of the cap.  This value is the *source* of
    ``n_estimators`` rather than a cap layered on top of it: a cap that only
    shortened the scan left the extra trees trained and unscored (a 1000 cap over
    a 3000-tree fit wasted two thirds of every fit).
    """
    total = int((cfg.model_params or {}).get("lightgbm", {}).get("n_estimators", 0))
    return scan_span(cfg, total) if total > 0 else int(cfg.n_scan_max or 0)


def scan_grid(cfg: ExperimentConfig) -> list[int]:
    """The coarse n-tree grid ``_tabular_n_scan`` will sweep (refine points extra).

    Empty for torch arms: they have no tabular scan even though the base config
    still carries LightGBM params.
    """
    if not any(m in {"lightgbm", "xgboost"} for m in cfg.model_names):
        return []
    top = resolve_scan_top(cfg)
    if top <= 0:
        return []
    step = max(1, int(cfg.n_scan_step))
    return sorted({n for n in range(int(cfg.n_scan_min), top + 1, step)} | {top})


def _write_run_config(
    args: argparse.Namespace,
    seeds: list[int],
    folds: list[str],
    factors: tuple[str, ...],
    cfg: ExperimentConfig,
    grid: list[int],
) -> None:
    """Record the calibre knobs of this invocation next to the timing file.

    The per-cell run_manifest does not carry the n-scan grid, so without this a
    changed ``n_scan_step`` would leave no trace in the artifacts.  The cap and the
    tree count it derives belong here for the same reason: a ``--n-scan-max`` that
    silently shortened the scan while ``n_estimators`` stayed at its uncapped value
    was invisible in every recorded artifact.
    """
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    record = {
        "arm": args.arm,
        "model": ARMS[args.arm]["model"],
        "gate": ARMS[args.arm]["gate"],
        "seeds": seeds,
        "folds": folds,
        "features": len(factors),
        "panel": args.panel,
        "end_date": END_DATE,
        "sealed_test": args.sealed_test,
        "smoke": args.smoke,
        "n_scan_min": int(cfg.n_scan_min),
        "n_scan_step": int(cfg.n_scan_step),
        "n_scan_max": cfg.n_scan_max,
        "n_scan_top": resolve_scan_top(cfg),
        "lightgbm_n_estimators": (
            (cfg.model_params or {}).get("lightgbm", {}).get("n_estimators")
        ),
        "n_scan_grid": grid,
        "n_scan_points": len(grid),
        "n_scan_refine_levels": [int(cfg.n_scan_step) // 2, int(cfg.n_scan_step) // 4],
        "n_scan_production_default_step": 100,
        "n_scan_step_overridden": bool(
            args.n_scan_step is not None or args.n_scan_min is not None
        ),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    path = out_root / f"run_config_{args.arm}.json"
    history = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    if isinstance(history, dict):
        history = [history]
    history.append(record)
    path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[run-config] recorded -> {path}", flush=True)


def plan(arms: list[str], seeds: list[int], folds: list[str]) -> dict:
    fits = len(arms) * len(seeds) * len(folds)
    return {
        "arms": arms, "seeds": seeds, "folds": folds,
        "fits": fits,
        "driver_invocations": len(arms) * len(seeds),
        "note": "1 driver invocation = 1 (arm, seed) over its folds",
    }


def _stitch_oos(out_root: Path, arms: list[str], folds: list[str], seeds: list[int]) -> None:
    """Stitch test predictions across folds.

    Overlapping dates keep the **latest** fold (W3 > W2 > W1), matching the
    retired `backup/run_walkforward.py::_stitch_oos`.

    Three clarifications the closeout review asked for (S05.3), recorded here
    because the stitched series is what a "single executable NAV" would use:

    1. a day contributed by fold Wk uses a model whose train/valid selection was
       completed before that day, since each fold trains only on its own train
       window;
    2. the stitch is "concatenate predictions, then backtest once" - **not**
       separately initialised per-fold returns.  Positions therefore carry over
       fold boundaries and a rebalance happens on the seam date;
    3. costs and the seam date are those of the single continuous backtest, so a
       stitched NAV is only comparable to another stitched NAV produced the same
       way.  Turnover on seam dates is an artifact of relabelling, not a trade.
    """
    models = ("dlinear", "lightgbm")
    frames = []
    for arm in arms:
        for seed in seeds:
            for fold in folds:
                for model in models:
                    p = out_root / arm / fold / f"seed{seed}" / f"predictions_test_{model}.parquet"
                    if not p.exists():
                        continue
                    df = pd.read_parquet(p)
                    df["fold"] = fold
                    df["arm"] = arm
                    df["seed"] = seed
                    df["model"] = model
                    frames.append(df)
    if not frames:
        print("[stitch] no test predictions found; nothing to stitch")
        return
    all_df = pd.concat(frames, ignore_index=True)
    if all_df.empty:
        print(
            f"[stitch] every test prediction under {out_root} is EMPTY (0 rows).\n"
            "  That is the signature of a SEALED root: sealed runs never evaluate\n"
            "  test. Point --out-root at the --open-test output (default\n"
            "  <out-root>_test_opened) instead."
        )
        return
    all_df["time"] = pd.to_datetime(all_df["time"])
    rank = {fold: i for i, fold in enumerate(sorted(folds))}
    all_df["fold_rank"] = all_df["fold"].map(rank)
    # The dedup key MUST include arm and seed.  With only (time, stock_id, model)
    # the three seeds' series collapsed into one -- keep="last" silently retained
    # whichever seed happened to come last, so the "stitched" NAV was a mix of
    # seeds, not any single one of them.
    LATEST_KEY = ["arm", "seed", "time", "stock_id", "model"]
    latest = (
        all_df.sort_values(["arm", "seed", "time", "stock_id", "model", "fold_rank"])
        .drop_duplicates(LATEST_KEY, keep="last")
        .drop(columns=["fold_rank"])
    )
    # The arm set is part of the filename: stitching two arms in sequence used to
    # write the same path twice and silently drop the first arm's series.
    out = out_root / f"stitched_oos_latest_{'-'.join(sorted(arms))}.parquet"
    latest.to_parquet(out, index=False)
    per = latest.groupby(["arm", "seed"]).size()
    print(f"[stitch] {len(all_df):,} rows -> {len(latest):,} deduped -> {out}")
    print(f"[stitch] series kept: {len(per)} (arm x seed) with "
          f"{int(per.min()):,}-{int(per.max()):,} rows each; "
          f"dates {latest['time'].min().date()} .. {latest['time'].max().date()}")


def _find_torch_checkpoint(cell_dir: Path, model_name: str) -> Path:
    """The checkpoint a sealed run actually predicted with.

    Mirrors ``src/train/train_torch.py`` lines 1415-1440 exactly: the trainer
    reloads ``_best_composite.pt`` when it exists, else ``_best_icir.pt``, else
    the best-RMSE copy at ``{Class}.pt``.  Picking the bare ``{Class}.pt`` file
    instead is wrong whenever a composite/ICIR checkpoint exists -- verified on a
    real cell, where the bare file differed from the selected epoch-32 model and
    moved valid predictions by 1.3e-02.
    """
    model_dir = cell_dir / "models" / model_name
    if not model_dir.is_dir():
        raise FileNotFoundError(
            f"no saved model under {model_dir}; the sealed run for this cell is "
            "missing, so test cannot be opened from a checkpoint."
        )
    for suffix in ("_best_composite.pt", "_best_icir.pt"):
        candidates = sorted(model_dir.glob(f"*{suffix}"))
        if candidates:
            if len(candidates) > 1:
                raise FileNotFoundError(
                    f"ambiguous checkpoints in {model_dir}: "
                    f"{[p.name for p in candidates]}"
                )
            return candidates[0]
    bare = sorted(
        p for p in model_dir.glob("*.pt")
        if "_best_" not in p.name and "_epoch" not in p.name
    )
    if len(bare) != 1:
        raise FileNotFoundError(
            f"expected exactly one selected checkpoint in {model_dir}, found "
            f"{[p.name for p in bare]}"
        )
    return bare[0]


def _find_tabular_checkpoint(cell_dir: Path, model_name: str) -> Path:
    """The truncated booster a sealed tree run actually predicted with.

    ``runner._save_truncated_tabular_model`` writes ``<Class>_best<n>.txt`` at the
    ``best_n`` the valid n-scan chose, and predictions use that truncation.  The
    bare ``<Class>.txt`` is the *full-tree audit asset*, not what was predicted
    with -- opening from it would use the wrong number of trees.
    """
    model_dir = cell_dir / "models" / model_name
    if not model_dir.is_dir():
        raise FileNotFoundError(
            f"no saved model under {model_dir}; the sealed run for this cell is "
            "missing, so test cannot be opened from a checkpoint."
        )
    candidates = sorted(model_dir.glob("*_best[0-9]*.txt"))
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"expected exactly one truncated booster (*_best<n>.txt) in "
            f"{model_dir}, found {[p.name for p in candidates]}"
        )
    return candidates[0]


def _find_checkpoint(cell_dir: Path, model_name: str) -> Path:
    if model_name in {"lightgbm", "xgboost"}:
        return _find_tabular_checkpoint(cell_dir, model_name)
    return _find_torch_checkpoint(cell_dir, model_name)


def _progress(index: int, total: int, label: str, started: float,
              width: int = 26) -> None:
    """One-line, dependency-free progress bar (prints a new line each call)."""
    fraction = index / total if total else 0.0
    filled = int(width * fraction)
    bar = "#" * filled + "." * (width - filled)
    elapsed = time.perf_counter() - started
    eta = (elapsed / index) * (total - index) if index else 0.0
    print(f"[{bar}] {index}/{total} {fraction:6.1%}  {label}"
          f"  | elapsed {_hhmm(elapsed)}  ETA {_hhmm(eta)}", flush=True)


def _hhmm(seconds: float) -> str:
    minutes, sec = divmod(int(max(0.0, seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    return f"{minutes}m{sec:02d}s"


def _cell_state(cell_dir: Path) -> str:
    """``finished`` / ``partial`` / ``missing`` for one (arm, fold, seed) cell.

    The runner never clears ``output_dir`` (it only ``mkdir(exist_ok=True)``), so a
    cell interrupted mid-fit keeps stale checkpoints.  ``partial`` therefore has to
    be distinguishable from ``finished`` -- the marker is the manifest's
    ``finished_at``, which is only written when a fit runs to completion.
    """
    manifest = cell_dir / "run_manifest.json"
    if not manifest.exists():
        return "missing"
    try:
        meta = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "partial"
    return "finished" if meta.get("finished_at") else "partial"


def _newest_mtime(cell_dir: Path) -> float:
    newest = 0.0
    for path in cell_dir.rglob("*"):
        try:
            if path.is_file():
                newest = max(newest, path.stat().st_mtime)
        except OSError:
            continue
    return newest


def _resume_filter(
    args: argparse.Namespace, factors: tuple[str, ...], units: list[tuple[int, str]]
) -> list[tuple[int, str]]:
    """Drop already-finished cells; move interrupted ones aside so they rerun clean.

    A partial cell is *renamed* (never deleted) to ``<seed>__partial_<stamp>`` so
    its stale epoch checkpoints cannot be mistaken for the fresh run's, and so the
    old attempt stays inspectable.  ``_stitch_oos`` globs the exact
    ``seed<seed>`` directory name, so a renamed sibling is invisible to it.

    Safety gate: a "partial" cell that was written to seconds ago is almost
    certainly a fit that is *still running* in another process, and renaming it out
    from under that process would be destructive.  Refuse instead of guessing.
    """
    stamp = time.strftime("%Y%m%d_%H%M%S")
    now = time.time()
    kept: list[tuple[int, str]] = []
    skipped = 0
    moved: list[str] = []
    for seed, fold in units:
        cfg = build_window_config(
            args.arm, seed, fold, factors=factors, panel_path=args.panel,
            out_root=args.out_root, sealed_test=args.sealed_test, smoke=args.smoke,
            n_scan_min=args.n_scan_min, n_scan_step=args.n_scan_step,
            n_scan_max=args.n_scan_max,
        )
        cell = Path(cfg.output_dir)
        state = _cell_state(cell)
        if state == "finished":
            skipped += 1
            print(f"[resume] skip (finished): {cell}", flush=True)
            continue
        if state == "partial":
            age = now - _newest_mtime(cell)
            if age < args.resume_fresh_seconds:
                raise SystemExit(
                    f"[resume] REFUSING to touch {cell}: it is marked partial but "
                    f"was written {age:.0f}s ago (< --resume-fresh-seconds "
                    f"{args.resume_fresh_seconds}). Another run is probably still "
                    "writing this cell. Make sure no walkforward process is active, "
                    "then retry (or lower --resume-fresh-seconds)."
                )
            backup = cell.with_name(f"{cell.name}__partial_{stamp}")
            cell.rename(backup)
            moved.append(str(backup))
            print(f"[resume] partial cell moved aside -> {backup}", flush=True)
        kept.append((seed, fold))

    print(f"[resume] {skipped} finished (skipped), {len(kept)} to run, "
          f"{len(moved)} partial moved aside", flush=True)
    if not kept:
        print("[resume] nothing to do; every requested cell is already finished",
              flush=True)
    return kept


def _open_test(
    args: argparse.Namespace,
    factors: tuple[str, ...],
    seeds: list[int],
    folds: list[str],
    test_out_root: str,
) -> None:
    """Stage-3 test opening: predict test from each sealed cell's checkpoint.

    Training is skipped entirely (the runner loads the state_dict instead), so
    every frame/gate/feature decision below comes from the *same* code that
    trained the cell.  Output goes to a separate root so the sealed artifacts
    are never overwritten, and each cell asserts that the regenerated valid
    predictions are byte-identical to the sealed ones -- that assertion IS the
    proof that the opening uses the same pipeline.
    """
    model_name = ARMS[args.arm]["model"]
    sealed_root = Path(args.out_root)
    print(f"[open-test] arm={args.arm} model={model_name} seeds={seeds} "
          f"folds={folds}\n[open-test] sealed={sealed_root} -> opened={test_out_root}")

    openings = []
    for seed in seeds:
        for fold in folds:
            sealed_cell = sealed_root / args.arm / fold / f"seed{seed}"
            if not sealed_cell.is_dir():
                raise FileNotFoundError(
                    f"sealed cell {sealed_cell} does not exist; nothing to open."
                )
            checkpoint = _find_checkpoint(sealed_cell, model_name)

            cfg = build_window_config(
                args.arm, seed, fold, factors=factors, panel_path=args.panel,
                out_root=test_out_root, sealed_test=False, smoke=args.smoke,
                n_scan_min=args.n_scan_min, n_scan_step=args.n_scan_step,
            n_scan_max=args.n_scan_max,
            )
            cfg = replace(cfg, open_test_from_checkpoint=str(checkpoint))
            print(f"\n{'=' * 74}\n[open-test] [{args.arm}] seed={seed} fold={fold}\n"
                  f"  from {checkpoint}\n  -> {cfg.output_dir}\n{'=' * 74}")
            run_experiment(cfg)

            opened_cell = Path(cfg.output_dir)
            sealed_valid = sealed_cell / f"predictions_valid_{model_name}.parquet"
            opened_valid = opened_cell / f"predictions_valid_{model_name}.parquet"
            same, note = _same_predictions(sealed_valid, opened_valid)
            print(f"[open-test] valid side {'IDENTICAL' if same else 'DIFFERS'} "
                  f"({note})")
            if not same:
                raise SystemExit(
                    "open-test changed the valid side, so the opening did not "
                    f"reproduce the sealed pipeline ({sealed_valid} vs "
                    f"{opened_valid}, {note}). Test output is NOT trustworthy."
                )
            test_rows = int(len(pd.read_parquet(
                opened_cell / f"predictions_test_{model_name}.parquet")))
            print(f"[open-test] test rows opened: {test_rows:,}")
            openings.append({"arm": args.arm, "seed": seed, "fold": fold,
                             "checkpoint": str(checkpoint),
                             "valid_identical": same, "test_rows": test_rows,
                             "output_dir": cfg.output_dir})

    Path(test_out_root).mkdir(parents=True, exist_ok=True)
    record = Path(test_out_root) / f"open_test_{args.arm}.json"
    existing = json.loads(record.read_text(encoding="utf-8")) if record.exists() else []
    record.write_text(json.dumps(existing + openings, ensure_ascii=False, indent=2),
                      encoding="utf-8")
    print(f"\n[open-test done] {len(openings)} cell(s) -> {record}")


def _same_predictions(a: Path, b: Path) -> tuple[bool, str]:
    if not a.exists() or not b.exists():
        return False, f"missing file (sealed={a.exists()}, opened={b.exists()})"
    da = pd.read_parquet(a)
    db = pd.read_parquet(b)
    if len(da) != len(db):
        return False, f"row count {len(da)} vs {len(db)}"
    if list(da.columns) != list(db.columns):
        return False, "column list differs"
    keys = [c for c in ("time", "stock_id") if c in da.columns]
    if keys:
        da = da.sort_values(keys).reset_index(drop=True)
        db = db.sort_values(keys).reset_index(drop=True)
    diff = float(np.max(np.abs(
        da["y_pred"].to_numpy(dtype=np.float64)
        - db["y_pred"].to_numpy(dtype=np.float64)
    )))
    return diff == 0.0, f"max|dy_pred|={diff:.3e}, rows={len(da)}"


def main() -> None:
    ap = argparse.ArgumentParser(description="V3 dynamic-IC walk-forward driver")
    ap.add_argument("--arm", choices=sorted(ARMS), default=None,
                    help="one arm; omit to plan every arm")
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--folds", nargs="*", default=None,
                    help=f"subset of {sorted(WINDOWS)}")
    ap.add_argument("--panel", default=PANEL)
    ap.add_argument("--out-root", default=OUT_ROOT)
    ap.add_argument("--sealed-test", action="store_true",
                    help="run with a zero-width test window (isolation checks)")
    ap.add_argument("--open-test", action="store_true",
                    help="stage 3: predict test from each sealed cell's saved "
                         "checkpoint, into --test-out-root (never retrains, never "
                         "overwrites the sealed artifacts)")
    ap.add_argument("--test-out-root", default=None,
                    help="where --open-test writes (default: <out-root>_test_opened)")
    ap.add_argument("--smoke", action="store_true",
                    help="1 dlinear epoch / 400 lgbm trees, coarse n scan")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and stop")
    ap.add_argument("--stitch", action="store_true",
                    help="STITCH ONLY: concatenate the already-written test "
                         "predictions under --out-root and exit. It never trains; "
                         "point --out-root at the --open-test output")
    ap.add_argument("--resume", action="store_true",
                    help="skip cells whose run_manifest.json has finished_at "
                         "(already complete); move interrupted cells aside and "
                         "re-run only those")
    ap.add_argument("--resume-fresh-seconds", type=int, default=180,
                    help="refuse to move aside a partial cell written more "
                         "recently than this (guards against another live run)")
    ap.add_argument("--n-scan-step", type=int, default=None,
                    help="override the tree-arm n-tree scan grid step. Production "
                         "default is 100 (a 28-point sweep, 300..3000). A coarser "
                         "step keeps the coarse+refine protection at far lower "
                         "cost but CHANGES the selected best_n, so both arms of a "
                         "pair must use the same value and the report must declare it")
    ap.add_argument("--n-scan-min", type=int, default=None,
                    help="override the scan grid lower bound (default 300). Do not "
                         "raise it: the 2026-08-12 audit found the true peak below "
                         "the old 1500 endpoint")
    ap.add_argument("--n-scan-max", type=int, default=None,
                    help="upper end of the scan grid in trees (default = the "
                         "configured n_estimators). It is also DERIVED INTO "
                         "n_estimators, so capping the scan lowers the training "
                         "cost too and no tree is ever trained without being "
                         "scored. The grid top is always a scanned point, so a "
                         "best_n landing exactly on it means the peak may lie "
                         "above -- the run prints a warning when that happens")
    args = ap.parse_args()

    factors = load_101_factors(args.panel)
    arms = [args.arm] if args.arm else sorted(ARMS)
    seeds = args.seeds if args.seeds else list(SEEDS)
    folds = args.folds if args.folds else sorted(WINDOWS)
    unknown = [f for f in folds if f not in WINDOWS]
    if unknown:
        raise SystemExit(f"unknown fold(s) {unknown}; known are {sorted(WINDOWS)}")
    if args.open_test and args.sealed_test:
        raise SystemExit("--open-test and --sealed-test are mutually exclusive")
    if args.open_test and args.arm is None:
        raise SystemExit("--open-test needs an explicit --arm")
    if args.stitch:
        # Stitch is post-processing and must never train.  Before this guard the
        # flag was only consulted AFTER the fit loop, so `--arm X --stitch` silently
        # re-trained all nine fits of that arm into --out-root.
        if args.sealed_test:
            raise SystemExit(
                "--stitch and --sealed-test are mutually exclusive: sealed cells "
                "have empty test predictions, so there is nothing to stitch."
            )
        _stitch_oos(Path(args.out_root), arms, folds, seeds)
        return
    if args.dry_run or args.arm is None:
        info = plan(arms, seeds, folds)
        info["features"] = len(factors)
        info["panel"] = args.panel
        info["end_date"] = END_DATE
        info["sealed_test"] = args.sealed_test
        print(json.dumps(info, ensure_ascii=False, indent=2))
        if args.arm is None and not args.dry_run:
            print("\n(plan only: pass --arm <name> to run)")
        return

    out_root = Path(args.out_root)
    if args.open_test:
        if args.arm is None:
            raise SystemExit("--open-test needs an explicit --arm")
        if args.sealed_test:
            raise SystemExit("--open-test and --sealed-test are mutually exclusive")
        test_out_root = args.test_out_root or f"{args.out_root}_test_opened"
        _open_test(args, factors, seeds, folds, test_out_root)
        if args.stitch:
            _stitch_oos(Path(test_out_root), arms, folds, seeds)
        return

    print(f"arm={args.arm} model={ARMS[args.arm]['model']} "
          f"gate={ARMS[args.arm]['gate']} seeds={seeds} folds={folds} "
          f"features={len(factors)} sealed_test={args.sealed_test}")
    probe_cfg = build_window_config(
        args.arm, seeds[0], folds[0], factors=factors, panel_path=args.panel,
        out_root=args.out_root, sealed_test=args.sealed_test, smoke=args.smoke,
        n_scan_min=args.n_scan_min, n_scan_step=args.n_scan_step,
            n_scan_max=args.n_scan_max,
    )
    grid = scan_grid(probe_cfg)
    if grid:
        top = grid[-1]
        print(f"n_scan grid: min={probe_cfg.n_scan_min} step={probe_cfg.n_scan_step} "
              f"max={top} -> {len(grid)} coarse points {grid}, then refine at "
              f"step/2 and step/4 (<=4 extra points); "
              f"lightgbm n_estimators={top} (= scan top)")
    _write_run_config(args, seeds, folds, factors, probe_cfg, grid)
    units = [(seed, fold) for seed in seeds for fold in folds]
    run_started = time.perf_counter()

    if args.resume:
        units = _resume_filter(args, factors, units)

    print(f"[plan] {len(units)} fit(s) in this invocation; "
          f"started {time.strftime('%H:%M:%S')}", flush=True)
    timings = []
    for index, (seed, fold) in enumerate(units, start=1):
        cfg = build_window_config(
            args.arm, seed, fold, factors=factors, panel_path=args.panel,
            out_root=args.out_root, sealed_test=args.sealed_test, smoke=args.smoke,
            n_scan_min=args.n_scan_min, n_scan_step=args.n_scan_step,
            n_scan_max=args.n_scan_max,
        )
        _progress(index - 1, len(units), f"{args.arm} seed={seed} {fold} "
                  f"(starting)", run_started)
        print(f"\n{'=' * 74}\n[{args.arm}] fit {index}/{len(units)} "
              f"seed={seed} fold={fold} -> {cfg.output_dir}\n"
              f"  started {time.strftime('%H:%M:%S')}\n{'=' * 74}", flush=True)
        t0 = time.perf_counter()
        run_experiment(cfg)
        elapsed = time.perf_counter() - t0
        timings.append({"arm": args.arm, "seed": seed, "fold": fold,
                        "seconds": round(elapsed, 1),
                        "output_dir": cfg.output_dir})
        print(f"[timing] {args.arm} seed={seed} fold={fold}: {elapsed / 60:.2f} min")
        _progress(index, len(units),
                  f"{args.arm} seed={seed} {fold} done in {elapsed / 60:.1f} min",
                  run_started)

    out_root.mkdir(parents=True, exist_ok=True)
    timing_path = out_root / f"timing_{args.arm}.json"
    existing = []
    if timing_path.exists():
        existing = json.loads(timing_path.read_text(encoding="utf-8"))
    timing_path.write_text(
        json.dumps(existing + timings, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    total = sum(t["seconds"] for t in timings)
    print(f"\n[done] {len(timings)} fit(s), {total / 60:.1f} min total -> {timing_path}")

    if args.stitch:
        _stitch_oos(out_root, arms, folds, seeds)


if __name__ == "__main__":
    main()

