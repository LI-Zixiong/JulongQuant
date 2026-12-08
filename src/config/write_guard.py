"""Write guards for production artifacts.

Only three trees are hard-frozen: the production experiment
``dataset/output/experiment_888``, the committed live-store generations and the
raw inputs under ``dataset/input``.  Everything else (the ``dataset/processed``
panels, dated experiment directories, published ledgers) is writable, because
the daily chain and the rebuild scripts legitimately overwrite their own
outputs there.

The daily chain (``scripts/dataset/daily_update.py``, the ledger writer in
``src/backtest/live_account.py``) passes ``allow=True``: it *is* the authorized
production writer.  Manual rebuild entrypoints keep the guard so a forgotten
output path cannot land on the frozen production state.

Opt in for one command when a deliberate write into a frozen tree is needed::

    JULONG_ALLOW_PROTECTED_WRITE=1 python -m scripts.dataset.build_base_panel
"""

from __future__ import annotations

import os
from pathlib import Path

from src.config.paths import INPUT, LIVE, OUTPUT, V2

REPO_ROOT = Path(__file__).resolve().parents[2]
ALLOW_ENV_VAR = "JULONG_ALLOW_PROTECTED_WRITE"

EXPERIMENT_888 = OUTPUT / "experiment_888"
LIVE_GENERATIONS = LIVE / "generations"

ALWAYS_PROTECTED_DIRS: tuple[Path, ...] = (
    EXPERIMENT_888,
    LIVE_GENERATIONS,
    INPUT,
)


def _relative(path: Path) -> Path:
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT)
    except ValueError:
        return resolved


def _is_within(path: Path, root: Path) -> bool:
    try:
        _relative(path).relative_to(root)
    except ValueError:
        return False
    return True


def _override_enabled() -> bool:
    return os.environ.get(ALLOW_ENV_VAR, "") == "1"


def guard_write(path: str | Path, *, purpose: str = "", allow: bool = False) -> Path:
    """Reject writes that would touch frozen production artifacts.

    Returns the path unchanged so callers can wrap their save statements.
    """
    target = Path(path)
    reason: str | None = None

    for root in ALWAYS_PROTECTED_DIRS:
        if _is_within(target, root):
            reason = f"it lives under the protected tree {root.as_posix()}"
            break

    if reason is None or allow:
        return target

    if _override_enabled():
        print(
            f"[WRITE-GUARD] allowed protected write: {_relative(target).as_posix()} "
            f"({purpose or 'no purpose given'}) via {ALLOW_ENV_VAR}=1",
            flush=True,
        )
        return target

    raise PermissionError(
        f"write_guard: refusing to write {_relative(target).as_posix()} "
        f"({purpose or 'no purpose given'}) because {reason}. "
        "Write to a new dated path instead, or re-run the command with "
        f"{ALLOW_ENV_VAR}=1 when the production refresh is intentional."
    )


def guard_writes(paths: list[str | Path], *, purpose: str = "") -> None:
    for path in paths:
        guard_write(path, purpose=purpose)
