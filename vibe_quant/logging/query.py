"""Run-id validation for event log file paths."""

from __future__ import annotations

import re

_SAFE_RUN_ID = re.compile(r"^[a-zA-Z0-9_\-]+$")


def _validate_run_id(run_id: str) -> None:
    """Validate run_id is safe for use in file paths and queries."""
    if not _SAFE_RUN_ID.match(run_id):
        msg = f"Invalid run_id: must be alphanumeric/hyphens/underscores, got '{run_id}'"
        raise ValueError(msg)
