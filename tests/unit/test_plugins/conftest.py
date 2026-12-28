"""Shared fixtures for the indicator plugin tests."""

from __future__ import annotations

import pytest

from vibe_quant.dsl.prefix_memo import MEMO


@pytest.fixture(autouse=True)
def _clean_memo() -> object:
    MEMO.clear()
    yield
    MEMO.clear()
