"""Endpoint tests for POST /api/research/indicators/{name}/promote.

Promote a scaffolded ``proposed_<name>.py`` plugin to a
permanent ``<name>.py``. The git commit and ``bd remember`` steps are
monkeypatched so the suite never mutates the real repo. The file
move is real (it runs against a tmp ``PLUGINS_DIR``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from tests.unit.api.test_research_router import _seed_extraction, _seed_item
from vibe_quant.research import indicator_scaffold

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

    from fastapi.testclient import TestClient

    from vibe_quant.db.state_manager import StateManager

pytestmark = pytest.mark.usefixtures("_isolate_log_root", "_isolate_reddit_registry")


@pytest.fixture
def _stub_external(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[Path]:
    """Pin PLUGINS_DIR + stub git_commit_promotion + bd_remember + reload_plugins."""
    plugins = tmp_path / "plugins"
    plugins.mkdir()
    monkeypatch.setattr(indicator_scaffold, "PLUGINS_DIR", plugins)
    monkeypatch.setattr(
        indicator_scaffold,
        "git_commit_promotion",
        lambda _o, _n, *, name, repo_root=None: "f" * 40,
    )
    monkeypatch.setattr(
        indicator_scaffold,
        "bd_remember_indicator",
        lambda **_kw: (True, "saved"),
    )
    monkeypatch.setattr("vibe_quant.dsl.plugin_loader.reload_plugins", lambda: [])
    yield plugins


def _seed_scaffold(
    sm: StateManager, *, name: str, plugin_rel_path: str, url: str
) -> tuple[int, int]:
    """Insert item + extraction + scaffold row matching ``proposed_<name>.py``."""
    item_id = _seed_item(sm, external_id=f"ext-{name}", url=url)
    ext_id = _seed_extraction(sm, item_id)
    sm.upsert_indicator_scaffold(
        extraction_id=ext_id,
        idx=0,
        status="ok",
        plugin_path=plugin_rel_path,
        test_path=f"tests/test_proposed_{name.lower()}.py",
        commit_sha="a" * 40,
    )
    return item_id, ext_id


def _promote(research_client: TestClient, name: str) -> dict:
    resp = research_client.post(f"/api/research/indicators/{name}/promote")
    return {"status_code": resp.status_code, "body": resp.json()}


def test_promote_invalid_name_returns_400(
    research_client: TestClient,
) -> None:
    out = _promote(research_client, "lowercase")
    assert out["status_code"] == 400
    assert "lowercase" in out["body"]["detail"]


def test_promote_not_found_when_no_proposed_file(
    research_client: TestClient, _stub_external: Path
) -> None:
    out = _promote(research_client, "GHOST")
    assert out["status_code"] == 404


def test_promote_collision_when_target_already_exists(
    research_client: TestClient, _stub_external: Path
) -> None:
    (_stub_external / "proposed_demo.py").write_text('"""h"""\n')
    (_stub_external / "demo.py").write_text("# already promoted\n")

    out = _promote(research_client, "DEMO")
    assert out["status_code"] == 409
    # detail names the colliding file.
    assert "demo.py" in out["body"]["detail"]
    # Both files still on disk — no write/delete happened.
    assert (_stub_external / "proposed_demo.py").exists()
    assert (_stub_external / "demo.py").exists()


# ---------- ok (happy path) ----------


def test_promote_happy_path_renames_strips_header_and_commits(
    research_client: TestClient, sm: StateManager, _stub_external: Path
) -> None:
    src = '"""AUTO-GENERATED FROM EXTRACTION 1 ON 2026-01-01 — review."""\n\nX = 1\n'
    (_stub_external / "proposed_demo.py").write_text(src)
    _seed_scaffold(
        sm,
        name="DEMO",
        plugin_rel_path="vibe_quant/dsl/plugins/proposed_demo.py",
        url="https://reddit.com/r/x/demo",
    )

    out = _promote(research_client, "DEMO")
    assert out["body"]["status"] == "ok"
    assert out["body"]["name"] == "DEMO"
    assert out["body"]["commit_sha"] == "f" * 40
    assert out["body"]["bd_remember_ok"] is True
    # Path is repo-relative or absolute — just check the basename lands.
    assert out["body"]["plugin_path"].endswith("demo.py")
    assert not out["body"]["plugin_path"].endswith("proposed_demo.py")

    # File system effects: old gone, new present with header stripped.
    assert not (_stub_external / "proposed_demo.py").exists()
    new_text = (_stub_external / "demo.py").read_text()
    assert "AUTO-GENERATED" not in new_text
    assert "X = 1" in new_text


def test_promote_happy_path_invokes_bd_with_extraction_provenance(
    research_client: TestClient,
    sm: StateManager,
    _stub_external: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The scaffold row's extraction_id + research item URL flow into bd remember."""
    (_stub_external / "proposed_demo.py").write_text('"""h"""\n')
    _, ext_id = _seed_scaffold(
        sm,
        name="DEMO",
        plugin_rel_path="vibe_quant/dsl/plugins/proposed_demo.py",
        url="https://example.com/post/123",
    )

    captured: dict[str, object] = {}

    def fake_bd(**kwargs):
        captured.update(kwargs)
        return True, "saved"

    monkeypatch.setattr(indicator_scaffold, "bd_remember_indicator", fake_bd)

    out = _promote(research_client, "DEMO")
    assert out["body"]["status"] == "ok"
    assert captured["name"] == "DEMO"
    assert captured["extraction_id"] == ext_id
    assert captured["source_url"] == "https://example.com/post/123"


def test_promote_happy_path_when_no_provenance_still_promotes(
    research_client: TestClient, _stub_external: Path
) -> None:
    """No scaffold row matching the file — promote runs, bd gets None provenance."""
    (_stub_external / "proposed_orphan.py").write_text('"""h"""\nA = 1\n')

    out = _promote(research_client, "ORPHAN")
    assert out["body"]["status"] == "ok"
    assert (_stub_external / "orphan.py").exists()
    assert not (_stub_external / "proposed_orphan.py").exists()


def test_promote_commit_failure_rolls_back_new_file(
    research_client: TestClient,
    sm: StateManager,
    _stub_external: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vibe_quant.research.indicator_scaffold import PromoteError

    (_stub_external / "proposed_demo.py").write_text('"""h"""\n')

    def fail(*_a, **_kw):
        raise PromoteError("commit_failed", "pre-commit nope")

    monkeypatch.setattr(indicator_scaffold, "git_commit_promotion", fail)

    out = _promote(research_client, "DEMO")
    assert out["status_code"] == 500
    assert "nope" in (out["body"].get("detail") or "")
    # Rolled back: new file is gone.
    assert not (_stub_external / "demo.py").exists()


def test_promote_bd_failure_is_non_fatal_status_still_ok(
    research_client: TestClient,
    sm: StateManager,
    _stub_external: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (_stub_external / "proposed_demo.py").write_text('"""h"""\n')
    monkeypatch.setattr(
        indicator_scaffold,
        "bd_remember_indicator",
        lambda **_kw: (False, "bd not on PATH"),
    )

    out = _promote(research_client, "DEMO")
    assert out["body"]["status"] == "ok"
    assert out["body"]["bd_remember_ok"] is False
    assert "PATH" in (out["body"].get("bd_remember_output") or "")
