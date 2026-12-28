"""Policy: every dynamic-import call site in vibe_quant/ is modelled by the gate.

scripts/agents/swarm_check.py selects tests through the import graph. A module loaded by
directory scan or a computed name (pkgutil.iter_modules, importlib.import_module, __import__,
spec_from_file_location, spec_from_loader, importlib.reload) has no import edge, so each such
file must be a DIRECTORY_LOADERS loader or a LOADER_EXEMPTIONS entry with a reason. A new
loader otherwise reopens the gap the round-1/2 reviews found (rams.py, research sources);
the gate itself also runs the full suite while one is unmodelled.
"""

from __future__ import annotations

from pathlib import Path

from tests.unit.conftest import load_script

_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = _ROOT / "scripts" / "agents" / "swarm_check.py"
swarm_check = load_script("swarm_check", _SCRIPT)


def test_every_dynamic_import_site_is_modelled() -> None:
    sites = swarm_check.loader_call_sites(_ROOT)
    assert sites, "the scan found no call site at all: the regex is broken"
    assert swarm_check.unmodelled_loaders(_ROOT) == []
