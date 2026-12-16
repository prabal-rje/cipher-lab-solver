"""Verify the published measurements without a GPU or an external corpus."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPLAY = ROOT / "replication" / "scripts" / "replay_saved.py"


def test_saved_replay_rebuilds_every_claim(tmp_path: Path) -> None:
    """Run the release command outside the checkout and compare both JSON exports."""
    out = tmp_path / "results"
    result = subprocess.run(
        [sys.executable, str(REPLAY), "--tables-only", "--out-dir", str(out)],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=True,
        timeout=120,
    )
    saved = ROOT / "replication" / "output" / "unified-v2-export"
    for name in ("paper_numbers_unified_v2.json", "claim_to_receipt_crosswalk.json"):
        assert json.loads((out / name).read_text()) == json.loads((saved / name).read_text())
    assert "524 inputs across eight groups" in result.stdout
    assert "97 claims" in result.stdout
    assert len(list((out / "tables").glob("table*.tex"))) == 6
