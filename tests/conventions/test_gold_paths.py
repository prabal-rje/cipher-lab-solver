"""No string constant on the fitting side names a gold key or a gold reading."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUITE = ROOT / "benchmarks" / "paper_suite"
_GOLD_FRAGMENTS = (
    "witness_key",
    "audit.json",
    "reading_pr20",
    "validation.tsv",
    "key.json",
    "copiale-deciphered",
    "corrected-latin-translation",
    "public_exact_alignment",
    "decryption",
    "r5635.md",
    "reading.md",
    "key_extra",
    "token_audit",
    "reading_edition",
    "kauderbach1754/cipher/",
    "cipher-ceva1632-cyphersolver",
    "plaintext",
)


def gold_constants(source: str) -> list[str]:
    """Return the string constants that contain a gold path fragment."""
    found: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            lowered = node.value.lower()
            found.extend(f for f in _GOLD_FRAGMENTS if f in lowered)
    return found


def test_planted_gold_paths_are_found() -> None:
    planted = 'A = "decode-groupb/nunzio_1736/witness_key/k.txt"\nB = "z408.py"\nC = "PLAINTEXT"\n'
    assert gold_constants(planted) == ["witness_key", "plaintext"]


def test_no_gold_paths_on_the_fitting_side() -> None:
    found = {
        str(path.relative_to(ROOT)): hits
        for path in sorted(SUITE.rglob("*.py"))
        if (hits := gold_constants(path.read_text("utf-8")))
    }
    assert found == {}
