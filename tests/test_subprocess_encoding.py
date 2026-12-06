"""The CLI writes UTF-8; any test that reads it back must say so.

This is not a style rule. `subprocess.run(..., text=True)` with no `encoding`
decodes with `locale.getpreferredencoding(False)`. On the GitHub Windows runner
that is cp1252, so the UTF-8 bytes of 部署目录 arrive as éƒ¨ç½² and every
assertion about Chinese output fails there while passing on a UTF-8 workstation.

That is exactly what happened: tests/test_graveyard.py's CLI test was added,
went green locally, and failed on both Windows CI jobs in the 0.3.0 push.

A local run cannot catch it because the local locale is UTF-8. This test reads
the source instead.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# Calls that decode subprocess output into str and must therefore name the codec.
_TEXT_CALL = re.compile(r"subprocess\.run\(", re.S)


def _test_files() -> list[Path]:
    # Skip this file: it quotes `subprocess.run(` in prose, which the block
    # scanner would read as a call. Easier than making the scanner understand
    # docstrings, and the file contains no real subprocess call to check.
    return [p for p in sorted((REPO / "tests").glob("*.py")) if p.name != Path(__file__).name]


def _call_blocks(source: str) -> list[str]:
    """Split the source into parenthesised argument blocks for subprocess.run."""
    blocks: list[str] = []
    for match in _TEXT_CALL.finditer(source):
        depth = 0
        start = match.end() - 1
        for i in range(start, len(source)):
            char = source[i]
            if char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0:
                    blocks.append(source[start : i + 1])
                    break
    return blocks


def test_every_text_subprocess_names_its_encoding() -> None:
    offenders: list[str] = []
    for path in _test_files():
        source = path.read_text(encoding="utf-8")
        for block in _call_blocks(source):
            has_text = re.search(r"\btext\s*=\s*True", block)
            # capture_output without text= returns bytes and needs no codec.
            if has_text and "encoding=" not in block:
                line = source[: source.find(block)].count("\n") + 1
                offenders.append(f"{path.name}:{line}")

    assert offenders == [], (
        "these subprocess.run calls decode with the platform locale, which is "
        "cp1252 on the Windows CI runner; add encoding='utf-8':\n  " + "\n  ".join(offenders)
    )
