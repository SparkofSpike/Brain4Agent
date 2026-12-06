"""The commit guard must actually guard, including inside its own allowlist.

D-042's lesson was that a green test which never reaches the code it claims to
test proves nothing. So these tests do two things: they assert the shipped
behaviour, and one of them fails if ALLOW ever regresses to a whole-file skip.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from tools.check_no_local_context import ALLOW, ROOT, RULES, SELF, scan  # noqa: E402


def _leak() -> str:
    """A machine-local path, assembled so this file does not match itself."""
    return "see " + "C:" + "\\" + "Users" + "\\" + "someone" + "\\" + "secret.txt"


def test_a_plain_machine_path_is_refused() -> None:
    hits = scan("src/brain4agent/store.py", _leak())
    assert len(hits) == 1
    lineno, label, _ = hits[0]
    assert label == "machine-local path"
    assert lineno == 1


def test_the_repository_as_tracked_is_clean() -> None:
    """Every tracked file passes. If this fails, either fix the file or add a
    precise ALLOW entry -- never widen a whole file."""
    out = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True
    )
    problems: list[str] = []
    for path in out.stdout.split():
        full = ROOT / path
        if not full.is_file():
            continue
        try:
            text = full.read_text("utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for lineno, label, line in scan(path, text):
            problems.append(f"{path}:{lineno} [{label}] {line}")
    assert problems == [], "tracked files leak machine-local content:\n" + "\n".join(problems)


@pytest.mark.parametrize(
    "path",
    [
        "bench/nmem/import_to_b4a.py",
        "bench/nmem/prune_probe.py",
        "bench/nmem/README.md",
        ".gitignore",
        "bench/zh/scale_probe.py",
    ],
)
def test_an_allowlisted_file_is_still_scanned_elsewhere(path: str) -> None:
    """The old ALLOW was `if path in ALLOW: return []` -- whole-file skip.

    A leak added to one of those files would have passed the hook. This is the
    regression test for that: the same file, a line nobody allowlisted, must be
    refused.
    """
    assert scan(path, _leak()) != []


def test_only_the_rule_definition_file_is_skipped_whole() -> None:
    assert scan(SELF, _leak()) == []


def test_every_allow_entry_names_a_real_file() -> None:
    for allowed_path, _label, _line in ALLOW:
        assert (ROOT / allowed_path).is_file(), f"ALLOW points at a missing file: {allowed_path}"


def test_every_allow_entry_matches_the_line_it_claims() -> None:
    """An entry that no longer matches the file is dead weight that hides a real
    change. Each (path, label, line) must still be present, verbatim."""
    for allowed_path, label, allowed_line in ALLOW:
        text = (ROOT / allowed_path).read_text("utf-8")
        stripped = {line.strip() for line in text.splitlines()}
        assert allowed_line in stripped, (
            f"ALLOW entry is stale: {allowed_path} no longer contains {allowed_line!r}"
        )
        assert any(name == label for name, _ in RULES), f"unknown rule label: {label}"


def test_the_ci_entry_point_is_clean() -> None:
    """--scan-tracked is what the workflow runs. It must exit 0 on this tree.

    The path it walks is absolute while ALLOW is keyed on repo-relative names.
    Before that was fixed, every exemption was dead on this path and CI would
    have failed on files a local commit accepts.
    """
    result = subprocess.run(
        [sys.executable, "-m", "tools.check_no_local_context", "--scan-tracked"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert result.returncode == 0, result.stderr


def test_scan_paths_uses_repo_relative_names(tmp_path: Path) -> None:
    """An exempted file reached by absolute path must still be exempt."""
    from tools.check_no_local_context import _scan_paths

    target = ROOT / ".gitignore"
    assert target.is_file()
    assert _scan_paths([target], "tracked files") == []


def test_allow_labels_are_real_rule_labels() -> None:
    known = {label for label, _ in RULES}
    for _path, label, _line in ALLOW:
        assert label in known
