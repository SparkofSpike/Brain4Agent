"""The PowerShell hook, exercised the way a client actually invokes it.

`recall-context` has its own tests (test_recall_context.py). This file is about
the wrapper around it, and it exists because that wrapper shipped broken for
months without a single test noticing.

The bug: the script read `[Console]::In.ReadToEnd()`, which returns the empty
string whenever the caller pipes into `powershell -File`. The hook therefore
exited 0 with no output on *every* prompt. That is byte-for-byte what a correct
"nothing relevant" result looks like, so nothing looked wrong.

These tests are Windows-only and skipped elsewhere: the script is PowerShell,
and the encoding fault it guards against only exists inside PowerShell 5.1.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

from brain4agent.store import MemoryStore

REPO_ROOT = Path(__file__).resolve().parents[1]
HOOK = REPO_ROOT / "integrations" / "hooks" / "recall-before-prompt.ps1"

pytestmark = pytest.mark.skipif(
    sys.platform != "win32" or shutil.which("powershell") is None,
    reason="PowerShell hook is Windows-only",
)


def run_hook(prompt: str, db: Path, *, set_encoding: bool = True) -> str:
    """Invoke the hook exactly as the README tells a client to.

    A driver script is written to a temp file and run with `powershell -File`,
    because that is the invocation the docs show and the one whose semantics
    differ from `-Command` (the bug being guarded against only reproduces under
    -File). `set_encoding` mirrors the documented caller contract; when False
    the test asserts the *documented* failure instead of a silent pass.
    """
    setup = (
        "$OutputEncoding=[System.Text.Encoding]::UTF8\n"
        "[Console]::OutputEncoding=[System.Text.Encoding]::UTF8\n"
        if set_encoding
        else ""
    )
    hook_path = str(HOOK).replace("'", "''")
    prompt_literal = prompt.replace("'", "''")
    db_literal = str(db).replace("'", "''")
    # A child `powershell -File` is what the docs show and the only form where
    # [Console]::OpenStandardInput() is the real pipe. `& script.ps1` runs the
    # script in-process, where that stream is the parent's and the bug does not
    # reproduce.
    driver = (
        "$ErrorActionPreference='Stop'\n"
        f"{setup}"
        f"$env:BRAIN4AGENT_DB='{db_literal}'\n"
        f"'{prompt_literal}' | powershell -NoProfile -File '{hook_path}'\n"
    )
    driver_path = db.parent / f"driver-{uuid.uuid4().hex[:8]}.ps1"
    # A test that writes into the working tree is a test whose garbage can be
    # committed by accident. Keep the driver beside the temp database.
    assert not str(driver_path.resolve()).startswith(str(REPO_ROOT)), (
        f"driver would be written into the repository: {driver_path}"
    )
    # UTF-8 with BOM: PowerShell 5.1 reads a BOM-less script as ANSI and would
    # mangle the prompt inside the driver itself, which is a different bug.
    driver_path.write_text(driver, encoding="utf-8-sig")

    result = subprocess.run(
        ["powershell", "-NoProfile", "-File", str(driver_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    return result.stdout


@pytest.fixture()
def db(tmp_path: Path) -> Path:
    path = tmp_path / "hook.db"
    with MemoryStore(path) as s:
        s.add(
            "部署目录在 /opt/demo-app，跑 PostgreSQL 14",
            session_id="s1",
            role="assistant",
        )
    return path


def test_chinese_prompt_reaches_the_store(db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The regression this file was written for.

    Before the fix the hook printed nothing here: it never read the prompt, so
    it could not match. A hook that is silent because it is broken is
    indistinguishable from one that is silent because it worked.
    """
    monkeypatch.setenv("BRAIN4AGENT_DB", str(db))
    out = run_hook("部署目录在哪", db)
    assert "Possibly relevant memory" in out, f"hook produced no output at all: {out!r}"
    assert "demo-app" in out


def test_ascii_prompt_still_works(db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BRAIN4AGENT_DB", str(db))
    out = run_hook("demo-app", db)
    assert "Possibly relevant memory" in out


def test_silent_when_nothing_matches(db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Silence is the contract, so this must stay silent for the right reason."""
    monkeypatch.setenv("BRAIN4AGENT_DB", str(db))
    out = run_hook("quantum chromodynamics", db)
    assert out.strip() == ""


def test_hook_does_nothing_without_a_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BRAIN4AGENT_DB", raising=False)
    out = run_hook("部署目录在哪", tmp_path / "unused.db")
    assert out.strip() == ""


def test_missing_db_file_is_silent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BRAIN4AGENT_DB", str(tmp_path / "does-not-exist.db"))
    out = run_hook("部署目录在哪", tmp_path / "does-not-exist.db")
    assert out.strip() == ""


def test_without_caller_encoding_the_prompt_is_mangled(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Documents *why* the README now tells the caller to set $OutputEncoding.

    PowerShell replaces CJK with '?' while filling the pipe, before the script
    runs. No code inside the hook can undo that, so the failure is asserted
    rather than papered over: it is a real limit, not a bug to retry.
    """
    monkeypatch.setenv("BRAIN4AGENT_DB", str(db))
    out = run_hook("部署目录在哪", db, set_encoding=False)
    assert "Possibly relevant memory" not in out
