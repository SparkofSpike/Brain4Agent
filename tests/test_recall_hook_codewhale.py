"""The CodeWhale `message_submit` hook, exercised as CodeWhale invokes it.

`recall-context` (plain text on stdin, text on stdout) and this one (JSON on
stdin, JSON on stdout) answer the same question, but they fail differently and
that difference is the whole point of this file.

CodeWhale replaces the submitted prompt only when a hook exits 0 and prints a
non-empty `{"text": "..."}`; every other shape leaves the prompt alone. So the
contract here is inverted relative to `recall-context`: there, silence means
"nothing relevant"; here, silence *and* malformed output both mean "keep the
user's prompt exactly as typed". A hook that crashes into a JSON error, or
returns `{"text": ""}`, is worse than useless -- it makes the submission
unusable. Every one of those paths is asserted below.

The tests pass UTF-8 bytes straight to the process, which is what CodeWhale
does over its pipe. That is also why the PowerShell CJK trap documented in
`test_recall_hook.py` does not apply here: `cmd /C` plus a JSON pipe never
round-trips the prompt through a console code page.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from brain4agent.store import MemoryStore

REPO_ROOT = Path(__file__).resolve().parents[1]


def run_hook(payload: bytes, db: Path, *extra: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8",
            "-m",
            "brain4agent",
            "--db",
            str(db),
            "recall-hook",
            *extra,
        ],
        input=payload,
        capture_output=True,
        timeout=120,
    )


def submit(text: str, **extra: object) -> bytes:
    """A payload shaped like CodeWhale's, including the fields this hook ignores."""
    body = {
        "event": "message_submit",
        "text": text,
        "text_bytes": len(text.encode("utf-8")),
        "text_original_bytes": len(text.encode("utf-8")),
        "text_truncated": False,
        "session_id": "sess_12345678",
        "workspace": "/path/to/workspace",
        "mode": "ACT",
        "model": "deepseek-chat",
        "total_tokens": 1234,
        **extra,
    }
    return json.dumps(body, ensure_ascii=False).encode("utf-8")


@pytest.fixture()
def db(tmp_path: Path) -> Path:
    path = tmp_path / "hook.db"
    with MemoryStore(path) as s:
        s.add("部署目录在 /opt/demo-app，跑 PostgreSQL 14", session_id="s1", role="assistant")
        s.add("用户想把记忆库换成 SQLite", session_id="s2", role="user")
    return path


class TestReplacement:
    def test_prompt_is_prefixed_with_memory(self, db: Path) -> None:
        r = run_hook(submit("部署目录在哪"), db)
        assert r.returncode == 0
        out = json.loads(r.stdout.decode("utf-8"))
        assert "Possibly relevant memory" in out["text"]
        assert "demo-app" in out["text"]

    def test_original_prompt_is_preserved_verbatim(self, db: Path) -> None:
        """Injection prepends; it never rewrites what the user typed."""
        prompt = "部署目录在哪？顺便看看 cover 的配置"
        r = run_hook(submit(prompt), db)
        assert r.returncode == 0
        out = json.loads(r.stdout.decode("utf-8"))["text"]
        assert out.endswith("\n\n" + prompt)

    def test_chinese_survives_the_pipe(self, db: Path) -> None:
        """The regression the PowerShell path could not fix.

        A console code page would turn this into '?'; a JSON pipe does not. If
        this fails with question marks, something started routing the payload
        through a shell that re-encodes it.
        """
        r = run_hook(submit("部署目录在哪"), db)
        assert r.returncode == 0
        out = json.loads(r.stdout.decode("utf-8"))["text"]
        assert "部署目录在哪" in out
        assert "\ufffd" not in out


class TestStaysSilent:
    """Silence leaves the submission untouched, which is always safe."""

    def test_nothing_relevant(self, db: Path) -> None:
        r = run_hook(submit("今天天气怎么样"), db)
        assert r.returncode == 0
        assert r.stdout.strip() == b""

    def test_empty_stdin(self, db: Path) -> None:
        r = run_hook(b"", db)
        assert r.returncode == 0
        assert r.stdout.strip() == b""

    def test_whitespace_prompt(self, db: Path) -> None:
        r = run_hook(submit("   \n\t"), db)
        assert r.returncode == 0
        assert r.stdout.strip() == b""

    def test_not_json(self, db: Path) -> None:
        r = run_hook("部署目录在哪".encode(), db)
        assert r.returncode == 0
        assert r.stdout.strip() == b""

    def test_json_but_not_an_object(self, db: Path) -> None:
        r = run_hook(b'["deploy", "demo-app"]', db)
        assert r.returncode == 0
        assert r.stdout.strip() == b""

    def test_missing_text_key(self, db: Path) -> None:
        r = run_hook(json.dumps({"event": "message_submit"}).encode(), db)
        assert r.returncode == 0
        assert r.stdout.strip() == b""

    def test_text_is_not_a_string(self, db: Path) -> None:
        r = run_hook(json.dumps({"text": 42}).encode(), db)
        assert r.returncode == 0
        assert r.stdout.strip() == b""

    def test_missing_db_file(self, tmp_path: Path) -> None:
        """A fresh machine has no database. That is normal, not an error."""
        r = run_hook(submit("部署目录在哪"), tmp_path / "nope.db")
        assert r.returncode == 0
        assert r.stdout.strip() == b""


class TestSizeBound:
    def test_oversized_replacement_is_dropped_not_truncated(self, db: Path) -> None:
        """CodeWhale discards a replacement over 32 000 chars and logs it.

        Returning nothing keeps the user's prompt intact; returning a truncated
        prompt would silently eat their words. So the hook yields.
        """
        huge = "部署目录 " + ("x" * 31_000)
        r = run_hook(submit(huge), db)
        assert r.returncode == 0
        assert r.stdout.strip() == b""

    def test_long_but_fitting_prompt_still_gets_memory(self, db: Path) -> None:
        prompt = "部署目录 " + ("y" * 20_000)
        r = run_hook(submit(prompt), db)
        assert r.returncode == 0
        out = json.loads(r.stdout.decode("utf-8"))["text"]
        assert "demo-app" in out
        assert out.endswith(prompt)


class TestFilters:
    def test_writer_filter_applies(self, tmp_path: Path) -> None:
        path = tmp_path / "w.db"
        with MemoryStore(path) as s:
            s.add("根因在 a.py", session_id="mine", writer="agent-a")
            s.add("根因在 b.py", session_id="theirs", writer="agent-b")
        r = run_hook(submit("根因在哪"), path, "--writer", "agent-a")
        assert r.returncode == 0
        out = json.loads(r.stdout.decode("utf-8"))["text"]
        assert "a.py" in out
        assert "b.py" not in out

    def test_tag_filter_applies(self, tmp_path: Path) -> None:
        path = tmp_path / "t.db"
        with MemoryStore(path) as s:
            s.add("根因在 c.py", session_id="c1", tags=["scope:code"])
            s.add("根因在 d.py", session_id="w1", tags=["scope:writing"])
        r = run_hook(submit("根因在哪"), path, "--tag", "scope:code")
        assert r.returncode == 0
        out = json.loads(r.stdout.decode("utf-8"))["text"]
        assert "c.py" in out
        assert "d.py" not in out

    def test_top_k_bounds_the_block(self, db: Path) -> None:
        r = run_hook(submit("部署目录 记忆库"), db, "-k", "1")
        assert r.returncode == 0
        out = json.loads(r.stdout.decode("utf-8"))["text"]
        assert out.count("[s") == 1


class TestShippedConfig:
    """The sample `hooks.toml` has to stay runnable, not just illustrative."""

    def test_sample_config_names_a_real_event_and_command(self) -> None:
        config = REPO_ROOT / "integrations" / "codewhale" / "hooks.toml"
        text = config.read_text(encoding="utf-8")
        assert 'event = "message_submit"' in text
        assert "recall-hook" in text
