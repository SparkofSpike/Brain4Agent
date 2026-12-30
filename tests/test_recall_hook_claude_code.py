"""The Claude Code `UserPromptSubmit` hook, exercised as Claude Code invokes it.

This is the third contract in the repo, and it differs from both that came
before:

| | `recall-context` | `recall-hook` (codewhale) | this one |
|---|---|---|---|
| stdin | plain text | `message_submit` JSON | `UserPromptSubmit` JSON |
| stdout | text block | `{"text": ...}` replacement | plain text, appended |
| prompt replaced | n/a | yes | **no, context only** |
| exit 2 means | nothing | nothing | **block the prompt** |

That last row is the reason this file exists. Every path asserts exit 0, because
Claude Code reads a 2 as "reject the user's prompt" -- a hook that crashes that
way destroys their message. Silence is the only safe refusal.

The payload fields below are the ones Claude Code documents as common to all
hooks (`session_id`, `prompt_id`, `transcript_path`, `cwd`, `permission_mode`,
`hook_event_name`) plus the event's own `prompt`.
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
            "--format",
            "claude-code",
            *extra,
        ],
        input=payload,
        capture_output=True,
        timeout=120,
    )


def submit(prompt: str, **extra: object) -> bytes:
    """A payload shaped like Claude Code's `UserPromptSubmit`."""
    body = {
        "session_id": "abc123",
        "prompt_id": "550e8400-e29b-41d4-a716-446655440000",
        "transcript_path": "/var/tmp/proj/.claude/transcript.jsonl",
        "cwd": "/var/tmp/proj",
        "permission_mode": "default",
        "hook_event_name": "UserPromptSubmit",
        "prompt": prompt,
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


class TestAppendedContext:
    def test_block_is_plain_text_not_json(self, db: Path) -> None:
        """Claude Code appends stdout as context; a JSON envelope would be noise.

        The distinction is not cosmetic: printing `{"text": ...}` here would put
        a JSON literal into the model's context and add nothing else.
        """
        r = run_hook(submit("部署目录在哪"), db)
        assert r.returncode == 0
        out = r.stdout.decode("utf-8")
        assert "Possibly relevant memory" in out
        assert "demo-app" in out
        # Not a JSON object: nothing wraps the block.
        assert not out.lstrip().startswith("{")

    def test_prompt_is_not_echoed_back(self, db: Path) -> None:
        """The client already has the prompt; repeating it doubles its cost.

        The CodeWhale form must echo because it *replaces* the submission. Here
        echoing would be a bug the user pays tokens for.
        """
        prompt = "部署目录在哪？顺便看看 cover 的配置"
        r = run_hook(submit(prompt), db)
        assert r.returncode == 0
        out = r.stdout.decode("utf-8")
        assert prompt not in out

    def test_chinese_survives_the_pipe(self, db: Path) -> None:
        r = run_hook(submit("部署目录在哪"), db)
        assert r.returncode == 0
        out = r.stdout.decode("utf-8")
        assert "demo-app" in out
        assert "\ufffd" not in out


class TestAlwaysExitsZero:
    """Exit 2 blocks the user's prompt. No failure here may produce one."""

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
        """A non-JSON payload must not crash into a non-zero exit."""
        r = run_hook("部署目录在哪".encode(), db)
        assert r.returncode == 0
        assert r.stdout.strip() == b""

    def test_json_but_not_an_object(self, db: Path) -> None:
        r = run_hook(b'["deploy", "demo-app"]', db)
        assert r.returncode == 0
        assert r.stdout.strip() == b""

    def test_missing_db_file(self, tmp_path: Path) -> None:
        r = run_hook(submit("部署目录在哪"), tmp_path / "nope.db")
        assert r.returncode == 0
        assert r.stdout.strip() == b""

    def test_undecodable_bytes(self, db: Path) -> None:
        r = run_hook(b"\xff\xfe\x00\x01 not utf-8 at all", db)
        assert r.returncode == 0
        assert r.stdout.strip() == b""


class TestPayloadShape:
    """The prompt lives under `prompt` here, not under `text`."""

    def test_codewhale_payload_injects_nothing(self, db: Path) -> None:
        """A `text` key is not this client's contract.

        Injecting from it would mean a CodeWhale payload had silently driven a
        Claude Code hook -- the two are separate contracts and a hook pointed at
        the wrong one should do nothing, not the wrong thing.
        """
        payload = json.dumps({"event": "message_submit", "text": "部署目录在哪"}).encode()
        r = run_hook(payload, db)
        assert r.returncode == 0
        assert r.stdout.strip() == b""

    def test_missing_prompt_key(self, db: Path) -> None:
        payload = json.dumps({"session_id": "abc", "hook_event_name": "UserPromptSubmit"})
        r = run_hook(payload.encode(), db)
        assert r.returncode == 0
        assert r.stdout.strip() == b""

    def test_prompt_is_not_a_string(self, db: Path) -> None:
        r = run_hook(json.dumps({"prompt": 42}).encode(), db)
        assert r.returncode == 0
        assert r.stdout.strip() == b""

    def test_default_format_is_still_codewhale(self, db: Path) -> None:
        """Omitting --format must not silently change the existing contract."""
        r = subprocess.run(
            [
                sys.executable,
                "-X",
                "utf8",
                "-m",
                "brain4agent",
                "--db",
                str(db),
                "recall-hook",
            ],
            input=json.dumps({"text": "部署目录在哪"}).encode(),
            capture_output=True,
            timeout=120,
        )
        assert r.returncode == 0
        assert "text" in json.loads(r.stdout.decode("utf-8"))


class TestSizeBound:
    def test_oversized_block_is_truncated_not_dropped(self, db: Path) -> None:
        """Unlike the replacement form, there is no whole-submission cap here.

        Dropping the block would lose the memory for no benefit, so it is cut to
        its useful head and marked with an ellipsis.
        """
        path = db.parent / "big.db"
        with MemoryStore(path) as s:
            s.add("部署目录 " + ("填充文本 " * 4000), session_id="big", role="assistant")
        r = run_hook(submit("部署目录"), path, "--max-chars", "50000")
        assert r.returncode == 0
        out = r.stdout.decode("utf-8")
        assert len(out) < 50_000
        assert out.endswith("…")


class TestFilters:
    def test_writer_filter_applies(self, tmp_path: Path) -> None:
        path = tmp_path / "w.db"
        with MemoryStore(path) as s:
            s.add("根因在 a.py", session_id="mine", writer="agent-a")
            s.add("根因在 b.py", session_id="theirs", writer="agent-b")
        r = run_hook(submit("根因在哪"), path, "--writer", "agent-a")
        assert r.returncode == 0
        out = r.stdout.decode("utf-8")
        assert "a.py" in out
        assert "b.py" not in out

    def test_top_k_bounds_the_block(self, db: Path) -> None:
        r = run_hook(submit("部署目录 记忆库"), db, "-k", "1")
        assert r.returncode == 0
        out = r.stdout.decode("utf-8")
        assert out.count("[s") == 1
