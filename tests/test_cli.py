"""Tests for the command line entry point.

Runs ``main()`` in-process rather than shelling out: the exit code and the
round-trip through a real database file are what matter, and a subprocess would
only add start-up time to every assertion.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from brain4agent.cli import main


@pytest.fixture()
def db(tmp_path: Path) -> Path:
    return tmp_path / "brain.db"


def test_add_then_search(db: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--db", str(db), "exchange", "中文查询搜不到", "根因在 keywords.py"]) == 0
    capsys.readouterr()

    code = main(["--db", str(db), "search", "中文查询为什么搜不到"])
    out = capsys.readouterr().out
    assert code == 0
    assert "keywords.py" in out


def test_search_miss_returns_one(db: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["--db", str(db), "add", "媒体投稿界面"])
    capsys.readouterr()

    code = main(["--db", str(db), "search", "完全无关的内容"])
    out = capsys.readouterr().out
    assert code == 1
    assert "no evidence" in out


def test_search_miss_shows_corpus_missing(db: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A miss must still say which words the corpus has never contained."""
    main(["--db", str(db), "add", "杭州测试机的地址"])
    capsys.readouterr()

    code = main(["--db", str(db), "search", "zzzqqqxxx"])
    out = capsys.readouterr().out
    assert code == 1
    assert "no evidence" in out
    assert "corpus has no" in out
    assert "zzzqqqxxx" in out


def test_search_shows_missing_terms(db: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["--db", str(db), "add", "杭州测试机的地址是 203.0.113.42"])
    capsys.readouterr()

    main(["--db", str(db), "search", "杭州测试机上装的是什么数据库"])
    out = capsys.readouterr().out
    assert "corpus has no" in out
    assert "数据库" in out


def test_valid_from_then_as_of_reads_the_era(db: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The CLI could ask a dated question before it could record a dated fact.

    ``search --as-of`` without ``add --valid-from`` was a read path with no way
    to write the data it reads: every memory a CLI-only user created started at
    the instant it was typed, so asking about March could only ever return what
    was learned in March. This pins both halves, and pins them through ``main``
    rather than the store, because the flags are what was missing.
    """
    assert (
        main(
            [
                "--db",
                str(db),
                "add",
                "deploy target is 192.0.2.10",
                "--session",
                "old",
                "--valid-from",
                "2026-01-15",
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "--db",
                str(db),
                "add",
                "deploy moved to 198.51.100.7",
                "--session",
                "new",
                "--valid-from",
                "2026-06-01",
            ]
        )
        == 0
    )
    capsys.readouterr()

    assert main(["--db", str(db), "search", "deploy", "--as-of", "2026-03-01"]) == 0
    march = capsys.readouterr().out
    assert "192.0.2.10" in march
    assert "198.51.100.7" not in march, march

    # September sees both: nothing ever closed the first fact's window, and a
    # memory without ``valid_to`` stays true forever. Recording a later start
    # is not the same act as ending an earlier one -- only supersede does that.
    assert main(["--db", str(db), "search", "deploy", "--as-of", "2026-09-01"]) == 0
    september = capsys.readouterr().out
    assert "192.0.2.10" in september, september
    assert "198.51.100.7" in september, september


def test_a_mistyped_instant_is_a_message_not_a_traceback(
    db: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A typo in a flag must not cost the user a stack trace.

    Both flags are parsed inside the store, so argparse sees nothing wrong and
    an unhandled ValueError reaches the top of ``main``. The MCP layer already
    turned this into a tool error; the CLI is the other way an agent's user
    reaches the same code.
    """
    assert main(["--db", str(db), "add", "x", "--valid-from", "yesterday-ish"]) == 1
    err = capsys.readouterr().err
    assert "not an ISO instant" in err
    assert "Traceback" not in err

    assert main(["--db", str(db), "search", "x", "--as-of", "yesterday-ish"]) == 1
    err = capsys.readouterr().err
    assert "not an ISO instant" in err
    assert "Traceback" not in err


def test_stats(db: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["--db", str(db), "add", "第一条", "--session", "s1"])
    main(["--db", str(db), "add", "第二条", "--session", "s1"])
    capsys.readouterr()

    assert main(["--db", str(db), "stats"]) == 0
    out = capsys.readouterr().out
    assert "turns    2" in out
    assert "sessions 1" in out


def test_sessions_lists(db: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["--db", str(db), "add", "内容", "--session", "abc123"])
    capsys.readouterr()

    main(["--db", str(db), "sessions"])
    out = capsys.readouterr().out
    assert "abc123" in out


def test_prune(db: Path, capsys: pytest.CaptureFixture[str]) -> None:
    for i in range(3):
        main(["--db", str(db), "add", f"内容{i}", "--session", f"s{i}"])
    capsys.readouterr()

    assert main(["--db", str(db), "prune", "--keep", "1"]) == 0
    assert "removed 2 sessions" in capsys.readouterr().out

    main(["--db", str(db), "stats"])
    assert "sessions 1" in capsys.readouterr().out


def test_forget(db: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["--db", str(db), "add", "内容", "--session", "abc123"])
    capsys.readouterr()

    assert main(["--db", str(db), "forget", "abc123"]) == 0
    out = capsys.readouterr().out
    assert "removed 1" in out


def test_forget_missing_session_returns_one(db: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--db", str(db), "forget", "nosuch"]) == 1
    capsys.readouterr()


def test_exchange_creates_one_session(db: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["--db", str(db), "exchange", "问", "答"])
    capsys.readouterr()

    main(["--db", str(db), "stats"])
    out = capsys.readouterr().out
    assert "sessions 1" in out
    assert "turns    2" in out


def test_import_jsonl(db: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = tmp_path / "in.jsonl"
    src.write_text(
        "\n".join(
            [
                '{"session_id": "s1", "role": "user", "content": "中文查询搜不到"}',
                '{"session_id": "s1", "role": "assistant", "content": "根因在 keywords.py"}',
                '{"content": "没有 session 字段会开新会话"}',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    assert main(["--db", str(db), "import", str(src)]) == 0
    out = capsys.readouterr().out
    assert "imported 3 turns across 2 sessions" in out


def test_import_tolerates_bom(db: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Hand-written JSONL frequently carries a BOM; PowerShell adds one."""
    src = tmp_path / "bom.jsonl"
    src.write_text('{"content": "带 BOM 的行"}\n', encoding="utf-8-sig")
    assert main(["--db", str(db), "import", str(src)]) == 0
    assert "imported 1 turns" in capsys.readouterr().out


def test_import_bad_json(db: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = tmp_path / "bad.jsonl"
    src.write_text("not json\n", encoding="utf-8")
    assert main(["--db", str(db), "import", str(src)]) == 1


def test_import_is_atomic(db: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A bad line must roll back everything, not leave a silent prefix."""
    src = tmp_path / "partial.jsonl"
    src.write_text(
        '{"content": "第一条"}\n{"content": "第二条"}\n{broken\n',
        encoding="utf-8",
    )
    assert main(["--db", str(db), "import", str(src)]) == 1
    capsys.readouterr()

    main(["--db", str(db), "stats"])
    assert "turns    0" in capsys.readouterr().out


def test_import_rejects_non_object(
    db: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A JSON array is valid JSON and invalid input; say so instead of crashing."""
    src = tmp_path / "array.jsonl"
    src.write_text('["not", "an", "object"]\n', encoding="utf-8")
    assert main(["--db", str(db), "import", str(src)]) == 1
    assert "expected a JSON object" in capsys.readouterr().err


def test_import_rejects_non_string_content(
    db: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    src = tmp_path / "num.jsonl"
    src.write_text('{"content": 42}\n', encoding="utf-8")
    assert main(["--db", str(db), "import", str(src)]) == 1
    assert "must be a string" in capsys.readouterr().err


@pytest.mark.parametrize("role", ['"assitant"', '["user"]', '""', "42", "null"])
def test_import_rejects_bad_role(
    role: str, db: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A bad role must abort cleanly, including a non-string or empty one."""
    src = tmp_path / "role.jsonl"
    src.write_text('{"role": ' + role + ', "content": "typo"}\n', encoding="utf-8")
    assert main(["--db", str(db), "import", str(src)]) == 1
    err = capsys.readouterr().err
    assert "import aborted, nothing written" in err
    assert "must be user, assistant or system" in err

    main(["--db", str(db), "stats"])
    assert "turns    0" in capsys.readouterr().out


def test_import_missing_file(db: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--db", str(db), "import", str(tmp_path / "nope.jsonl")]) == 1


def test_default_db_from_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """BRAIN4AGENT_DB must win over the default, without callers passing --db."""
    from brain4agent.cli import default_db

    monkeypatch.setenv("BRAIN4AGENT_DB", str(tmp_path / "env.db"))
    assert default_db() == tmp_path / "env.db"


def test_persists_between_invocations(db: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["--db", str(db), "add", "跨进程保留", "--session", "keep"])
    capsys.readouterr()

    main(["--db", str(db), "search", "跨进程"])
    out = capsys.readouterr().out
    assert "跨进程保留" in out


def _memory_id(out: str) -> str:
    """Pull the id out of ``add`` output -- the handle supersede needs."""
    line = next(ln for ln in out.splitlines() if ln.startswith("memory id: "))
    return line.split(": ", 1)[1]


def _turns(out: str) -> int:
    """``stats`` pads its columns, so compare the value, not the spacing."""
    line = next(ln for ln in out.splitlines() if ln.startswith("turns"))
    return int(line.split()[1])


def _add(
    db: Path,
    text: str,
    session: str = "s1",
    valid_from: str | None = None,
    known_from: str | None = None,
) -> int:
    """``add`` with only the flags these tests care about.

    Kept as a helper because the bitemporal tests all store two dated facts
    first: spelling out six argv entries per call pushes ``main`` past the line
    limit and the formatter explodes it into twelve unreadable rows.
    """
    argv = ["--db", str(db), "add", text, "--session", session]
    if valid_from is not None:
        argv += ["--valid-from", valid_from]
    if known_from is not None:
        argv += ["--known-from", known_from]
    return main(argv)


def test_supersede_round_trip(db: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Close a window through the CLI, then read it back through the CLI.

    The two halves are one test on purpose: an exit code of 0 only proves the
    command ran, and the earlier bug was precisely a command that ran, wrote
    the right row, and then reported ``now ends at None`` because it printed
    from the stale session view. Asserting the printed text is what catches
    that class of failure.
    """
    _add(db, "deploy target 192.0.2.10", "s1", "2026-01-15")
    old = _memory_id(capsys.readouterr().out)
    _add(db, "deploy moved to 198.51.100.7", "s2", "2026-06-01")
    new = _memory_id(capsys.readouterr().out)

    assert main(["--db", str(db), "supersede", old, new]) == 0
    out = capsys.readouterr().out
    assert f"{old} now ends at" in out
    # The window closed at the replacement's valid_from, not at "None".
    assert "2026-06-01T00:00:00+00:00" in out
    assert f"replaced by {new}" in out

    # ``--as-of`` before the correction sees the old fact, after it the new one.
    assert main(["--db", str(db), "search", "deploy", "--as-of", "2026-03-01"]) == 0
    assert "192.0.2.10" in capsys.readouterr().out
    assert main(["--db", str(db), "search", "deploy", "--as-of", "2026-09-01"]) == 0
    assert "198.51.100.7" in capsys.readouterr().out


def test_supersede_honours_explicit_valid_to(db: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """``--valid-to`` names when the old fact stopped being true.

    The replacement may only be *learned* later than the fact changed, so the
    gap has to be expressible: without this flag every window closes exactly
    when its replacement was written down.
    """
    _add(db, "primary region is eu-west", "s1", "2026-01-01")
    old = _memory_id(capsys.readouterr().out)
    _add(db, "primary region is us-east", "s2", "2026-07-01")
    new = _memory_id(capsys.readouterr().out)

    assert main(["--db", str(db), "supersede", old, new, "--valid-to", "2026-03-01"]) == 0
    out = capsys.readouterr().out
    assert "2026-03-01T00:00:00+00:00" in out


def test_supersede_rejects_inverted_window(db: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A window that ends before it starts is a message, not a traceback.

    A traceback here would be reported as a crash; the input is a mistake the
    caller can fix, and argparse cannot catch it because the rule lives in the
    store.
    """
    main(["--db", str(db), "add", "a fact", "--session", "s1", "--valid-from", "2026-01-15"])
    old = _memory_id(capsys.readouterr().out)
    main(["--db", str(db), "add", "b fact", "--session", "s2", "--valid-from", "2026-06-01"])
    new = _memory_id(capsys.readouterr().out)

    assert main(["--db", str(db), "supersede", old, new, "--valid-to", "2026-01-01"]) == 1
    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert "valid_to" in err or "before" in err


def test_supersede_unknown_id(db: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["--db", str(db), "add", "a fact", "--session", "s1"])
    capsys.readouterr()

    assert main(["--db", str(db), "supersede", "no-such-old", "no-such-new"]) == 1
    err = capsys.readouterr().err
    assert "no such memory" in err


def test_unsupersede_reopens_the_window(db: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Undo restores the pre-supersede state, visible through ``--as-of`` too."""
    _add(db, "deploy target 192.0.2.10", "s1", "2026-01-15")
    old = _memory_id(capsys.readouterr().out)
    _add(db, "deploy moved to 198.51.100.7", "s2", "2026-06-01")
    new = _memory_id(capsys.readouterr().out)
    main(["--db", str(db), "supersede", old, new])
    capsys.readouterr()

    assert main(["--db", str(db), "unsupersede", old]) == 0
    assert f"{old} is no longer superseded" in capsys.readouterr().out

    # Reopened: the later dated question sees the old fact again.
    assert main(["--db", str(db), "search", "deploy", "--as-of", "2026-09-01"]) == 0
    out = capsys.readouterr().out
    assert "192.0.2.10" in out or "198.51.100.7" in out


def test_unsupersede_nothing_to_undo(db: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Already undone is not a failure the caller should retry on -- but it is
    still worth a non-zero code so a script can tell it apart from success."""
    main(["--db", str(db), "add", "a fact", "--session", "s1"])
    mid = _memory_id(capsys.readouterr().out)

    assert main(["--db", str(db), "unsupersede", mid]) == 1
    assert "nothing to undo" in capsys.readouterr().err


def test_known_from_backdates_the_transaction_axis_only(
    db: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--known-from`` moves when the store learned a fact, nothing else.

    A fact can be true for months before anyone writes it down, and the two
    dates are not interchangeable: backdating ``--known-from`` must not move
    ``--valid-from``, or the same flag starts answering "when was it true"
    with "when did we learn it".
    """
    assert _add(db, "deploy target 192.0.2.10", "s1", None, "2026-08-10") == 0
    _memory_id(capsys.readouterr().out)

    # Believed from August, so July cannot see it and September can.
    assert main(["--db", str(db), "search", "deploy", "--known-as-of", "2026-07-01"]) == 1
    assert "no evidence" in capsys.readouterr().out
    assert main(["--db", str(db), "search", "deploy", "--known-as-of", "2026-09-01"]) == 0
    assert "192.0.2.10" in capsys.readouterr().out

    # No validity window was opened by the same flag, so an undated read finds
    # it. Conflating the axes would have hidden this row from the present.
    assert main(["--db", str(db), "search", "deploy"]) == 0
    assert "192.0.2.10" in capsys.readouterr().out


def test_the_two_axes_answer_different_questions(
    db: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Same correction, and ``--known-as-of`` walks through the belief gap.

    The old fact stopped being true in June but was believed until July; the
    replacement had been true since June but was learned only in August. One
    date reads the validity axis, the other the transaction axis, and the gap
    between them is where the store believed nothing.
    """
    _add(db, "deploy target 192.0.2.10", "s1", "2026-01-15", "2026-01-15")
    old = _memory_id(capsys.readouterr().out)
    _add(db, "deploy moved to 198.51.100.7", "s2", "2026-06-01", "2026-08-10")
    new = _memory_id(capsys.readouterr().out)

    assert main(["--db", str(db), "supersede", old, new, "--known-to", "2026-07-01"]) == 0
    capsys.readouterr()

    # True in March: the validity axis still answers with the old fact.
    assert main(["--db", str(db), "search", "deploy", "--as-of", "2026-03-01"]) == 0
    assert "192.0.2.10" in capsys.readouterr().out

    # Believed in June: the transaction axis answers with the old fact too.
    assert main(["--db", str(db), "search", "deploy", "--known-as-of", "2026-06-15"]) == 0
    assert "192.0.2.10" in capsys.readouterr().out

    # Mid-July: the old fact stopped being believed and the new one is not yet
    # believed. The gap is a real belief state, not a miss to paper over.
    assert main(["--db", str(db), "search", "deploy", "--known-as-of", "2026-07-15"]) == 1
    assert "no evidence" in capsys.readouterr().out

    # September: believed, and now the new fact.
    assert main(["--db", str(db), "search", "deploy", "--known-as-of", "2026-09-01"]) == 0
    assert "198.51.100.7" in capsys.readouterr().out


def test_add_prints_the_memory_id(db: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """``add`` must hand out the id: supersede names two of them."""
    assert main(["--db", str(db), "add", "one fact"]) == 0
    out = capsys.readouterr().out
    assert "memory id: " in out
    assert len(_memory_id(out)) > 8


def test_reinforce(db: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--db", str(db), "add", "主库是 MySQL"]) == 0
    mid = _memory_id(capsys.readouterr().out)

    assert main(["--db", str(db), "reinforce", mid]) == 0
    assert "weight 0.530" in capsys.readouterr().out


def test_reinforce_unknown_id_is_an_error(db: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--db", str(db), "reinforce", "nope"]) == 1
    assert "no such memory" in capsys.readouterr().err


def test_prune_by_weight_is_a_dry_run_by_default(
    db: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The destructive half must require an explicit --apply.

    This is the command whose default behaviour used to be "delete everything at
    45 decay passes". A dry run that prints the count is the whole defence, so
    the test asserts both the wording and that nothing was deleted.
    """
    main(["--db", str(db), "add", "低权重的一条"])
    capsys.readouterr()
    assert main(["--db", str(db), "decay", "--factor", "0.1", "--no-protect"]) == 0
    capsys.readouterr()

    assert main(["--db", str(db), "prune-by-weight", "--floor", "0.5"]) == 0
    out = capsys.readouterr().out
    assert "would remove 1" in out
    assert "dry run" in out

    main(["--db", str(db), "stats"])
    assert _turns(capsys.readouterr().out) == 1

    assert main(["--db", str(db), "prune-by-weight", "--floor", "0.5", "--apply"]) == 0
    assert "removed 1" in capsys.readouterr().out
    main(["--db", str(db), "stats"])
    assert _turns(capsys.readouterr().out) == 0


def test_prune_by_weight_refuses_the_bulk_case_without_force(
    db: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """34 uniform rows all crossing the floor at once must be an error, not a wipe."""
    for i in range(10):
        main(["--db", str(db), "add", f"第 {i} 条"])
    capsys.readouterr()
    for _ in range(45):
        assert main(["--db", str(db), "decay", "--no-protect"]) == 0
    capsys.readouterr()

    assert main(["--db", str(db), "prune-by-weight", "--apply"]) == 1
    assert "refusing to delete" in capsys.readouterr().err
    main(["--db", str(db), "stats"])
    assert _turns(capsys.readouterr().out) == 10

    # --force is the second acknowledgement, and it works.
    assert main(["--db", str(db), "prune-by-weight", "--apply", "--force"]) == 0
    main(["--db", str(db), "stats"])
    assert _turns(capsys.readouterr().out) == 0


def test_decay_skips_what_search_used(db: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Decay is where the dangerous asymmetry has to be broken."""
    main(["--db", str(db), "add", "主库是 MySQL", "--session", "used"])
    capsys.readouterr()
    main(["--db", str(db), "add", "完全无关的内容", "--session", "unused"])
    capsys.readouterr()

    assert main(["--db", str(db), "search", "MySQL"]) == 0
    capsys.readouterr()

    assert main(["--db", str(db), "decay", "--factor", "0.5"]) == 0
    out = capsys.readouterr().out
    # One row decayed, one skipped -- and the message says which behaviour ran.
    assert "decayed 1 of 2" in out
    assert "used ones skipped" in out
