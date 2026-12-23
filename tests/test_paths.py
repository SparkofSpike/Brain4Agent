"""Where the database lives by default, and the command that moves an old one.

The old default was ``./brain.db`` -- relative to the caller's working directory.
For an MCP server the client picks that directory and never says where, and for a
CodeWhale plugin hook it is the active workspace, which changes per project. The
result was one database per directory, each looking correctly installed and
empty. These tests pin the replacement: one absolute, per-user location.

Nothing here may contain a real drive-letter path -- ``tools/check_no_local_context.py``
refuses machine-local content in tracked files, and this file is tracked.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from brain4agent import paths
from brain4agent.cli import main
from brain4agent.paths import data_dir, default_db, platform_db_path
from brain4agent.store import MemoryStore


class TestPlatformLocation:
    """Each platform gets the directory its own convention names."""

    def test_windows_uses_localappdata_not_roaming(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """``LOCALAPPDATA`` over ``APPDATA``: roaming profiles get copied.

        A SQLite file with a live ``-wal`` sibling is not safe to copy between
        machines, and ``APPDATA`` is exactly the directory a domain profile roams.
        """
        monkeypatch.setattr(paths.sys, "platform", "win32")
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "Local"))
        monkeypatch.setenv("APPDATA", str(tmp_path / "Roaming"))
        assert platform_db_path() == tmp_path / "Local" / "brain4agent" / "brain.db"

    def test_windows_falls_back_when_localappdata_is_unset(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(paths.sys, "platform", "win32")
        monkeypatch.delenv("LOCALAPPDATA", raising=False)
        monkeypatch.setenv("APPDATA", str(tmp_path / "Roaming"))
        assert platform_db_path() == tmp_path / "Roaming" / "brain4agent" / "brain.db"

    def test_macos_uses_application_support(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(paths.sys, "platform", "darwin")
        # _home() is injected rather than HOME: on Windows Path.home() reads
        # USERPROFILE and ignores HOME, so setting HOME here would test nothing.
        monkeypatch.setattr(paths, "_home", lambda: tmp_path)
        assert platform_db_path() == (
            tmp_path / "Library" / "Application Support" / "brain4agent" / "brain.db"
        )

    def test_linux_honours_xdg_data_home(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(paths.sys, "platform", "linux")
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
        assert platform_db_path() == tmp_path / "xdg" / "brain4agent" / "brain.db"

    def test_linux_falls_back_to_local_share(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(paths.sys, "platform", "linux")
        monkeypatch.delenv("XDG_DATA_HOME", raising=False)
        monkeypatch.setattr(paths, "_home", lambda: tmp_path)
        assert platform_db_path() == tmp_path / ".local" / "share" / "brain4agent" / "brain.db"


class TestDefaultDb:
    def test_is_absolute_without_any_environment(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The whole point: no working directory can change where memory goes."""
        monkeypatch.setattr(paths.sys, "platform", "linux")
        monkeypatch.delenv("BRAIN4AGENT_DB", raising=False)
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
        assert default_db().is_absolute()

    def test_does_not_depend_on_the_working_directory(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(paths.sys, "platform", "linux")
        monkeypatch.delenv("BRAIN4AGENT_DB", raising=False)
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))

        first = default_db()
        monkeypatch.chdir(tmp_path)
        assert default_db() == first

    def test_environment_still_wins(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        monkeypatch.setenv("BRAIN4AGENT_DB", str(tmp_path / "chosen.db"))
        assert default_db() == tmp_path / "chosen.db"

    def test_data_dir_is_not_created_by_lookup(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Looking up the location must not touch the disk.

        ``MemoryStore`` already creates parents on demand, so creating them here
        would mean every `--help` left an empty directory behind.
        """
        monkeypatch.setattr(paths.sys, "platform", "linux")
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "never-made"))
        directory = data_dir()
        assert not directory.exists()


class TestOneDefinition:
    """Two copies of a default is how a CLI writes where the server cannot read."""

    def test_cli_and_server_share_the_same_function(self) -> None:
        from brain4agent import cli, mcp_server

        assert cli.default_db is default_db
        assert mcp_server.default_db is default_db

    def test_no_module_defines_its_own_default(self) -> None:
        """A grep-level guard: neither entry point resolves a relative default.

        ``store.py`` keeps ``"brain.db"`` as its own parameter default on purpose
        -- a library may not guess where a caller's data belongs. The two entry
        points that answer "where does my memory live" must not, because the
        caller's working directory is exactly what they cannot know.

        ``cli.py`` is allowed exactly one occurrence: `relocate-db`'s source
        default, which exists to find the old relative location and copy it away.
        Any second one would be a path a normal command could write to.
        """
        source_root = Path(paths.__file__).parent

        mcp_text = (source_root / "mcp_server.py").read_text(encoding="utf-8")
        assert 'Path("brain.db")' not in mcp_text, (
            "mcp_server.py resolves a relative database path of its own"
        )

        cli_text = (source_root / "cli.py").read_text(encoding="utf-8")
        occurrences = cli_text.count('Path("brain.db")')
        assert occurrences == 1, (
            f"cli.py mentions a relative brain.db {occurrences} times; only the "
            "relocate-db source default may do that"
        )
        # And that one occurrence must be the relocation source, not a default
        # any other command could fall back to.
        line = next(row for row in cli_text.splitlines() if 'Path("brain.db")' in row)
        assert "args.source" in line, (
            f"the remaining relative path is not relocate-db's source: {line.strip()}"
        )


class TestRelocateDb:
    def build(self, path: Path, count: int = 3) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        with MemoryStore(path) as store:
            for index in range(count):
                store.add(f"memory number {index}", session_id=f"s{index}", role="user")
        return path

    def rows(self, path: Path) -> int:
        import sqlite3

        con = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
        try:
            return con.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        finally:
            con.close()

    def test_dry_run_reports_without_copying(self, tmp_path: Path) -> None:
        source = self.build(tmp_path / "brain.db")
        target = tmp_path / "moved" / "brain.db"

        assert main(["relocate-db", "--from", str(source), "--to", str(target)]) == 0
        assert not target.exists(), "a dry run must not create the target"

    def test_apply_copies_every_row_and_leaves_the_source_alone(self, tmp_path: Path) -> None:
        source = self.build(tmp_path / "brain.db", count=5)
        target = tmp_path / "moved" / "brain.db"

        code = main(["relocate-db", "--from", str(source), "--to", str(target), "--apply"])
        assert code == 0
        assert self.rows(target) == 5
        assert self.rows(source) == 5, "the source must not be modified or emptied"

    def test_refuses_to_overwrite_a_populated_target(self, tmp_path: Path) -> None:
        source = self.build(tmp_path / "brain.db", count=5)
        target = self.build(tmp_path / "existing.db", count=2)

        code = main(["relocate-db", "--from", str(source), "--to", str(target), "--apply"])
        assert code == 1
        assert self.rows(target) == 2, "the target was overwritten without --force"

    def test_force_replaces_but_keeps_the_old_file(self, tmp_path: Path) -> None:
        source = self.build(tmp_path / "brain.db", count=5)
        target = self.build(tmp_path / "existing.db", count=2)

        code = main(
            [
                "relocate-db",
                "--from",
                str(source),
                "--to",
                str(target),
                "--apply",
                "--force",
            ]
        )
        assert code == 0
        assert self.rows(target) == 5
        kept = target.with_suffix(target.suffix + ".replaced")
        assert kept.is_file(), "the replaced database must survive as .replaced"
        assert self.rows(kept) == 2

    def test_missing_source_is_an_error(self, tmp_path: Path) -> None:
        target = tmp_path / "brain.db"
        code = main(["relocate-db", "--from", str(tmp_path / "nope.db"), "--to", str(target)])
        assert code == 1
        assert not target.exists(), "a missing source must not create a target"

    def test_a_file_that_is_not_a_database_is_refused(self, tmp_path: Path) -> None:
        source = tmp_path / "not-a-db.db"
        source.write_text("this is not sqlite", encoding="utf-8")
        target = tmp_path / "brain.db"

        code = main(["relocate-db", "--from", str(source), "--to", str(target), "--apply"])
        assert code == 1
        assert not target.is_file() or self.rows(target) == 0

    def test_source_equal_to_target_is_refused(self, tmp_path: Path) -> None:
        source = self.build(tmp_path / "brain.db")
        code = main(["relocate-db", "--from", str(source), "--to", str(source), "--apply"])
        assert code == 1

    def test_the_wal_sibling_is_carried(self, tmp_path: Path) -> None:
        """A plain file copy would lose commits that are still only in the WAL.

        In WAL mode a commit lands in the ``-wal`` file before any checkpoint, so
        copying ``brain.db`` alone can copy a database missing its newest writes,
        with no error reported. `relocate-db` uses SQLite's backup API instead.

        The WAL is captured *while a writer holds the store open*: closing the
        last connection checkpoints and removes the -wal file (measured), so a
        test that waited for close would find nothing to miss.
        """
        source = tmp_path / "brain.db"
        target = tmp_path / "moved" / "brain.db"

        with MemoryStore(source) as store:
            for index in range(4):
                store.add(f"memory number {index}", session_id=f"s{index}", role="user")
            assert Path(str(source) + "-wal").exists(), (
                "expected a live WAL while the writer is open"
            )
            assert main(["relocate-db", "--from", str(source), "--to", str(target), "--apply"]) == 0

        assert self.rows(target) == 4, (
            "rows still in the source's WAL were not carried to the target"
        )
