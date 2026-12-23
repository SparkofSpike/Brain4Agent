"""The CodeWhale plugin bundle, checked against the rules CodeWhale enforces.

CodeWhale reads a bundle directory through `plugin.json` (the legacy
`plugin.toml` is only a fallback), validates it against a **closed** schema, and
then looks for the component directories named under
`extensions["net.codewhale"]`. Three of those rules fail in ways that are hard
to diagnose later:

* An unknown root key is rejected outright, so a helpful extra field is a
  broken install, not a harmless one.
* A hook that sets `working_dir` is rejected, because a plugin runs in whatever
  workspace is active and cannot pin a directory.
* `default_timeout_secs`, when present, *replaces* each hook's own
  `timeout_secs` instead of filling in a default.

None of that can be checked here by running CodeWhale -- `/plugin validate`
needs a live session. So the bundle's shape is asserted directly, and the part
that is easiest to get wrong by hand -- two copies of one SKILL.md drifting
apart -- is asserted byte-for-byte.
"""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BUNDLE = REPO_ROOT / "integrations" / "codewhale" / "brain4agent"
PLUGIN_JSON = BUNDLE / "plugin.json"
STANDALONE_HOOKS = REPO_ROOT / "integrations" / "codewhale" / "hooks.toml"
SKILL_SOURCE = REPO_ROOT / "integrations" / "skills" / "brain4agent" / "SKILL.md"
INSTALLER_SCRIPT = REPO_ROOT / "tools" / "install-codewhale-plugin.ps1"

# validate_plugin_json's ROOT_KEYS, in the order the standard lists them.
ROOT_KEYS = {
    "$schema",
    "name",
    "version",
    "description",
    "author",
    "homepage",
    "repository",
    "license",
    "keywords",
    "extensions",
}


def load_plugin_json() -> dict[str, object]:
    return json.loads(PLUGIN_JSON.read_text(encoding="utf-8"))


def codewhale_extension() -> dict[str, object]:
    extensions = load_plugin_json()["extensions"]
    assert isinstance(extensions, dict)
    return extensions["net.codewhale"]


class TestManifest:
    def test_bundle_exists_where_the_docs_point(self) -> None:
        assert PLUGIN_JSON.is_file(), (
            "integrations/README.md tells the reader to install this directory as "
            "a plugin, so plugin.json has to be there."
        )

    def test_root_keys_are_in_the_closed_schema(self) -> None:
        """CodeWhale rejects the whole bundle over one unknown root key."""
        extra = set(load_plugin_json()) - ROOT_KEYS
        assert extra == set(), f"plugin.json has keys outside the schema: {sorted(extra)}"

    def test_required_keys_are_present(self) -> None:
        manifest = load_plugin_json()
        for key in ("$schema", "name"):
            assert isinstance(manifest[key], str) and manifest[key].strip()

    def test_name_passes_the_standard_name_rule(self) -> None:
        """1-64 chars, lowercase alnum, single ./-, no -- or .., ends alnum.

        The directory name is the plugin's identity when installed, so a name
        that fails here fails before anything else runs.
        """
        name = load_plugin_json()["name"]
        assert isinstance(name, str)
        assert 1 <= len(name) <= 64
        assert re.fullmatch(r"[a-z0-9]+(?:[-.][a-z0-9]+)*", name), name
        assert name == BUNDLE.name, (
            "The directory name is what a reader types to install it; keep the "
            "manifest name and the directory name identical."
        )

    def test_author_is_an_object_with_a_name(self) -> None:
        author = load_plugin_json()["author"]
        assert isinstance(author, dict)
        assert set(author) <= {"name", "email", "url"}
        assert isinstance(author.get("name"), str)

    def test_keywords_are_strings(self) -> None:
        keywords = load_plugin_json()["keywords"]
        assert isinstance(keywords, list)
        assert all(isinstance(keyword, str) for keyword in keywords)

    def test_version_matches_the_package(self) -> None:
        """A bundle that claims a version the code does not have misleads.

        `tests/test_version.py` already pins pyproject against
        `brain4agent.__version__`; this extends the same rule to the manifest,
        so there is no fourth place to update for a release.
        """
        pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        project = tomllib.loads(pyproject)["project"]
        assert load_plugin_json()["version"] == project["version"]


# Extension keys that name a directory, as opposed to display metadata.
COMPONENT_KINDS = ("skills", "commands", "agents", "hooks", "lsp", "native")


class TestComponents:
    def test_every_declared_path_exists(self) -> None:
        """A declared component that is missing is a silent no-op at runtime."""
        extension = codewhale_extension()
        declared = {"skills", "hooks"} & set(extension)
        assert declared == {"skills", "hooks"}, (
            "the bundle is meant to ship a skill and a hook; a silently dropped "
            "declaration would install nothing"
        )
        for kind in COMPONENT_KINDS:
            if kind not in extension:
                continue
            spec = extension[kind]
            assert isinstance(spec, dict), f"{kind} must be a table, not a bare string"
            path = BUNDLE / str(spec["path"])
            assert path.exists(), f"plugin declares {kind} at {path}, which is absent"

    def test_no_path_spec_is_written_as_a_bare_string(self) -> None:
        """`"hooks": "hooks"` may or may not deserialize; a table always does."""
        extension = codewhale_extension()
        for kind in COMPONENT_KINDS:
            if kind in extension:
                assert isinstance(extension[kind], dict), kind

    def test_skills_directory_holds_the_skill(self) -> None:
        skills = codewhale_extension()["skills"]
        assert isinstance(skills, dict)
        skill_file = BUNDLE / str(skills["path"]) / "brain4agent" / "SKILL.md"
        assert skill_file.is_file()


class TestHookComponent:
    def hooks_document(self) -> dict[str, object]:
        hooks = codewhale_extension()["hooks"]
        assert isinstance(hooks, dict)
        path = BUNDLE / str(hooks["path"])
        files = sorted(path.glob("*.toml"))
        assert len(files) == 1, f"expected one hooks file in {path}, found {files}"
        return tomllib.loads(files[0].read_text(encoding="utf-8"))

    def test_component_is_enabled(self) -> None:
        """A plugin hooks file is skipped entirely unless it opts in."""
        document = self.hooks_document()
        assert document["hooks"]["enabled"] is True

    def test_no_default_timeout_because_it_overrides_per_hook_values(self) -> None:
        document = self.hooks_document()
        assert "default_timeout_secs" not in document["hooks"], (
            "Setting default_timeout_secs *replaces* each hook's timeout_secs "
            "instead of defaulting it; the per-hook value would be silently lost."
        )

    def test_hook_targets_message_submit_and_runs_recall(self) -> None:
        hooks = self.hooks_document()["hooks"]["hooks"]
        assert any(
            hook["event"] == "message_submit" and "recall-hook" in hook["command"] for hook in hooks
        )

    def test_no_hook_pins_a_working_directory(self) -> None:
        """Plugin hooks are rejected if they set working_dir.

        CodeWhale runs a plugin hook in the active workspace, which differs per
        session, so a *relative* database path would mean one database per
        workspace. The shipped bundle therefore carries no path at all and lets
        BRAIN4AGENT_DB supply it.

        An absolute path is *not* refused -- `codewhale plugins install` accepted
        a hook command carrying one (D-068), and only `working_dir` is rejected
        by name in crates/engine/src/hooks/config.rs. `tools/install-codewhale-plugin.ps1`
        relies on that to pin a database at install time. It works because `--db`
        is a global argument on the root parser, so `brain4agent --db <path>
        recall-hook` is valid.

        Every hook is checked, not just the first: a mutation probe caught an
        earlier version of this test passing while a second hook declared a
        working_dir, because only `hooks[0]` was ever read.
        """
        for hook in self.hooks_document()["hooks"]["hooks"]:
            assert "working_dir" not in hook, hook["name"]

    def test_no_hook_backgrounds_because_stdout_is_the_point(self) -> None:
        for hook in self.hooks_document()["hooks"]["hooks"]:
            assert hook.get("background") is not True, hook["name"]
            assert hook["continue_on_error"] is True, hook["name"]

    def test_every_hook_command_is_one_line(self) -> None:
        """CodeWhale runs it through `cmd /C` (or `sh -c`); a newline breaks it."""
        for hook in self.hooks_document()["hooks"]["hooks"]:
            assert "\n" not in hook["command"], hook["name"]

    def test_both_delivery_paths_run_the_same_command(self) -> None:
        """The standalone sample and the plugin must not drift apart.

        They are the same hook installed two ways; if one gets `-X utf8` and the
        other does not, the difference only shows up as mojibake in one of them.
        """
        plugin_commands = [
            hook["command"]
            for hook in self.hooks_document()["hooks"]["hooks"]
            if hook["event"] == "message_submit"
        ]
        standalone = tomllib.loads(STANDALONE_HOOKS.read_text(encoding="utf-8"))
        standalone_commands = [
            hook["command"]
            for hook in standalone["hooks"]["hooks"]
            if hook["event"] == "message_submit"
        ]
        assert plugin_commands == standalone_commands

    def test_the_self_contained_form_stays_documentable(self) -> None:
        """The `uvx` fallback is a comment, so nothing else would notice it rotting.

        It exists for a machine with no `pip install Brain4Agent`: `uvx` fetches
        the package on first use, the way `npx -y` does. Three properties make it
        usable, and all are easy to lose in an edit:

        * the source is pinned, either as a PyPI version (`==0.5.0`) or as an
          exact git revision (`@v0.5.0`). An unpinned source makes uvx re-resolve
          HEAD on every prompt. Measured: a git source costs 20107 ms cold, which
          alone exhausts the 20 s hook timeout; the PyPI wheel costs 2352 ms.
        * it carries its own larger `timeout_secs`, because the first fetch is
          not instant and the 20 s the Python form uses is not enough.
        * it is commented out. The local `python -m` form is the default.

        Either pin satisfies this test. The shape that does not is a bare name or
        a branch, which is the one that silently drifts.
        """
        files = [BUNDLE / "hooks" / "b4a-recall.toml", STANDALONE_HOOKS]
        for path in files:
            text = path.read_text(encoding="utf-8")
            commands = [
                line.strip()
                for line in text.splitlines()
                if line.lstrip().startswith("# command =") and "uvx" in line
            ]
            assert commands, f"{path.name} no longer documents the uvx fallback"
            for line in commands:
                assert "recall-hook" in line
                pypi_pin = re.search(r"Brain4Agent==\d+\.\d+\.\d+", line)
                git_pin = re.search(r"Brain4Agent@[0-9a-zA-Z._-]+", line)
                assert pypi_pin or git_pin, (
                    f"{path.name}: the uvx source must pin an exact version or "
                    "revision; an unpinned source re-resolves on every prompt"
                )
                assert "@main" not in line and "@master" not in line, (
                    f"{path.name}: a branch pin drifts; pin a version or tag"
                )
            assert "# timeout_secs = " in text, (
                f"{path.name}: the uvx form needs its own larger timeout"
            )

    def test_the_active_form_needs_no_fetch(self) -> None:
        """The shipped command must be the local one, not the network one.

        Every prompt runs this. `uvx` costs 4458-5179 ms warm against 2902 ms for
        `python -m`, and the hook has 20 s to work with, so the network form is a
        documented fallback rather than the default.
        """
        for hook in self.hooks_document()["hooks"]["hooks"]:
            command = hook["command"]
            assert "uvx" not in command, (
                "the active hook fetches from the network on every prompt; "
                "keep uvx in the commented fallback instead"
            )
            assert "recall-hook" in command


class TestSkillCopies:
    def test_plugin_skill_is_byte_identical_to_the_standalone_one(self) -> None:
        """Two hand-maintained copies of one document drift; this forbids it.

        The plugin needs the skill inside its own directory, and the `cp -r`
        instructions need it at `integrations/skills/`. Rather than pick one and
        break the other path, both exist and this test refuses to let them
        diverge -- the same reason `test_docs_tool_list.py` exists.
        """
        assert (
            SKILL_SOURCE.read_bytes()
            == (BUNDLE / "skills" / "brain4agent" / "SKILL.md").read_bytes()
        ), (
            "integrations/skills/brain4agent/SKILL.md and the plugin's copy have "
            "diverged. Edit one, then copy it over the other."
        )


class TestNoLocalPaths:
    """The repository is public; a bundle must not carry one machine's paths."""

    @pytest.mark.parametrize("path", [PLUGIN_JSON], ids=["plugin.json"])
    def test_manifest_carries_no_absolute_path(self, path: Path) -> None:
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"[A-Za-z]:\\\\|[A-Za-z]:\\", text), (
            "plugin.json contains a Windows absolute path"
        )
        assert "/home/" not in text and "/Users/" not in text


class TestInstallerScript:
    """The one-command installer rewrites a line of TOML with a regex.

    That is two silent failure modes in one: a pattern that no longer matches
    leaves the hook without a database path and the installer still exits 0, and
    a path written into a double-quoted TOML string either fails to parse or
    eats the backslashes. Neither shows up at install time -- `plugins install`
    does not parse the hooks file at all, which a negative control proved by
    installing a bundle whose hooks file sets the rejected `working_dir`.

    So the pattern is read out of the script rather than copied here: if the
    script's anchor changes, these tests exercise the new one.
    """

    def script_text(self) -> str:
        assert INSTALLER_SCRIPT.is_file(), (
            "integrations/README.md tells the reader to run this script; it has to exist"
        )
        return INSTALLER_SCRIPT.read_text(encoding="utf-8")

    def anchor_pattern(self) -> str:
        """The single-quoted PowerShell regex the script uses to find the command."""
        match = re.search(r"\$pattern = '([^']+)'", self.script_text())
        assert match, "installer no longer assigns $pattern in the expected form"
        return match.group(1)

    def test_anchor_matches_the_shipped_command_exactly_once(self) -> None:
        hooks_text = (BUNDLE / "hooks" / "b4a-recall.toml").read_text(encoding="utf-8")
        hits = re.findall(self.anchor_pattern(), hooks_text, flags=re.MULTILINE)
        assert len(hits) == 1, (
            f"the installer's anchor matched {len(hits)} lines, not 1; "
            "a rewording of the hook command breaks the one-command install"
        )
        assert "recall-hook" in hits[0]

    def test_rewrite_keeps_the_path_parseable(self) -> None:
        """Replays the rewrite using the installer's own quoting, then parses it.

        The quoting is read out of the script, not written here. An earlier
        version of this test hardcoded the single quotes and passed while the
        installer emitted double ones -- a mutation probe caught it, asserting
        itself instead of the script.
        """
        prefix, suffix = self.toml_line_shape()
        assert prefix.rstrip().endswith("'") and suffix.lstrip().startswith("'"), (
            "the installer must build a TOML literal string (single quotes); "
            f"it builds {prefix!r} + command + {suffix!r} instead"
        )

        db_path = "C:/Users/example/memory/brain.db"
        hooks_text = (BUNDLE / "hooks" / "b4a-recall.toml").read_text(encoding="utf-8")
        command = (
            'python -X utf8 -m brain4agent --db "' + db_path + '" '
            "recall-hook --top-k 3 --max-chars 1500"
        )
        rewritten = re.sub(
            self.anchor_pattern(),
            lambda _: prefix + command + suffix,
            hooks_text,
            count=1,
        )
        document = tomllib.loads(rewritten)
        hooks = document["hooks"]["hooks"]
        assert len(hooks) == 1
        assert hooks[0]["event"] == "message_submit"
        assert db_path in hooks[0]["command"]

    def toml_line_shape(self) -> tuple[str, str]:
        """The text the installer wraps around the generated command."""
        match = re.search(
            r'\$tomlLine = "([^"]*)" \+ \$newCommand \+ "([^"]*)"', self.script_text()
        )
        assert match, (
            "installer no longer builds $tomlLine as prefix + $newCommand + suffix; "
            "this test cannot verify quoting it cannot read"
        )
        return match.group(1), match.group(2)

    def test_a_backslash_path_could_not_survive_a_basic_string(self) -> None:
        """Why the installer must emit a literal string, not a basic one.

        This is not hypothetical: `D:\\temp\\brain.db` parses as a tab followed by
        `emp`, and the hook then reads a path that does not exist and stays
        silent forever. The assertion is here so nobody "simplifies" the quoting.
        """
        windows_path = "C:\\Users\\example\\brain.db"
        basic = 'command = "python -m brain4agent --db ' + windows_path + '"'
        with pytest.raises(tomllib.TOMLDecodeError):
            tomllib.loads(basic)

        literal = "command = 'python -m brain4agent --db " + windows_path + "'"
        assert tomllib.loads(literal)["command"].endswith(windows_path)

    def test_installer_forwards_the_database_to_the_hook(self) -> None:
        """`--db` must be a global argument, or the rewrite produces a bad command.

        `brain4agent --db <path> recall-hook` only works because --db lives on the
        root parser. If it ever moved into a subcommand, the installer's command
        would fail at runtime while install still reported success.
        """
        from brain4agent.cli import build_parser

        args = build_parser().parse_args(["--db", "x.db", "recall-hook", "--top-k", "3"])
        assert str(args.db) == "x.db"
        assert args.func.__name__ == "cmd_recall_hook"
        assert args.top_k == 3
