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
        session. That is also why the database path cannot be an argument here:
        an absolute path is rejected, and a relative one would mean one database
        per workspace. The path has to arrive through BRAIN4AGENT_DB.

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
