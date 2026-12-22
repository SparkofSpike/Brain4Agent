"""Temporarily break the bundle three ways and confirm the tests notice.

Run from the repo root. Restores every file it touches, even on failure.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PLUGIN_JSON = REPO / "integrations" / "codewhale" / "brain4agent" / "plugin.json"
HOOKS = REPO / "integrations" / "codewhale" / "brain4agent" / "hooks" / "b4a-recall.toml"
SKILL_COPY = (
    REPO / "integrations" / "codewhale" / "brain4agent" / "skills" / "brain4agent" / "SKILL.md"
)


def run_tests() -> tuple[int, str]:
    result = subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8",
            "-m",
            "pytest",
            "tests/test_plugin_bundle.py",
            "-o",
            "addopts=",
            "-q",
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=300,
    )
    return result.returncode, result.stdout + result.stderr


def main() -> int:
    originals = {path: path.read_bytes() for path in (PLUGIN_JSON, HOOKS, SKILL_COPY)}
    failures: list[str] = []
    try:
        # 1. An unknown root key: CodeWhale rejects the whole bundle.
        manifest = json.loads(originals[PLUGIN_JSON])
        manifest["notes"] = "helpful extra field"
        PLUGIN_JSON.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        code, out = run_tests()
        print(f"[closed schema] exit={code} failing={out.count('FAILED')}")
        if code == 0:
            failures.append("unknown root key was not caught")

        # 2. A hook that pins its own working directory.
        PLUGIN_JSON.write_bytes(originals[PLUGIN_JSON])
        HOOKS.write_text(
            originals[HOOKS].decode()
            + '\n[[hooks.hooks]]\nname = "x"\nevent = "message_submit"\n'
            + 'command = "true"\nworking_dir = "C:/tmp"\n',
            encoding="utf-8",
        )
        code, out = run_tests()
        print(f"[working_dir / one file] exit={code} failing={out.count('FAILED')}")
        if code == 0:
            failures.append("a second hooks file and working_dir were accepted")

        # 3. The two SKILL.md copies drift by one byte.
        HOOKS.write_bytes(originals[HOOKS])
        drifted = originals[SKILL_COPY] + b"\n"
        SKILL_COPY.write_bytes(drifted)
        code, out = run_tests()
        print(f"[skill drift] exit={code} failing={out.count('FAILED')}")
        if code == 0:
            failures.append("skill drift was not caught")
    finally:
        for path, data in originals.items():
            path.write_bytes(data)

    code, out = run_tests()
    print(f"[restored] exit={code} failing={out.count('FAILED')}")
    if code != 0:
        print(out)
        return 1

    if failures:
        for line in failures:
            print("NOT CAUGHT:", line)
        return 1
    print("every mutation was caught and the restored bundle is green")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
