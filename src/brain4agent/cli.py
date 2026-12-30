"""Command line entry point.

    python -m brain4agent add "中文查询搜不到记忆" --role user
    python -m brain4agent search "中文查询为什么搜不到"
    python -m brain4agent stats

The search output deliberately prints ``missing`` when there is one. It is the
single most useful thing this tool can tell a person: not that it found nothing,
but which word in the question the corpus never contained.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sqlite3
import sys
from pathlib import Path

from brain4agent.evidence import describe
from brain4agent.paths import default_db, platform_db_path
from brain4agent.read import read as read_memory
from brain4agent.store import MemoryStore

__all__ = ["default_db", "main", "build_parser"]


def _open(args: argparse.Namespace) -> MemoryStore:
    return MemoryStore(args.db)


def _bad_value(exc: ValueError) -> int:
    """A value the caller mistyped is a message, not a traceback.

    The date flags, and the window rules in ``supersede``, are checked deep
    inside the store, so argparse sees nothing wrong and an unhandled
    ValueError reaches the top of ``main``. The MCP layer already turns these
    into a tool error; the CLI is the other way a caller reaches the same
    code, and owes the same courtesy.
    """
    print(str(exc), file=sys.stderr)
    return 1


def cmd_add(args: argparse.Namespace) -> int:
    store = _open(args)
    try:
        sid = args.session or store.new_session()
        try:
            mid = store.add(
                args.content,
                session_id=sid,
                role=args.role,
                tags=tuple(args.tags),
                valid_from=args.valid_from,
                known_from=args.known_from,
                writer=args.writer,
            )
        except ValueError as exc:
            return _bad_value(exc)
        print(f"stored in session {sid}")
        # The id is the handle every later act needs: supersede names two of
        # them, and a CLI that never shows one leaves the user no way to close
        # a window except by opening SQLite. Printed on its own line so nothing
        # parsing the first line has to change.
        print(f"memory id: {mid}")
        return 0
    finally:
        store.close()


def cmd_remember(args: argparse.Namespace) -> int:
    """Store a turn by distilling it into durable memories.

    Slower than add by design: one model call per turn. The trade is that a
    week of chit-chat does not end up competing with real memories at search
    time. Without an API key this degrades to storing the raw turn.
    """
    store = _open(args)
    try:
        try:
            ids = store.remember(
                args.content,
                session_id=args.session,
                role=args.role,
                tags=tuple(args.tags),
                valid_from=args.valid_from,
                known_from=args.known_from,
                writer=args.writer,
            )
        except ValueError as exc:
            return _bad_value(exc)
        if not ids:
            print("nothing durable in that turn -- not stored")
            return 0
        first = store._by_session_memory(ids[0])
        where = first.session_id if first else args.session or "?"
        print(f"stored {len(ids)} memories in session {where}")
        for mid in ids:
            mem = store._by_session_memory(mid)
            if mem:
                print(f"  [{mem.kind} {mem.importance:.1f}] {mem.content[:90]}")
        return 0
    finally:
        store.close()


def cmd_exchange(args: argparse.Namespace) -> int:
    store = _open(args)
    try:
        sid = store.add_exchange(
            user=args.user,
            assistant=args.assistant,
            session_id=args.session,
            writer=args.writer,
        )
        print(f"stored exchange in session {sid}")
        return 0
    finally:
        store.close()


def _read_prompt() -> str:
    """Read a prompt from stdin, whatever encoding the shell handed us.

    Windows is the reason this exists. ``sys.stdin.read()`` decodes with the
    locale codec (cp936 on a Chinese system), so UTF-8 bytes arrive as mojibake
    and a Chinese prompt matches nothing. PowerShell may also hand over UTF-16
    with a BOM when it is piping a string rather than a file. Neither failure is
    loud: the search just returns nothing.
    """
    raw = sys.stdin.buffer.read()
    if not raw.strip():
        return ""
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16", errors="replace").strip()
    return raw.decode("utf-8-sig", errors="replace").strip()


def cmd_recall_context(args: argparse.Namespace) -> int:
    """Print memory relevant to a prompt read from stdin, ready to inject.

    MCP is pull-only: a server cannot volunteer a memory, so an agent sees one
    only when it decides to call ``b4a_recall``. That covers "the user asked
    about something from before" and misses "the task is about to touch
    something we have context on". A client can close that gap with a hook --
    run this before handing the prompt to the model and prepend the output --
    but only if the output is already shaped for injection and silent when
    there is nothing worth saying.

    Silence is the common case. A hook that emits "no memories found" every turn
    trains the model to skip the block entirely.
    """
    prompt = _read_prompt()
    if not prompt:
        return 0

    store = _open(args)
    try:
        block = _recall_block(
            store,
            prompt,
            top_k=args.top_k,
            max_chars=args.max_chars,
            tags=tuple(args.tags) or None,
            writers=tuple(args.writer) or None,
        )
    finally:
        store.close()

    if block:
        sys.stdout.write(block + "\n")
    return 0


RECALL_HEADER = (
    "## Possibly relevant memory\n\n"
    "Excerpts from earlier sessions on this machine, retrieved by keyword\n"
    "match. They may be about a different task. Use them only if they help,\n"
    "and say when you are relying on one.\n"
)


def _recall_block(
    store: MemoryStore,
    prompt: str,
    *,
    top_k: int,
    max_chars: int,
    tags: tuple[str, ...] | None = None,
    writers: tuple[str, ...] | None = None,
) -> str:
    """The injectable memory block for a prompt, or the empty string.

    Shared by the plain-text hook (``recall-context``) and the CodeWhale hook
    (``recall-hook``): both have to answer the same question with the same
    excerpts, so the shaping lives here rather than in two call sites that can
    drift. Returns ``""`` whenever there is nothing worth saying, which is the
    common case -- a block emitted every turn teaches the model to skip it.
    """
    result = store.search(prompt, top_k=top_k, tags=tags, writers=writers)
    if result.empty:
        return ""

    blocks: list[str] = []
    used = len(RECALL_HEADER)
    for e in result.evidence:
        text = store.session_text(e.session_id).strip()
        if not text:
            continue
        block = f"\n[{e.session_id} · coverage {e.coverage:.2f}]\n{text}"
        if used + len(block) > max_chars:
            remaining = max_chars - used
            if remaining < 200:
                break
            block = block[:remaining] + "\n…"
        blocks.append(block)
        used += len(block)
        if used >= max_chars:
            break

    if not blocks:
        return ""
    return RECALL_HEADER + "".join(blocks)


# CodeWhale's `message_submit` hook accepts a replacement of at most 32 000
# characters; a longer one is logged and silently ignored. Stay well under it so
# a long user prompt plus the injected block is never thrown away.
HOOK_MAX_REPLACEMENT = 30_000

# Claude Code appends `UserPromptSubmit` stdout as context and reads no size
# field, so there is no client cap to respect. The bound is ours: a block that
# dwarfs the prompt is one the model skips, and a fixed ceiling keeps a hook
# that runs on every turn from costing more as a conversation grows.
CLAUDE_CODE_MAX_CONTEXT = 8_000

# The two payload shapes this understands. `codewhale` is CodeWhale's
# `message_submit`; `claude-code` is Claude Code's `UserPromptSubmit`.
HOOK_FORMATS = ("codewhale", "claude-code")


def _hook_prompt(payload: dict, fmt: str) -> str:
    """The user's prompt out of a hook payload, or "" when it is not there.

    Kept separate from the two output shapes because the field name is the whole
    of what differs on the way in: CodeWhale nests the submission under ``text``,
    Claude Code puts the prompt under ``prompt``. A client that renames either
    field should fail to inject, never inject the wrong thing -- so an absent or
    non-string value returns "" and the hook stays silent.
    """
    field = "prompt" if fmt == "claude-code" else "text"
    value = payload.get(field)
    return value if isinstance(value, str) and value.strip() else ""


def cmd_recall_hook(args: argparse.Namespace) -> int:
    """Handle a client hook payload on stdin. JSON in; the shape depends on format.

    Two clients, two contracts, one retrieval path:

    * ``--format codewhale`` (default): CodeWhale's ``message_submit``. The
      answer is ``{"text": "<memory>\\n\\n<original>"}``, a *replacement* of what
      the user submitted. Empty stdout, a missing ``text`` key or ``{"text": ""}``
      all leave the prompt untouched.
    * ``--format claude-code``: Claude Code's ``UserPromptSubmit``. Plain-text
      stdout is *appended as extra context*; the client does not offer a
      replacement, so the block goes out on its own.

    The difference that matters is failure. CodeWhale reads an absent ``text`` as
    "leave it alone". Claude Code reserves exit 2 for "block this prompt", so a
    hook that dies that way costs the user their message. Every path here
    therefore returns 0 -- silence is how this declines to act.

    The PowerShell CJK trap does not apply to either: both clients spawn the
    command directly and speak JSON over a pipe, so the prompt never passes
    through a console code page.
    """
    raw = sys.stdin.buffer.read()
    if not raw.strip():
        return 0
    try:
        payload = json.loads(raw.decode("utf-8-sig", errors="replace"))
    except ValueError:
        return 0
    if not isinstance(payload, dict):
        return 0

    text = _hook_prompt(payload, args.format)
    if not text:
        return 0
    # A missing database is the normal state on a fresh machine, not an error.
    if not Path(args.db).is_file():
        return 0

    store = _open(args)
    try:
        block = _recall_block(
            store,
            text,
            top_k=args.top_k,
            max_chars=args.max_chars,
            tags=tuple(args.tags) or None,
            writers=tuple(args.writer) or None,
        )
    finally:
        store.close()

    if not block:
        return 0

    if args.format == "claude-code":
        # Plain text, appended after the prompt by the client. Truncated rather
        # than dropped: unlike the replacement form there is no whole-submission
        # cap to protect, so the useful head of the block still gets sent.
        if len(block) > CLAUDE_CODE_MAX_CONTEXT:
            block = block[:CLAUDE_CODE_MAX_CONTEXT] + "\n…"
        sys.stdout.buffer.write(block.encode("utf-8"))
        sys.stdout.buffer.flush()
        return 0

    combined = block + "\n\n" + text
    if len(combined) > HOOK_MAX_REPLACEMENT:
        # Dropping the injection beats having CodeWhale discard the whole
        # replacement: the user's prompt still goes through, just without
        # memory. Truncating the prompt itself would be worse.
        return 0

    # Written as raw UTF-8 bytes so the console code page never touches it.
    sys.stdout.buffer.write(json.dumps({"text": combined}, ensure_ascii=False).encode("utf-8"))
    sys.stdout.buffer.flush()
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    store = _open(args)
    try:
        try:
            result = store.search(
                args.query,
                top_k=args.top_k,
                tags=tuple(args.tags) or None,
                writers=tuple(args.writer) or None,
                as_of=args.as_of,
                known_as_of=args.known_as_of,
            )
        except ValueError as exc:
            return _bad_value(exc)
        if result.empty:
            print(f"no evidence for {args.query!r}")
            print(f"({result.sessions_searched} sessions searched)")
            if result.corpus_missing:
                # The strongest thing an empty result can say.
                print(f"corpus has no: {', '.join(result.corpus_missing)}")
            return 1

        print(describe(result))
        for e in result.evidence:
            matched = store.memory(e.matched_memory_id or e.memory.id) or e.memory
            who = f"  writer={matched.writer}" if matched.writer else ""
            print()
            print(f"--- {e.session_id}  score={e.score:.2f}  coverage={e.coverage:.2f}{who} ---")
            if e.missing_terms:
                print(f"this session lacks: {', '.join(e.missing_terms)}")
            print(store.session_text(e.session_id))
        return 0
    finally:
        store.close()


def cmd_import(args: argparse.Namespace) -> int:
    """Bulk-load turns from JSONL, one object per line.

    Expected shape, all keys optional except content:

        {"session_id": "s1", "role": "assistant", "content": "..."}

    Other keys are ignored. ``role`` is validated here for the same reason the
    ``add`` command restricts it: a typo stored today is a session read back
    with an impossible role tomorrow.

    A missing session_id starts a new session. Imported as one transaction --
    a thousand individual commits costs more than the thousand writes.
    """
    path = Path(args.path)
    if not path.exists():
        print(f"no such file: {path}", file=sys.stderr)
        return 1

    store = _open(args)
    try:
        turns = 0
        sessions: set[str] = set()
        # One transaction for the whole file. Any bad line aborts the import and
        # rolls back -- a half-imported history is worse than none, because the
        # caller cannot tell how far it got.
        try:
            with store.batch(), path.open("r", encoding="utf-8-sig") as fh:
                # utf-8-sig, and streamed rather than read whole: hand-written
                # files often carry a BOM, and an import is the one operation
                # likely to be pointed at a large file.
                for lineno, line in enumerate(fh, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"line {lineno}: {exc}") from exc
                    if not isinstance(obj, dict):
                        raise ValueError(
                            f"line {lineno}: expected a JSON object, got {type(obj).__name__}"
                        )
                    content = obj.get("content")
                    if not isinstance(content, str):
                        raise ValueError(f"line {lineno}: 'content' must be a string")
                    content = content.strip()
                    if not content:
                        continue
                    sid = obj.get("session_id") or store.new_session()
                    # Default only when the key is absent. An explicit null is a
                    # bad value, not a missing one, and must reach the check.
                    role = obj.get("role", "user")
                    if not isinstance(role, str) or role not in {
                        "user",
                        "assistant",
                        "system",
                    }:
                        raise ValueError(
                            f"line {lineno}: 'role' must be user, assistant or system, got {role!r}"
                        )
                    store.add(content, session_id=sid, role=role)
                    sessions.add(sid)
                    turns += 1
        except ValueError as exc:
            print(f"import aborted, nothing written: {exc}", file=sys.stderr)
            return 1
        print(f"imported {turns} turns across {len(sessions)} sessions")
        return 0
    finally:
        store.close()


def cmd_ask(args: argparse.Namespace) -> int:
    """Retrieve then read: an answer instead of a pile of sessions."""
    store = _open(args)
    try:
        result = read_memory(store, args.query, top_k=args.top_k)
        if result.answer is None:
            print(
                "no model configured (set BRAIN4AGENT_LLM_KEY); use 'search' to get the evidence",
                file=sys.stderr,
            )
            return 1
        print(result.answer)
        return 0
    finally:
        store.close()


def cmd_sessions(args: argparse.Namespace) -> int:
    store = _open(args)
    try:
        if not store._by_session:
            print("(no sessions)")
            return 0
        for sid in store._by_session:
            turns = store.session(sid)
            first = turns[0].content[:40].replace("\n", " ")
            print(f"{sid}  {len(turns):2d} turns  {first}")
        return 0
    finally:
        store.close()


def cmd_duplicates(args: argparse.Namespace) -> int:
    """Print the groups of memories that say the same thing more than once.

    Reports only -- this never merges. Two memories may look identical and still
    belong to different projects, and only the caller can tell (D-028). The point
    is to make the repetition visible instead of leaving it in a library method
    no one could reach (D-055, D-057).
    """
    store = _open(args)
    try:
        groups = store.duplicate_groups(min_size=args.min_size)
        rows = sum(len(g) for g in groups)
        print(f"{len(groups)} groups, {rows} memories duplicated")
        for members in groups[: args.limit]:
            print(f"  {len(members):4d} copies  {members[0].content[:60].replace(chr(10), ' ')}")
            print(f"           {len({m.session_id for m in members})} sessions")
        if len(groups) > args.limit:
            print(f"  ... {len(groups) - args.limit} more groups (pass --limit)")
        return 0
    finally:
        store.close()


def cmd_stats(args: argparse.Namespace) -> int:
    store = _open(args)
    try:
        st = store.stats()
        print(f"turns    {st['turns']}")
        print(f"sessions {st['sessions']}")
        print(f"terms    {st['index_terms']}")
        counts = store.writer_counts()
        if counts:
            by = ", ".join(f"{name or '(unnamed)'}={n}" for name, n in counts.items())
            print(f"writers  {by}")
        if st["graveyard"]:
            print(f"archived {st['graveyard']}  (deleted, see `grave`; restore with `restore`)")
        hint = store.compaction_hint()
        if hint:
            print(f"compact  {hint['suggestion']}")
        print(f"db       {args.db}")
        return 0
    finally:
        store.close()


def cmd_compact(args: argparse.Namespace) -> int:
    """Return free space to the filesystem after deletions.

    Deleting rows never shrinks the file, and in WAL mode the deletes sit in the
    log, so a pruned store can be *larger* than before it was pruned. This is
    the only command that gives the space back.
    """
    store = _open(args)
    try:
        result = store.compact(dry_run=not args.apply)
        print(f"main  {result['main']:>12,} bytes")
        print(f"wal   {result['wal']:>12,} bytes")
        print(f"shm   {result['shm']:>12,} bytes")
        if args.apply:
            print(f"total {result['total']:>12,} bytes")
            print(f"reclaimed {result['reclaimed']:,} bytes")
            return 0
        print(f"total {result['total']:>12,} bytes")
        print("(dry run -- pass --apply to rewrite the file and truncate the log)")
        return 0
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    finally:
        store.close()


def cmd_relocate_db(args: argparse.Namespace) -> int:
    """Copy an existing database to this platform's default location.

    The default used to be ``./brain.db``, so anyone who used this before the
    change has a database sitting in whichever directory they happened to run
    the CLI from. Nothing moves it automatically: silently relocating a file on
    someone else's disk is not a decision a default may make, and guessing wrong
    costs them the memories they came for.

    The copy goes through SQLite's own backup API rather than a file copy. In WAL
    mode the newest commits are in the ``-wal`` sibling, not the main file, so
    copying ``brain.db`` alone can produce a database that is missing the most
    recent writes with no error to show for it.

    The source is never deleted and never modified. If the copy verifies, this
    prints the source path and leaves removing it to the person.
    """
    source = Path(args.source) if args.source else Path("brain.db")
    target = Path(args.target) if args.target else platform_db_path()

    if not source.is_file():
        print(f"no database at {source}", file=sys.stderr)
        print(
            "pass --from <path> if it lives somewhere else; `stats` prints the `db` line",
            file=sys.stderr,
        )
        return 1

    if source.resolve() == target.resolve():
        print(f"source and target are the same file: {source}", file=sys.stderr)
        return 1

    # Read-only, so a typo cannot create an empty database at the source path.
    try:
        con = sqlite3.connect(f"file:{source.as_posix()}?mode=ro", uri=True)
        try:
            rows = con.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
            sessions = con.execute("SELECT COUNT(DISTINCT session_id) FROM memories").fetchone()[0]
        finally:
            con.close()
    except sqlite3.DatabaseError as exc:
        print(f"not a readable Brain4Agent database: {source} ({exc})", file=sys.stderr)
        return 1

    target_exists = target.is_file()
    target_rows = 0
    if target_exists:
        try:
            con = sqlite3.connect(f"file:{target.as_posix()}?mode=ro", uri=True)
            try:
                target_rows = con.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
            finally:
                con.close()
        except sqlite3.DatabaseError:
            target_rows = -1

    print(f"from    {source}")
    print(f"        {rows:,} memories in {sessions:,} sessions")
    print(f"to      {target}")
    if not target_exists:
        print("        (does not exist yet)")
    elif target_rows:
        print(f"        {target_rows:,} memories already there")

    if target_exists and target_rows != 0 and not args.force:
        print("", file=sys.stderr)
        print(
            "target already has memories; refusing to overwrite. Merge by hand, or pass "
            "--force to replace it (the old file is kept as .replaced)",
            file=sys.stderr,
        )
        return 1

    if not args.apply:
        print("(dry run -- pass --apply to copy)")
        return 0

    target.parent.mkdir(parents=True, exist_ok=True)
    if target_exists:
        backup_path = target.with_suffix(target.suffix + ".replaced")
        target.replace(backup_path)
        print(f"kept    {backup_path}")

    src = sqlite3.connect(str(source))
    dst = sqlite3.connect(str(target))
    try:
        src.backup(dst)
        copied = dst.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
    finally:
        dst.close()
        src.close()

    if copied != rows:
        print(
            f"copy did not verify: source has {rows:,} memories, target has {copied:,}",
            file=sys.stderr,
        )
        return 1

    print(f"copied  {copied:,} memories")
    print("")
    print("The source is untouched. Point the MCP server and the hook at the new file,")
    print("or unset BRAIN4AGENT_DB so they fall back to it:")
    print(f"  {target}")
    print("Then delete the old file once `stats` shows what you expect.")
    return 0


def cmd_prune(args: argparse.Namespace) -> int:
    """Keep only the most recently written sessions."""
    store = _open(args)
    try:
        before = store.stats()["sessions"]
        removed = store.prune(keep_sessions=args.keep)
        print(f"removed {removed} sessions, {before} -> {store.stats()['sessions']}")
        return 0
    finally:
        store.close()


def cmd_grave(args: argparse.Namespace) -> int:
    """Show what was deleted, so a prune can be reviewed after the fact."""
    store = _open(args)
    try:
        rows = store.grave(limit=args.limit)
        total = store.graveyard_size()
        if not rows:
            print("nothing deleted")
            return 0
        for row in rows:
            first = row["content"].splitlines()[0][:80] if row["content"] else ""
            print(
                f"{row['id'][:12]}  {row['deleted_at'][:19]}  {row['reason']:<17} "
                f"w={row['weight']:.2f}  {first}"
            )
        if total > len(rows):
            print(f"... {total - len(rows)} more; raise --limit to see them")
        return 0
    finally:
        store.close()


def cmd_restore(args: argparse.Namespace) -> int:
    """Put deleted memories back. Undoes prune, prune-by-weight and forget."""
    if bool(args.session) == bool(args.memory):
        print("pass exactly one of --session or --memory", file=sys.stderr)
        return 2
    store = _open(args)
    try:
        restored = store.restore(session_id=args.session, memory_id=args.memory)
        if not restored:
            where = args.session or args.memory
            print(f"nothing archived for {where}", file=sys.stderr)
            return 1
        print(f"restored {restored} memories")
        return 0
    finally:
        store.close()


def cmd_forget(args: argparse.Namespace) -> int:
    store = _open(args)
    try:
        removed = store.forget_session(args.session)
        print(f"removed {removed} turns from {args.session}")
        return 0 if removed else 1
    finally:
        store.close()


def cmd_reinforce(args: argparse.Namespace) -> int:
    """Raise one memory's weight, the manual counterpart to retrieval's own.

    Exit 1 on an unknown id, matching ``forget``: the caller named a row and it
    is not there.
    """
    store = _open(args)
    try:
        weight = store.reinforce(args.memory)
        if weight is None:
            print(f"no such memory: {args.memory}", file=sys.stderr)
            return 1
        print(f"{args.memory} weight {weight:.3f}")
        return 0
    finally:
        store.close()


def cmd_decay(args: argparse.Namespace) -> int:
    """Decay weights, skipping memories retrieval has actually used.

    Nothing is deleted here -- this only lowers weights, and ``prune-by-weight``
    is the separate, guarded step that acts on them. The split is deliberate:
    decaying is reversible by reinforcing, deleting is not.
    """
    store = _open(args)
    try:
        changed = store.decay(
            factor=args.factor,
            floor=args.floor,
            protect_accessed=not args.no_protect,
        )
        print(
            f"decayed {changed} of {store.stats()['turns']} memories "
            f"by {args.factor}" + ("" if args.no_protect else ", used ones skipped")
        )
        return 0
    finally:
        store.close()


def cmd_prune_by_weight(args: argparse.Namespace) -> int:
    """Delete weight-decayed memories, refusing to wipe the store by accident.

    Dry run by default. Deleting is irreversible and this command exists to
    forget a little, not to empty a database -- the measured failure mode was
    exactly that, all rows at default weight dropping below the floor at once.
    ``--apply`` is the acknowledgement that you looked at the count first.

    ``--force`` is the second, separate acknowledgement: it lifts the
    bulk-deletion guard, so taking most of the store is allowed when you mean it.
    """
    store = _open(args)
    try:
        try:
            removed = store.prune_by_weight(
                floor=args.floor,
                dry_run=not args.apply,
                max_fraction=1.0 if args.force else 0.5,
            )
        except ValueError as exc:
            return _bad_value(exc)
        verb = "would remove" if not args.apply else "removed"
        print(f"{verb} {removed} memories below weight {args.floor}")
        if not args.apply:
            print("(dry run -- pass --apply to delete)")
        return 0
    finally:
        store.close()


def cmd_supersede(args: argparse.Namespace) -> int:
    """Close ``old``'s window and point it at ``new``.

    Without this command the CLI could ask a dated question but never end a
    fact's validity, so every window opened by ``--valid-from`` stayed open
    forever and ``--as-of`` could only ever add history, never correct it. The
    MCP surface has had the pair since the bitemporal work; a CLI that cannot
    do it is a different product on the same database.

    Exit 1 on an unknown id, matching ``forget``: the caller asked about two
    specific rows and one of them is not there to act on.
    """
    store = _open(args)
    try:
        try:
            linked = store.supersede(
                args.old,
                args.new,
                valid_to=args.valid_to,
                known_to=args.known_to,
            )
        except ValueError as exc:
            return _bad_value(exc)
        if not linked:
            print(f"no such memory: {args.old} or {args.new}", file=sys.stderr)
            return 1
        old = store._by_session_memory(args.old)
        closes = old.valid_to if old is not None else args.valid_to or "?"
        print(f"{args.old} now ends at {closes}, replaced by {args.new}")
        return 0
    finally:
        store.close()


def cmd_unsupersede(args: argparse.Namespace) -> int:
    """Undo a supersession, reopening the window.

    Returns 1 when there was nothing to undo, for the same reason
    ``unsupersede`` returns False rather than raising: "already undone" is not
    a failure, and a script that retries after a crash should be able to say
    so without inspecting error text.
    """
    store = _open(args)
    try:
        undone = store.unsupersede(args.memory)
        if not undone:
            print(f"nothing to undo for {args.memory}", file=sys.stderr)
            return 1
        print(f"{args.memory} is no longer superseded")
        return 0
    finally:
        store.close()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="brain4agent",
        description="Long-term memory for agents. Chinese-first, no model in the core path.",
    )
    p.add_argument("--db", type=Path, default=default_db(), help="database path")
    sub = p.add_subparsers(dest="command", required=True)

    a = sub.add_parser("add", help="store one turn")
    a.add_argument("content")
    a.add_argument("--session", "-s", default=None)
    a.add_argument("--role", default="user", choices=["user", "assistant", "system"])
    a.add_argument("--tag", action="append", dest="tags", default=[], help="label; repeatable")
    a.add_argument(
        "--writer",
        default="",
        metavar="NAME",
        help=(
            "who is writing this: the calling agent's own name, e.g. "
            "'SpikeBot 000(CodeWhale-LOCAL)'; default is your own name"
        ),
    )
    a.add_argument(
        "--valid-from",
        dest="valid_from",
        default=None,
        metavar="WHEN",
        help=(
            "when this became true, if that is not now (ISO instant, e.g. 2026-01-15); "
            "recorded separately from when it was learned"
        ),
    )
    a.add_argument(
        "--known-from",
        dest="known_from",
        default=None,
        metavar="WHEN",
        help=(
            "when you came to know this, if that is not now (ISO instant); the "
            "other axis: --valid-from says when it was true, this says when the "
            "store started believing it"
        ),
    )
    a.set_defaults(func=cmd_add)

    r = sub.add_parser("remember", help="distil a turn into durable memories")
    r.add_argument("content")
    r.add_argument("--session", "-s", default=None)
    r.add_argument("--role", default="user", choices=["user", "assistant", "system"])
    r.add_argument("--tag", action="append", dest="tags", default=[], help="label; repeatable")
    r.add_argument(
        "--writer",
        default="",
        metavar="NAME",
        help=(
            "who is writing this: the calling agent's own name, e.g. "
            "'SpikeBot 000(CodeWhale-LOCAL)'; default is your own name"
        ),
    )
    r.add_argument(
        "--valid-from",
        dest="valid_from",
        default=None,
        metavar="WHEN",
        help=(
            "when this became true, if that is not now (ISO instant, e.g. 2026-01-15); "
            "recorded separately from when it was learned"
        ),
    )
    r.add_argument(
        "--known-from",
        dest="known_from",
        default=None,
        metavar="WHEN",
        help=(
            "when you came to know this, if that is not now (ISO instant); "
            "survives distillation, unlike a value inferred from the text"
        ),
    )
    r.set_defaults(func=cmd_remember)

    e = sub.add_parser("exchange", help="store a user/assistant pair as one session")
    e.add_argument("user")
    e.add_argument("assistant")
    e.add_argument("--session", "-s", default=None)
    e.add_argument(
        "--writer",
        default="",
        metavar="NAME",
        help=(
            "who is writing this: the calling agent's own name, e.g. "
            "'SpikeBot 000(CodeWhale-LOCAL)'; default is your own name"
        ),
    )
    e.set_defaults(func=cmd_exchange)

    s = sub.add_parser("search", help="search and show evidence")
    s.add_argument("query")
    s.add_argument("--top-k", "-k", type=int, default=3)
    s.add_argument("--tag", action="append", dest="tags", default=[], help="filter; repeatable")
    s.add_argument(
        "--writer",
        action="append",
        dest="writer",
        default=[],
        metavar="NAME",
        help="only memories written by this agent; repeatable; exact match",
    )
    s.add_argument(
        "--as-of",
        dest="as_of",
        default=None,
        metavar="WHEN",
        help=(
            "ask the question as it stood at an ISO instant, e.g. 2026-03-01; "
            "only memories whose validity window covers that instant are shown"
        ),
    )
    s.add_argument(
        "--known-as-of",
        dest="known_as_of",
        default=None,
        metavar="WHEN",
        help=(
            "ask what the store believed at an ISO instant, true or not; filters "
            "the transaction window instead of the validity window"
        ),
    )
    s.set_defaults(func=cmd_search)

    rc = sub.add_parser(
        "recall-context", help="print memory relevant to a prompt on stdin (for hooks)"
    )
    rc.add_argument("--top-k", "-k", type=int, default=3)
    rc.add_argument("--max-chars", type=int, default=1500)
    rc.add_argument("--tag", action="append", dest="tags", default=[])
    rc.add_argument(
        "--writer",
        action="append",
        dest="writer",
        default=[],
        metavar="NAME",
        help="only memories written by this agent; repeatable; exact match",
    )
    rc.set_defaults(func=cmd_recall_context)

    rh = sub.add_parser(
        "recall-hook",
        help="client hook: JSON payload on stdin, shape set by --format",
    )
    rh.add_argument(
        "--format",
        choices=HOOK_FORMATS,
        default="codewhale",
        help=(
            "codewhale: message_submit, answers with a JSON replacement; "
            "claude-code: UserPromptSubmit, answers with plain-text context"
        ),
    )
    rh.add_argument("--top-k", "-k", type=int, default=3)
    rh.add_argument("--max-chars", type=int, default=1500)
    rh.add_argument("--tag", action="append", dest="tags", default=[])
    rh.add_argument(
        "--writer",
        action="append",
        dest="writer",
        default=[],
        metavar="NAME",
        help="only memories written by this agent; repeatable; exact match",
    )
    rh.set_defaults(func=cmd_recall_hook)

    q = sub.add_parser("ask", help="retrieve and answer in one step")
    q.add_argument("query")
    q.add_argument("--top-k", "-k", type=int, default=5)
    q.set_defaults(func=cmd_ask)

    i = sub.add_parser("import", help="bulk-load turns from JSONL")
    i.add_argument("path")
    i.set_defaults(func=cmd_import)

    sub.add_parser("sessions", help="list sessions").set_defaults(func=cmd_sessions)

    du = sub.add_parser("duplicates", help="list groups of memories saying the same thing")
    du.add_argument("--min-size", type=int, default=2, help="smallest group to report")
    du.add_argument("--limit", type=int, default=15, help="groups to print")
    du.set_defaults(func=cmd_duplicates)

    sub.add_parser("stats", help="show counts").set_defaults(func=cmd_stats)

    pr = sub.add_parser("prune", help="keep only the newest N sessions")
    pr.add_argument("--keep", type=int, required=True)
    pr.set_defaults(func=cmd_prune)

    f = sub.add_parser("forget", help="delete a session")
    f.add_argument("session")
    f.set_defaults(func=cmd_forget)

    g = sub.add_parser("grave", help="list deleted memories, newest first")
    g.add_argument("--limit", type=int, default=20, help="how many rows to show")
    g.set_defaults(func=cmd_grave)

    c = sub.add_parser("compact", help="reclaim disk space left behind by deletions")
    c.add_argument(
        "--apply",
        action="store_true",
        help="rewrite the file and truncate the WAL; without it this only reports",
    )
    c.set_defaults(func=cmd_compact)

    mv = sub.add_parser(
        "relocate-db",
        help="copy a database left at ./brain.db to this platform's default location",
    )
    mv.add_argument(
        "--from",
        dest="source",
        metavar="PATH",
        help="the database to copy (default: ./brain.db in the current directory)",
    )
    mv.add_argument(
        "--to",
        dest="target",
        metavar="PATH",
        help="where to copy it (default: the platform default location)",
    )
    mv.add_argument(
        "--apply",
        action="store_true",
        help="actually copy; without it this only reports what would move",
    )
    mv.add_argument(
        "--force",
        action="store_true",
        help="replace a target that already holds memories, keeping it as .replaced",
    )
    mv.set_defaults(func=cmd_relocate_db)

    r = sub.add_parser("restore", help="bring deleted memories back")
    r.add_argument("--session", help="restore every archived turn from a session")
    r.add_argument("--memory", help="restore one memory by id")
    r.set_defaults(func=cmd_restore)

    sp = sub.add_parser(
        "supersede",
        help="close an old memory's validity window, pointing it at its replacement",
    )
    sp.add_argument("old", metavar="OLD_ID", help="the memory being replaced")
    sp.add_argument("new", metavar="NEW_ID", help="the memory that replaces it")
    sp.add_argument(
        "--valid-to",
        dest="valid_to",
        default=None,
        metavar="WHEN",
        help=(
            "when the old fact stopped being true, if that differs from when the "
            "replacement starts (ISO instant); defaults to the replacement's valid_from"
        ),
    )
    sp.add_argument(
        "--known-to",
        dest="known_to",
        default=None,
        metavar="WHEN",
        help=(
            "when the store stopped believing the old memory (ISO instant); "
            "defaults to the replacement's known_from -- when the correction was "
            "recorded, not when it took effect"
        ),
    )
    sp.set_defaults(func=cmd_supersede)

    rf = sub.add_parser("reinforce", help="raise one memory's reinforcement weight")
    rf.add_argument("memory", metavar="MEMORY_ID")
    rf.set_defaults(func=cmd_reinforce)

    dc = sub.add_parser("decay", help="lower weights, skipping memory retrieval has used")
    dc.add_argument("--factor", type=float, default=0.95, help="multiply every weight by this")
    dc.add_argument("--floor", type=float, default=0.0, help="never decay below this")
    dc.add_argument(
        "--no-protect",
        dest="no_protect",
        action="store_true",
        help="also decay memories a search has returned (the old uniform behaviour)",
    )
    dc.set_defaults(func=cmd_decay)

    pw = sub.add_parser(
        "prune-by-weight",
        help="delete memories that decayed below a weight (dry run unless --apply)",
    )
    pw.add_argument("--floor", type=float, default=0.05)
    pw.add_argument("--apply", action="store_true", help="actually delete, not just count")
    pw.add_argument(
        "--force",
        action="store_true",
        help="allow deleting more than half the store (lifts the bulk guard)",
    )
    pw.set_defaults(func=cmd_prune_by_weight)

    us = sub.add_parser("unsupersede", help="undo a supersession, reopening the window")
    us.add_argument("memory", metavar="MEMORY_ID")
    us.set_defaults(func=cmd_unsupersede)

    return p


def _force_utf8_output() -> None:
    """Write UTF-8 to stdout/stderr, and never crash on an unencodable character.

    On a Chinese Windows console the default encoding is cp936, so printing a
    memory containing an emoji raised UnicodeEncodeError and exited non-zero
    after the work had already succeeded. errors="replace" keeps the exit code
    honest at the cost of a garbled glyph.

    Note this cannot fix argv: Python decoded the command line with the locale
    encoding before this ran. Set PYTHONUTF8=1 on Windows for full support.
    """
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError):  # exotic streams
            stream.reconfigure(encoding="utf-8", errors="replace")


def main(argv: list[str] | None = None) -> int:
    _force_utf8_output()
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
