"""MCP server over stdio, standard library only.

Why not the official SDK: this project's whole constraint is that the core adds
no dependency until a measured number demands it (D-004), and the stdio
transport is four methods over newline-delimited JSON-RPC. Pulling in a package
to serialize four dicts would be the largest thing in the install.

The one rule that matters here: **stdout carries protocol messages and nothing
else.** A stray ``print`` corrupts the stream and the client sees a parse error
instead of a tool result. Every diagnostic goes to stderr.

Run it::

    python -m brain4agent.mcp_server

Client configuration (Claude Desktop, CodeWhale, anything MCP):

    {"mcpServers": {"brain4agent": {
        "command": "python",
        "args": ["-m", "brain4agent.mcp_server"],
        "env": {"BRAIN4AGENT_DB": "/path/to/brain.db"}
    }}}
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
import traceback
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from brain4agent import __version__
from brain4agent.read import read as read_memory
from brain4agent.store import MemoryStore

PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "brain4agent"

TOOLS: list[dict[str, Any]] = [
    {
        "name": "b4a_remember",
        "description": (
            "Store one turn in long-term memory. The turn is stored verbatim by "
            "default; pass distil=true to run a model call that keeps only durable "
            "memories (facts, decisions, errors, preferences). Distilling costs a "
            "model call per turn and measurably hurts retrieval -- store raw and let "
            "b4a_ask extract at read time. Pass session_id to append to an existing "
            "conversation. Pass writer as your own agent name -- the default you "
            "should use -- so a store shared by several agents can say whose claim "
            "each memory is."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "content": {"type": "string", "description": "The text to remember."},
                "session_id": {
                    "type": "string",
                    "description": "Existing session to append to. Omit to start a new one.",
                },
                "role": {
                    "type": "string",
                    "enum": ["user", "assistant", "system"],
                    "default": "user",
                },
                "distil": {
                    "type": "boolean",
                    "default": False,
                    "description": (
                        "Run a model call to extract durable memories instead of "
                        "storing the turn verbatim. Off by default: measured worse "
                        "for retrieval, and it needs a model."
                    ),
                },
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Optional labels, no spaces, e.g. ['scope:code']. Retrieval "
                        "can filter on them. Use them for what the text does not say: "
                        "which project, which domain. An untagged memory matches any "
                        "tag filter."
                    ),
                },
                "kind": {
                    "type": "string",
                    "default": "raw",
                    "description": (
                        "What kind of memory this is: raw, decision, error, preference. "
                        "Also written as a kind: tag so retrieval can filter on it."
                    ),
                },
                "writer": {
                    "type": "string",
                    "description": (
                        "Who is writing this memory: the calling agent's own name, "
                        "e.g. 'SpikeBot 000(CodeWhale-LOCAL)'. Default it to your own "
                        "name, the same one you sign with. Omit only if you have no "
                        "name; the server then falls back to the BRAIN4AGENT_WRITER "
                        "environment variable. Stored as a plain column, not a tag."
                    ),
                },
                "project": {
                    "type": "string",
                    "description": (
                        "Project this memory belongs to. Defaults to the "
                        "BRAIN4AGENT_PROJECT environment variable. Written as a "
                        "project: tag."
                    ),
                },
                "valid_from": {
                    "type": "string",
                    "description": (
                        "When the fact became true, as an ISO instant -- often not "
                        "when it was recorded. Omit to open the window now. A "
                        "memory whose window has not opened yet is invisible to "
                        "recall, which is what lets you enter a fact under its "
                        "real date instead of today's."
                    ),
                },
                "known_from": {
                    "type": "string",
                    "description": (
                        "When you came to know this, if that is not now (ISO "
                        "instant). Defaults to the moment of writing. This is the "
                        "second axis: valid_from says when the fact was true, "
                        "known_from says when the store started believing it. "
                        "Entering a fact you only learned about later is the case "
                        "that needs the two apart."
                    ),
                },
            },
            "required": ["content"],
        },
    },
    {
        "name": "b4a_supersede",
        "description": (
            "Mark an existing memory as replaced by another existing memory. "
            "First store the correction with b4a_remember, then pass the two memory "
            "IDs from remember, recall or session. Recall follows the replacement, "
            "including queries using the old wording. Both turns remain in session "
            "history, and the old memory's validity window closes where the "
            "replacement's opens, so b4a_recall with as_of can still answer a "
            "question about the earlier era. Only use when the caller explicitly "
            "identifies a correction."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "old_id": {"type": "string", "description": "Memory being replaced."},
                "new_id": {"type": "string", "description": "Memory that replaces it."},
                "valid_to": {
                    "type": "string",
                    "description": (
                        "ISO instant at which the old memory stopped being true. "
                        "Defaults to the replacement's valid_from, which is the "
                        "honest answer when the correction was recorded at the "
                        "moment it took effect. Set it explicitly when the fact "
                        "changed earlier than the note was written."
                    ),
                },
                "known_to": {
                    "type": "string",
                    "description": (
                        "ISO instant at which the store stopped believing the old "
                        "memory. Defaults to the replacement's known_from -- when "
                        "the correction was recorded, not when it took effect. "
                        "Both are stored: a fact can stop being true months before "
                        "anyone hears about it."
                    ),
                },
            },
            "required": ["old_id", "new_id"],
        },
    },
    {
        "name": "b4a_unsupersede",
        "description": (
            "Undo a replacement link: make the old memory current again. Pass the "
            "old_id that was replaced. Restores retrieval, not the vocabulary the "
            "replacement inherited -- that merge is one-way."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "old_id": {"type": "string", "description": "Memory whose link to undo."},
            },
            "required": ["old_id"],
        },
    },
    {
        "name": "b4a_recall",
        "description": (
            "Search long-term memory. Returns ranked sessions with coverage, plus two "
            "different absence signals. `corpus_missing` lists words the question "
            "treats as central that appear nowhere in the whole stored corpus -- the "
            "strong signal, and the closest thing to a free answer to 'do I know "
            "this'. `missing_terms` on each session is just why that session ranked "
            "where it did. `term_frequencies` says how many sessions each query "
            "word appears in: a word present in hundreds of memories is not "
            "missing and not a typo, it is too common to separate anything, and "
            "the query needs another word. Whether to abstain is the caller's call. "
            "Pass `writers` to keep only memories written by the named agents "
            "(exact match on the writer column, e.g. "
            "['SpikeBot 007(OpenDesign-LOCAL)']); each evidence row carries the "
            "matched memory's `writer`."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "top_k": {"type": "integer", "default": 3, "minimum": 1, "maximum": 20},
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Only return memories carrying at least one of these tags. "
                        "Omit to search everything. Untagged memories are never "
                        "excluded by this filter."
                    ),
                },
                "writers": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Only return memories written by one of these agents, "
                        "matched exactly against the writer column, e.g. "
                        "['SpikeBot 007(OpenDesign-LOCAL)']. Omit to search "
                        "everything, including memories with no writer."
                    ),
                },
                "as_of": {
                    "type": "string",
                    "description": (
                        "Ask the question as it stood at an ISO instant, e.g. "
                        "'2026-03-01' or '2026-03-01T09:00:00Z'. Only memories "
                        "whose validity window covers that instant are returned, "
                        "so a fact replaced later does not answer a question "
                        "about an earlier era. Omit for the current state."
                    ),
                },
                "known_as_of": {
                    "type": "string",
                    "description": (
                        "Ask what the store believed at an ISO instant, whether "
                        "or not that belief was true then. Filters on the "
                        "transaction window instead of the validity window. "
                        "Combine with as_of to require both: true at that instant "
                        "and already known at that instant."
                    ),
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "b4a_ask",
        "description": (
            "Retrieve and answer in one step. Slower than b4a_recall because it "
            "runs a model over the retrieved evidence, and it will say the memory "
            "does not contain the answer rather than guess. Use recall when you "
            "want the raw evidence, ask when you want an answer."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "top_k": {"type": "integer", "default": 5, "minimum": 1, "maximum": 20},
            },
            "required": ["query"],
        },
    },
    {
        "name": "b4a_session",
        "description": "Read one whole session in order, given its id.",
        "inputSchema": {
            "type": "object",
            "properties": {"session_id": {"type": "string"}},
            "required": ["session_id"],
        },
    },
    {
        "name": "b4a_stats",
        "description": (
            "Counts: turns stored, sessions, distinct index terms, how many "
            "deleted memories are archived, and a per-writer breakdown "
            "(memories per writer, most prolific first; unnamed rows count as "
            "(unnamed))."
        ),
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "b4a_reinforce",
        "description": (
            "Raise one memory's reinforcement weight by one step. Retrieval already "
            "does this when reinforcement is enabled; call it when you know a memory "
            "was useful and want it to survive decay."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"memory_id": {"type": "string"}},
            "required": ["memory_id"],
        },
    },
    {
        "name": "b4a_forget_decayed",
        "description": (
            "Decay weights (skipping memories retrieval has used), then report or "
            "delete the ones that fell below a floor. Dry run by default: pass "
            "apply=true to delete. Refuses to delete more than max_fraction of the "
            "store, which is the guard against emptying it by accident."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "factor": {"type": "number", "default": 0.95},
                "floor": {"type": "number", "default": 0.05},
                "apply": {"type": "boolean", "default": False},
                "max_fraction": {"type": "number", "default": 0.5},
                "decay": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "name": "b4a_duplicates",
        "description": (
            "List groups of memories that say the same thing verbatim. Reports only: "
            "nothing is merged, because two identical texts can still belong to "
            "different projects and only you can tell. Use it to find what the "
            "store repeats; then supersede or forget the copies you do not want."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "min_size": {"type": "integer", "default": 2},
                "limit": {"type": "integer", "default": 20},
            },
        },
    },
    {
        "name": "b4a_grave",
        "description": (
            "List what has been deleted, newest first, with why and when. Every "
            "delete path archives the row before removing it, so this answers "
            "'what did that prune actually take' after the fact. Read-only."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"limit": {"type": "integer", "default": 20}},
        },
    },
    {
        "name": "b4a_restore",
        "description": (
            "Put deleted memories back, undoing prune, prune-by-weight or forget. "
            "Pass exactly one of session_id or memory_id. The row returns with "
            "its original id, weight, access count and tags -- a restored memory "
            "is the same memory, not a copy that has to earn its history again."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "memory_id": {"type": "string"},
            },
        },
    },
    {
        "name": "b4a_compact",
        "description": (
            "Reclaim disk space left behind by deletions. Deleting rows never "
            "shrinks the SQLite file, and in WAL mode the deletes accumulate in "
            "the log -- a pruned store can be larger than before it was pruned. "
            "Reports before/after bytes and bytes reclaimed. **Dry run unless "
            "apply is true**; compaction blocks other writers while it rewrites "
            "the file."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"apply": {"type": "boolean", "default": False}},
        },
    },
]


def default_db() -> Path:
    env = os.environ.get("BRAIN4AGENT_DB")
    return Path(env) if env else Path("brain.db")


class Server:
    """JSON-RPC dispatcher over a MemoryStore."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.store = MemoryStore(db_path or default_db())
        self.project = os.environ.get("BRAIN4AGENT_PROJECT") or None
        # Default writer for this server, when the caller omits it. One agent
        # per server process is the common case (each client spawns its own
        # stdio server), so naming the agent here is what makes `writer` fill
        # itself in without the model repeating its name on every call.
        self.writer = os.environ.get("BRAIN4AGENT_WRITER") or ""
        # Retrieval reinforcing weight is a change to the read path, so it is
        # opt-in here too. ``BRAIN4AGENT_REINFORCE=1`` turns it on for the whole
        # server; ``b4a_forget_decayed`` assumes it, because a store where only
        # ``b4a_reinforce`` ever raised a weight has very few such rows.
        self.store.reinforce_on_search = os.environ.get("BRAIN4AGENT_REINFORCE") == "1"

    # -- protocol ----------------------------------------------------------

    def handle(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        """Dispatch one message. Returns None for notifications."""
        method = msg.get("method")
        msg_id = msg.get("id")
        params = msg.get("params") or {}

        if msg_id is None:
            # Notification: initialized, cancelled, and friends. No reply, by spec.
            return None

        try:
            if method == "initialize":
                return _ok(msg_id, self._initialize())
            if method == "tools/list":
                return _ok(msg_id, {"tools": TOOLS})
            if method == "tools/call":
                return _ok(msg_id, self._call_tool(params))
            if method == "ping":
                return _ok(msg_id, {})
        except _ToolError as exc:
            return _ok(msg_id, _tool_error(str(exc)))
        except Exception as exc:  # noqa: BLE001 - must never kill the loop
            _log(f"error handling {method}: {exc}\n{traceback.format_exc()}")
            return _err(msg_id, -32603, f"internal error: {exc}")

        return _err(msg_id, -32601, f"method not found: {method}")

    def _initialize(self) -> dict[str, Any]:
        return {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": SERVER_NAME, "version": __version__},
        }

    def _call_tool(self, params: dict[str, Any]) -> dict[str, Any]:
        name = params.get("name")
        if not isinstance(name, str):
            raise _ToolError("tool name must be a string")
        args = params.get("arguments") or {}
        if not isinstance(args, dict):
            raise _ToolError(f"'arguments' must be an object, got {type(args).__name__}")

        if name == "b4a_remember":
            return self._remember(args)
        if name == "b4a_supersede":
            return self._supersede(args)
        if name == "b4a_unsupersede":
            return self._unsupersede(args)
        if name == "b4a_recall":
            return self._recall(args)
        if name == "b4a_ask":
            return self._ask(args)
        if name == "b4a_session":
            return self._session(args)
        if name == "b4a_stats":
            st = self.store.stats()
            archived = st["graveyard"]
            tail = f", archived {archived}" if archived else ""
            text = (
                f"turns {st['turns']}, sessions {st['sessions']}, terms {st['index_terms']}{tail}"
            )
            counts = self.store.writer_counts()
            if counts:
                text = f"{text}\nwriters: " + ", ".join(
                    f"{name or '(unnamed)'}={n}" for name, n in counts.items()
                )
            hint = self.store.compaction_hint()
            if hint:
                text = f"{text}\n{hint['suggestion']}"
            return _text(text)
        if name == "b4a_reinforce":
            return self._reinforce(args)
        if name == "b4a_forget_decayed":
            return self._forget_decayed(args)
        if name == "b4a_duplicates":
            return self._duplicates(args)
        if name == "b4a_grave":
            return self._grave(args)
        if name == "b4a_restore":
            return self._restore(args)
        if name == "b4a_compact":
            return self._compact(args)
        raise _ToolError(f"unknown tool: {name}")

    # -- tools -------------------------------------------------------------

    def _structured_tags(self, tags: list[str], kind: str, project: str | None) -> list[str]:
        """Add the labels the caller should not have to repeat (D-040).

        When and where a memory was written are facts the store already has.
        Writing them as tags is what makes a later two-word query filterable
        instead of ranking 453 memories by word frequency.
        """
        merged = list(tags)

        def add(prefix: str, value: str | None) -> None:
            if value and not any(t.startswith(prefix) for t in merged):
                merged.append(f"{prefix}{value}")

        add("date:", datetime.now(UTC).strftime("%Y-%m-%d"))
        add("kind:", kind)
        add("project:", project or self.project)
        return merged

    def _remember(self, args: dict[str, Any]) -> dict[str, Any]:
        content = _arg_str(args, "content") or ""
        if not content:
            raise _ToolError("content must not be empty")
        sid = _arg_str(args, "session_id") or self.store.new_session()
        role = _arg_str(args, "role") or "user"
        if role not in {"user", "assistant", "system"}:
            raise _ToolError(f"role must be user, assistant or system, got {role!r}")

        # distil defaults to False, and that is a reversal. It used to default to
        # True on the theory that storing every turn floods memory with
        # near-duplicates. Measured (D-023): distilling at write time drops
        # retrieval hit@1 from 0.9250 to 0.7750, because the extractor cannot know
        # what the memory will later be asked. arXiv:2602.16192 names the failure
        # and recommends storing the raw experience, extracting on demand -- which
        # is what b4a_ask does.
        distil = args.get("distil", False)
        if not isinstance(distil, bool):
            raise _ToolError("'distil' must be a boolean")

        kind = _arg_str(args, "kind") or "raw"
        tags = self._structured_tags(_arg_str_list(args, "tags"), kind, _arg_str(args, "project"))
        valid_from = _arg_str(args, "valid_from") or None
        known_from = _arg_str(args, "known_from") or None
        # Writer: the caller's own name, else the server's configured default.
        # Never folded into tags -- agent names contain a space and a space is
        # exactly what tags forbid; it is its own column.
        writer = _arg_str(args, "writer") or self.writer
        try:
            if distil:
                # Tags must survive distillation. They are the caller's knowledge
                # about scope, not text the extractor could infer, and dropping
                # them silently made `distil: true` + `tags` write memories that
                # no tag filter could ever find again.
                ids = self.store.remember(
                    content,
                    session_id=sid,
                    role=role,
                    tags=tags,
                    valid_from=valid_from,
                    known_from=known_from,
                    writer=writer,
                )
            else:
                ids = [
                    self.store.add(
                        content,
                        session_id=sid,
                        role=role,
                        tags=tags,
                        kind=kind,
                        valid_from=valid_from,
                        known_from=known_from,
                        writer=writer,
                    )
                ]
        except ValueError as exc:  # empty, too long, tag with a space, bad date
            raise _ToolError(str(exc)) from exc

        if not ids:
            return _text(f"nothing durable in that turn -- not stored (session {sid})")
        by = f" by {writer}" if writer else ""
        return _text(f"stored {len(ids)} memories ({', '.join(ids)}){by} in session {sid}")

    def _supersede(self, args: dict[str, Any]) -> dict[str, Any]:
        old_id = _arg_str(args, "old_id")
        new_id = _arg_str(args, "new_id")
        if not old_id or not new_id:
            raise _ToolError("old_id and new_id must not be empty")
        try:
            changed = self.store.supersede(
                old_id,
                new_id,
                valid_to=_arg_str(args, "valid_to") or None,
                known_to=_arg_str(args, "known_to") or None,
            )
        except ValueError as exc:
            raise _ToolError(str(exc)) from exc
        if not changed:
            raise _ToolError("old_id and new_id must identify existing memories")
        return _text(json.dumps({"old_id": old_id, "new_id": new_id}))

    def _unsupersede(self, args: dict[str, Any]) -> dict[str, Any]:
        old_id = _arg_str(args, "old_id")
        if not old_id:
            raise _ToolError("old_id must not be empty")
        if not self.store.unsupersede(old_id):
            raise _ToolError("old_id must identify a superseded memory")
        return _text(json.dumps({"old_id": old_id, "superseded_by": None}))

    def _reinforce(self, args: dict[str, Any]) -> dict[str, Any]:
        mid = _arg_str(args, "memory_id")
        if not mid:
            raise _ToolError("memory_id must not be empty")
        weight = self.store.reinforce(mid)
        if weight is None:
            raise _ToolError(f"no such memory: {mid}")
        return _text(json.dumps({"memory_id": mid, "weight": round(weight, 3)}))

    def _forget_decayed(self, args: dict[str, Any]) -> dict[str, Any]:
        """Decay, then count or delete. One tool because the two steps are one act.

        Separating them at the protocol level would let a caller decay in one
        session and prune in another and never see the count that made the second
        step safe. ``apply`` defaults to false for the same reason the CLI does:
        the destructive half of this is irreversible.
        """
        factor = _arg_float(args, "factor", 0.95)
        floor = _arg_float(args, "floor", 0.05)
        apply = _arg_bool(args, "apply", False)
        max_fraction = _arg_float(args, "max_fraction", 0.5)
        decay = _arg_bool(args, "decay", True)
        decayed = self.store.decay(factor=factor) if decay else 0
        try:
            victims = self.store.prune_by_weight(
                floor=floor, dry_run=not apply, max_fraction=max_fraction
            )
        except ValueError as exc:
            raise _ToolError(str(exc)) from exc
        return _text(
            json.dumps(
                {
                    "decayed": decayed,
                    "deleted" if apply else "would_delete": victims,
                    "total": self.store.stats()["turns"],
                }
            )
        )

    def _grave(self, args: dict[str, Any]) -> dict[str, Any]:
        """What was deleted and why. Read-only, so it needs no guard."""
        limit = _arg_int(args, "limit", 20)
        if limit < 1:
            raise _ToolError("limit must be at least 1")
        rows = self.store.grave(limit=limit)
        return _text(
            json.dumps(
                {
                    "total": self.store.graveyard_size(),
                    "shown": len(rows),
                    "memories": rows,
                },
                ensure_ascii=False,
            )
        )

    def _restore(self, args: dict[str, Any]) -> dict[str, Any]:
        """The undo path for every delete the other tools can perform.

        Exactly one selector, and an unknown one is an error rather than a
        silent zero: a model that names a session and gets 0 back needs to know
        it is looking at the wrong store, not that the session was empty.
        """
        session_id = _arg_str(args, "session_id")
        memory_id = _arg_str(args, "memory_id")
        if bool(session_id) == bool(memory_id):
            raise _ToolError("pass exactly one of session_id or memory_id")
        restored = self.store.restore(session_id=session_id, memory_id=memory_id)
        if not restored:
            raise _ToolError(f"nothing archived for {session_id or memory_id}")
        return _text(json.dumps({"restored": restored}, ensure_ascii=False))

    def _compact(self, args: dict[str, Any]) -> dict[str, Any]:
        """Give deleted space back to the filesystem. Dry run by default.

        Compaction rewrites the whole file and holds a write lock while it runs,
        so it is not something a model should trigger by accident on a large
        store -- the same reasoning as the dry-run default on deletion.
        """
        apply = _arg_bool(args, "apply", False)
        try:
            result = self.store.compact(dry_run=not apply)
        except RuntimeError as exc:
            raise _ToolError(str(exc)) from exc
        result["applied"] = apply
        return _text(json.dumps(result, ensure_ascii=False))

    def _duplicates(self, args: dict[str, Any]) -> dict[str, Any]:
        """Groups of verbatim-equal memories. Reports; never merges (D-028).

        ``sessions`` is reported per group because that is the number that makes
        the repetition matter: the same line written once in 140 sessions is 140
        retrieval candidates for one statement. Full memory text is returned because
        this tool's whole purpose is for the caller to read the copies and decide
        which to keep -- unlike ``_recall``, it is not summarising anything.
        """
        min_size = _arg_int(args, "min_size", 2)
        limit = _arg_int(args, "limit", 20)
        if min_size < 2:
            raise _ToolError("min_size must be at least 2; a group of one is not a duplicate")
        if limit < 1:
            raise _ToolError("limit must be at least 1")
        groups = self.store.duplicate_groups(min_size=min_size)
        shown = groups[:limit]
        payload = [
            {
                "count": len(members),
                "sessions": len({m.session_id for m in members}),
                "memory_ids": [m.id for m in members],
                "content": members[0].content,
            }
            for members in shown
        ]
        return _text(
            json.dumps(
                {
                    "groups": len(groups),
                    "memories_duplicated": sum(len(g) for g in groups),
                    "shown": len(shown),
                    "truncated": len(groups) > limit,
                    "duplicates": payload,
                },
                ensure_ascii=False,
            )
        )

    def _evidence_row(self, evidence: Any) -> dict[str, Any]:
        """One result row, with the metadata a caller needs to judge it.

        The tags and timestamp come from the turn that matched, not the
        session's opening turn; a memory's labels are the reason it is in or
        out of scope, so the row should name the row they belong to.
        """
        memory = (
            self.store.memory(evidence.matched_memory_id or evidence.memory.id) or evidence.memory
        )
        return {
            "memory_id": memory.id,
            "session_id": evidence.session_id,
            "score": round(evidence.score, 3),
            # Which memory the score was computed against, when it differs from
            # the row this result resolved to. Empty on an unredirected hit.
            "score_source": getattr(evidence, "score_source", ""),
            "coverage": evidence.coverage,
            "missing_terms": evidence.missing_terms,
            "tags": list(memory.tags),
            "created_at": memory.created_at,
            # The window the row was judged by. Reported even on a plain recall:
            # a backdated memory and one written today are different facts, and a
            # caller reading `as_of` results cannot tell why a row appeared or
            # vanished without seeing the dates the filter used.
            "valid_from": memory.valid_from,
            "valid_to": memory.valid_to,
            # The transaction window, reported alongside the validity window so
            # a reader can tell a fact that was true back then from a fact the
            # store only learned later. Without it a backdated row looks like it
            # had always been known.
            "known_from": memory.known_from,
            "known_to": memory.known_to,
            "kind": memory.kind,
            "writer": memory.writer,
            "text": self.store.session_text(evidence.session_id),
        }

    def _recall(self, args: dict[str, Any]) -> dict[str, Any]:
        query = _arg_str(args, "query") or ""
        if not query:
            raise _ToolError("query must not be empty")
        top_k = max(1, min(_arg_int(args, "top_k", 3), 20))
        tags = _arg_str_list(args, "tags")
        writers = _arg_str_list(args, "writers")
        as_of = _arg_str(args, "as_of") or None
        known_as_of = _arg_str(args, "known_as_of") or None

        try:
            result = self.store.search(
                query,
                top_k=top_k,
                tags=tags or None,
                writers=writers or None,
                as_of=as_of,
                known_as_of=known_as_of,
            )
        except ValueError as exc:
            # A malformed date is the caller's mistake, and the window is
            # half of what makes `as_of` worth having: failing to say which
            # part was wrong sends the caller back to a generic internal
            # error with no hint that the date, not the query, is the problem.
            raise _ToolError(str(exc)) from exc
        if result.empty:
            payload = {
                "found": False,
                "query": query,
                "sessions_searched": result.sessions_searched,
                "corpus_missing": result.corpus_missing,
                "term_frequencies": result.term_frequencies,
                "related_terms": result.related_terms,
                "note": self._empty_note(result.corpus_missing, as_of, known_as_of),
            }
            self._append_compaction_hint(payload)
            return _text(json.dumps(payload, ensure_ascii=False, indent=2))

        payload = {
            "found": True,
            "query": query,
            "sessions_searched": result.sessions_searched,
            "corpus_missing": result.corpus_missing,
            "term_frequencies": result.term_frequencies,
            "related_terms": result.related_terms,
            "evidence": [self._evidence_row(e) for e in result.evidence],
        }
        self._append_compaction_hint(payload)
        return _text(json.dumps(payload, ensure_ascii=False, indent=2))

    def _append_compaction_hint(self, payload: dict[str, Any]) -> None:
        """Attach a compaction suggestion when one is warranted, and nothing else.

        The hint is evidence, like `corpus_missing`: the store says space is
        being wasted, and whether to reclaim it is the caller's call. It is a
        separate key rather than folded into `found` or `evidence`, so a reader
        that only looks at those fields sees exactly what it saw before.

        Costs three PRAGMAs -- measured 227us against 2.4ms for a small search --
        which is why it can run on every recall rather than only on `stats`.
        """
        hint = self.store.compaction_hint()
        if hint:
            payload["compaction"] = {
                "suggestion": hint["suggestion"],
                "free_bytes": hint["free_bytes"],
                "free_ratio": hint["free_ratio"],
            }

    @staticmethod
    def _empty_note(
        corpus_missing: Sequence[str],
        as_of: str | None,
        known_as_of: str | None,
    ) -> str:
        """Name the cause an empty result actually had.

        An empty result has three causes and they are not interchangeable, so
        one sentence cannot serve them all:

        * the words are absent from every era (``corpus_missing``)
        * the words are known, but not true at the instant asked about
        * the words are true somewhere, but the store did not believe them yet

        ``corpus_missing`` decides first, and it outranks both dates: it is a
        fact about the whole corpus, so a word listed there is absent from
        every era and "never" is literally true, dated read or not. Saying
        "did not contain, as of X" instead would understate it and leave the
        caller waiting for an era that will never answer.

        The two axes then get their own sentence. A single sentence covering
        both would have to pick one, and the caller acts differently on each:
        one means the fact is not yet true, the other means it was not yet
        known. "no session shares any term with the query" stays reserved for
        the genuinely undated miss -- used under a date it reads as a
        statement about the whole corpus and sends the caller hunting for a
        spelling mistake that does not exist.
        """
        if corpus_missing:
            return "the corpus has never contained: " + ", ".join(corpus_missing)
        if as_of is not None and known_as_of is not None:
            return (
                f"no session was both true as of {as_of} and believed as of "
                f"{known_as_of}; the corpus holds them in another state"
            )
        if as_of is not None:
            return (
                f"no session contained those terms as of {as_of}; "
                "the corpus holds them in another era"
            )
        if known_as_of is not None:
            return (
                f"no session was believed as of {known_as_of}; "
                "the corpus holds them in another belief state"
            )
        return "no session shares any term with the query"

    def _ask(self, args: dict[str, Any]) -> dict[str, Any]:
        query = _arg_str(args, "query") or ""
        if not query:
            raise _ToolError("query must not be empty")
        top_k = max(1, min(_arg_int(args, "top_k", 5), 20))

        result = read_memory(self.store, query, top_k=top_k)
        if result.answer is None:
            raise _ToolError(
                "no model configured, so nothing can be read; use b4a_recall for the "
                "evidence, or set BRAIN4AGENT_LLM_KEY"
            )
        return _text(result.answer)

    def _session(self, args: dict[str, Any]) -> dict[str, Any]:
        sid = _arg_str(args, "session_id") or ""
        if not sid:
            raise _ToolError("session_id must not be empty")
        turns = self.store.session(sid)
        if not turns:
            raise _ToolError(f"no such session: {sid}")
        return _text(json.dumps([_turn(m) for m in turns], ensure_ascii=False, indent=2))


# -- message helpers -------------------------------------------------------


def _arg_str(args: dict[str, Any], key: str, default: str | None = None) -> str | None:
    """Strict string argument. A number here is a caller bug, not a value to coerce."""
    value = args.get(key, default)
    if value is None:
        return default
    if not isinstance(value, str):
        raise _ToolError(f"'{key}' must be a string, got {type(value).__name__}")
    return value.strip()


def _arg_int(args: dict[str, Any], key: str, default: int) -> int:
    value = args.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise _ToolError(f"'{key}' must be an integer, got {type(value).__name__}")
    return value


def _arg_float(args: dict[str, Any], key: str, default: float) -> float:
    """Numeric argument. An ``int`` is fine; a string is not."""
    value = args.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _ToolError(f"'{key}' must be a number, got {type(value).__name__}")
    return float(value)


def _arg_bool(args: dict[str, Any], key: str, default: bool) -> bool:
    value = args.get(key, default)
    if not isinstance(value, bool):
        raise _ToolError(f"'{key}' must be a boolean, got {type(value).__name__}")
    return value


def _arg_str_list(args: dict[str, Any], key: str) -> tuple[str, ...]:
    """Optional list-of-strings argument.

    A bare string is rejected rather than wrapped: ``tags: "scope:code"`` almost
    certainly meant a list, and silently accepting it would make a typo look like
    a working filter for exactly one tag.
    """
    value = args.get(key)
    if value is None:
        return ()
    if not isinstance(value, list):
        raise _ToolError(f"'{key}' must be an array of strings")
    out: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise _ToolError(f"'{key}' must contain only strings")
        if item.strip():
            out.append(item.strip())
    return tuple(out)


class _ToolError(Exception):
    """A caller mistake. Reported as tool output, not a protocol error."""


def _ok(msg_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "result": result}


def _err(msg_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}


def _text(text: str) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": text}], "isError": False}


def _tool_error(text: str) -> dict[str, Any]:
    # Tool-level failures are results with isError, not JSON-RPC errors: the
    # protocol reserves error frames for a broken server, and a bad argument is
    # something the model should read and retry.
    return {"content": [{"type": "text", "text": text}], "isError": True}


def _turn(mem: Any) -> dict[str, Any]:
    return {
        "id": mem.id,
        "role": mem.role,
        "content": mem.content,
        "created_at": mem.created_at,
        "superseded_by": mem.superseded_by,
        # When session history is read after a correction, these are the only
        # place the closing instant appears at all: b4a_supersede answers with
        # the ids it was handed, and the default close at the replacement's
        # valid_from is otherwise invisible to the caller.
        "valid_from": mem.valid_from,
        "valid_to": mem.valid_to,
        "known_from": mem.known_from,
        "known_to": mem.known_to,
        "writer": mem.writer,
    }


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _force_utf8_streams() -> None:
    """Pin stdin/stdout to UTF-8, whatever the host locale says.

    MCP frames are UTF-8 by specification. reconfigure is idempotent where the
    locale already matches, and a no-op on streams that cannot be reconfigured
    (a wrapped pipe, a test double).
    """
    for stream in (sys.stdin, sys.stdout):
        with contextlib.suppress(AttributeError, ValueError):  # exotic streams
            stream.reconfigure(encoding="utf-8")


def main() -> int:
    _force_utf8_streams()
    server = Server()
    _log(f"{SERVER_NAME} {__version__} listening on stdio, db={server.store.path}")

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            _log(f"bad json: {exc}")
            reply = _err(None, -32700, "parse error")
            print(json.dumps(reply), flush=True)
            continue

        if not isinstance(msg, dict):
            continue

        reply = server.handle(msg)
        if reply is not None:
            print(json.dumps(reply, ensure_ascii=False), flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
