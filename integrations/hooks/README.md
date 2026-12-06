# Hook: prepend relevant memory to a user prompt before the model sees it

MCP is **pull-only**. A server cannot volunteer a memory, so an agent only sees
one when it decides to call `b4a_recall`. That covers "the user asked about
something from before" and misses "the task is about to touch something we have
context on".

Closing that gap is a client-side job: run this before handing the prompt to the
model, and prepend its output. This file is the Windows wrapper that makes the
piping survive PowerShell's encoding.

```
$prompt | .\recall-before-prompt.ps1
```

Environment:

- `BRAIN4AGENT_DB` — path to the memory file. Unset means the hook does nothing.

Behaviour worth knowing:

- **Silent when nothing is relevant.** That is the common case, and a hook that
  prints a header on every turn trains the model to skip the block.
- **Never blocks.** Retrieval is BM25, single-digit milliseconds. If the memory
  file is missing the hook exits 0 without output.
- **Never decides.** It injects evidence with a coverage number and a warning
  that it may be about a different task. Whether to use it is the model's call.

## Windows: the caller must set the encoding too

The script sets `$OutputEncoding` for what it sends to Python, but that cannot
help with what it *receives*. PowerShell 5.1 replaces each CJK character with
`?` while filling the pipe, before any script code runs. Measured: the six
characters `部署目录在哪` arrive as `3f-3f-3f-3f-3f-3f` — not recoverable, and
indistinguishable from a prompt that genuinely matched nothing.

So the side that invokes the hook has to do this first:

```powershell
$OutputEncoding = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$prompt | .\recall-before-prompt.ps1
```

A client that can feed UTF-8 bytes directly (`cmd /c`, a native launcher, or
Python's `subprocess` with `encoding="utf-8"`) does not need this. It is a
PowerShell-to-PowerShell problem.

Before 0.3.0 the script read `[Console]::In.ReadToEnd()`, which returns the
**empty string** when the caller pipes into `powershell -File`. The hook exited
0 with no output on every prompt, Chinese or English, which is exactly what a
correct silent result looks like. It had never worked.
