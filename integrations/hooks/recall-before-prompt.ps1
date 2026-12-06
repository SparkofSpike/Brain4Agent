# Hook: prepend relevant memory to a user prompt before the model sees it.
#
# MCP is pull-only -- brain4agent cannot volunteer a memory, so proactive recall
# has to happen client-side. Register this as a "user prompt submitted" hook in
# your agent client and prepend its output to the prompt.
#
#   $prompt | .\recall-before-prompt.ps1
#
# Env: BRAIN4AGENT_DB points at the memory file. Unset = the hook does nothing.
#
# Silent when nothing is relevant, which is the common case. Silent is correct:
# a block on every turn trains the model to skip it.

$ErrorActionPreference = 'Stop'

# Env: BRAIN4AGENT_DB points at the memory file. Unset = the hook does nothing.
if (-not $env:BRAIN4AGENT_DB) { exit 0 }

# Two separate encoding hops matter, and they fail differently:
#
#   1. caller -> this script. PowerShell 5.1 replaces each CJK character with
#      '?' *before* the bytes reach us when its output encoding is ANSI.
#      Measured: 部署目录在哪 arrived as 3f-3f-3f-3f-3f-3f, which cannot be
#      recovered. Nothing inside this script can undo that, so the caller must
#      set $OutputEncoding (see the docs shipped next to this file).
#   2. this script -> python. The same ANSI default applies to what we pipe out,
#      which is why the next two lines are here and not optional.
#
# Reading the raw byte stream (rather than [Console]::In, which is empty under a
# PowerShell pipeline, or $input, which yields the already-mangled string) is
# what makes hop 1 correct once the caller has set its encoding.
$OutputEncoding = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$stdin = [System.IO.StreamReader]::new(
    [System.Console]::OpenStandardInput(),
    [System.Text.Encoding]::UTF8
)
$prompt = $stdin.ReadToEnd()
if (-not $prompt -or -not $prompt.Trim()) { exit 0 }
if ($prompt.Contains([char]0xFFFD)) { exit 0 }

$prompt | python -X utf8 -m brain4agent --db $env:BRAIN4AGENT_DB recall-context
