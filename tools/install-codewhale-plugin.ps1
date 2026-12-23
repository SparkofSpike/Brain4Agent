#Requires -Version 5.1
<#
.SYNOPSIS
    Install the Brain4Agent CodeWhale plugin and pin it to one memory database.

.DESCRIPTION
    A CodeWhale plugin hook has no `env` field -- struct Hook in
    crates/config/src/hooks.rs carries command, condition, timeout_secs,
    background, continue_on_error and name, nothing else. BRAIN4AGENT_DB is read
    from the process environment, which a hook cannot set for itself. So a
    bundle whose command is just `... recall-hook` reads ./brain.db in whatever
    directory the workspace happens to be, silently, forever.

    `--db` is a *global* argument on Brain4Agent's root parser, so it can be
    written before the subcommand: `brain4agent --db <path> recall-hook ...`.
    This script bakes that path into the bundle's hook command, which is what
    turns "install the plugin" and "tell it where the database is" into one
    action instead of two.

    The path is emitted as a TOML *literal* string (single quotes) with forward
    slashes. A basic string (double quotes) cannot carry a Windows path: a path
    segment that begins with a backslash and a letter TOML does not recognise as
    an escape fails to parse outright, and one beginning with `\t` is read as a
    tab and silently loses the following character.
    Neither failure is visible at install time -- verified the hard way, by
    installing a bundle whose hooks file sets the explicitly-rejected
    `working_dir` and watching `plugins install` accept it. `install` does not
    parse the hooks file at all; the rejection only fires when the hooks load.
    That is why this script validates the generated TOML itself instead of
    trusting the install exit code.

    Run this in a normal terminal, not from inside an agent session. CodeWhale
    marks every process an agent starts with CODEWHALE_AGENT_PROJECT, and
    `plugins trust` refuses an agent-issued approval: "The agent may approve
    only a plugin it installed with `codewhale install` from a folder inside its
    project". The trust step has to be a person's.

.PARAMETER DbPath
    Absolute path to the memory database. Defaults to the BRAIN4AGENT_DB already
    configured for the b4a MCP server in ~/.codewhale/mcp.json, so the hook and
    the MCP server end up reading the same store. Two stores is the failure
    D-031 recorded: an agent asks one, is told "no such memory", and the memory
    was in the other one.

.PARAMETER PluginName
    Plugin name to install. Default: brain4agent.

.PARAMETER Force
    Uninstall a plugin of the same name before installing.

.PARAMETER SkipTrust
    Install only, then print the trust command instead of running it.

.PARAMETER KeepBundle
    Leave the generated bundle on disk for inspection.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\tools\install-codewhale-plugin.ps1

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\tools\install-codewhale-plugin.ps1 -DbPath C:/memory/brain.db -Force
#>
[CmdletBinding()]
param(
    [string]$DbPath,
    [string]$PluginName = 'brain4agent',
    [switch]$Force,
    [switch]$SkipTrust,
    [switch]$KeepBundle
)

$ErrorActionPreference = 'Stop'

function Write-Step { param([string]$Message) Write-Host "==> $Message" -ForegroundColor Cyan }
function Write-Note { param([string]$Message) Write-Host "    $Message" -ForegroundColor DarkGray }
function Write-Ok { param([string]$Message) Write-Host "    [ok] $Message" -ForegroundColor Green }
function Write-Warn2 { param([string]$Message) Write-Host "    [warn] $Message" -ForegroundColor Yellow }
function Fail { param([string]$Message) Write-Host "ERROR: $Message" -ForegroundColor Red; exit 1 }

function Get-McpDbPath {
    $mcpFile = Join-Path $HOME '.codewhale\mcp.json'
    if (-not (Test-Path -LiteralPath $mcpFile)) { return $null }
    try {
        $json = Get-Content -LiteralPath $mcpFile -Raw -Encoding UTF8 | ConvertFrom-Json
    } catch {
        return $null
    }
    if (-not $json.mcpServers) { return $null }
    foreach ($name in @('b4a', 'brain4agent')) {
        $server = $json.mcpServers.PSObject.Properties[$name]
        if (-not $server) { continue }
        $envBlock = $server.Value.env
        if ($envBlock -and $envBlock.BRAIN4AGENT_DB) { return [string]$envBlock.BRAIN4AGENT_DB }
    }
    return $null
}

function Invoke-Captured {
    <#
      Run a native command and keep its stderr as text.

      Under $ErrorActionPreference = 'Stop', PowerShell 5.1 turns the first
      stderr line of a native command into a terminating error. "Plugin not
      installed" is a normal answer from `plugins show`, not a reason to abort
      the installer, so the preference is relaxed for the call and restored
      afterwards.
    #>
    param([string]$Program, [string[]]$Arguments)
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $output = & $Program @Arguments 2>&1 | Out-String
        $code = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $previous
    }
    return @{ ExitCode = $code; Output = $output }
}

function Invoke-CodeWhale {
    param([string[]]$Arguments)
    return Invoke-Captured -Program 'codewhale' -Arguments $Arguments
}

# ---------------------------------------------------------------- environment

if (-not $PSScriptRoot) { Fail 'Run this as a saved file, not as a pasted snippet.' }
$repoRoot = Split-Path -Parent $PSScriptRoot
$bundleSrc = Join-Path $repoRoot 'integrations\codewhale\brain4agent'
if (-not (Test-Path -LiteralPath (Join-Path $bundleSrc 'plugin.json'))) {
    Fail "Not a Brain4Agent checkout: $bundleSrc has no plugin.json"
}

if (-not (Get-Command codewhale -ErrorAction SilentlyContinue)) {
    Fail 'codewhale is not on PATH. Install CodeWhale first.'
}

$importProbe = Invoke-Captured -Program 'python' -Arguments @('-c', 'import brain4agent')
if ($importProbe.ExitCode -ne 0) {
    Fail "python cannot import brain4agent. Run: pip install -e . from the repository root. $($importProbe.Output.Trim())"
}

if ($env:CODEWHALE_AGENT_PROJECT) {
    Write-Warn2 'This shell carries CODEWHALE_AGENT_PROJECT, so it is an agent session.'
    Write-Warn2 'The trust step will be refused by design. Run this script in your own terminal.'
}

# ------------------------------------------------------------------ database

$dbFromMcp = $false
if (-not $DbPath) {
    $DbPath = Get-McpDbPath
    $dbFromMcp = $null -ne $DbPath
}
if (-not $DbPath) {
    Fail 'No -DbPath given and ~/.codewhale/mcp.json has no b4a server with BRAIN4AGENT_DB. Pass -DbPath <absolute path> (forward slashes are fine)'
}
if (-not [System.IO.Path]::IsPathRooted($DbPath)) {
    Fail "-DbPath must be absolute; a relative path would mean one database per workspace. Got: $DbPath"
}
$DbPath = $DbPath -replace '\\', '/'

Write-Step 'Database'
Write-Note "path: $DbPath"
if ($dbFromMcp) { Write-Note 'source: b4a MCP server in ~/.codewhale/mcp.json' }
if (Test-Path -LiteralPath $DbPath) {
    Write-Ok 'exists'
} else {
    Write-Warn2 'does not exist yet; Brain4Agent creates it on first write'
}

# ------------------------------------------------------- generate the bundle

Write-Step 'Generating a bundle whose hook knows the database'
$stamp = [guid]::NewGuid().ToString('N').Substring(0, 8)
$bundle = Join-Path ([System.IO.Path]::GetTempPath()) "b4a-plugin-$stamp"
New-Item -ItemType Directory -Path $bundle -Force | Out-Null
Copy-Item -Path (Join-Path $bundleSrc '*') -Destination $bundle -Recurse -Force | Out-Null

$hooksFile = Join-Path $bundle 'hooks\b4a-recall.toml'
if (-not (Test-Path -LiteralPath $hooksFile)) { Fail "Generated bundle has no hooks\b4a-recall.toml" }

$newCommand = 'python -X utf8 -m brain4agent --db "' + $DbPath + '" recall-hook --top-k 3 --max-chars 1500'
# Single quotes: a TOML literal string, so backslashes and $ are never escapes.
$tomlLine = "command = '" + $newCommand + "'"
$pattern = '(?m)^command = "python -X utf8 -m brain4agent recall-hook[^"]*"'
$text = [System.IO.File]::ReadAllText($hooksFile)
if ($text -notmatch $pattern) { Fail 'Could not find the recall-hook command line to rewrite; the bundle format changed.' }
$updated = [regex]::Replace($text, $pattern, $tomlLine.Replace('$', '$$'), 1)
$utf8NoBom = New-Object System.Text.UTF8Encoding $false
[System.IO.File]::WriteAllText($hooksFile, $updated, $utf8NoBom)
Write-Note "hook: $newCommand"

# Validate the TOML ourselves. `plugins install` will not: it accepted a bundle
# with working_dir, which the loader rejects outright.
$verifyScript = Join-Path $env:TEMP "b4a-verify-$stamp.py"
$verifySource = @'
import sys, tomllib
path, want = sys.argv[1], sys.argv[2]
with open(path, "rb") as handle:
    doc = tomllib.load(handle)
hooks = doc["hooks"]["hooks"]
if len(hooks) != 1:
    sys.exit("expected exactly one hook, found %d" % len(hooks))
command = hooks[0]["command"]
if "--db" not in command or want not in command:
    sys.exit("hook command lost the database path: %r" % command)
print(command)
'@
[System.IO.File]::WriteAllText($verifyScript, $verifySource, $utf8NoBom)
$verify = Invoke-Captured -Program 'python' -Arguments @('-X', 'utf8', $verifyScript, $hooksFile, $DbPath)
if ($verify.ExitCode -ne 0) {
    Remove-Item -LiteralPath $verifyScript -Force -ErrorAction SilentlyContinue
    Fail "Generated hook TOML is invalid: $($verify.Output.Trim())"
}
Remove-Item -LiteralPath $verifyScript -Force -ErrorAction SilentlyContinue
Write-Ok 'hook TOML parses and carries the path'

# -------------------------------------------------------------- probe the db

Write-Step 'Checking the database is readable'
$stats = Invoke-Captured -Program 'python' -Arguments @('-X', 'utf8', '-m', 'brain4agent', '--db', $DbPath, 'stats')
if ($stats.ExitCode -eq 0) {
    Write-Ok 'stats read OK'
    ($stats.Output -split "`n" | Where-Object { $_.Trim() } | Select-Object -First 4) |
        ForEach-Object { Write-Note $_.TrimEnd() }
} else {
    Write-Warn2 "stats failed: $($stats.Output.Trim())"
}

# -------------------------------------------------------------------- install

Write-Step 'Installing the plugin'
# Exit 0 means a plugin of this name exists; a refusal with "not found" is the
# normal first-install state and is handled by the branch below.
$show = Invoke-CodeWhale -Arguments @('plugins', 'show', $PluginName, '--json')
if ($show.ExitCode -eq 0) {
    if (-not $Force) {
        Remove-Item -LiteralPath $bundle -Recurse -Force -ErrorAction SilentlyContinue
        Fail "Plugin '$PluginName' is already installed. Re-run with -Force to replace it, or run: codewhale plugins uninstall $PluginName --yes"
    }
    Write-Note "removing the existing '$PluginName'"
    Invoke-CodeWhale -Arguments @('plugins', 'uninstall', $PluginName, '--yes') | Out-Null
}

$install = Invoke-CodeWhale -Arguments @('plugins', 'install', $bundle, '--json')
if ($install.ExitCode -ne 0) {
    if (-not $KeepBundle) { Remove-Item -LiteralPath $bundle -Recurse -Force -ErrorAction SilentlyContinue }
    Fail "install failed: $($install.Output.Trim())"
}
try {
    $installed = $install.Output | ConvertFrom-Json
} catch {
    if (-not $KeepBundle) { Remove-Item -LiteralPath $bundle -Recurse -Force -ErrorAction SilentlyContinue }
    Fail "install produced no JSON: $($install.Output.Trim())"
}
Write-Ok "installed as $($installed.name) ($($installed.id))"
Write-Note "content:    $($installed.content_hash)"
Write-Note "capability: $($installed.capability_hash)"

# ---------------------------------------------------------------------- trust

$reviewToken = "$($installed.content_hash).$($installed.capability_hash)"
if ($SkipTrust) {
    Write-Step 'Skipping trust (-SkipTrust)'
    Write-Note 'Run these two in your own terminal:'
    Write-Note "  codewhale plugins trust $PluginName"
    Write-Note "  codewhale plugins enable $PluginName"
    Write-Note 'The first one shows the capability review and asks; there is no --review-token to copy,'
    Write-Note 'because a token written to a transcript is a token an agent could have chosen.'
} else {
    Write-Step 'Trusting this exact content'
    $trust = Invoke-CodeWhale -Arguments @('plugins', 'trust', $PluginName, '--review-token', $reviewToken, '--yes')
    if ($trust.ExitCode -ne 0) {
        Write-Host ''
        Write-Host $trust.Output.Trim() -ForegroundColor Red
        Write-Host ''
        Write-Host 'Trust was refused. If this shell is an agent session, that is expected:' -ForegroundColor Yellow
        Write-Host 'CodeWhale lets an agent approve only what it installed itself, and this' -ForegroundColor Yellow
        Write-Host 'installer is not that. Open your own terminal and run:' -ForegroundColor Yellow
        Write-Host "  codewhale plugins trust $PluginName"
        Write-Host "  codewhale plugins enable $PluginName"
        if (-not $KeepBundle) { Remove-Item -LiteralPath $bundle -Recurse -Force -ErrorAction SilentlyContinue }
        exit 1
    }
    Write-Ok 'trusted'

    Write-Step 'Enabling'
    $enable = Invoke-CodeWhale -Arguments @('plugins', 'enable', $PluginName, '--json')
    if ($enable.ExitCode -ne 0) {
        Write-Host $enable.Output.Trim() -ForegroundColor Red
        if (-not $KeepBundle) { Remove-Item -LiteralPath $bundle -Recurse -Force -ErrorAction SilentlyContinue }
        Fail 'enable failed; the bundle is installed and trusted, so re-run: codewhale plugins enable ' + $PluginName
    }
    try {
        $enabled = $enable.Output | ConvertFrom-Json
    } catch {
        $enabled = $null
    }
    if ($enabled -and $enabled.PSObject.Properties['enabled'] -and -not $enabled.enabled) {
        Write-Warn2 'enable reported enabled=false'
    } else {
        Write-Ok 'enabled'
    }
}

# ----------------------------------------------------------------- self-check

Write-Step 'Running the hook the way CodeWhale will'
$probeScript = Join-Path $env:TEMP "b4a-probe-$stamp.py"
$probeSource = @'
import json, subprocess, sys
command = sys.argv[1]
payload = json.dumps({"text": "brain4agent database memory"}, ensure_ascii=False).encode("utf-8")
proc = subprocess.run(["cmd", "/C", command], input=payload, capture_output=True)
print("exit=%d bytes=%d" % (proc.returncode, len(proc.stdout)))
stderr = proc.stderr.decode("utf-8", "replace").strip()
if stderr:
    print("stderr: " + stderr[:400])
'@
[System.IO.File]::WriteAllText($probeScript, $probeSource, $utf8NoBom)
$probe = Invoke-Captured -Program 'python' -Arguments @('-X', 'utf8', $probeScript, $newCommand)
Remove-Item -LiteralPath $probeScript -Force -ErrorAction SilentlyContinue
($probe.Output -split "`n" | Where-Object { $_.Trim() }) | ForEach-Object { Write-Note $_.TrimEnd() }
if ($probe.Output -match 'bytes=0') {
    Write-Warn2 'No memory matched this probe prompt. That is normal in an empty or unrelated database;'
    Write-Warn2 'it is only a problem if `stats` above reported memories and every prompt stays empty.'
} else {
    Write-Ok 'the hook injects memory'
}

if (-not $KeepBundle) { Remove-Item -LiteralPath $bundle -Recurse -Force -ErrorAction SilentlyContinue }

Write-Step 'Done'
Write-Note "database: $DbPath"
Write-Note "verify:   codewhale plugins show $PluginName"
Write-Note 'The hook fires on your next prompt in a new CodeWhale session.'
Write-Note 'Caveat: `codewhale plugins update` restores the bundle from its recorded source and drops the'
Write-Note 'pinned --db, because the source bundle never had it. Re-run this script after an update.'
exit 0
