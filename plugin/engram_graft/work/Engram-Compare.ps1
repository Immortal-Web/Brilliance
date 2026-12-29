<#
.SYNOPSIS
  Opens the Engram A/B page: paste a prompt, it runs without and then with the graft, and compares.

.DESCRIPTION
  Starts compare\engram_compare.py with Brilliance's own Python (app\runtime\python) on
  http://127.0.0.1:8790 and opens it in your browser. Each run loads Muse twice on port 8011
  (your muse-uncensored-m335-256k profile, the context you pick), one copy at a time, so stop the
  model in Brilliance first. Results are kept in compare\runs\. Close it with Ctrl-C in this window;
  it stops any model it started.

.EXAMPLE
  & ".\Engram-Compare.ps1"
#>
[CmdletBinding()]
param(
  [ValidateRange(1024, 65535)][int]$Port = 8790,
  [switch]$NoBrowser
)
$ErrorActionPreference = 'Stop'
$work = $PSScriptRoot
$python = Join-Path (Split-Path -Parent $work) 'Brilliance\app\runtime\python\python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { $python = 'python' }
$argv = @('-I', (Join-Path $work 'compare\engram_compare.py'), '--port', $Port)
if ($NoBrowser) { $argv += '--no-browser' }
# RADIANCE_HOME from elsewhere must not reach the stock run; the tool sets each run's own.
Remove-Item Env:RADIANCE_HOME -ErrorAction SilentlyContinue
& $python @argv
