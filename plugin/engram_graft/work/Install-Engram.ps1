<#
.SYNOPSIS
  Puts the Engram graft into this PC's Brilliance, so the control panel can load it (or takes it out).

.DESCRIPTION
  Install (default) adds three things to ..\Brilliance\app and changes nothing else:
    share\radiance-engram\                the graft's plugin home: kernels\engram_graft.dll and
                                          architectures\museglimmer_ktq.dll (Muse built with the graft hook),
                                          copied from engram-work\radiance-engram
    libexec\brilliance\package.tsv        two rows for that home (a copy of the file as it was is kept
                                          beside it as package.tsv.before-engram)
    user\profiles\muse-uncensored-m335-256k-engram.yaml
                                          your muse-uncensored-m335-256k profile with the graft on
                                          (profiles\make_handover.py --installed)
  serve.ps1, and so the control panel, then puts share\radiance-engram first for any profile whose
  kernels: list names engram_graft, and only for those: every other profile loads as before.

  In the control panel: Model profile -> Custom -> muse-uncensored-m335-256k-engram -> Load.

  -Uninstall removes those three again (only the profile if it still carries this script's marker).
  Run it again after a Brilliance update: an update unpacks a new app folder without these.

.EXAMPLE
  & ".\Install-Engram.ps1"
.EXAMPLE
  & ".\Install-Engram.ps1" -Alpha 0.5
.EXAMPLE
  & ".\Install-Engram.ps1" -Uninstall
#>
[CmdletBinding()]
param(
  [switch]$Uninstall,
  [ValidatePattern('^[0-9]+(\.[0-9]+)?$')][string]$Alpha = '1.0'
)
$ErrorActionPreference = 'Stop'

$work = $PSScriptRoot
$app = Join-Path (Split-Path -Parent $work) 'Brilliance\app'
$plugin = Join-Path $app 'share\radiance-engram'
$catalog = Join-Path $app 'libexec\brilliance\package.tsv'
$backup = "$catalog.before-engram"
$profileOut = Join-Path $app 'user\profiles\muse-uncensored-m335-256k-engram.yaml'
$marker = '# engram-graft-profile: written by engram-work/Install-Engram.ps1'
$rows = @(
  "engram_graft`tdll`talways`tradiance_home_engram`tradiance-engram`tkernels`tengram_graft.dll",
  "engram_graft`tdll`talways`tradiance_home_engram`tradiance-engram`tarchitectures`tmuseglimmer_ktq.dll"
)
$utf8 = New-Object System.Text.UTF8Encoding($false)

if (-not (Test-Path -LiteralPath (Join-Path $app 'serve.ps1') -PathType Leaf) -or
    -not (Test-Path -LiteralPath $catalog -PathType Leaf)) {
  throw "No Brilliance install at $app (this script expects engram-work beside the Brilliance folder)."
}
$running = @(Get-Process -Name radiance -ErrorAction SilentlyContinue)
if ($running.Count) {
  throw "A model is running (radiance, pid $($running.Id -join ', ')). Stop it in Brilliance first: its plugin files cannot be replaced while it runs."
}

function Read-Catalog { [IO.File]::ReadAllText($catalog, $utf8) }
function Test-OurProfile { [bool](@(Get-Content -LiteralPath $profileOut -TotalCount 3 -Encoding UTF8) -like "$marker*") }
function Write-Catalog([string]$text) { [IO.File]::WriteAllText($catalog, $text, $utf8) }

if ($Uninstall) {
  if (Test-Path -LiteralPath $profileOut -PathType Leaf) {
    if (Test-OurProfile) {
      Remove-Item -LiteralPath $profileOut
      Write-Host "removed  $profileOut"
    } else {
      Write-Warning "kept ${profileOut}: it does not carry this script's marker line, so it may be yours"
    }
  }
  if (Test-Path -LiteralPath $plugin) {
    Remove-Item -LiteralPath $plugin -Recurse
    Write-Host "removed  $plugin"
  }
  $text = Read-Catalog
  $kept = @(($text -split "`n") | Where-Object { $rows -notcontains $_.TrimEnd("`r") })
  $new = $kept -join "`n"
  if ($new -ne $text) {
    Write-Catalog $new
    Write-Host "removed  the engram_graft rows from $catalog"
  }
  if ((Test-Path -LiteralPath $backup -PathType Leaf) -and ([IO.File]::ReadAllText($backup, $utf8) -eq (Read-Catalog))) {
    Remove-Item -LiteralPath $backup
  }
  Write-Host 'Engram graft removed from Brilliance. Your other profiles are unchanged.'
  return
}

# ---- install
$src = Join-Path $work 'radiance-engram'
$files = @('kernels\engram_graft.dll', 'architectures\museglimmer_ktq.dll')
foreach ($f in $files) {
  if (-not (Test-Path -LiteralPath (Join-Path $src $f) -PathType Leaf)) { throw "Missing $src\$f (build it: README.md, Rebuild)." }
}
foreach ($f in @('engram-L1.json', 'tokenizer.json', 'muse-id2b.bin', 'engram_graft_l1.safetensors', 'muse-engram-l1.sidecar.rad')) {
  if (-not (Test-Path -LiteralPath (Join-Path $work "bundle\$f") -PathType Leaf)) { throw "Missing $work\bundle\$f (README.md, Folder layout)." }
}
if ((Test-Path -LiteralPath $profileOut -PathType Leaf) -and -not (Test-OurProfile)) {
  throw "$profileOut exists and was not written by this script; rename it first."
}

foreach ($f in $files) {
  $dst = Join-Path $plugin $f
  New-Item -ItemType Directory -Force -Path (Split-Path -Parent $dst) | Out-Null
  Copy-Item -LiteralPath (Join-Path $src $f) -Destination $dst -Force
  Write-Host "copied   $dst"
}

$text = Read-Catalog
$have = @(($text -split "`n") | ForEach-Object { $_.TrimEnd("`r") })
$missing = @($rows | Where-Object { $have -notcontains $_ })
if ($missing.Count) {
  if (-not (Test-Path -LiteralPath $backup)) { Copy-Item -LiteralPath $catalog -Destination $backup; Write-Host "kept     $backup" }
  if (-not $text.EndsWith("`n")) { $text += "`n" }
  Write-Catalog ($text + (($missing -join "`n") + "`n"))
  Write-Host "added    $($missing.Count) engram_graft row(s) to $catalog"
}

$python = Join-Path $app 'runtime\python\python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { $python = 'python' }
& $python -I (Join-Path $work 'profiles\make_handover.py') --installed --alpha $Alpha --out $profileOut | Out-Null
if ($LASTEXITCODE) { throw 'Could not write the profile (profiles\make_handover.py).' }
Write-Host "wrote    $profileOut (engram-alpha $Alpha)"
Write-Host ''
Write-Host 'Done. In the Brilliance control panel: Model profile -> Custom -> muse-uncensored-m335-256k-engram -> Load.'
Write-Host 'Or from Brilliance\app:  .\serve.ps1 muse-uncensored-m335-256k-engram'
