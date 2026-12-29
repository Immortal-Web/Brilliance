# Start the Brilliance server on Muse Glimmer 1.5 Uncensored with the Engram graft switched on.
# The same as Brilliance\Start-Server.ps1, plus the graft's plugin home (engram-work\radiance-engram)
# put first on RADIANCE_HOME for this server only. Nothing under Brilliance\ is changed.
# Stop it with Brilliance\Stop-Server.cmd (or Ctrl+C in this window). README.md has the details.
#   -Port N, -Background -Log FILE, -WhatIf are passed to serve.ps1.
param(
    [string]$Profile = (Join-Path $PSScriptRoot 'muse-uncensored-m335-256k-engram.yaml'),
    [int]$Port = 0,
    [switch]$Background,
    [string]$Log = '',
    [switch]$WhatIf
)
$ErrorActionPreference = 'Stop'
$app = Join-Path (Split-Path $PSScriptRoot -Parent) 'Brilliance\app'
$graftHome = Join-Path $PSScriptRoot 'radiance-engram'
foreach ($f in @("$graftHome\architectures\museglimmer_ktq.dll", "$graftHome\kernels\engram_graft.dll", $Profile)) {
    if (-not (Test-Path -LiteralPath $f -PathType Leaf)) { throw "missing: $f (README.md, 'Rebuild')" }
}
if (-not $WhatIf -and (Get-Process radiance -ErrorAction SilentlyContinue)) {
    Write-Host 'A radiance server is already running. Stop it first (Brilliance\Stop-Server.cmd), then start again.' -ForegroundColor Yellow
    return
}
$pass = @{}
if ($Port) { $pass['Port'] = $Port }
if ($Background) { $pass['Background'] = $true }
if ($Log) { $pass['Log'] = $Log }
if ($WhatIf) { $pass['WhatIf'] = $true }
if (-not $Background) { $Host.UI.RawUI.WindowTitle = 'Brilliance: Muse + Engram graft' }
$shown = if ($Port) { $Port } else { 8000 }
Write-Host "Profile : $Profile"
Write-Host "Graft   : $graftHome (first on RADIANCE_HOME for this server only)"
Write-Host "Endpoint: http://127.0.0.1:$shown/v1   (model id: muse-glimmer-1.5, no API key)"
Write-Host 'The graft adds ~156 MiB of VRAM (about 24k fewer tokens of KV cache) and reads the 94.6 GiB table from disk.'
Write-Host ''
$env:RADIANCE_HOME = "$graftHome;$app\share\radiance"
try {
    Set-Location $app
    & "$app\serve.ps1" $Profile @pass
} finally {
    Remove-Item Env:RADIANCE_HOME -ErrorAction SilentlyContinue
}
