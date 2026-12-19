$ErrorActionPreference='Stop'
$py = if ($env:CL_PYTHON) { $env:CL_PYTHON } else { 'python' }
$dest=Join-Path (Split-Path -Parent $PSScriptRoot) ('repeat_ABCDF_'+(Get-Date -Format yyyyMMdd_HHmmss))
New-Item -ItemType Directory -Path $dest | Out-Null
Write-Output $dest
foreach ($file in @('prepare.py','distance.py','experiment.py','run.ps1','reverse.py','reverse.ps1','sensitivity.py','sensitivity.ps1','cpu_check.py','audit.py')) {
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot $file) -Destination $dest
}
Push-Location -LiteralPath $dest
try {
    & .\run.ps1
    & .\reverse.ps1
    & .\sensitivity.ps1
    & $py cpu_check.py
    if ($LASTEXITCODE){throw 'CPU check failed'}
    & $py audit.py
    if ($LASTEXITCODE){throw 'audit failed'}
} finally { Pop-Location }
