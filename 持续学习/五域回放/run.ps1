$ErrorActionPreference='Stop'
$py = if ($env:CL_PYTHON) { $env:CL_PYTHON } else { 'python' }
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONUTF8='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
if (Test-Path run/frozen.json) { throw "Archived results found. Use repeat.ps1 for a fresh run." }
if (!(Test-Path verified.json) -or !(Test-Path cache/0A_train.npy)) { & $py prepare.py *> prepare2.log; if($LASTEXITCODE){throw 'prepare failed'} }
& $py -u experiment.py --device cuda *> train.log
if($LASTEXITCODE){throw 'training failed'}
