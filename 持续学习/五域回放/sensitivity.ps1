$ErrorActionPreference='Stop'
$py = if ($env:CL_PYTHON) { $env:CL_PYTHON } else { 'python' }
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONUTF8='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
& $py -u sensitivity.py *> sensitivity.log
if($LASTEXITCODE){throw 'sensitivity failed'}
