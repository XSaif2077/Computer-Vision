# CSE437 P5 - start the live demo (Recognize - Remember - Review) on a COPY of the gallery.
# Products remembered or forgotten during a demo change only the copy, never the gallery behind the
# reported test results.  Every audit is kept in the history folder set in configs\local.yaml (paths.history_dir).
#
#   .\scripts\windows\demo.ps1           # start the demo (copies the gallery the first time), open http://127.0.0.1:7860
#   .\scripts\windows\demo.ps1 -Fresh    # forget everything added during earlier demos: start again from the evaluated gallery
param([switch]$Fresh)
$ErrorActionPreference = 'Stop'
$Repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$CV = Split-Path -Parent $Repo
$Py = Join-Path $CV 'venv\Scripts\python.exe'
$Evaluated = Join-Path $CV 'work\artifacts\index\fusion'
$DemoIndex = Join-Path $CV 'work\demo_index'
if (-not (Test-Path $Py)) { throw "venv not found - run .\scripts\windows\setup.ps1 first" }
if (-not (Test-Path (Join-Path $Evaluated 'meta.json'))) { throw "gallery index not found at $Evaluated - run .\scripts\windows\run_local.ps1 first" }

if ($Fresh -and (Test-Path (Join-Path $DemoIndex 'fusion\meta.json'))) {
    Remove-Item (Join-Path $DemoIndex 'fusion') -Recurse -Force
    Write-Host "removed the demo copy of the gallery (and every product added during earlier demos)"
}
if (-not (Test-Path (Join-Path $DemoIndex 'fusion\meta.json'))) {
    New-Item -ItemType Directory -Force -Path $DemoIndex | Out-Null
    Copy-Item $Evaluated (Join-Path $DemoIndex 'fusion') -Recurse
    Write-Host "copied the gallery to $DemoIndex - the evaluated gallery stays untouched"
}
Set-Location $Repo
$env:PYTHONUTF8 = '1'
Write-Host "starting the demo on the gallery copy - open http://127.0.0.1:7860 (Ctrl+C to stop)" -ForegroundColor Green
& $Py -m shelfaudit --set "paths.index_dir=$($DemoIndex -replace '\\', '/')" demo
