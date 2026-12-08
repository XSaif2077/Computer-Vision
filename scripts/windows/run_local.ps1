# CSE437 P5 - run the REMAINING stages on this PC (the detector is already trained and is NOT retrained).
# Every step can be re-run: finished work is detected and skipped, so after a crash just run it again.
#
#   .\scripts\windows\run_local.ps1                          # everything except the demo, in order
#   .\scripts\windows\run_local.ps1 -Steps tune,evaluate     # selected steps only
#   .\scripts\windows\run_local.ps1 -AdoptFrom "D:\CV\drive2\cse437_p5"   # first re-use verified Drive work
#   .\scripts\windows\run_local.ps1 -Steps demo              # live demo (C11) at http://127.0.0.1:7860
#
# Steps (in order): tests, weights, data, sku110k, adopt, tune, evaluate, report, pack, demo
# Logs: <CV>\work\logs\<step>.log  (CV = the folder that holds this repository, now D:\CV)
param(
    [string[]]$Steps = @('tests', 'weights', 'data', 'sku110k', 'adopt', 'tune', 'evaluate', 'report', 'pack'),
    [string]$AdoptFrom = ''
)
$ErrorActionPreference = 'Stop'
$Repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$CV = Split-Path -Parent $Repo
$Py = Join-Path $CV 'venv\Scripts\python.exe'
$Work = Join-Path $CV 'work'
$Logs = Join-Path $Work 'logs'
$Results = Join-Path $Work 'results'
if (-not (Test-Path $Py)) { throw "venv not found - run .\scripts\windows\setup.ps1 first" }
if (-not (Test-Path (Join-Path $Repo 'configs\local.yaml'))) { throw "configs\local.yaml missing - run setup.ps1" }
New-Item -ItemType Directory -Force -Path $Logs, $Results | Out-Null
Set-Location $Repo
$env:PYTHONUTF8 = '1'                 # UTF-8 file I/O on Windows
$env:PYTHONUNBUFFERED = '1'
$Steps = @($Steps | ForEach-Object { $_ -split ',' } | Where-Object { $_ })

function Invoke-Step([string]$Name, [string[]]$ArgList) {
    $log = Join-Path $Logs "$Name.log"
    Write-Host ""
    Write-Host "==== $Name : python $($ArgList -join ' ')" -ForegroundColor Cyan
    "==== $(Get-Date -Format s)  python $($ArgList -join ' ')" | Tee-Object -FilePath $log -Append | Out-Null
    $ErrorActionPreference = 'Continue'                  # python writes progress to stderr
    & $Py @ArgList 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log -Append
    $code = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    if ($code -ne 0) { throw "step '$Name' failed (exit $code) - see $log. Fix the cause and run the same command again." }
}
function Wants([string]$Name) { return $Steps -contains $Name }

$tunedHere = Join-Path $Repo 'configs\tuned.yaml'
$tunedSaved = Join-Path $Work 'tuned.yaml'                # copy kept outside the code folder
if (-not (Test-Path $tunedHere) -and (Test-Path $tunedSaved)) {
    Copy-Item $tunedSaved $tunedHere
    Write-Host "restored configs\tuned.yaml from $tunedSaved"
}

if (Wants 'tests')   { Invoke-Step 'tests' @('-m', 'pytest', '-q') }
if (Wants 'weights') { Invoke-Step 'weights' @('-m', 'shelfaudit', 'check-weights') }   # refuses non-trained weights
if (Wants 'data') {
    Invoke-Step 'data-prepare' @('-m', 'shelfaudit', 'prepare')
    Invoke-Step 'data-splits' @('-m', 'shelfaudit', 'splits')                      # SHA-256 of every split list
}
if (Wants 'sku110k') {
    $sku = Join-Path $CV 'SKU-110K'
    if ((Test-Path (Join-Path $sku '.download_complete')) -or (Test-Path (Join-Path $sku '.download_complete_test_only'))) {
        Write-Host "==== sku110k : test subset already on disk - skipped" -ForegroundColor Cyan
    } else {
        # streams the 12 GB archive once and keeps only the 600 fixed test images (about 1 GB on disk)
        Invoke-Step 'sku110k' @('-m', 'shelfaudit', 'prepare-sku110k', '--test-only')
    }
}
if ((Wants 'adopt') -and $AdoptFrom) { Invoke-Step 'adopt' @('-m', 'shelfaudit', 'adopt', '--from', $AdoptFrom) }
if (Wants 'tune') {
    Invoke-Step 'tune' @('-m', 'shelfaudit', 'tune')                                 # skips itself when current
    if (Test-Path $tunedHere) { Copy-Item $tunedHere $tunedSaved -Force }
}
if (Wants 'evaluate') { Invoke-Step 'evaluate' @('-m', 'shelfaudit', 'evaluate', '--skip-done') }
if (Wants 'report') {
    Write-Host ""
    Get-Content (Join-Path $Results 'summary.md')
    $fail = Join-Path $Results 'failures\failures.md'
    if (Test-Path $fail) { Write-Host ""; Get-Content $fail | Select-Object -First 40 }
    Write-Host ""; Write-Host "figures:"; Get-ChildItem (Join-Path $Results 'figures') -Filter *.png | ForEach-Object { "  $($_.FullName)" }
}
if (Wants 'pack') {
    & $Py -m pip freeze | Out-File -FilePath (Join-Path $Results 'environment_local.txt') -Encoding utf8
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        try { & nvidia-smi | Out-File -FilePath (Join-Path $Results 'nvidia_smi_local.txt') -Encoding utf8 } catch { }
    }
    Invoke-Step 'pack' @('-m', 'shelfaudit', 'pack', '--out', (Join-Path $CV 'local_outputs.zip'), '--with-weights')
}
if (Wants 'demo') { Invoke-Step 'demo' @('-m', 'shelfaudit', 'demo') }
Write-Host ""; Write-Host "done: $($Steps -join ', ')" -ForegroundColor Green
