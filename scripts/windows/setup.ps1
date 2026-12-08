# CSE437 P5 - one-time setup on the Windows PC: Python venv in <CV>\venv (D:\CV\venv), torch, libraries, local.yaml.
# Safe to run again (it only adds what is missing).
# Usage:   .\scripts\windows\setup.ps1            (auto: CUDA build if an NVIDIA driver is present)
#          .\scripts\windows\setup.ps1 -Torch cpu (force the CPU build)
param([ValidateSet('auto', 'cu126', 'cu130', 'cpu')][string]$Torch = 'auto')
$ErrorActionPreference = 'Stop'
$Repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$CV = Split-Path -Parent $Repo
$Venv = Join-Path $CV 'venv'
$Py = Join-Path $Venv 'Scripts\python.exe'

function Invoke-Native([string]$Exe, [string[]]$ArgList) {
    & $Exe @ArgList
    if ($LASTEXITCODE -ne 0) { throw "command failed ($LASTEXITCODE): $Exe $($ArgList -join ' ')" }
}

# 1) virtual environment with Python 3.12
if (-not (Test-Path $Py)) {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        Invoke-Native 'py' @('-3.12', '-m', 'venv', $Venv)
    } else {
        $v = & python -c "import sys; print('%d.%d' % sys.version_info[:2])"
        if ($v -ne '3.12') { throw "Python 3.12 (64-bit) is required. Install it from python.org (tick 'Add python.exe to PATH') and run this script again." }
        Invoke-Native 'python' @('-m', 'venv', $Venv)
    }
}
Invoke-Native $Py @('-m', 'pip', 'install', '--upgrade', 'pip')

# 2) torch: CUDA 12.6 build if an NVIDIA driver answers, otherwise CPU
if ($Torch -eq 'auto') {
    $Torch = 'cpu'
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        try { & nvidia-smi -L | Out-Null; if ($LASTEXITCODE -eq 0) { $Torch = 'cu126' } } catch { }
    }
}
Write-Host "installing torch 2.14.1 ($Torch build) ..." -ForegroundColor Cyan
Invoke-Native $Py @('-m', 'pip', 'install', 'torch==2.14.1', 'torchvision==0.29.1', '--index-url', "https://download.pytorch.org/whl/$Torch")
Invoke-Native $Py @('-m', 'pip', 'install', '-r', (Join-Path $Repo 'requirements-windows.txt'))

# 3) machine settings + work folders (an existing local.yaml is kept)
$local = Join-Path $Repo 'configs\local.yaml'
if (-not (Test-Path $local)) {
    Copy-Item (Join-Path $Repo 'configs\local.windows.yaml') $local
    Write-Host "created configs\local.yaml from configs\local.windows.yaml"
} else { Write-Host "configs\local.yaml exists - kept as it is" }
New-Item -ItemType Directory -Force -Path (Join-Path $CV 'work\results'), (Join-Path $CV 'work\logs') | Out-Null

Invoke-Native $Py @('-c', "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')")
Write-Host "setup finished. Next:  .\scripts\windows\run_local.ps1" -ForegroundColor Green
