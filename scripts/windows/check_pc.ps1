# CSE437 P5 - report what this PC has (GPU, Python, RAM, disk, project files). Changes nothing.
# Usage (PowerShell, from D:\CV\cse437-p5-shelf-audit):   .\scripts\windows\check_pc.ps1
$ErrorActionPreference = 'Continue'
$Repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$CV = Split-Path -Parent $Repo

Write-Host "== GPU ==" -ForegroundColor Cyan
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
} else {
    Write-Host "nvidia-smi not found: no NVIDIA driver -> the CPU build of torch will be used"
}
Get-CimInstance Win32_VideoController | ForEach-Object { "  adapter: $($_.Name)" }

Write-Host "== CPU / RAM ==" -ForegroundColor Cyan
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
$os = Get-CimInstance Win32_OperatingSystem
"  CPU: $($cpu.Name)  ($($cpu.NumberOfCores) cores / $($cpu.NumberOfLogicalProcessors) threads)"
"  RAM: {0:N1} GB total, {1:N1} GB free" -f ($os.TotalVisibleMemorySize / 1MB), ($os.FreePhysicalMemory / 1MB)

Write-Host "== Disk ==" -ForegroundColor Cyan
$drive = (Get-Item $CV).PSDrive
"  {0}: {1:N0} GB free" -f $drive.Name, ($drive.Free / 1GB)

Write-Host "== Python ==" -ForegroundColor Cyan
if (Get-Command py -ErrorAction SilentlyContinue) { py -0p } else { Write-Host "  'py' launcher not found" }
if (Get-Command python -ErrorAction SilentlyContinue) { python --version }
$venvPy = Join-Path $CV 'venv\Scripts\python.exe'
if (Test-Path $venvPy) {
    & $venvPy -c "import torch; print('  project venv: torch', torch.__version__, '| CUDA available:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
} else { "  project venv not created yet ($venvPy)" }

Write-Host "== Project files ==" -ForegroundColor Cyan
$items = [ordered]@{
    'trained detector (D:\CV\sku110k_yolo11s.pt)'      = (Join-Path $CV 'sku110k_yolo11s.pt')
    'Grocery Products (Training, Testing, bb, planos)'  = (Join-Path $CV 'Grocery_products\planos')
    'SKU-110K test subset'                              = (Join-Path $CV 'SKU-110K\images')
    'local settings (configs\local.yaml)'               = (Join-Path $Repo 'configs\local.yaml')
    'validation tuning (configs\tuned.yaml)'            = (Join-Path $Repo 'configs\tuned.yaml')
    'results folder (D:\CV\work\results)'               = (Join-Path $CV 'work\results')
}
foreach ($k in $items.Keys) { "  [{0}] {1}" -f ($(if (Test-Path $items[$k]) { 'x' } else { ' ' })), $k }
