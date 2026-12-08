# Viva live-change rehearsal on a COPY of the gallery index (the evaluated index is never touched).
# remove 2 products -> audit -> add them back -> hand-edited planogram -> audit.  Logs + timings to <CV>\work\audit\viva\
param([string]$CV = 'D:\CV')
$ErrorActionPreference = 'Stop'
$repo = "$CV\cse437-p5-shelf-audit"; $py = "$CV\venv\Scripts\python.exe"
$out = "$CV\work\audit\viva"; $idx = "$CV\work\audit\viva\index"
New-Item -ItemType Directory -Force $out | Out-Null
if (Test-Path $idx) { Remove-Item $idx -Recurse -Force -Confirm:$false }
New-Item -ItemType Directory -Force $idx | Out-Null
Copy-Item "$CV\work\artifacts\index\fusion" "$idx\fusion" -Recurse
Set-Location $repo
$env:PYTHONUTF8 = '1'
$set = @('--set', "paths.index_dir=$($idx -replace '\\','/')")
$log = "$out\viva_log.txt"; "viva rehearsal $(Get-Date -Format s)" | Out-File $log -Encoding utf8
$t0 = Get-Date
function Step($name, [string[]]$a) {
    $s = Get-Date
    $ErrorActionPreference = 'Continue'
    $o = & $py -m shelfaudit @set @a 2>&1 | ForEach-Object { "$_" } | Where-Object { $_ -notmatch 'xFormers|warnings.warn|HF Hub' }
    $code = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    $sec = [math]::Round(((Get-Date) - $s).TotalSeconds, 1)
    "`n== $name ($sec s, exit $code): python -m shelfaudit $($a -join ' ')" | Tee-Object -FilePath $log -Append
    $o | Tee-Object -FilePath $log -Append
    if ($code -ne 0) { throw "$name failed" }
}
Step 'baseline audit' @('audit', 's2_11', '--out', "$out\0_baseline")
Step 'remove 2 SKUs' @('remove-sku', 'Food/Tea/44', 'Food/Tea/45')
Step 'audit without them' @('audit', 's2_11', '--out', "$out\1_removed")
Step 'add Tea/44' @('add-sku', 'Food/Tea/44')
Step 'add Tea/45' @('add-sku', 'Food/Tea/45')
Step 'audit after re-adding' @('audit', 's2_11', '--out', "$out\2_readded")
# hand-edit: replace the first slot of the first row with another product of the gallery
$rec = Get-Content "$repo\data\prepared\s2_11.json" -Raw | ConvertFrom-Json
$rows = @($rec.planogram.rows | ForEach-Object { , @($_) })
$before = $rows[0][0]; $rows[0][0] = 'Food/Tea/31'; if ($before -eq 'Food/Tea/31') { $rows[0][0] = 'Food/Tea/51' }
@{ rows = $rows } | ConvertTo-Json -Depth 5 -Compress | Out-File "$out\my_planogram.json" -Encoding ascii
"`nhand edit: row 0 slot 0 $before -> $($rows[0][0])" | Tee-Object -FilePath $log -Append
Step 'audit hand-edited planogram' @('audit', 's2_11', '--planogram', "$out\my_planogram.json", '--out', "$out\3_edited")
"`nTOTAL wall time: $([math]::Round(((Get-Date) - $t0).TotalSeconds, 1)) s" | Tee-Object -FilePath $log -Append
# was the re-added index identical to the original?
& $py -I -c "
import numpy as np, json
a=np.load(r'$CV\work\artifacts\index\fusion\index.npz'); b=np.load(r'$idx\fusion\index.npz')
ma=json.load(open(r'$CV\work\artifacts\index\fusion\meta.json')); mb=json.load(open(r'$idx\fusion\meta.json'))
print('same SKU order:', ma['skus']==mb['skus'], '| max |diff| per array:', {k: float(np.abs(a[k]-b[k]).max()) for k in a.files})
" 2>&1 | Tee-Object -FilePath $log -Append
