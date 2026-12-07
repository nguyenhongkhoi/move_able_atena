param(
    [Parameter(Mandatory=$true)][string]$RunRoot,
    [Parameter(Mandatory=$true)][string]$RepoUrl,
    [Parameter(Mandatory=$true)][string]$Commit,
    [string]$Seeds = '0',
    [string]$Antennas = '4,5,6,7,8',
    [string]$Method = 'greedy_wmmse',
    [string]$Branch = 'exp/monet-greedy-baseline',
    [switch]$Timing
)
# Greedy baseline (kieu QIMARL): greedy_wmmse (WMMSE + chi) hoac greedy_mmse (chi MMSE robust + chi, khong WMMSE) theo so anten, mu = 0.05, 30 dBm, P_J 20 dBm.
# Moi diem: $Method + pga_wmmse tren cung 100 episode (seed base 200000 + 1000 * seed).
# Timing: batch 1, CPU 1 luong, 10 episode, seed 0 (giong bang thoi gian cua bai).

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
$env:OPENBLAS_NUM_THREADS = '4'
$env:TEMP = Join-Path $RunRoot 'tmp'
$env:TMP = $env:TEMP
$env:TORCH_HOME = Join-Path $RunRoot 'torch_cache'
$repo = Join-Path $RunRoot 'repo'
$log = Join-Path $RunRoot 'launcher.log'
$python = 'D:\workspaceq\venv\Scripts\python.exe'

try {
    New-Item -ItemType Directory -Path $env:TEMP -Force | Out-Null
    (Get-Process -Id $PID).PriorityClass = 'BelowNormal'
    "START PID=$PID $(Get-Date -Format o)" | Out-File $log -Append -Encoding utf8
    $ErrorActionPreference = 'Continue'
    if (-not (Test-Path -LiteralPath $repo)) {
        & git clone --depth 1 --single-branch --branch $Branch $RepoUrl $repo 2>&1 |
            Out-File $log -Append -Encoding utf8
        if ($LASTEXITCODE -ne 0) { throw "checkout exit $LASTEXITCODE" }
    }
    Set-Location -LiteralPath $repo
    if ((& git rev-parse HEAD) -ne $Commit) { throw 'Unexpected experiment commit' }
    $script = 'code/Rl_code/evaluate_virtual_aod.py'
    $smoke = Join-Path $RunRoot 'smoke'
    if (-not (Test-Path -LiteralPath $smoke)) {
        & $python -B $script evaluate --methods $Method pga_wmmse --antennas 6 --mu 0.05 `
            --episodes 20 --batch 20 --slots 3 --device cuda:0 --out $smoke 2>&1 | Out-File $log -Append -Encoding utf8
        if ($LASTEXITCODE -ne 0) { throw "smoke exit $LASTEXITCODE" }
        'SMOKE PASS' | Out-File $log -Append -Encoding utf8
    }
    foreach ($seed in ($Seeds -split ',')) {
        foreach ($n in ($Antennas -split ',')) {
            $out = Join-Path $RunRoot "full/N${n}_seed${seed}"
            if (Test-Path -LiteralPath (Join-Path $out 'paired.csv')) { "SKIP N=$n seed=$seed" | Out-File $log -Append -Encoding utf8; continue }
            if (Test-Path -LiteralPath $out) { Remove-Item -LiteralPath $out -Recurse -Force }
            "POINT N=$n seed=$seed $(Get-Date -Format o)" | Out-File $log -Append -Encoding utf8
            $base = 200000 + 1000 * [int]$seed
            & $python -B $script evaluate --methods $Method pga_wmmse --antennas $n --mu 0.05 `
                --seed-base $base --train-seed $seed --episodes 100 --batch 20 --device cuda:0 --out $out 2>&1 |
                Out-File $log -Append -Encoding utf8
            if ($LASTEXITCODE -ne 0) { throw "point N=$n seed=$seed exit $LASTEXITCODE" }
        }
    }
    if ($Timing) {
        foreach ($n in ($Antennas -split ',')) {
            $out = Join-Path $RunRoot "timing/N${n}"
            if (Test-Path -LiteralPath (Join-Path $out 'summary.csv')) { continue }
            if (Test-Path -LiteralPath $out) { Remove-Item -LiteralPath $out -Recurse -Force }
            "TIMING N=$n $(Get-Date -Format o)" | Out-File $log -Append -Encoding utf8
            & $python -B $script evaluate --methods $Method --antennas $n --mu 0.05 --seed-base 200000 `
                --train-seed 0 --episodes 10 --batch 1 --timing --out $out 2>&1 | Out-File $log -Append -Encoding utf8
            if ($LASTEXITCODE -ne 0) { throw "timing N=$n exit $LASTEXITCODE" }
        }
    }
    "EXIT=0 $(Get-Date -Format o)" | Out-File $log -Append -Encoding utf8
} catch {
    "EXIT=1 $($_.Exception.Message)" | Out-File $log -Append -Encoding utf8
    exit 1
}
