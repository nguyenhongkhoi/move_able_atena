param(
    [Parameter(Mandatory=$true)][string]$RunRoot,
    [Parameter(Mandatory=$true)][string]$RepoUrl,
    [Parameter(Mandatory=$true)][string]$Commit,
    [string]$Branch = 'exp/monet-hung-mmse',
    [int]$Lanes = 6,
    [string]$Beam = 'mmse'
)
# greedy_mrt + Hung PPO/TD3 khoi tao MMSE, 1 seed moi N (xem tools_runner/monet_hung_mmse_worker.py).
# Smoke (N = 4, train --smoke_test) truoc, roi chay that.

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONUTF8 = '1'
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
        & git clone --depth 1 --single-branch --branch $Branch $RepoUrl $repo 2>&1 | Out-File $log -Append -Encoding utf8
        if ($LASTEXITCODE -ne 0) { throw "checkout exit $LASTEXITCODE" }
    }
    Set-Location -LiteralPath $repo
    if ((& git rev-parse HEAD) -ne $Commit) { throw 'Unexpected experiment commit' }
    $worker = 'tools_runner/monet_hung_mmse_worker.py'
    $smoke = Join-Path $RunRoot 'smoke'
    if (-not (Test-Path -LiteralPath (Join-Path $smoke 'SMOKE_OK'))) {
        & $python -B $worker --out $smoke --lanes 3 --smoke --beam $Beam 2>&1 | Out-File $log -Append -Encoding utf8
        if ($LASTEXITCODE -ne 0) { throw "smoke exit $LASTEXITCODE" }
        'ok' | Out-File (Join-Path $smoke 'SMOKE_OK') -Encoding ascii
        'SMOKE PASS' | Out-File $log -Append -Encoding utf8
    }
    & $python -B $worker --out (Join-Path $RunRoot 'full') --lanes $Lanes --seeds 0 --beam $Beam 2>&1 | Out-File $log -Append -Encoding utf8
    "EXIT=$LASTEXITCODE $(Get-Date -Format o)" | Out-File $log -Append -Encoding utf8
} catch {
    "EXIT=1 $($_.Exception.Message)" | Out-File $log -Append -Encoding utf8
    exit 1
}
