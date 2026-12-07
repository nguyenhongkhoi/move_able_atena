param(
    [Parameter(Mandatory=$true)][string]$RunRoot,
    [Parameter(Mandatory=$true)][string]$RepoUrl,
    [Parameter(Mandatory=$true)][string]$Commit,
    [Parameter(Mandatory=$true)][string]$CheckpointDir,
    [Parameter(Mandatory=$true)][string]$SeedZeroMps,
    [Parameter(Mandatory=$true)][string]$SeedZeroCritic,
    [Parameter(Mandatory=$true)][string]$SeedZeroReference,
    [Parameter(Mandatory=$true)][string]$OtherFits,
    [Parameter(Mandatory=$true)][string]$OtherReferences
)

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
    (Get-Process -Id $PID).ProcessorAffinity = [IntPtr]65535
    "START PID=$PID $(Get-Date -Format o)" | Out-File $log -Encoding utf8
    $ErrorActionPreference = 'Continue'
    & git clone --depth 1 --single-branch --branch exp/monet-component-ablation $RepoUrl $repo 2>&1 |
        Out-File $log -Append -Encoding utf8
    if ($LASTEXITCODE -ne 0) { throw "checkout exit $LASTEXITCODE" }
    Set-Location -LiteralPath $repo
    if ((& git rev-parse HEAD) -ne $Commit) { throw 'Unexpected experiment commit' }
    $common = @('-B', 'code/Rl_code/study_qirl_components.py', '--device', 'cuda:0',
        '--checkpoint-dir', $CheckpointDir, '--seed-zero-mps', $SeedZeroMps, '--seed-zero-critic', $SeedZeroCritic,
        '--seed-zero-reference', $SeedZeroReference, '--other-fits', $OtherFits, '--other-references', $OtherReferences)
    & $python @common --smoke --out (Join-Path $RunRoot 'smoke') 2>&1 | Out-File $log -Append -Encoding utf8
    if ($LASTEXITCODE -ne 0) { throw "smoke exit $LASTEXITCODE" }
    'SMOKE PASS' | Out-File $log -Append -Encoding utf8
    & $python @common --out (Join-Path $RunRoot 'full') 2>&1 | Out-File $log -Append -Encoding utf8
    if ($LASTEXITCODE -ne 0) { throw "worker exit $LASTEXITCODE" }
    "EXIT=0 $(Get-Date -Format o)" | Out-File $log -Append -Encoding utf8
} catch {
    "EXIT=1 $($_.Exception.Message)" | Out-File $log -Append -Encoding utf8
    exit 1
}
