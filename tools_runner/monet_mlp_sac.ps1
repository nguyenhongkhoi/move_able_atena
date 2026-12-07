param(
    [Parameter(Mandatory=$true)][string]$RunRoot,
    [Parameter(Mandatory=$true)][string]$RepoUrl,
    [Parameter(Mandatory=$true)][string]$Commit,
    [Parameter(Mandatory=$true)][long]$Affinity,
    [string]$Ablation = '',
    [string]$Sac = '',
    [switch]$Timing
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
    (Get-Process -Id $PID).ProcessorAffinity = [IntPtr]$Affinity
    "START PID=$PID $(Get-Date -Format o)" | Out-File $log -Encoding utf8
    $ErrorActionPreference = 'Continue'
    & git clone --depth 1 --single-branch --branch exp/monet-mlp-mps-sac $RepoUrl $repo *>> $log
    if ($LASTEXITCODE -ne 0) { throw "checkout exit $LASTEXITCODE" }
    Set-Location -LiteralPath $repo
    if ((& git rev-parse HEAD) -ne $Commit) { throw 'Unexpected experiment commit' }
    & nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader *>> $log
    $argsList = @('-B', 'tools_runner/monet_mlp_sac_worker.py', '--root', $RunRoot)
    if ($Ablation) { $argsList += @('--ablation') + ($Ablation -split ',') }
    if ($Sac) { $argsList += @('--sac') + ($Sac -split ',') }
    if ($Timing) { $argsList += '--timing' }
    & $python @argsList *>> $log
    if ($LASTEXITCODE -ne 0) { throw "worker exit $LASTEXITCODE" }
    "EXIT=0 $(Get-Date -Format o)" | Out-File $log -Append -Encoding utf8
} catch {
    "EXIT=1 $($_.Exception.Message)" | Out-File $log -Append -Encoding utf8
    exit 1
}
