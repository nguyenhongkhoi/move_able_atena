param(
    [Parameter(Mandatory=$true)][string]$SourceRun,
    [Parameter(Mandatory=$true)][string]$Tag,
    [long]$Affinity = 0xFFFF,
    [int]$Threads = 16,
    [int]$GpuReserveMiB = 1024
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$workspace = Split-Path -Parent $repo
$python = Join-Path $workspace 'venv\Scripts\python.exe'
$checkpoint = Join-Path $SourceRun 'best_model.pt'
if (-not (Test-Path -LiteralPath $checkpoint)) { throw "Missing reference checkpoint: $checkpoint" }

Set-Location -LiteralPath $repo
$logDir = New-Item -ItemType Directory -Path (Join-Path $repo 'logs') -Force
$env:TEMP = (New-Item -ItemType Directory -Path (Join-Path $repo '.tmp') -Force).FullName
$env:TMP = $env:TEMP
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:OMP_NUM_THREADS = "$Threads"
$env:MKL_NUM_THREADS = "$Threads"
$env:OPENBLAS_NUM_THREADS = "$Threads"
$proc = Get-Process -Id $PID
$proc.ProcessorAffinity = [IntPtr]$Affinity
$proc.PriorityClass = 'BelowNormal'
$runtimeLog = Join-Path $logDir.FullName "$Tag.log"
"START $(Get-Date -Format s) PID=$PID commit=$(git rev-parse --short HEAD)" | Out-File $runtimeLog -Encoding utf8

function Invoke-Stage([string]$Name, [string[]]$Arguments) {
    "START $Name $(Get-Date -Format s)" | Out-File $runtimeLog -Append -Encoding utf8
    $stageLog = Join-Path $logDir.FullName "${Tag}_${Name}.log"
    # Python and pytest can write progress to stderr while returning success.
    $ErrorActionPreference = 'Continue'
    & $python @Arguments *> $stageLog
    $code = $LASTEXITCODE
    "EXIT $Name $code $(Get-Date -Format s)" | Out-File $runtimeLog -Append -Encoding utf8
    if ($code -ne 0) { throw "$Name failed with exit code $code. See $stageLog" }
}

$root = "results_$Tag"
$holdout = '510000'
$train = @(
    '-u', 'code/Rl_code/train.py', '--config', 'code/Rl_code/configs/qppo_amplitude_learned_aod.yaml',
    '--device', 'cuda:0', '--seed', '0',
    '--set', "ppo.warm_start_aod_checkpoint=$checkpoint",
    '--set', "runtime.cuda_reserve_mib=$GpuReserveMiB",
    '--set', "eval.eval_seed_base=$holdout"
)
Invoke-Stage 'tests' @(
    '-m', 'pytest', '-q', 'code/Rl_code/tests/test_monet.py', '-k', 'learned_aod'
)
Invoke-Stage 'smoke' ($train + @('--smoke_test', '--set', "runtime.results_root=${root}_smoke"))
Invoke-Stage 'reference' @(
    '-u', 'code/Rl_code/evaluate.py', '--run', $SourceRun, '--out', "$root/hybrid_reference",
    '--model', 'best_model.pt', '--device', 'cuda:0', '--sweeps', 'p_max', '--n_ep', '200',
    '--set', "eval.eval_seed_base=$holdout",
    '--set', "runtime.results_root=$root",
    '--set', 'monet.P_J_dBm=20', '--set', 'power.p_max_eval_dBm=[30]', '--set', 'power.summary_p_max_dBm=30'
)
Invoke-Stage 'train' ($train + @('--set', "runtime.results_root=$root"))
"ALL_DONE $(Get-Date -Format s)" | Out-File $runtimeLog -Append -Encoding utf8
