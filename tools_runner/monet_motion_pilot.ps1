param(
    [Parameter(Mandatory=$true)][string]$Commit,
    [Parameter(Mandatory=$true)][string]$Checkpoint
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$logs = (New-Item -ItemType Directory -Path 'logs' -Force).FullName
$status = Join-Path $logs 'status.log'

function Write-Status([string]$Message) {
    "$(Get-Date -Format s) $Message" | Out-File -LiteralPath $status -Append -Encoding utf8
}

function Invoke-Stage([string]$Name, [string[]]$Arguments) {
    $gpu = nvidia-smi --query-gpu=utilization.gpu,memory.free --format=csv,noheader,nounits
    if ($LASTEXITCODE -ne 0 -or [int]($gpu.Split(',')[1]) -lt 4096) { throw 'Insufficient free GPU memory' }
    Write-Status "GPU $Name util,free=$gpu"
    Write-Status "START $Name"
    $ErrorActionPreference = 'Continue'
    & $Python @Arguments *> (Join-Path $logs "$Name.log")
    $code = $LASTEXITCODE
    Write-Status "EXIT $Name $code"
    if ($code -ne 0) { throw "$Name failed with exit code $code" }
}

function Read-Run([string]$ResultRoot) {
    $files = @(Get-ChildItem -LiteralPath (Join-Path $ResultRoot 'ppo_antenna_motion_pilot_ma') `
              -Recurse -File -Filter 'summary.csv')
    if ($files.Count -ne 1) { throw "Expected one completed run in $ResultRoot" }
    return $files[0].DirectoryName
}

try {
    $head = git rev-parse HEAD
    if ($LASTEXITCODE -ne 0 -or $head -ne $Commit) { throw 'Unexpected checkout' }
    $Python = 'D:\workspaceq\venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) { throw 'Missing project venv' }
    $Checkpoint = (Resolve-Path -LiteralPath $Checkpoint).Path
    if (-not (Test-Path -LiteralPath $Checkpoint -PathType Leaf)) { throw 'Missing frozen beamformer' }
    $process = Get-Process -Id $PID
    $process.ProcessorAffinity = [IntPtr]65535
    $process.PriorityClass = 'BelowNormal'
    $env:OMP_NUM_THREADS = '16'
    $env:MKL_NUM_THREADS = '16'
    $env:OPENBLAS_NUM_THREADS = '16'
    $env:PYTHONUTF8 = '1'
    $env:PYTHONIOENCODING = 'utf-8'
    $env:TEMP = (New-Item -ItemType Directory -Path '.tmp' -Force).FullName
    $env:TMP = $env:TEMP
    Write-Status "LAUNCH PID=$PID COMMIT=$head AFFINITY=65535 THREADS=16"
    $common = @('-u','code/Rl_code/train.py','--config','code/Rl_code/configs/monet_ppo_motion_pilot.yaml',
                '--experiment','monet_fd','--seed','0','--device','cuda:0',
                '--set',"env.frozen_beamformer_checkpoint=$Checkpoint",'--set','eval.final_sweeps=[p_max]',
                '--set','eval.eval_p_max_during_train_dBm=[30]','--set','power.p_max_eval_dBm=[30]')
    Invoke-Stage 'smoke_train' ($common + @('--smoke_test','--set','runtime.results_root=results_smoke'))
    $smokeRun = Read-Run 'results_smoke'
    Invoke-Stage 'smoke_compare' @('-u','code/Rl_code/evaluate_motion_pilot.py','--run',$smokeRun,'--device','cuda:0')
    Invoke-Stage 'train' ($common + @('--set','runtime.results_root=results_monet_motion_pilot'))
    $fullRun = Read-Run 'results_monet_motion_pilot'
    Write-Status "RUN $fullRun"
    Invoke-Stage 'compare' @('-u','code/Rl_code/evaluate_motion_pilot.py','--run',$fullRun,'--device','cuda:0')
    Write-Status 'ALL_DONE'
    exit 0
} catch {
    Write-Status "ABORT $($_.Exception.Message)"
    exit 1
}
