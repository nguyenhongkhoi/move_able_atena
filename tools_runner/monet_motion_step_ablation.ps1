param(
    [Parameter(Mandatory=$true)][string]$Commit,
    [Parameter(Mandatory=$true)][string]$Checkpoint,
    [ValidateSet('relative_gradient', 'two_virtual_steps')][string]$Worker
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$logs = (New-Item -ItemType Directory -Path 'logs' -Force).FullName
$statusName = if ($Worker) { "$Worker.status.log" } else { 'status.log' }
$status = Join-Path $logs $statusName
$resultRoot = 'results_monet_motion_step_ablation'
$variants = @('relative_gradient', 'two_virtual_steps')
$Python = 'D:\workspaceq\venv\Scripts\python.exe'
$entry = 'code/Rl_code/evaluate_motion_step_ablation.py'

function Write-Status([string]$Message) {
    "$(Get-Date -Format s) $Message" | Out-File -LiteralPath $status -Append -Encoding utf8
}

function Set-ThreadBudget([int]$ThreadCount, [long]$Mask) {
    (Get-Process -Id $PID).ProcessorAffinity = [IntPtr]$Mask
    $env:OMP_NUM_THREADS = "$ThreadCount"
    $env:MKL_NUM_THREADS = "$ThreadCount"
    $env:OPENBLAS_NUM_THREADS = "$ThreadCount"
}

function Invoke-Stage([string]$Name, [string[]]$Arguments, [switch]$UseGpu) {
    if ($UseGpu) {
        $gpu = nvidia-smi --query-gpu=utilization.gpu,memory.free --format=csv,noheader,nounits
        if ($LASTEXITCODE -ne 0 -or [int]($gpu.Split(',')[1]) -lt 4096) { throw 'Insufficient free GPU memory' }
        Write-Status "GPU $Name util,free=$gpu"
    }
    Write-Status "START $Name"
    $ErrorActionPreference = 'Continue'
    & $Python -u $entry @Arguments *> (Join-Path $logs "$Name.log")
    $code = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    Write-Status "EXIT $Name $code"
    if ($code -ne 0) { throw "$Name failed with exit code $code" }
}

function Read-Run([string]$Root, [string]$Variant) {
    $files = @(Get-ChildItem -LiteralPath (Join-Path $Root "fresh_motion_${Variant}_ma") `
                           -Recurse -File -Filter 'rate.csv')
    if ($files.Count -ne 1) { throw "Expected one completed $Variant run in $Root" }
    return $files[0].DirectoryName
}

try {
    $head = git rev-parse HEAD
    if ($LASTEXITCODE -ne 0 -or $head -ne $Commit) { throw 'Unexpected checkout' }
    if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) { throw 'Missing project venv' }
    $Checkpoint = (Resolve-Path -LiteralPath $Checkpoint).Path
    if (-not (Test-Path -LiteralPath $Checkpoint -PathType Leaf)) { throw 'Missing frozen beamformer' }
    (Get-Process -Id $PID).PriorityClass = 'BelowNormal'
    $env:PYTHONUTF8 = '1'
    $env:PYTHONIOENCODING = 'utf-8'
    $tempName = if ($Worker) { ".tmp_$Worker" } else { '.tmp_timing' }
    $env:TEMP = (New-Item -ItemType Directory -Path $tempName -Force).FullName
    $env:TMP = $env:TEMP

    if ($Worker) {
        $mask = if ($Worker -eq 'relative_gradient') { 65535L } else { 4294901760L }
        Set-ThreadBudget 16 $mask
        Write-Status "LAUNCH $Worker PID=$PID COMMIT=$head AFFINITY=$mask THREADS=16"
        $common = @('--variant',$Worker,'--experiment','monet_fd','--device','cuda:0','--seed','0',
                    '--set',"env.frozen_beamformer_checkpoint=$Checkpoint")
        Invoke-Stage "smoke_$Worker" ($common + @('--smoke_test','--set','runtime.results_root=results_smoke')) -UseGpu
        $smokeRun = Read-Run 'results_smoke' $Worker
        Write-Status "SMOKE_PASS RUN=$smokeRun"
        Invoke-Stage "rate_$Worker" $common -UseGpu
        $rateRun = Read-Run $resultRoot $Worker
        Write-Status "RATE_DONE RUN=$rateRun"
        exit 0
    }

    Write-Status "LAUNCH PID=$PID COMMIT=$head"
    $workers = foreach ($variant in $variants) {
        $argsText = '-NoProfile -NonInteractive -ExecutionPolicy Bypass -File "{0}" -Commit {1} -Checkpoint "{2}" -Worker {3}' -f `
                    $PSCommandPath, $Commit, $Checkpoint, $variant
        $process = Start-Process -FilePath (Join-Path $PSHOME 'powershell.exe') -ArgumentList $argsText `
                                 -WindowStyle Hidden -PassThru
        Write-Status "WORKER $variant PID=$($process.Id)"
        $process
    }
    foreach ($process in $workers) { $process.WaitForExit() }
    if (@($workers | Where-Object { $_.ExitCode -ne 0 }).Count -gt 0) { throw 'At least one rate worker failed' }

    Set-ThreadBudget 1 1
    $rows = foreach ($variant in $variants) {
        $run = Read-Run $resultRoot $variant
        Invoke-Stage "timing_$variant" @('--timing-run',$run)
        Import-Csv -LiteralPath (Join-Path $run 'comparison.csv')
    }
    $output = Join-Path $resultRoot 'motion_step_comparison.csv'
    $rows | Export-Csv -LiteralPath $output -NoTypeInformation -Encoding UTF8
    Write-Status "ALL_DONE CSV=$output"
    exit 0
} catch {
    Write-Status "ABORT $($_.Exception.Message)"
    exit 1
}
