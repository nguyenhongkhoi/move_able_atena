param(
    [Parameter(Mandatory=$true)][string]$Commit,
    [Parameter(Mandatory=$true)][string]$Checkpoint,
    [Parameter(Mandatory=$true)][string]$DriverCheckpoint,
    [ValidateSet('mean_raw','pairwise_raw','mean_feasible','mean_rate','pairwise_rate')][string]$Worker,
    [switch]$Smoke
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$logs = (New-Item -ItemType Directory -Path 'logs' -Force).FullName
$variants = @('mean_raw','pairwise_raw','mean_feasible','mean_rate','pairwise_rate')
$prefix = if ($Smoke) { 'smoke_' } else { '' }
$statusName = if ($Worker) { "${prefix}${Worker}.status.log" } else { 'status.log' }
$status = Join-Path $logs $statusName
$resultRoot = 'results_monet_motion_imitation_diagnostics'
$python = 'D:\workspaceq\venv\Scripts\python.exe'
$entry = 'code/Rl_code/study_motion_imitation.py'

function Write-Status([string]$Message) {
    "$(Get-Date -Format s) $Message" | Out-File -LiteralPath $status -Append -Encoding utf8
}

function Set-Threads([int]$Count, [long]$Mask) {
    (Get-Process -Id $PID).ProcessorAffinity = [IntPtr]$Mask
    $env:OMP_NUM_THREADS = "$Count"
    $env:MKL_NUM_THREADS = "$Count"
    $env:OPENBLAS_NUM_THREADS = "$Count"
}

function Invoke-Stage([string]$Name, [string[]]$Arguments, [switch]$UseGpu) {
    if ($UseGpu) {
        $gpu = nvidia-smi --query-gpu=utilization.gpu,memory.free --format=csv,noheader,nounits
        if ($LASTEXITCODE -ne 0 -or [int]($gpu.Split(',')[1]) -lt 4096) { throw 'Insufficient free GPU memory' }
        Write-Status "GPU $Name util,free=$gpu"
    }
    Write-Status "START $Name"
    $ErrorActionPreference = 'Continue'
    & $python -u $entry @Arguments *> (Join-Path $logs "$Name.log")
    $code = $LASTEXITCODE
    Write-Status "EXIT $Name $code"
    if ($code -ne 0) { throw "$Name failed with exit code $code" }
}

function Start-Workers([switch]$ForSmoke) {
    foreach ($variant in $variants) {
        $argsText = '-NoProfile -NonInteractive -ExecutionPolicy Bypass -File "{0}" -Commit {1} -Checkpoint "{2}" -DriverCheckpoint "{3}" -Worker {4}' -f `
                    $PSCommandPath, $Commit, $Checkpoint, $DriverCheckpoint, $variant
        if ($ForSmoke) { $argsText += ' -Smoke' }
        $proc = Start-Process -FilePath (Join-Path $PSHOME 'powershell.exe') -ArgumentList $argsText `
                             -WindowStyle Hidden -PassThru
        Write-Status "WORKER $variant smoke=$ForSmoke PID=$($proc.Id)"
        $proc
    }
}

function Confirm-Workers($Processes) {
    foreach ($proc in $Processes) { $proc.WaitForExit() }
    if (@($Processes | Where-Object { $_.ExitCode -ne 0 }).Count -gt 0) { throw 'At least one worker failed' }
}

try {
    $head = git rev-parse HEAD
    if ($LASTEXITCODE -ne 0 -or $head -ne $Commit) { throw 'Unexpected checkout' }
    foreach ($path in $python, $Checkpoint, $DriverCheckpoint) {
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing required file $path" }
    }
    (Get-Process -Id $PID).PriorityClass = 'BelowNormal'
    $tempName = if ($Worker) { ".tmp_${prefix}$Worker" } else { '.tmp_coordinator' }
    $env:TEMP = (New-Item -ItemType Directory -Path $tempName -Force).FullName
    $env:TMP = $env:TEMP
    $env:PYTHONUTF8 = '1'
    $env:PYTHONIOENCODING = 'utf-8'
    $common = @('--experiment','monet_fd','--device','cuda:0','--seed','0',
                '--set',"env.frozen_beamformer_checkpoint=$Checkpoint",'--set','power.p_max_train_dBm=[30,30]',
                '--set','power.p_max_eval_dBm=[30]','--set','monet.P_J_dBm=20','--set','monet.P_J_train_dBm=null')
    if ($Worker) {
        $index = [Array]::IndexOf($variants, $Worker)
        $mask = 7L -shl (3 * $index)
        Set-Threads 3 $mask
        Write-Status "LAUNCH $Worker PID=$PID THREADS=3 AFFINITY=$mask"
        $argsWorker = $common + @('--variant',$Worker,'--corpus',"${prefix}corpus.pt")
        if ($Smoke) { $argsWorker += @('--smoke_test','--set','runtime.results_root=results_smoke') }
        else { $argsWorker += @('--set',"runtime.results_root=$resultRoot") }
        Invoke-Stage "${prefix}$Worker" $argsWorker -UseGpu
        exit 0
    }

    Write-Status "LAUNCH PID=$PID COMMIT=$head"
    Set-Threads 16 65535
    $build = $common + @('--build-corpus','--driver-checkpoint',$DriverCheckpoint)
    Invoke-Stage 'smoke_corpus' ($build + @('--corpus','smoke_corpus.pt','--smoke_test')) -UseGpu
    $smokeWorkers = @(Start-Workers -ForSmoke)
    Confirm-Workers $smokeWorkers
    Write-Status 'SMOKE_ALL_PASS'
    Invoke-Stage 'corpus' ($build + @('--corpus','corpus.pt')) -UseGpu
    $workers = @(Start-Workers)
    Confirm-Workers $workers

    Set-Threads 1 1
    $rows = foreach ($variant in $variants) {
        $files = @(Get-ChildItem -LiteralPath (Join-Path $resultRoot "motion_imitation_${variant}_ma") `
                                 -Recurse -File -Filter 'summary.csv')
        if ($files.Count -ne 1) { throw "Expected one completed run for $variant" }
        $run = $files[0].DirectoryName
        Invoke-Stage "timing_$variant" @('--timing-run',$run)
        $row = Import-Csv -LiteralPath $files[0].FullName
        $timing = Import-Csv -LiteralPath (Join-Path $run 'timing.csv')
        if ($row.run_id -ne $timing.run_id) { throw "Mismatched timing for $variant" }
        $row | Add-Member -NotePropertyName ap_total_ms_slot_batch1 -NotePropertyValue $timing.ap_total_ms -PassThru
    }
    $output = Join-Path $resultRoot 'comparison.csv'
    $rows | Export-Csv -LiteralPath $output -NoTypeInformation -Encoding UTF8
    Write-Status "ALL_DONE CSV=$output"
    exit 0
} catch {
    Write-Status "ABORT $($_.Exception.Message)"
    exit 1
}
