param(
    [Parameter(Mandatory=$true)][string]$Commit,
    [string]$Config = 'code/Rl_code/configs/monet_beamforming_pilot.yaml',
    [string]$Checkpoint = ''
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$Repo = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $Repo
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
    $stageLog = Join-Path $logs "$Name.log"
    $ErrorActionPreference = 'Continue'
    & $Python @Arguments *> $stageLog
    $code = $LASTEXITCODE
    Write-Status "EXIT $Name $code"
    if ($code -ne 0) { throw "$Name failed with exit code $code. See $stageLog" }
}

try {
    $head = git rev-parse HEAD
    if ($LASTEXITCODE -ne 0 -or $head -ne $Commit) { throw 'Unexpected checkout' }
    $Python = 'D:\workspaceq\venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) { throw 'Missing project venv' }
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
    $entry = 'code/Rl_code/beamforming_pilot.py'
    $extra = @()
    if ($Checkpoint) {
        if (-not (Test-Path -LiteralPath $Checkpoint -PathType Leaf)) { throw 'Checkpoint is missing' }
        $entry = 'code/Rl_code/evaluate_beamforming_trajectory.py'
        $extra = @('--checkpoint',$Checkpoint)
    }
    $common = @('-u',$entry,'--config',$Config,'--experiment','monet_fd','--seed','0','--device','cuda:0') + $extra
    Invoke-Stage 'smoke' ($common + @('--smoke_test','--set','runtime.results_root=results_smoke'))
    Invoke-Stage 'full' $common
    Write-Status 'ALL_DONE'
    exit 0
} catch {
    Write-Status "ABORT $($_.Exception.Message)"
    exit 1
}
