param(
    [Parameter(Mandatory=$true)][string]$Python,
    [Parameter(Mandatory=$true)][string]$Assets
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $repo
New-Item -ItemType Directory -Path 'logs','run_tmp' -Force | Out-Null
$env:TEMP = Join-Path $repo 'run_tmp'
$env:TMP = $env:TEMP
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
$env:PYTHONUNBUFFERED = '1'
$cpuCount = [Math]::Min(16,[Math]::Max(1,[Math]::Floor([Environment]::ProcessorCount / 2)))
[Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity = [IntPtr]([int]([Math]::Pow(2,$cpuCount) - 1))
[Diagnostics.Process]::GetCurrentProcess().PriorityClass = 'BelowNormal'
$source = 'code/Rl_code/study_fourier_physics_features.py'

function Write-Status {
    param([string]$Message)
    $entry = '{0} {1}' -f (Get-Date -Format 'o'), $Message
    Add-Content -LiteralPath 'logs/status.log' -Value $entry -Encoding ASCII
}

function Invoke-Study {
    param([string]$Label, [string[]]$Arguments)
    Write-Status "START $Label PID=$PID"
    $ErrorActionPreference = 'Continue'
    & $Python $source --checkpoint-dir $Assets @Arguments *> "logs/$Label.log"
    $code = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    Write-Status "DONE $Label EXIT=$code"
    if ($code -ne 0) { throw "$Label failed; see its log" }
}

try {
    $gpu = & nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.free --format=csv,noheader,nounits
    if ($LASTEXITCODE -ne 0) { throw 'nvidia-smi failed' }
    Write-Status "LAUNCH_PID=$PID CPU_AFFINITY=$cpuCount GPU $gpu"
    Invoke-Study 'smoke' @('--out','smoke','--device','cuda:0','--batch','2','--train-episodes','2',
        '--audit-episodes','2','--episodes','2','--slots','6','--stride','2','--epochs','1','--condition','nominal')
    Invoke-Study 'full' @('--out','full','--device','cuda:0','--batch','20','--train-episodes','80',
        '--audit-episodes','40','--episodes','200','--slots','150','--stride','15','--epochs','15',
        '--train-seed-base','238000','--validation-seed-base','200000','--condition','nominal','--condition','unseen_aod')
    Invoke-Study 'timing' @('--out','timing','--timing','--batch','1','--episodes','10','--slots','150',
        '--validation-seed-base','200000','--condition','nominal','--rankers','full/rankers.pt')
    Write-Status 'ALL_DONE EXIT=0'
    exit 0
}
catch {
    Write-Status "ERROR $($_.Exception.Message)"
    Write-Status 'EXIT=1'
    exit 1
}
