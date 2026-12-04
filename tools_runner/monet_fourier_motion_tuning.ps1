param(
    [Parameter(Mandatory=$true)][string]$Python,
    [Parameter(Mandatory=$true)][string]$Source,
    [Parameter(Mandatory=$true)][string]$Ranker,
    [Parameter(Mandatory=$true)][string]$Previous,
    [Parameter(Mandatory=$true)][string]$Baseline,
    [ValidateSet('all','fixed_candidates','learned_steps')][string]$Variant = 'all'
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
$cpuCount = [Math]::Min(16, [Math]::Max(1, [Math]::Floor([Environment]::ProcessorCount / 2)))
$affinity = [IntPtr]([int]([Math]::Pow(2, $cpuCount) - 1))
[Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity = $affinity
$common = @('--source',$Source,'--ranker',$Ranker,'--previous',$Previous,'--baseline',$Baseline)
$study = 'code/Rl_code/study_fourier_motion_tuning.py'
$statusFile = if ($Variant -eq 'all') { 'logs/status.log' } else { "logs/status_$Variant.log" }

function Write-Status {
    param([string]$Message)
    $line = '{0} {1}' -f (Get-Date -Format 'o'), $Message
    Add-Content -LiteralPath (Join-Path $repo $statusFile) -Value $line -Encoding ASCII
}

function Invoke-Study {
    param([string]$Label, [string[]]$Arguments)
    Write-Status "START $Label PID=$PID"
    $log = Join-Path $repo "logs/$Label.log"
    $ErrorActionPreference = 'Continue'
    & $Python $study @common @Arguments *> $log
    $code = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    Write-Status "DONE $Label EXIT=$code"
    return $code
}

if ($Variant -ne 'all') {
    $code = Invoke-Study "smoke_$Variant" @('--variant',$Variant,'--smoke','--out',"smoke/$Variant")
    if ($code -ne 0) { exit $code }
    exit (Invoke-Study "full_$Variant" @('--variant',$Variant,'--out',"full/$Variant"))
}

try {
    Write-Status "LAUNCH_PID=$PID CPU_AFFINITY=$cpuCount"
    $gpu = & nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.free --format=csv,noheader,nounits
    if ($LASTEXITCODE -ne 0) { throw 'nvidia-smi failed' }
    Write-Status "GPU $gpu"
    $jobs = foreach ($name in @('fixed_candidates','learned_steps')) {
        $params = @('-NoProfile','-NonInteractive','-File',$PSCommandPath,
                    '-Python',$Python,'-Source',$Source,'-Ranker',$Ranker,
                    '-Previous',$Previous,'-Baseline',$Baseline,'-Variant',$name)
        $commandLine = ($params | ForEach-Object { '"' + $_ + '"' }) -join ' '
        $job = Start-Process -FilePath 'powershell.exe' -ArgumentList $commandLine -WorkingDirectory $repo -WindowStyle Hidden -PassThru
        Write-Status "WORKER $name PID=$($job.Id)"
        $job
    }
    $failed = $false
    foreach ($job in $jobs) {
        $job.WaitForExit()
        if ($job.ExitCode -ne 0) { $failed = $true }
    }
    if ($failed) { throw 'At least one Fourier worker failed; see its log' }
    $checkpoint = Join-Path $repo 'full/learned_steps/learned_round2.pt'
    $code = Invoke-Study 'timing' @('--learned',$checkpoint,'--out','timing')
    if ($code -ne 0) { throw 'Timing failed; see logs/timing.log' }
    Write-Status 'ALL_DONE EXIT=0'
    exit 0
}
catch {
    Write-Status "ERROR $($_.Exception.Message)"
    Write-Status 'EXIT=1'
    exit 1
}
