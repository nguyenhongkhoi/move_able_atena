param(
    [Parameter(Mandatory=$true)][string]$Python,
    [Parameter(Mandatory=$true)][string]$Assets,
    [ValidateSet('all','audit','train')][string]$Worker = 'all'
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
$status = if ($Worker -eq 'all') { 'logs/status.log' } else { "logs/status_block_$Worker.log" }
$source = 'code/Rl_code/study_fourier_block_decisions.py'

function Write-Status {
    param([string]$Message)
    $entry = '{0} {1}' -f (Get-Date -Format 'o'), $Message
    Add-Content -LiteralPath (Join-Path $repo $status) -Value $entry -Encoding ASCII
}

function Invoke-Study {
    param([string]$Label, [string[]]$Arguments)
    Write-Status "START $Label PID=$PID"
    $log = Join-Path $repo "logs/$Label.log"
    $ErrorActionPreference = 'Continue'
    & $Python $source --checkpoint-dir $Assets @Arguments *> $log
    $code = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    Write-Status "DONE $Label EXIT=$code"
    if ($code -ne 0) { throw "$Label failed; see its log" }
}

try {
    $smoke = @('--device','cuda:0','--episodes','2','--batch','2','--max-blocks','1')
    if ($Worker -eq 'audit') {
        Invoke-Study 'smoke_block_audit' (@('--task','audit','--condition','nominal','--out','smoke/block_audit') + $smoke)
        Invoke-Study 'full_block_audit' @('--task','audit','--device','cuda:0','--episodes','200','--batch','50',
                                          '--seed-base','200000','--out','full/block_audit')
        exit 0
    }
    if ($Worker -eq 'train') {
        Invoke-Study 'smoke_block_train' (@('--task','train','--out','smoke/block_train') + $smoke)
        Invoke-Study 'smoke_block_validate' (@('--task','validate','--condition','nominal',
            '--model','smoke/block_train/block_round2.pt','--out','smoke/block_validate') + $smoke)
        Invoke-Study 'full_block_train' @('--task','train','--device','cuda:0','--episodes','96','--batch','24',
                                           '--seed-base','237000','--out','full/block_train')
        Invoke-Study 'full_block_validate' @('--task','validate','--device','cuda:0','--episodes','200','--batch','50',
            '--seed-base','200000','--model','full/block_train/block_round2.pt','--out','full/block_validate')
        exit 0
    }

    Write-Status "LAUNCH_PID=$PID CPU_AFFINITY=$cpuCount"
    $gpu = & nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.free --format=csv,noheader,nounits
    if ($LASTEXITCODE -ne 0) { throw 'nvidia-smi failed' }
    Write-Status "GPU $gpu"
    $jobs = foreach ($name in @('audit','train')) {
        $params = @('-NoProfile','-NonInteractive','-File',$PSCommandPath,'-Python',$Python,
                    '-Assets',$Assets,'-Worker',$name)
        $commandLine = ($params | ForEach-Object { '"' + $_ + '"' }) -join ' '
        $job = Start-Process -FilePath 'powershell.exe' -ArgumentList $commandLine -WorkingDirectory $repo -WindowStyle Hidden -PassThru
        Write-Status "WORKER block_$name PID=$($job.Id)"
        $job
    }
    $failed = $false
    foreach ($job in $jobs) {
        $job.WaitForExit()
        if ($job.ExitCode -ne 0) { $failed = $true }
    }
    if ($failed) { throw 'At least one worker failed; see its log' }
    Invoke-Study 'timing' @('--task','validate','--timing','--episodes','10','--batch','1',
                            '--seed-base','200000','--model','full/block_train/block_round2.pt','--out','timing')
    Write-Status 'ALL_DONE EXIT=0'
    exit 0
}
catch {
    Write-Status "ERROR $($_.Exception.Message)"
    Write-Status 'EXIT=1'
    exit 1
}
