param(
    [Parameter(Mandatory=$true)][string]$Python,
    [Parameter(Mandatory=$true)][string]$Assets,
    [Parameter(Mandatory=$true)][string]$Rankers,
    [string]$ReuseSweep,
    [string]$Grid,
    [string]$ReuseMu
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $repo
New-Item -ItemType Directory -Path 'logs','run_tmp','full' -Force | Out-Null
$env:TEMP = Join-Path $repo 'run_tmp'
$env:TMP = $env:TEMP
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:PYTHONUNBUFFERED = '1'
$cpuCount = [Math]::Min(16,[Math]::Max(1,[Math]::Floor([Environment]::ProcessorCount / 2)))
[Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity = [IntPtr]([int]([Math]::Pow(2,$cpuCount) - 1))
[Diagnostics.Process]::GetCurrentProcess().PriorityClass = 'BelowNormal'
$source = 'code/Rl_code/evaluate_virtual_aod.py'

function Write-Status([string]$Message) {
    Add-Content -LiteralPath 'logs/status.log' -Value ('{0} {1}' -f (Get-Date -Format 'o'), $Message) -Encoding ASCII
}

function Invoke-Study([string]$Label, [string[]]$CommandArgs) {
    Write-Status "START $Label PID=$PID"
    $ErrorActionPreference = 'Continue'
    & $Python $source @CommandArgs *> "logs/$Label.log"
    $code = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    Write-Status "DONE $Label EXIT=$code"
    if ($code -ne 0) { throw "$Label failed; see its log" }
}

try {
    $gpu = & nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.free --format=csv,noheader,nounits
    if ($LASTEXITCODE -ne 0) { throw 'nvidia-smi failed' }
    Write-Status "LAUNCH_PID=$PID CPU_AFFINITY=$cpuCount GPU $gpu"
    $base = @('evaluate','--checkpoint-dir',$Assets,'--rankers',$Rankers,'--device','cuda:0','--seed-base','200000')
    $inputs = @('full/fourier','full/pga')
    if ($ReuseSweep) {
        $previous = (Resolve-Path -LiteralPath $ReuseSweep).Path
        $inputs += @((Join-Path $previous 'fourier'),(Join-Path $previous 'pga'))
        $defaultGrid = '0,0.02,0.04,0.06,0.08,0.10'
        if (!$ReuseMu) { $ReuseMu = '0,0.10' }
    } else {
        if ($ReuseMu) { throw 'ReuseMu requires ReuseSweep' }
        $defaultGrid = '0,0.10,0.20,0.30,0.35'
    }
    $gridPoints = if ($Grid) { @($Grid.Split(',') | ForEach-Object { $_.Trim() }) } else { @($defaultGrid.Split(',')) }
    $reusedPoints = if ($ReuseMu) { @($ReuseMu.Split(',') | ForEach-Object { [double]$_.Trim() }) } else { @() }
    $newPoints = @($gridPoints | Where-Object { [double]$_ -notin $reusedPoints })
    if (!$newPoints.Count) { throw 'The grid has no new points to evaluate' }
    $smokePoints = @('0', $newPoints[-1])
    Invoke-Study 'smoke' ($base + @('--out','smoke','--batch','2','--episodes','2','--slots','4',
        '--check-pairing','--mu') + $smokePoints)
    $settings = $base + @('--batch','20','--episodes','100','--mu') + $newPoints
    $jobs = @{}
    foreach ($group in 'fourier','pga') {
        $methods = if ($group -eq 'fourier') { @('fourier','physics') } else { @('pga_wmmse') }
        $arguments = @('-B',$source) + $settings + @('--out',"full/$group",'--methods') + $methods
        $commandLine = ($arguments | ForEach-Object { '"' + $_ + '"' }) -join ' '
        $spawn = @{
            FilePath = $Python
            ArgumentList = $commandLine
            WorkingDirectory = $repo
            RedirectStandardOutput = "logs/full_$group.log"
            RedirectStandardError = "logs/full_$group.err"
            WindowStyle = 'Hidden'
            PassThru = $true
        }
        $job = Start-Process @spawn
        # Keep the Windows process handle open so ExitCode remains available after WaitForExit.
        $null = $job.Handle
        $job.ProcessorAffinity = [Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity
        $job.PriorityClass = 'BelowNormal'
        $jobs[$group] = $job
        Write-Status "WORKER $group PID=$($job.Id)"
    }
    $failed = $false
    foreach ($group in 'fourier','pga') {
        $job = $jobs[$group]
        $job.WaitForExit()
        $code = $job.ExitCode
        if ($null -eq $code) {
            $complete = (Get-Content -LiteralPath "logs/full_$group.log" -Tail 1) -eq 'GROUP_DONE'
            $code = if ($complete) { 0 } else { 1 }
            Write-Status "WORKER $group missing process exit code; checked GROUP_DONE"
        }
        Write-Status "DONE $group EXIT=$code"
        if ($code -ne 0) { $failed = $true }
    }
    if ($failed) { throw 'At least one worker failed; check its logs' }
    Invoke-Study 'merge' (@('merge','--out','full','--mu') + $gridPoints + @('--inputs') + $inputs)
    Write-Status 'ALL_DONE EXIT=0'
    exit 0
}
catch {
    Write-Status "ERROR $($_.Exception.Message)"
    Write-Status 'ALL_DONE EXIT=1'
    exit 1
}
