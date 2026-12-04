param(
    [Parameter(Mandatory=$true)][string]$Python,
    [Parameter(Mandatory=$true)][string]$Methods,
    [Parameter(Mandatory=$true)][ValidateSet('cpu','cuda:0')][string]$Device,
    [int]$TrainSeed = 0,
    [switch]$UseMostCpu
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $repo
New-Item -ItemType Directory -Path 'logs','run_tmp' -Force | Out-Null
$env:TEMP = Join-Path $repo 'run_tmp'
$env:TMP = $env:TEMP
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:PYTHONUNBUFFERED = '1'
$cores = if ($UseMostCpu) { [Math]::Max(1,[Environment]::ProcessorCount - 2) }
    else { [Math]::Min(16,[Math]::Max(1,[Math]::Floor([Environment]::ProcessorCount / 2))) }
[Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity = [IntPtr]([long]([Math]::Pow(2,$cores) - 1))
[Diagnostics.Process]::GetCurrentProcess().PriorityClass = 'BelowNormal'
$source = 'code/Rl_code/evaluate_virtual_aod.py'

function Write-Status([string]$Message) {
    Add-Content -LiteralPath 'logs/status.log' -Value ('{0} {1}' -f (Get-Date -Format 'o'), $Message) -Encoding ASCII
}

function Invoke-Study([string]$Label, [string[]]$CommandArgs) {
    Write-Status "START $Label PID=$PID"
    $ErrorActionPreference = 'Continue'
    & $Python -B $source @CommandArgs *> "logs/$Label.log"
    $code = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    Write-Status "DONE $Label EXIT=$code"
    if ($code -ne 0) { throw "$Label failed; see logs/$Label.log" }
}

$failures = 0
$checkpoints = @{
    hung_ppo = '20261203_181106_hung_ppo_orig_ma_monet_fd_N6_seed0'
    hung_td3 = '20261203_173813_hung_td3_orig_ma_monet_fd_N6_seed0'
}
Write-Status "LAUNCH_PID=$PID CPU_AFFINITY=$cores DEVICE=$Device TRAIN_SEED=$TrainSeed"
foreach ($method in $Methods.Split(',')) {
    try {
        $base = @('evaluate','--methods',$method,'--train-seed',"$TrainSeed",'--seed-base','200000')
        if ($checkpoints.ContainsKey($method)) {
            $id = $checkpoints[$method]
            $root = 'D:/workspaceq/monet_fd_20261202_182256/results_monet_fd'
            $run = Join-Path (Join-Path $root "$($method)_orig_ma") $id
            $checkpoint = 'best_model_unconstrained.pt'
            if ($TrainSeed -ne 0 -or !(Test-Path -LiteralPath (Join-Path $run $checkpoint))) {
                throw "Missing checkpoint for $method seed $TrainSeed"
            }
            Write-Status "CHECKPOINT $id/$checkpoint"
            $base += @('--ppo-run',$run,'--ppo-checkpoint',$checkpoint)
        }
        $runDir = "runs/seed_$TrainSeed/$method"
        Invoke-Study "$($method)_smoke" ($base + @('--device',$Device,'--out',"$runDir/smoke",'--batch','2',
            '--episodes','2','--slots','4','--tune-episodes','2','--mu','0.05'))
        Invoke-Study "$($method)_eval" ($base + @('--device',$Device,'--out',"$runDir/eval",'--batch','20',
            '--episodes','100','--mu','0','0.05','0.10','0.15','0.20'))
        $count = if ($method -eq 'mao_ma_pda') { '3' } else { '10' }
        Invoke-Study "$($method)_timing" ($base + @('--out',"$runDir/timing",'--nominal','--timing','--batch','1',
            '--episodes',$count))
    } catch {
        $failures++
        Write-Status "METHOD_FAILED $method $($_.Exception.Message)"
    }
}
Write-Status "ALL_DONE EXIT=$failures"
exit $failures
