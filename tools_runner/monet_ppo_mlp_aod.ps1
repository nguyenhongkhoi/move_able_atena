param(
    [Parameter(Mandatory=$true)][string]$Python,
    [Parameter(Mandatory=$true)][string]$Assets,
    [Parameter(Mandatory=$true)][string]$Rankers,
    [Parameter(Mandatory=$true)][string]$PpoRun,
    [Parameter(Mandatory=$true)][string]$Reference,
    [Parameter(Mandatory=$true)][string]$Ablation,
    [Parameter(Mandatory=$true)][string]$RunId
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $repo
New-Item -ItemType Directory -Path 'logs','run_tmp' -Force | Out-Null
$env:TEMP = Join-Path $repo 'run_tmp'
$env:TMP = $env:TEMP
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$cores = [Math]::Min(16,[Math]::Max(1,[Math]::Floor([Environment]::ProcessorCount / 2)))
[Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity = [IntPtr]([int]([Math]::Pow(2,$cores) - 1))
[Diagnostics.Process]::GetCurrentProcess().PriorityClass = 'BelowNormal'

function Write-Status([string]$Message) {
    Add-Content -LiteralPath 'logs/status.log' -Value ('{0} {1}' -f (Get-Date -Format 'o'), $Message) -Encoding ASCII
}

function Invoke-Study([string]$Label, [string]$Script, [string[]]$CommandArgs) {
    Write-Status "START $Label PID=$PID"
    $ErrorActionPreference = 'Continue'
    & $Python -B $Script @CommandArgs *> "logs/$Label.log"
    $code = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    Write-Status "DONE $Label EXIT=$code"
    if ($code -ne 0) { throw "$Label failed; see logs/$Label.log" }
}

try {
    $gpu = & nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.free --format=csv,noheader,nounits
    if ($LASTEXITCODE -ne 0) { throw 'nvidia-smi failed' }
    $source = 'code/Rl_code/evaluate_virtual_aod.py'
    $checkpoint = 'best_model.pt'
    $base = @('evaluate','--checkpoint-dir',$Assets,'--rankers',$Rankers,'--ppo-run',$PpoRun,
        '--ppo-checkpoint',$checkpoint,'--seed-base','200000','--methods','ppo_mlp')
    Write-Status "LAUNCH_PID=$PID CPU_AFFINITY=$cores GPU $gpu"
    Write-Status "CHECKPOINT $(Split-Path $PpoRun -Leaf)/$checkpoint"
    Invoke-Study 'smoke_eval' $source ($base + @('--device','cuda:0','--out','smoke/eval','--batch','2',
        '--episodes','2','--slots','4','--check-pairing','--mu','0','0.2'))
    Invoke-Study 'smoke_timing' $source ($base + @('--out','smoke/timing','--nominal','--timing','--batch','1',
        '--episodes','1','--slots','4'))
    Invoke-Study 'full_eval' $source ($base + @('--device','cuda:0','--out','full/eval','--batch','20',
        '--episodes','100','--mu','0','0.05','0.10','0.15','0.20'))
    Invoke-Study 'full_timing' $source ($base + @('--out','full/timing','--nominal','--timing','--batch','1',
        '--episodes','10'))
    $ablationRun = (Get-Item -LiteralPath $Ablation).Parent.Parent.Name
    Invoke-Study 'report' 'code/Rl_code/report_mlp_physics.py' @('--reference',$Reference,'--run-id',$ablationRun,
        '--mlp',(Join-Path $Ablation 'eval'),'--timing',(Join-Path $Ablation 'timing'),'--out','full/report',
        '--ppo','full/eval','--ppo-timing','full/timing',
        '--ppo-source',"$RunId ($(Split-Path $PpoRun -Leaf)/$checkpoint)")
    Write-Status 'ALL_DONE EXIT=0'
} catch {
    Write-Status "ALL_DONE EXIT=1 $($_.Exception.Message)"
    throw
}
