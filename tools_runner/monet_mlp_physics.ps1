param(
    [Parameter(Mandatory=$true)][string]$Python,
    [Parameter(Mandatory=$true)][string]$Assets,
    [Parameter(Mandatory=$true)][string]$Rankers,
    [Parameter(Mandatory=$true)][string]$MaskRepo,
    [Parameter(Mandatory=$true)][string]$MaskSource,
    [Parameter(Mandatory=$true)][string]$Reference,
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
$trainer = 'code/Rl_code/train_mlp_physics.py'
$evaluator = 'code/Rl_code/evaluate_virtual_aod.py'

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
    Write-Status "LAUNCH_PID=$PID CPU_AFFINITY=$cores GPU $gpu"
    $mask = @('mask','--mask-repo',$MaskRepo,'--source',$MaskSource,'--ranker',(Join-Path $Assets 'w256.pt'))
    $selector = @('selector','--checkpoint-dir',$Assets,'--device','cuda:0','--stride','15','--train-seed-base','238000')
    $eval = @('evaluate','--checkpoint-dir',$Assets,'--rankers',$Rankers,'--seed-base','200000')
    foreach ($stage in 'smoke','full') {
        $paths = @('--mlp-proposer',"$stage/mask/mlp.pt",'--mlp-rankers',"$stage/selector/rankers.pt")
        $maskArgs = $mask + @('--out',"$stage/mask")
        $selectorArgs = $selector + @('--proposer',"$stage/mask/mlp.pt",'--out',"$stage/selector")
        $evalArgs = $eval + $paths + @('--methods','mlp_physics','--out',"$stage/eval")
        if ($stage -eq 'smoke') {
            $maskArgs += '--smoke'
            $selectorArgs += @('--batch','4','--train-episodes','4','--slots','6','--epochs','1')
            $evalArgs += @('--device','cuda:0','--batch','2','--episodes','2','--slots','4','--check-pairing','--mu','0.05')
        } else {
            $selectorArgs += @('--batch','20','--train-episodes','80','--slots','150','--epochs','15')
            $evalArgs += @('--device','cuda:0','--batch','20','--episodes','100','--mu','0','0.05','0.10','0.15','0.20')
        }
        Invoke-Study "$($stage)_mask" $trainer $maskArgs
        Invoke-Study "$($stage)_selector" $trainer $selectorArgs
        Invoke-Study "$($stage)_eval" $evaluator $evalArgs
        $timing = $eval + $paths + @('--out',"$stage/timing",'--nominal','--timing','--batch','1',
            '--methods','physics','mlp_physics','pga_wmmse')
        if ($stage -eq 'smoke') {
            $timing += @('--episodes','1','--slots','4')
        } else {
            $timing += @('--episodes','10')
        }
        Invoke-Study "$($stage)_timing" $evaluator $timing
    }
    Invoke-Study 'report' 'code/Rl_code/report_mlp_physics.py' @('--reference',$Reference,'--run-id',$RunId,
        '--mlp','full/eval','--timing','full/timing','--out','full/report')
    Write-Status 'ALL_DONE EXIT=0'
} catch {
    Write-Status "ALL_DONE EXIT=1 $($_.Exception.Message)"
    throw
}
