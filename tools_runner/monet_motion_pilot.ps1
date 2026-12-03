param(
    [Parameter(Mandatory=$true)][string]$Commit,
    [Parameter(Mandatory=$true)][string]$Checkpoint,
    [switch]$Guidance,
    [switch]$Probe,
    [switch]$Rollout,
    [switch]$Imitation,
    [ValidateSet('curriculum','counterfactual')][string]$MotionPpo,
    [ValidateSet('rank_frozen','rank_joint','hold_adapt','estimated_menu')][string]$MotionRank
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$logs = (New-Item -ItemType Directory -Path 'logs' -Force).FullName
$modeName = if ($MotionRank) { $MotionRank } else { $MotionPpo }
$statusName = if ($modeName) { "status_$modeName.log" } else { 'status.log' }
$status = Join-Path $logs $statusName

function Write-Status([string]$Message) {
    "$(Get-Date -Format s) $Message" | Out-File -LiteralPath $status -Append -Encoding utf8
}

function Invoke-Stage([string]$Name, [string[]]$Arguments) {
    $gpu = nvidia-smi --query-gpu=utilization.gpu,memory.free --format=csv,noheader,nounits
    if ($LASTEXITCODE -ne 0 -or [int]($gpu.Split(',')[1]) -lt 4096) { throw 'Insufficient free GPU memory' }
    Write-Status "GPU $Name util,free=$gpu"
    Write-Status "START $Name"
    $ErrorActionPreference = 'Continue'
    & $Python @Arguments *> (Join-Path $logs "$Name.log")
    $code = $LASTEXITCODE
    Write-Status "EXIT $Name $code"
    if ($code -ne 0) { throw "$Name failed with exit code $code" }
}

function Read-Run([string]$ResultRoot) {
    $files = @(Get-ChildItem -LiteralPath (Join-Path $ResultRoot $algoDir) `
              -Recurse -File -Filter 'summary.csv')
    if ($files.Count -ne 1) { throw "Expected one completed run in $ResultRoot" }
    return $files[0].DirectoryName
}

try {
    $head = git rev-parse HEAD
    if ($LASTEXITCODE -ne 0 -or $head -ne $Commit) { throw 'Unexpected checkout' }
    $Python = 'D:\workspaceq\venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) { throw 'Missing project venv' }
    $Checkpoint = (Resolve-Path -LiteralPath $Checkpoint).Path
    if (-not (Test-Path -LiteralPath $Checkpoint -PathType Leaf)) { throw 'Missing frozen beamformer' }
    $process = Get-Process -Id $PID
    $threads = if ($Rollout) { [Environment]::ProcessorCount } elseif ($Guidance -or $Probe) { 25 } else { 16 }
    $mask = (1L -shl $threads) - 1L
    if ($MotionPpo -eq 'counterfactual') { $mask = 4294901760L }
    if ($MotionRank) {
        $rankModes = @('rank_frozen','rank_joint','hold_adapt','estimated_menu')
        $index = [Array]::IndexOf($rankModes, $MotionRank)
        $threads = 8
        $mask = 255L -shl (8 * $index)
    }
    $process.ProcessorAffinity = [IntPtr]$mask
    $process.PriorityClass = 'BelowNormal'
    $env:OMP_NUM_THREADS = "$threads"
    $env:MKL_NUM_THREADS = "$threads"
    $env:OPENBLAS_NUM_THREADS = "$threads"
    $env:PYTHONUTF8 = '1'
    $env:PYTHONIOENCODING = 'utf-8'
    $tempName = if ($modeName) { ".tmp_$modeName" } else { '.tmp' }
    $env:TEMP = (New-Item -ItemType Directory -Path $tempName -Force).FullName
    $env:TMP = $env:TEMP
    Write-Status "LAUNCH PID=$PID COMMIT=$head AFFINITY=$mask THREADS=$threads"
    if ($MotionRank) {
        $rankArgs = @('-u','code/Rl_code/study_motion_ranked_joint.py','--variant',$MotionRank,
                      '--experiment','monet_fd','--device','cuda:0','--seed','0',
                      '--set',"env.frozen_beamformer_checkpoint=$Checkpoint",'--set','power.p_max_train_dBm=[30,30]',
                      '--set','power.p_max_eval_dBm=[30]','--set','monet.P_J_dBm=20','--set','monet.P_J_train_dBm=null')
        $fullRoot = "results_monet_motion_ranked_joint/$MotionRank"
        Invoke-Stage "smoke_$MotionRank" ($rankArgs + @('--smoke_test','--set',"runtime.results_root=results_smoke/$MotionRank"))
        Invoke-Stage "full_$MotionRank" ($rankArgs + @('--set',"runtime.results_root=$fullRoot"))
        Write-Status 'ALL_DONE'
        exit 0
    }
    if ($MotionPpo) {
        $ppoArgs = @('-u','code/Rl_code/train.py','--config','code/Rl_code/configs/monet_ppo_motion_credit.yaml',
                     '--experiment','monet_fd','--device','cuda:0','--seed','0',
                     '--set',"env.frozen_beamformer_checkpoint=$Checkpoint",'--set',"algo=ppo_motion_$MotionPpo",
                     '--set','eval.final_sweeps=[p_max]','--set','eval.eval_p_max_during_train_dBm=[30]',
                     '--set','power.p_max_eval_dBm=[30]','--set','power.p_max_train_dBm=[30,30]',
                     '--set','monet.P_J_dBm=20','--set','monet.P_J_train_dBm=null')
        if ($MotionPpo -eq 'curriculum') {
            $ppoArgs += @('--set','ppo.motion_step_scales=[0.15,0.30,0.60,1.0]','--set','ppo.motion_promotion_gain=0.02')
        } else {
            $ppoArgs += @('--set','ppo.motion_counterfactual_weight=0.25')
        }
        $fullRoot = "results_monet_ppo_motion_credit/$MotionPpo"
        Invoke-Stage "smoke_$MotionPpo" ($ppoArgs + @('--smoke_test','--set',"runtime.results_root=results_smoke/$MotionPpo"))
        Invoke-Stage "train_$MotionPpo" ($ppoArgs + @('--set',"runtime.results_root=$fullRoot"))
        Write-Status 'ALL_DONE'
        exit 0
    }
    if ($Imitation) {
        $imitationArgs = @('-u','code/Rl_code/bc_pretrain.py','--config','code/Rl_code/configs/monet_pga_motion_imitation.yaml',
                           '--experiment','monet_fd','--device','cuda:0','--seed','0',
                           '--set',"env.frozen_beamformer_checkpoint=$Checkpoint",'--set','eval.final_sweeps=[p_max]',
                           '--set','power.p_max_eval_dBm=[30]','--set','power.p_max_train_dBm=[30,30]',
                           '--set','monet.P_J_dBm=20','--set','monet.P_J_train_dBm=null')
        Invoke-Stage 'smoke_imitation' ($imitationArgs + @('--smoke_test','--set','runtime.results_root=results_smoke'))
        Invoke-Stage 'imitation' ($imitationArgs + @('--set','runtime.results_root=results_monet_pga_motion_imitation'))
        Write-Status 'ALL_DONE'
        exit 0
    }
    if ($Rollout) {
        $rolloutArgs = @('-u','code/Rl_code/evaluate_motion_rollout.py','--device','cuda:0','--seed','0',
                         '--set',"env.frozen_beamformer_checkpoint=$Checkpoint")
        Invoke-Stage 'smoke_rollout' ($rolloutArgs + @('--smoke_test','--set','runtime.results_root=results_smoke'))
        Invoke-Stage 'rollout' $rolloutArgs
        Write-Status 'ALL_DONE'
        exit 0
    }
    if ($Probe) {
        $probeArgs = @('-u','code/Rl_code/evaluate_motion_probe.py','--device','cuda:0','--seed','0',
                       '--set',"env.frozen_beamformer_checkpoint=$Checkpoint")
        Invoke-Stage 'smoke_probe' ($probeArgs + @('--smoke_test','--set','runtime.results_root=results_smoke'))
        Invoke-Stage 'probe' $probeArgs
        Write-Status 'ALL_DONE'
        exit 0
    }
    $config = 'code/Rl_code/configs/monet_ppo_motion_pilot.yaml'
    $algoDir = 'ppo_antenna_motion_pilot_ma'
    $resultRoot = 'results_monet_motion_pilot'
    if ($Guidance) {
        $config = 'code/Rl_code/configs/monet_motion_guidance.yaml'
        $algoDir = 'ppo_antenna_motion_warmstart_ma'
        $resultRoot = 'results_monet_motion_guidance'
    }
    $common = @('--config',$config,
                '--experiment','monet_fd','--seed','0','--device','cuda:0',
                '--set',"env.frozen_beamformer_checkpoint=$Checkpoint",'--set','eval.final_sweeps=[p_max]',
                '--set','eval.eval_p_max_during_train_dBm=[30]','--set','power.p_max_eval_dBm=[30]')
    foreach ($smoke in @($true, $false)) {
        $prefix = if ($smoke) { 'smoke_' } else { '' }
        $currentRoot = if ($smoke) { 'results_smoke' } else { $resultRoot }
        $smokeArgs = @()
        if ($smoke) { $smokeArgs = @('--smoke_test') }
        $trainArgs = @('-u','code/Rl_code/train.py') + $common + $smokeArgs + @('--set',"runtime.results_root=$currentRoot")
        $compareArgs = @()
        if ($Guidance) {
            $out = Join-Path (Get-Location).Path "${prefix}warmup"
            Invoke-Stage "${prefix}warmup" (@('-u','code/Rl_code/warmup_motion.py') + $common + $smokeArgs + @('--out',$out))
            $initial = Join-Path $out 'warmup.pt'
            $trainArgs += @('--set',"ppo.init_checkpoint=$initial")
            $compareArgs = @('--warmup-checkpoint',$initial)
        }
        Invoke-Stage "${prefix}train" $trainArgs
        $evaluated = Read-Run $currentRoot
        Write-Status "RUN $evaluated"
        Invoke-Stage "${prefix}compare" (@('-u','code/Rl_code/evaluate_motion_pilot.py','--run',$evaluated,'--device','cuda:0') + $compareArgs)
    }
    Write-Status 'ALL_DONE'
    exit 0
} catch {
    Write-Status "ABORT $($_.Exception.Message)"
    exit 1
}
