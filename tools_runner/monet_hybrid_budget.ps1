param(
    [Parameter(Mandatory=$true)][string]$Commit,
    [string]$ResumeRun = '',
    [long]$TrainAffinity = 16711680,
    [int]$TrainThreads = 8,
    [int]$BenchmarkCore = 24
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$Repo = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $Repo
$head = git rev-parse HEAD
if ($LASTEXITCODE -ne 0 -or $head -ne $Commit) { throw "Unexpected checkout $head" }

$phaseDir = (New-Item -ItemType Directory -Path 'logs' -Force).FullName
$status = Join-Path $phaseDir 'status.log'
$proc = Get-Process -Id $PID
$proc.PriorityClass = 'BelowNormal'
$proc.ProcessorAffinity = [IntPtr]$TrainAffinity
$env:OMP_NUM_THREADS = "$TrainThreads"
$env:MKL_NUM_THREADS = "$TrainThreads"
$env:OPENBLAS_NUM_THREADS = "$TrainThreads"
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:TEMP = (New-Item -ItemType Directory -Path '.tmp' -Force).FullName
$env:TMP = $env:TEMP
$Python = 'D:\workspaceq\venv\Scripts\python.exe'
$plan = 'code/Rl_code/plans/monet_qimarl_hybrid_budget.json'
$rateRoot = 'results_monet_hybrid_budget_validation'
$referenceRoot = 'results_monet_hybrid_budget_gs_validation'
$timingRoot = 'results_monet_hybrid_budget_timing'

function Write-Status([string]$Message) {
    "$(Get-Date -Format s) $Message" | Out-File -LiteralPath $status -Append -Encoding utf8
}

function Wait-FreeGpu([string]$Name) {
    while ($true) {
        $gpu = nvidia-smi --query-gpu=utilization.gpu,memory.free --format=csv,noheader,nounits
        if ($LASTEXITCODE -ne 0) { throw 'nvidia-smi failed' }
        $sample = $gpu.Split(',')
        $ids = @(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)
        if ($LASTEXITCODE -ne 0) { throw 'GPU process query failed' }
        $pythonGpu = @(Get-Process -Name python,pythonw -ErrorAction SilentlyContinue |
                       Where-Object { [string]$_.Id -in $ids })
        if ($pythonGpu.Count -eq 0 -and [int]$sample[0] -lt 15 -and [int]$sample[1] -ge 8192) {
            Write-Status "GPU $Name util,free=$gpu"
            return
        }
        Write-Status "WAIT_GPU $Name util,free=$gpu python=$($pythonGpu.Count)"
        Start-Sleep -Seconds 60
    }
}

function Invoke-BudgetStage([string]$Name, [string[]]$Arguments) {
    Write-Status "START $Name"
    $stageLog = Join-Path $phaseDir "$Name.log"
    $ErrorActionPreference = 'Continue'
    & $Python @Arguments *> $stageLog
    $code = $LASTEXITCODE
    Write-Status "EXIT $Name $code"
    if ($code -ne 0) { throw "$Name failed with exit code $code. See $stageLog" }
}

function Read-Validation([string]$Root, [string]$Algo) {
    $path = Join-Path $Root "$($Algo)_ma"
    $files = @(Get-ChildItem -LiteralPath $path -Recurse -Filter 'summary.csv' -File)
    if ($files.Count -ne 1) { throw "Expected one summary in $path" }
    $row = Import-Csv -LiteralPath $files[0].FullName
    if ($row.experiment -ne 'monet_fd' -or $row.qimarl_split -ne 'validation' -or
        $row.channel_sampling -ne 'cpu' -or $row.eval_seed_base -ne '200000' -or
        $row.n_episodes -ne '200' -or $row.eval_batch -ne '50' -or
        $row.N -ne '6' -or $row.K -ne '3' -or [double]$row.p_max_dBm -ne 30) {
        throw "Unexpected validation setup for $Algo"
    }
    return @{ Directory=$files[0].DirectoryName; Row=$row }
}

function Read-Timing([string]$Directory, [bool]$RequireInnerStages = $true) {
    $row = Import-Csv -LiteralPath (Join-Path $Directory 'summary.csv')
    if ($row.eval_batch -ne '1' -or $row.n_episodes -ne '10' -or
        ($RequireInnerStages -and ([double]$row.pga_target_time_ms -le 0 -or [double]$row.wmmse_time_ms -le 0)) -or
        [double]$row.chi_time_ms -le 0 -or [double]$row.inference_time_ms -le 0) {
        throw "Invalid batch-one timing in $Directory"
    }
    return $row
}

try {
    Write-Status "LAUNCH PID=$PID COMMIT=$head AFFINITY=$TrainAffinity THREADS=$TrainThreads"
    if ($ResumeRun) {
        $ResumeRun = (Resolve-Path -LiteralPath $ResumeRun).Path
        $source = Get-Item -LiteralPath $ResumeRun
        if ($source.Name -notmatch '^\d{8}_\d{6}_qppo_amplitude_pga3_w8_ma_monet_fd_N6_seed0$' -or
            -not $ResumeRun.StartsWith('D:\workspaceq\', [StringComparison]::OrdinalIgnoreCase) -or
            -not (Test-Path -LiteralPath (Join-Path $ResumeRun 'last.pt'))) {
            throw 'Resume requires the existing (3,8) seed-0 run'
        }
        $rateRoot = $source.Parent.Parent.FullName
        Write-Status "RESUME $ResumeRun"
    }
    $jobsDir = (New-Item -ItemType Directory -Path 'dispatch' -Force).FullName
    & $Python 'code/Rl_code/monet_plan.py' $plan --out_dir $jobsDir
    if ($LASTEXITCODE -ne 0) { throw 'Plan generation failed' }
    $jobs = @(Get-Content -LiteralPath (Join-Path $jobsDir 'monet_qimarl_hybrid_budget_s5060.txt') |
              Where-Object { $_ -match '^A\|' })
    if ($jobs.Count -ne 1) { throw 'Expected exactly one approved budget job' }
    $budgets = @{
        qppo_amplitude_pga3_w8 = @(3, 8)
    }
    $prepared = @()
    foreach ($line in $jobs) {
        $items = $line.Split('|')
        $name = $items[1]
        $algo = $name -replace '_N6_s0$', ''
        if (-not $budgets.ContainsKey($algo)) { throw "Unexpected job: $name" }
        $pga, $wmmse = $budgets[$algo]
        $argsFull = @('-u', $items[2]) + @($items[3].Split(' ')) +
            @('--device','cuda:0','--set','runtime.cuda_reserve_mib=1024')
        if ($ResumeRun) {
            $argsFull = @('-u', $items[2], '--resume', $ResumeRun, '--device', 'cuda:0',
                          '--set', 'runtime.cuda_reserve_mib=1024', '--set', "runtime.results_root=$rateRoot")
            $prepared += [pscustomobject]@{ Algo=$algo; Name=$name; Args=$argsFull; Pga=$pga; Wmmse=$wmmse }
            continue
        }
        Wait-FreeGpu "smoke_$name"
        Invoke-BudgetStage "smoke_$name" ($argsFull + @('--smoke_test','--set','runtime.results_root=results_smoke'))
        $metaFiles = @(Get-ChildItem -LiteralPath "results_smoke/$($algo)_ma" -Recurse -Filter 'meta.json' -File)
        if ($metaFiles.Count -ne 1) { throw "Expected one smoke metadata for $algo" }
        $meta = Get-Content -LiteralPath $metaFiles[0].FullName -Raw | ConvertFrom-Json
        $cfgFile = Join-Path $metaFiles[0].DirectoryName 'config.yaml'
        $cfgText = Get-Content -LiteralPath $cfgFile -Raw
        if ($meta.act_dim -ne 19 -or $meta.obs_dim -ne 172 -or $meta.actor_params -ne 2921 -or
            $meta.critic_params -ne 11251 -or $meta.n_critics -ne 2 -or $meta.margin_head -ne $false -or
            $cfgText -notmatch '(?m)^\s+obs_grad: true\s*$' -or $cfgText -notmatch '(?m)^\s+obs_target: true\s*$' -or
            $cfgText -notmatch "(?m)^\s+pga_target_iters: $pga\s*$" -or $cfgText -notmatch "(?m)^\s+wmmse_iters: $wmmse\s*$") {
            throw "Unexpected smoke config or metadata for $algo"
        }
        Write-Status "SMOKE_META $algo run=$($metaFiles[0].Directory.Name) obs=$($meta.obs_dim) act=$($meta.act_dim) actor=$($meta.actor_params) critic=$($meta.critic_params) PGA=$pga WMMSE=$wmmse"
        $prepared += [pscustomobject]@{ Algo=$algo; Name=$name; Args=$argsFull; Pga=$pga; Wmmse=$wmmse }
    }
    foreach ($job in $prepared) {
        if (-not $ResumeRun -or -not (Test-Path -LiteralPath (Join-Path $ResumeRun 'summary.csv'))) {
            Wait-FreeGpu "train_$($job.Name)"
            Invoke-BudgetStage "train_$($job.Name)" $job.Args
        }
        $trained = Read-Validation $rateRoot $job.Algo
        $budget = "$($job.Pga)_$($job.Wmmse)"
        $reference = "gs_full_budget_$budget"
        $gsArguments = @('-u','code/base_line_code/gs_full/run.py','--experiment','monet_fd','--seed','0',
                         '--set', "algo=$reference", '--set', "env.pga_target_iters=$($job.Pga)",
                         '--set', "beamforming.wmmse_iters=$($job.Wmmse)", '--set','system.N=6',
                         '--set','monet.P_J_dBm=20','--set','power.p_max_eval_dBm=[30]',
                         '--set','power.summary_p_max_dBm=30','--set','eval.final_sweeps=[p_max]',
                         '--set','eval.qimarl_split=validation','--set','eval.channel_sampling=cpu',
                         '--set','eval.eval_seed_base=200000')
        Wait-FreeGpu "gs_rate_$budget"
        Invoke-BudgetStage "gs_rate_$budget" ($gsArguments + @('--device','cuda:0','--set','runtime.cuda_reserve_mib=1024',
                                                          '--set', "runtime.results_root=$referenceRoot"))
        $gs = Read-Validation $referenceRoot $reference
        $pgaHoldArguments = @('-u','code/base_line_code/pga/run.py','--config','code/base_line_code/configs/pga_hold.yaml',
                              '--experiment','monet_fd','--seed','0','--set','system.N=6',
                              '--set','monet.P_J_dBm=20','--set','power.p_max_eval_dBm=[30]',
                              '--set','power.summary_p_max_dBm=30','--set','eval.final_sweeps=[p_max]',
                              '--set','eval.qimarl_split=validation','--set','eval.channel_sampling=cpu',
                              '--set','eval.eval_seed_base=200000','--set','eval.eval_batch=50',
                              '--set','eval.n_eval_ep_final=200')
        Wait-FreeGpu 'pga_hold_rate'
        Invoke-BudgetStage 'pga_hold_rate' ($pgaHoldArguments + @('--device','cuda:0',
            '--set','runtime.cuda_reserve_mib=1024','--set',"runtime.results_root=$referenceRoot"))
        $hold = Read-Validation $referenceRoot 'pga_hold'
        $diff = [double]$trained.Row.R_bar - [double]$gs.Row.R_bar
        Write-Status "RATE budget=$budget hybrid_run=$($trained.Row.run_id) hybrid=$($trained.Row.R_bar) gs_run=$($gs.Row.run_id) gs=$($gs.Row.R_bar) delta=$diff pga_hold_run=$($hold.Row.run_id) pga_hold=$($hold.Row.R_bar)"
        $job | Add-Member -NotePropertyName Trained -NotePropertyValue $trained
        $job | Add-Member -NotePropertyName Gs -NotePropertyValue $gs
        $job | Add-Member -NotePropertyName Reference -NotePropertyValue $reference
        $job | Add-Member -NotePropertyName GsArgs -NotePropertyValue $gsArguments
        $job | Add-Member -NotePropertyName PgaHold -NotePropertyValue $hold
        $job | Add-Member -NotePropertyName PgaHoldArgs -NotePropertyValue $pgaHoldArguments
    }
    $proc.ProcessorAffinity = [IntPtr]([long]1 -shl $BenchmarkCore)
    $env:CUDA_VISIBLE_DEVICES = '-1'
    $env:OMP_NUM_THREADS = '1'
    $env:MKL_NUM_THREADS = '1'
    $env:OPENBLAS_NUM_THREADS = '1'
    $cpu = Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name
    Write-Status "TIMING_CPU $($cpu.Trim()) CORE=$BenchmarkCore"
    $entry = "import runpy, sys, torch; torch.set_num_threads(1); torch.set_num_interop_threads(1); runpy.run_path(sys.argv.pop(1),run_name='__main__')"
    $commonTiming = @('--device','cpu','--set','eval.eval_batch=1','--set','eval.timing_warmup_ep=1',
                      '--set','eval.profile_stages=true','--set','eval.channel_sampling=cpu',
                      '--set','eval.eval_seed_base=200000','--set',"runtime.results_root=$timingRoot")
    foreach ($job in $prepared) {
        $budget = "$($job.Pga)_$($job.Wmmse)"
        $model = $job.Trained.Row.model_used
        if ($model -eq 'last') { $model = 'last.pt' }
        $hybridTimingOut = Join-Path $timingRoot "hybrid_$budget"
        Invoke-BudgetStage "hybrid_timing_$budget" (@('-c',$entry,'code/Rl_code/evaluate.py','--run',$job.Trained.Directory,
            '--model',$model,'--sweeps','p_max','--n_ep','10','--out',$hybridTimingOut) + $commonTiming)
        Invoke-BudgetStage "gs_timing_$budget" (@('-c',$entry) + $job.GsArgs[1..($job.GsArgs.Count-1)] +
            $commonTiming + @('--set','eval.n_eval_ep_final=10'))
        $ht = Read-Timing $hybridTimingOut
        $gsFiles = @(Get-ChildItem -LiteralPath (Join-Path $timingRoot "$($job.Reference)_ma") -Recurse -Filter 'summary.csv' -File)
        if ($gsFiles.Count -ne 1) { throw "Expected one GS timing for $budget" }
        $gt = Read-Timing $gsFiles[0].DirectoryName
        Invoke-BudgetStage 'pga_hold_timing' (@('-c',$entry) + $job.PgaHoldArgs[1..($job.PgaHoldArgs.Count-1)] +
            $commonTiming + @('--set','eval.n_eval_ep_final=10'))
        $holdFiles = @(Get-ChildItem -LiteralPath (Join-Path $timingRoot 'pga_hold_ma') -Recurse -Filter 'summary.csv' -File)
        if ($holdFiles.Count -ne 1) { throw 'Expected one PGA-Hold timing' }
        $pt = Read-Timing $holdFiles[0].DirectoryName $false
        [pscustomobject][ordered]@{
            Pga=$job.Pga; Wmmse=$job.Wmmse; Seed=0; ValidationSeed=200000; RateEpisodes=200; TimingBatch=1; TimingEpisodes=10
            HybridRun=$job.Trained.Row.run_id; GsRun=$job.Gs.Row.run_id; PgaHoldRun=$job.PgaHold.Row.run_id
            HybridRate=$job.Trained.Row.R_bar; GsRate=$job.Gs.Row.R_bar; PgaHoldRate=$job.PgaHold.Row.R_bar
            HybridViol=$job.Trained.Row.viol_rate; GsViol=$job.Gs.Row.viol_rate; PgaHoldViol=$job.PgaHold.Row.viol_rate
            HybridEtaMovMean=$job.Trained.Row.eta_mov_mean; GsEtaMovMean=$job.Gs.Row.eta_mov_mean
            HybridMs=$ht.inference_time_ms; GsMs=$gt.inference_time_ms; PgaHoldMs=$pt.inference_time_ms
            HybridPgaMs=$ht.pga_target_time_ms; GsPgaMs=$gt.pga_target_time_ms
            HybridWmmseMs=$ht.wmmse_time_ms; GsWmmseMs=$gt.wmmse_time_ms
            HybridChiMs=$ht.chi_time_ms; GsChiMs=$gt.chi_time_ms
            TimingCpu=$cpu.Trim(); TimingCore=$BenchmarkCore
        } | Export-Csv -LiteralPath 'budget_comparison.csv' -NoTypeInformation -Encoding utf8 -Append
        Write-Status "TIMING budget=$budget hybrid_ms=$($ht.inference_time_ms) gs_ms=$($gt.inference_time_ms) pga_hold_ms=$($pt.inference_time_ms)"
    }
    Write-Status 'ALL_DONE'
    exit 0
} catch {
    Write-Status "ABORT $_"
    exit 1
}
