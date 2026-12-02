param([string]$Repo, [string]$Jobs, [string]$Stream, [string]$Tag, [switch]$Setup, [switch]$Pip, [long]$Affinity = 0, [int]$Threads = 0, [string]$Branch = 'quantum-ppo', [switch]$CpuOnly, [switch]$SmokePerJob)
# Jobs file: one job per line "stream|name|script|arg1 arg2 ..." ; lines starting with # ignored
$ErrorActionPreference = 'Continue'
$ProgressPreference = 'SilentlyContinue'
$W = 'D:\workspaceq'
$PY = "$W\venv\Scripts\python.exe"
$env:TEMP = "$W\.tmp"; $env:TMP = "$W\.tmp"; $env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'
$env:PIP_CACHE_DIR = "$W\.cache\pip"
if ($CpuOnly) { $env:CUDA_VISIBLE_DEVICES = '-1' }
# Threads > 0: gioi han so luong torch/OpenMP moi tien trinh (chay nhieu job CPU song song khong tranh nhau)
if ($Threads -gt 0) { $env:OMP_NUM_THREADS = "$Threads"; $env:MKL_NUM_THREADS = "$Threads"; $env:OPENBLAS_NUM_THREADS = "$Threads" }
New-Item -ItemType Directory -Force "$W\logs", "$W\.tmp" | Out-Null
$L = "$W\logs\$($Tag)_$Stream.log"
$flag = "$W\logs\$($Tag).ready"
$bad = "$W\logs\$($Tag).fail"
try { (Get-Process -Id $PID).PriorityClass = 'BelowNormal' } catch {}
# Affinity (vd 0xFFFF = 16 luong dau): tien trinh con (python) ke thua tu launcher
if ($Affinity -ne 0) { try { (Get-Process -Id $PID).ProcessorAffinity = [IntPtr]$Affinity } catch {} }
"START $(Get-Date -Format s) PID=$PID" | Out-File $L -Encoding utf8
if ($Setup) {
  Remove-Item $flag, $bad -ErrorAction SilentlyContinue
  if (-not (Test-Path "$Repo\.git")) {
    git clone -q -b $Branch https://github.com/nguyenhongkhoi/move_able_atena.git $Repo *>> $L
    $gitExit = $LASTEXITCODE
  } else {
    git -C $Repo fetch -q origin *>> $L
    if ($LASTEXITCODE -eq 0) { git -C $Repo checkout -q $Branch *>> $L }
    if ($LASTEXITCODE -eq 0) { git -C $Repo merge -q --ff-only "origin/$Branch" *>> $L }
    $gitExit = $LASTEXITCODE
  }
  if ($gitExit -ne 0) {
    "ABORT git setup for branch $Branch EXIT $gitExit" | Out-File $L -Append -Encoding utf8
    New-Item -ItemType File $bad -Force | Out-Null
    "ALL_DONE" | Out-File $L -Append -Encoding utf8
    exit 1
  }
  if ($Pip) { & $PY -m pip install -q pyyaml pytest tqdm cvxpy *>> $L; "PIP EXIT $LASTEXITCODE" | Out-File $L -Append -Encoding utf8 }
  Set-Location $Repo
  New-Item -ItemType Directory -Force "$Repo\logs" | Out-Null
  & $PY -m pytest -q code/Rl_code/tests/test_monet.py *> "$Repo\logs\pytest_$Tag.log"
  "PYTEST EXIT $LASTEXITCODE" | Out-File $L -Append -Encoding utf8
  if ($LASTEXITCODE -ne 0) { New-Item -ItemType File $bad -Force | Out-Null }
  else { New-Item -ItemType File $flag -Force | Out-Null }
} else {
  for ($i = 0; ($i -lt 240) -and -not (Test-Path $flag) -and -not (Test-Path $bad); $i++) { Start-Sleep 5 }
}
if (-not (Test-Path $flag)) { "ABORT setup" | Out-File $L -Append -Encoding utf8; "ALL_DONE" | Out-File $L -Append -Encoding utf8; exit 1 }
Set-Location $Repo
"COMMIT $(git -C $Repo rev-parse --short HEAD)" | Out-File $L -Append -Encoding utf8
$list = @()
foreach ($ln in Get-Content $Jobs) {
  if ($ln.Trim() -eq '' -or $ln.StartsWith('#')) { continue }
  $p = $ln.Split('|')
  if ($p[0] -ne $Stream) { continue }
  $list += ,@($p[1], $p[2], @($p[3].Split(' ', [System.StringSplitOptions]::RemoveEmptyEntries)))
}
function Invoke-MonetSmoke($Job) {
  $a = @($Job[1]) + $Job[2] + @('--smoke_test', '--set', 'runtime.results_root=results_smoke', '--set', 'eval.final_sweeps=[p_max]', '--set', 'power.p_max_eval_dBm=[30]', '--set', 'power.summary_p_max_dBm=30', '--set', 'bsum.slot_pda_iters=5')
  "SMOKE $($Job[0]) START" | Out-File $L -Append -Encoding utf8
  & $PY @a *> "$Repo\logs\smoke_$($Job[0]).log"
  $code = $LASTEXITCODE
  "SMOKE $($Job[0]) EXIT $code" | Out-File $L -Append -Encoding utf8
  return ($code -eq 0)
}
if (-not $SmokePerJob) {
foreach ($j in $list) {
  if (-not (Invoke-MonetSmoke $j)) { "ABORT smoke" | Out-File $L -Append -Encoding utf8; "ALL_DONE" | Out-File $L -Append -Encoding utf8; exit 1 }
}
}
$failed = 0
foreach ($j in $list) {
  if ($SmokePerJob -and -not (Invoke-MonetSmoke $j)) { $failed++; continue }
  $t0 = Get-Date
  $a = @($j[1]) + $j[2]
  "FULL $($j[0]) START" | Out-File $L -Append -Encoding utf8
  & $PY @a *> "$Repo\logs\full_$($j[0]).log"
  $code = $LASTEXITCODE
  if ($code -ne 0) { $failed++ }
  "FULL $($j[0]) EXIT $code min=$([int]((Get-Date)-$t0).TotalMinutes)" | Out-File $L -Append -Encoding utf8
}
"ALL_DONE $(Get-Date -Format s) FAILED=$failed" | Out-File $L -Append -Encoding utf8
exit [int]($failed -gt 0)
