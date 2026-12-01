param([string]$Batches, [string]$Tag, [string]$Py = 'D:\workspaceq\venv_cu128\Scripts\python.exe')
# Batches: "qppo:1,qppo_hybrid:1;qppo:2,qppo_hybrid:2"  (';' = chay lan luot, ',' = song song)
$ErrorActionPreference = 'Continue'
$ProgressPreference = 'SilentlyContinue'
$W = 'D:\workspaceq'
$R = "$W\move_able_atena"
$env:TEMP = "$W\.tmp"; $env:TMP = "$W\.tmp"; $env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'
$L = "$W\logs\agents_$Tag.log"
"START $(Get-Date -Format s) PID=$PID" | Out-File $L -Encoding utf8
git -C $R fetch -q origin 2>&1 | Out-File $L -Append -Encoding utf8
git -C $R checkout -q quantum-ppo 2>&1 | Out-File $L -Append -Encoding utf8
git -C $R pull -q 2>&1 | Out-File $L -Append -Encoding utf8
"COMMIT $(git -C $R rev-parse --short HEAD)" | Out-File $L -Append -Encoding utf8
Set-Location $R
New-Item -ItemType Directory -Force "$R\logs" | Out-Null
foreach ($batch in $Batches.Split(';')) {
  $procs = @()
  foreach ($j in $batch.Split(',')) {
    $c, $s = $j.Split(':')
    $p = Start-Process -FilePath $Py -ArgumentList 'code/Rl_code/train.py', '--config', "code/Rl_code/configs/$c.yaml", '--experiment', 'monet', '--seed', $s -NoNewWindow -PassThru -RedirectStandardOutput "$R\logs\monet_${c}_s$s.out" -RedirectStandardError "$R\logs\monet_${c}_s$s.err"
    "PYPID $c s$s $($p.Id)" | Out-File $L -Append -Encoding utf8
    $procs += $p
  }
  foreach ($p in $procs) { $p.WaitForExit() }
  foreach ($p in $procs) { "EXIT $($p.Id) $($p.ExitCode)" | Out-File $L -Append -Encoding utf8 }
  "BATCH_DONE $(Get-Date -Format s)" | Out-File $L -Append -Encoding utf8
}
"ALL_DONE $(Get-Date -Format s)" | Out-File $L -Append -Encoding utf8
