param(
    [Parameter(Mandatory=$true)][string]$Root,
    [Parameter(Mandatory=$true)][string]$ModelRoot,
    [string]$Mu = '0.1',
    [string]$Seed = '4',
    [string]$Antennas = '7 8',
    [string]$MinKeep = '3',
    [string]$Commit = '',
    [string]$Affinity = ''
)
# Chan doan tat bot anten (diag_antenna_off.py): smoke roi full, QiRL + PGA cho moi N, chay song song.
# Model QiRL: <ModelRoot>\arrays_N<n>_mu<mu> va <ModelRoot>\fit\fit_N<n>_mu<mu>_s<seed>. Repo o <Root>\repo.
$ErrorActionPreference = 'Stop'
$Status = Join-Path $Root 'launcher.log'
function Write-Status([string]$Message) {
    Add-Content -LiteralPath $Status -Encoding ASCII -Value ((Get-Date).ToString('o') + ' ' + $Message)
}
function Get-JobArgs([string]$N, [string]$Method, [string]$Out, [bool]$Smoke) {
    $a = @('-B', 'code/Rl_code/run_with_overrides.py', '--chi-mode', 'aod_grid', '--',
           'code/Rl_code/diag_antenna_off.py', '--min-keep', $MinKeep, 'evaluate', '--methods', $Method,
           '--antennas', $N, '--train-seed', $Seed, '--seed-base', [string](200000 + 1000 * [int]$Seed),
           '--mu', $Mu, '--power-dBm', '30', '--jam-dBm', '20', '--device', 'cuda:0', '--out', $Out)
    if ($Smoke) { $a += @('--episodes', '2', '--batch', '2', '--slots', '4') } else { $a += @('--episodes', '100', '--batch', '20') }
    if ($Method -eq 'mps_own_wmmse') {
        $arrays = Join-Path $ModelRoot ('arrays_N' + $N + '_mu' + $Mu)
        $fit = Join-Path $ModelRoot ('fit\fit_N' + $N + '_mu' + $Mu + '_s' + $Seed)
        $a += @('--checkpoint-dir', $arrays, '--mps-proposer', (Join-Path $fit 'mps.pt'), '--mps-rankers', (Join-Path $fit 'rankers.pt'))
    }
    return ,$a
}
try {
    $process = Get-Process -Id $PID
    if ($Affinity -ne '') { $process.ProcessorAffinity = [IntPtr][Convert]::ToInt64($Affinity, 16) }
    $process.PriorityClass = 'BelowNormal'
    Write-Status "PID $PID MU=$Mu SEED=$Seed N=$Antennas MINKEEP=$MinKeep"
    $env:PYTHONUTF8 = '1'
    $env:PYTHONUNBUFFERED = '1'
    $env:OMP_NUM_THREADS = '2'
    $python = 'D:\workspaceq\venv\Scripts\python.exe'
    $repo = Join-Path $Root 'repo'
    Set-Location -LiteralPath $repo
    $head = git -C $repo rev-parse --short HEAD
    Write-Status "HEAD $head"
    if ($Commit -ne '' -and $head -ne $Commit) { throw "Unexpected commit $head" }
    $logs = Join-Path $Root 'logs'
    New-Item -ItemType Directory -Force -Path $logs | Out-Null
    $jobs = @()
    foreach ($n in $Antennas.Split(' ')) { foreach ($m in @('mps_own_wmmse', 'pga_wmmse')) { $jobs += ,@($n, $m) } }
    # Smoke: job dau, rat ngan
    $first = $jobs[0]
    $sargs = Get-JobArgs $first[0] $first[1] (Join-Path $Root 'smoke') $true
    Write-Status 'START smoke'
    $ErrorActionPreference = 'Continue'
    & $python @sargs 2>&1 | Out-File -LiteralPath (Join-Path $logs 'smoke.log') -Encoding UTF8
    $code = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    Write-Status "DONE smoke EXIT=$code"
    if ($code -ne 0) { throw "smoke failed with exit $code" }
    # Full: moi job mot tien trinh, chay song song
    $procs = @()
    foreach ($j in $jobs) {
        $name = $j[1] + '_N' + $j[0]
        $jargs = Get-JobArgs $j[0] $j[1] (Join-Path $Root ('full\' + $name)) $false
        $quoted = ($jargs | ForEach-Object { '"' + $_ + '"' }) -join ' '
        $p = Start-Process -FilePath $python -ArgumentList $quoted -WorkingDirectory $repo -NoNewWindow -PassThru `
             -RedirectStandardOutput (Join-Path $logs ($name + '.log')) -RedirectStandardError (Join-Path $logs ($name + '.err'))
        $null = $p.Handle   # PS 5.1: giu handle de doc duoc ExitCode sau WaitForExit
        Write-Status ('START ' + $name + ' PID ' + $p.Id)
        $procs += ,@($name, $p)
    }
    $bad = 0
    foreach ($pp in $procs) {
        $pp[1].WaitForExit()
        $c = $pp[1].ExitCode
        Write-Status ('DONE ' + $pp[0] + ' EXIT=' + $c)
        if ($c -ne 0) { $bad += 1 }
    }
    if ($bad -gt 0) { throw "$bad jobs failed" }
    Write-Status 'EXIT=0'
    exit 0
} catch {
    Write-Status ('ERROR ' + $_.Exception.Message)
    Write-Status 'EXIT=1'
    exit 1
}
