param(
    [Parameter(Mandatory=$true)][string]$Root,
    [Parameter(Mandatory=$true)][string]$HostName,
    [Parameter(Mandatory=$true)][string]$Mu,
    [Parameter(Mandatory=$true)][string]$Lanes,
    [Parameter(Mandatory=$true)][string]$Units,
    [string]$Methods = 'qirl pga',
    [string]$Jams = '',
    [switch]$PerJam,
    [switch]$SkipSmoke,
    [string]$AntennaOff = '0',
    [string]$Commit = '',
    [string]$Affinity = ''
)
# Smoke roi full cho monet_mu_default_worker.py (can luoi). Repo da clone o <Root>\repo.
# Arrays / fit da co: dat o <Root> (arrays_N*_mu*) va <Root>\reuse (fit_N*_mu*_s*).
$ErrorActionPreference = 'Stop'
$Status = Join-Path $Root 'launcher.log'
function Write-Status([string]$Message) {
    Add-Content -LiteralPath $Status -Encoding ASCII -Value ((Get-Date).ToString('o') + ' ' + $Message)
}
try {
    $process = Get-Process -Id $PID
    if ($Affinity -ne '') { $process.ProcessorAffinity = [IntPtr][Convert]::ToInt64($Affinity, 16) }
    $process.PriorityClass = 'BelowNormal'
    Write-Status "PID $PID HOST=$HostName MU=$Mu UNITS=$Units METHODS=$Methods JAMS=$Jams PERJAM=$PerJam ANTENNAOFF=$AntennaOff"
    $env:PYTHONUTF8 = '1'
    $env:PYTHONUNBUFFERED = '1'
    $python = 'D:\workspaceq\venv\Scripts\python.exe'
    $repo = Join-Path $Root 'repo'
    Set-Location -LiteralPath $repo
    $head = git -C $repo rev-parse --short HEAD
    Write-Status "HEAD $head"
    if ($Commit -ne '' -and $head -ne $Commit) { throw "Unexpected commit $head" }
    $reuse = Join-Path $Root 'reuse'
    New-Item -ItemType Directory -Force -Path $reuse | Out-Null
    # SkipSmoke: chi dung khi cung commit da qua smoke o run khac (smoke ngan sach nho co the loi ngau nhien)
    $stages = @('smoke', 'full')
    if ($SkipSmoke) { $stages = @('full'); Write-Status 'SKIP smoke' }
    foreach ($stage in $stages) {
        $out = Join-Path $Root $stage
        $args2 = @('-B', 'tools_runner/monet_mu_default_worker.py', '--host', $HostName, '--mu', $Mu,
                   '--units', $Units, '--methods') + $Methods.Split(' ') + @('--arrays-dir', $Root,
                   '--reuse-dir', $reuse, '--out', $out, '--lanes', $Lanes)
        if ($Jams -ne '') { $args2 += @('--jams') + $Jams.Split(' ') }
        if ($PerJam) { $args2 += '--train-per-jam' }
        if ($AntennaOff -ne '0') { $args2 += @('--antenna-off', $AntennaOff) }
        if ($stage -eq 'smoke') { $args2 += '--smoke' }
        Write-Status "START $stage"
        $ErrorActionPreference = 'Continue'
        & $python @args2 2>&1 | Out-File -LiteralPath (Join-Path $Root "$stage.log") -Encoding UTF8
        $code = $LASTEXITCODE
        $ErrorActionPreference = 'Stop'
        Write-Status "DONE $stage EXIT=$code"
        if ($code -ne 0) { throw "$stage failed with exit $code" }
        if ($stage -eq 'smoke') {
            $cfgs = @(Get-ChildItem (Join-Path $out 'points') -Recurse -Filter '*.yaml' -ErrorAction SilentlyContinue)
            $bad = @($cfgs | Where-Object { -not (Select-String -LiteralPath $_.FullName -Pattern 'chi_mode: aod_grid' -Quiet) })
            Write-Status ('SMOKE_CONFIGS total=' + $cfgs.Count + ' without_grid=' + $bad.Count)
            if ($cfgs.Count -eq 0 -or $bad.Count -gt 0) { throw 'smoke configs do not show chi_mode aod_grid' }
        }
    }
    Write-Status 'EXIT=0'
    exit 0
} catch {
    Write-Status ('ERROR ' + $_.Exception.Message)
    Write-Status 'EXIT=1'
    exit 1
}
