param(
    [Parameter(Mandatory=$true)][string]$Python,
    [Parameter(Mandatory=$true)][string]$Assets,
    [Parameter(Mandatory=$true)][string]$Rankers,
    [Parameter(Mandatory=$true)][string]$Out,
    [ValidateSet('all','residual20','residual10')][string]$Lane='all'
)

$ErrorActionPreference = 'Continue'
$repo = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $repo
$logs = Join-Path $Out 'logs'
New-Item -Path $logs -ItemType Directory -Force | Out-Null
$status = Join-Path $logs "$Lane.status.log"
$core = 'code/Rl_code/study_fourier_phase3.py'
$common = @('--checkpoint-dir',$Assets,'--seed','0','--mu','0')

function Set-Cpu([int]$Mask, [int]$Threads) {
    (Get-Process -Id $PID -ErrorAction Stop).ProcessorAffinity = [IntPtr]$Mask
    $env:OMP_NUM_THREADS = "$Threads"
    $env:MKL_NUM_THREADS = "$Threads"
}

function StatusLine([string]$Message) {
    Add-Content -LiteralPath $status -Value "$(Get-Date -Format o) $Message"
}

function Run-Stage([string]$Stage, [string[]]$Arguments) {
    StatusLine "START $Stage"
    & $Python -u $core @Arguments 1> "$logs\$Stage.log" 2> "$logs\$Stage.err"
    $result = $LASTEXITCODE
    if ($result -ne 0) { throw "$Stage EXIT=$result" }
    StatusLine "PASS $Stage"
}

function Quote-Literal([string]$Value) {
    return "'" + $Value.Replace("'", "''") + "'"
}

function Start-Lane([string]$Name) {
    $command = '& ' + (Quote-Literal $PSCommandPath)
    $command += ' -Python ' + (Quote-Literal $Python)
    $command += ' -Assets ' + (Quote-Literal $Assets)
    $command += ' -Rankers ' + (Quote-Literal $Rankers)
    $command += ' -Out ' + (Quote-Literal $Out) + ' -Lane ' + (Quote-Literal $Name)
    $encoded = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($command))
    $created = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
        CommandLine = "powershell.exe -NoProfile -NonInteractive -EncodedCommand $encoded"
        CurrentDirectory = $repo
    }
    if ($created.ReturnValue -ne 0) { throw "Cannot launch $Name code=$($created.ReturnValue)" }
    Set-Content -LiteralPath "$logs\$Name.pid" -Value $created.ProcessId -Encoding ascii
    StatusLine "LAUNCH $Name PID=$($created.ProcessId)"
    return $created.ProcessId
}

$code = 1
try {
    if ($Lane -ne 'all') {
        if ($Lane -eq 'residual20') { Set-Cpu 255 8 } else { Set-Cpu 65280 8 }
        Run-Stage $Lane (@('train-motion') + $common + @('--states',"$Out\data\states.pt",
                   '--beam',"$Out\beam\best.pt",'--variant',$Lane,'--epochs','8','--batch','20',
                   '--lr','0.0003','--device','cuda:0','--out',"$Out\$Lane"))
    } else {
        Set-Cpu 255 8
        $smoke = Join-Path $Out 'smoke'
        Run-Stage 'smoke_collect' (@('collect') + $common + @('--rankers',$Rankers,'--episodes','2',
                   '--holdout-episodes','2','--batch','2','--slots','3','--stride','1','--out',"$smoke\data"))
        Run-Stage 'smoke_beam' (@('train-beam') + $common + @('--states',"$smoke\data\states.pt",
                   '--batch','2','--epochs','1','--out',"$smoke\beam"))
        foreach ($name in @('residual20','residual10')) {
            Run-Stage "smoke_$name" (@('train-motion') + $common + @('--states',"$smoke\data\states.pt",
                       '--beam',"$smoke\beam\best.pt",'--variant',$name,'--batch','2','--epochs','1',
                       '--out',"$smoke\$name"))
        }
        Run-Stage 'smoke_evaluate' (@('evaluate') + $common + @('--rankers',$Rankers,'--beam',"$smoke\beam\best.pt",
                   '--residual20',"$smoke\residual20\best.pt",'--residual10',"$smoke\residual10\best.pt",
                   '--episodes','2','--batch','2','--slots','3','--out',"$smoke\eval"))
        Run-Stage 'collect' (@('collect') + $common + @('--rankers',$Rankers,'--episodes','80',
                   '--holdout-episodes','40','--batch','20','--stride','6','--out',"$Out\data"))
        Run-Stage 'beam' (@('train-beam') + $common + @('--states',"$Out\data\states.pt",
                   '--batch','20','--epochs','6','--lr','0.0001','--out',"$Out\beam"))
        $workers = @{residual20=(Start-Lane 'residual20');residual10=(Start-Lane 'residual10')}
        $finished = @{}
        while ($finished.Count -lt $workers.Count) {
            foreach ($name in $workers.Keys) {
                if ($finished.ContainsKey($name)) { continue }
                $exitFile = "$logs\$name.exit"
                if (!(Test-Path -LiteralPath $exitFile)) {
                    if (!(Get-Process -Id $workers[$name] -ErrorAction SilentlyContinue)) {
                        throw "$name launcher disappeared"
                    }
                    continue
                }
                $result = (Get-Content -LiteralPath $exitFile -Raw).Trim()
                if ($result -match '^\d+$') {
                    $finished[$name] = [int]$result
                    StatusLine "LANE_EXIT $name $result"
                }
            }
            if ($finished.Count -lt $workers.Count) { Start-Sleep -Seconds 5 }
        }
        if ($finished.residual20 -ne 0 -or $finished.residual10 -ne 0) { throw 'Motion training failed' }
        $compare = @('evaluate') + $common + @('--rankers',$Rankers,'--beam',"$Out\beam\best.pt",
                   '--residual20',"$Out\residual20\best.pt",'--residual10',"$Out\residual10\best.pt",
                   '--seed-base','200000')
        Run-Stage 'validation' ($compare + @('--device','cuda:0','--batch','20','--episodes','200',
                   '--out',"$Out\validation"))
        Set-Cpu 1 1
        Run-Stage 'timing' ($compare + @('--device','cpu','--timing','--batch','1','--episodes','10',
                   '--out',"$Out\timing"))
    }
    $code = 0
} catch {
    StatusLine "ERROR $($_.Exception.Message)"
} finally {
    StatusLine "EXIT=$code"
    Set-Content -LiteralPath "$logs\$Lane.exit" -Value $code -Encoding ascii
}
exit $code
