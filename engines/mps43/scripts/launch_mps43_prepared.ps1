param([int]$Iterations = 20, [int]$MaxFG = 200, [string]$ResumeFrom = '')
$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$dataRoot = 'D:\Desktop\DATA\GRAPE\43atoms'
$activeRecord = Join-Path $dataRoot 'ACTIVE-RUN.json'
if (Test-Path -LiteralPath $activeRecord) {
    $active = Get-Content -LiteralPath $activeRecord -Raw | ConvertFrom-Json
    $existing = Get-Process -Id $active.supervisor_pid -ErrorAction SilentlyContinue
    if ($existing -and [Math]::Abs(($existing.StartTime.ToUniversalTime()-[datetime]$active.started_utc).TotalSeconds) -lt 5) {
        throw "Prepared43 supervisor is already active. Output: $($active.output)"
    }
}
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$runOutput = Join-Path $dataRoot ('run-' + $stamp)
$logRoot = Join-Path $dataRoot 'launch_logs'
New-Item -ItemType Directory -Path $logRoot -Force | Out-Null
$pythonExe = (Get-Command python -CommandType Application | Select-Object -First 1).Source
$entry = Join-Path $projectRoot 'exp\mps43_speed_20261116\run_prepared.py'
$launchArgs = @('-B', $entry, '--iterations', [string]$Iterations, '--maxfg', [string]$MaxFG, '--out', $runOutput)
if ($ResumeFrom) {
    $resumePath = (Resolve-Path -LiteralPath $ResumeFrom).Path
    $launchArgs += @('--resume', ('"' + $resumePath + '"'))
} else { $launchArgs += '--start' }
$launchProcess = Start-Process -FilePath $pythonExe -ArgumentList $launchArgs -WorkingDirectory $projectRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $logRoot ($stamp + '.stdout.log')) -RedirectStandardError (Join-Path $logRoot ($stamp + '.stderr.log')) -PassThru
@{supervisor_pid=$launchProcess.Id;output=$runOutput;started_utc=$launchProcess.StartTime.ToUniversalTime().ToString('o');training_time_limit=$null} | ConvertTo-Json | Set-Content -LiteralPath $activeRecord -Encoding UTF8
Write-Output "Supervisor PID: $($launchProcess.Id)"
Write-Output "Output: $runOutput"
Write-Output 'No training wall-time limit. Numerical qualification and source identity are checked before training.'
