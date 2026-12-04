param([string]$RunDirectory = '')
$ErrorActionPreference = 'Stop'
if (!$RunDirectory) {
    $record = Get-Content -LiteralPath 'D:\Desktop\DATA\GRAPE\43atoms\ACTIVE-RUN.json' -Raw | ConvertFrom-Json
    $RunDirectory = $record.output
}
$run = (Resolve-Path -LiteralPath $RunDirectory).Path
$runState = Get-Content -LiteralPath (Join-Path $run 'RUN.json') -Raw | ConvertFrom-Json
if ($runState.status -eq 'paused') { Write-Output ('Already paused: ' + $run); return }
if ($runState.status -ne 'training') { throw ('Job is not training; current status: ' + $runState.status) }
$train = Join-Path $run 'train'
if (!(Test-Path -LiteralPath (Join-Path $train 'PROCESS.json'))) { throw 'No training process record in selected run' }
Set-Content -LiteralPath (Join-Path $train 'PAUSE_REQUEST') -Value 'user requested durable pause' -Encoding UTF8
Write-Output 'Pause requested. Do not power off until SAFE_TO_SHUTDOWN.json exists in this run directory.'
Write-Output 'The current FG may need to finish; result readout/plots follow before shutdown-ready is recorded.'
Write-Output $run
