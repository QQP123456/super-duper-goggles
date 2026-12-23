param([string]$BuildDir = (Join-Path $PSScriptRoot '../build-udg'))
$ErrorActionPreference = 'Stop'
$BuildDir = (Resolve-Path -LiteralPath $BuildDir).Path
$caseDir = Join-Path $BuildDir 'cli-check'
if (Test-Path -LiteralPath $caseDir) { Remove-Item -LiteralPath $caseDir -Recurse -Force }
New-Item -ItemType Directory -Path $caseDir -Force | Out-Null
$reduce = Join-Path $BuildDir 'reduce.exe'
$lift = Join-Path $BuildDir 'reduce_and_lift.exe'
$cycle = Join-Path $caseDir 'cycle6.graph'
$leaf = Join-Path $caseDir 'leaf.graph'
$prefix = Join-Path $caseDir 'output'
[IO.File]::WriteAllText($cycle, "6 6 10`n1 2 6`n1 1 3`n1 2 4`n1 3 5`n1 4 6`n1 1 5`n")
[IO.File]::WriteAllText($leaf, "3 2 10`n1 2`n5 1 3`n2 2`n")
& $reduce $cycle --preserve_udg --cyclicStrong "--kernel=$prefix"
if ($LASTEXITCODE -ne 0) { throw 'Cycle reduction failed' }
$meta = Get-Content -LiteralPath "$prefix.metadata.json" -Raw | ConvertFrom-Json
if (!$meta.induced_subgraph_verified -or $meta.kernel_vertices -ne 6 -or $meta.offset -ne 0) {
    throw 'Unexpected cycle metadata'
}
$mapping = @(Import-Csv -LiteralPath "$prefix.mapping.csv")
if ($mapping.Count -ne 6) { throw 'Kernel mapping size mismatch' }
for ($i = 0; $i -lt 6; $i++) {
    if ([int]$mapping[$i].original_vertex -ne $i+1) { throw 'Unexpected cycle mapping' }
}

$solution = Join-Path $caseDir 'cycle6.solution'
$fullSolution = Join-Path $caseDir 'lifted.solution'
# Deliberately omit the final newline: all six entries must still be read.
[IO.File]::WriteAllText($solution, "1`n0`n1`n0`n1`n0")
$solution | & $lift $cycle --preserve_udg "--kernel=$caseDir/lift" "--output=$fullSolution"
if ($LASTEXITCODE -ne 0) { throw 'Cycle lifting failed' }
$actual = @(Get-Content -LiteralPath $fullSolution | ForEach-Object { [int]$_ })
if ($actual.Count -ne 6 -or ($actual | Measure-Object -Sum).Sum -ne 3) { throw 'Invalid lifted cycle weight' }
for ($i = 0; $i -lt 6; $i++) {
    if ($actual[$i] -and $actual[($i+1)%6]) { throw 'Lifted cycle solution is not independent' }
}

$shortSolution = Join-Path $caseDir 'short.solution'
[IO.File]::WriteAllText($shortSolution, '0')
$prevEap = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
$shortSolution | & $lift $cycle --preserve_udg "--kernel=$caseDir/invalid" 2>$null | Out-Null
$shortExit = $LASTEXITCODE
$ErrorActionPreference = $prevEap
if ($shortExit -eq 0) { throw 'Truncated kernel solution should be rejected' }

# Reuse the earlier output path: the old nonempty kernel must be overwritten.
& $reduce $leaf --preserve_udg "--kernel=$prefix"
if ($LASTEXITCODE -ne 0) { throw 'Empty-kernel reduction failed' }
if ((Get-Content -LiteralPath "$prefix.kernel_graph" -Raw).Trim() -ne '0 0 10') {
    throw 'Old nonempty kernel was not replaced'
}
$meta = Get-Content -LiteralPath "$prefix.metadata.json" -Raw | ConvertFrom-Json
if ($meta.kernel_vertices -ne 0 -or $meta.offset -ne 5) { throw 'Invalid empty-kernel metadata' }
$leafOutput = Join-Path $caseDir 'leaf.solution'
& $lift $leaf --preserve_udg "--kernel=$caseDir/leaf-lift" "--output=$leafOutput"
if ($LASTEXITCODE -ne 0 -or ((Get-Content -LiteralPath $leafOutput) -join ',') -ne '0,1,0') {
    throw 'Empty-kernel lifting failed'
}
# Malformed METIS parser regression checks (Release-safe bounds & non-zero exit)
$malformedCases = [ordered]@{
    'excess_edges'   = "3 1 10`n1 2 3`n1 1 3`n1 1 2`n"
    'oob_target_hi'  = "3 1 10`n1 4`n1 1`n1`n"
    'oob_target_0'   = "3 1 10`n1 0`n1 1`n1`n"
    'extra_nodes'    = "2 1 10`n1 2`n1 1`n1`n"
    'truncated'      = "3 1 10`n1 2`n"
    'self_loop'      = "2 1 10`n1 1`n1 1`n"
    'bad_token'      = "2 1 10`n1 abc`n1 1`n"
}
foreach ($kv in $malformedCases.GetEnumerator()) {
    $badPath = Join-Path $caseDir "bad_$($kv.Key).graph"
    [IO.File]::WriteAllText($badPath, $kv.Value)
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    & $reduce $badPath --preserve_udg "--kernel=$caseDir/bad_out" 2>$null | Out-Null
    $badExit = $LASTEXITCODE
    $ErrorActionPreference = $prevEap
    if ($badExit -eq 0) {
        throw "Malformed METIS case '$($kv.Key)' unexpectedly exited 0!"
    }
}
Write-Output 'PASS CLI: mapping, metadata, lifting without final newline, malformed solution & METIS rejection, empty-kernel overwrite and recovery'
