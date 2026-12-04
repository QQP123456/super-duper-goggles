param(
    [Parameter(Mandatory=$true)][string]$OutputDir,
    [ValidateRange(1,1000)][int]$Count=1000,
    [ValidateSet(1,2,4)][int]$Workers=4,
    [string]$CompilerBin='E:\QT\Tools\mingw1310_64\bin',
    [switch]$SkipBuild
)
$ErrorActionPreference='Stop'
$sourceRoot=Split-Path -Parent $PSScriptRoot
$buildDir=Join-Path $sourceRoot 'build-udg-release'
$OutputDir=[IO.Path]::GetFullPath($OutputDir)
if(Test-Path -LiteralPath (Join-Path $OutputDir 'data/results.csv')){throw 'Choose a fresh output directory; existing results will not be overwritten.'}
foreach($part in @('data/inputs','data/kernels','data/solutions','data/rules','data/batches','reports','logs')){
    New-Item -ItemType Directory -Path (Join-Path $OutputDir $part) -Force|Out-Null
}
$savedPath=$env:PATH;$savedThreads=$env:OMP_NUM_THREADS
try{
    $env:PATH="$CompilerBin;$env:PATH";$env:OMP_NUM_THREADS='2'
    if(!$SkipBuild){
        & cmake -S $sourceRoot -B $buildDir -G 'MinGW Makefiles' "-DCMAKE_C_COMPILER=$CompilerBin/gcc.exe" "-DCMAKE_CXX_COMPILER=$CompilerBin/g++.exe" -DBUILD_CHILS=OFF -DUDG_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release
        if($LASTEXITCODE -ne 0){throw 'Configuration failed'}
        & cmake --build $buildDir --target udg_study udg_mode_test reduce reduce_and_lift -j 4
        if($LASTEXITCODE -ne 0){throw 'Build failed'}
    }
    foreach($dll in @('libgcc_s_seh-1.dll','libstdc++-6.dll','libwinpthread-1.dll','libgomp-1.dll')){
        Copy-Item -LiteralPath (Join-Path $CompilerBin $dll) -Destination $buildDir -Force
    }
    & ctest --test-dir $buildDir --output-on-failure
    if($LASTEXITCODE -ne 0){throw 'Regression tests failed'}
    & (Join-Path $PSScriptRoot 'cli_smoke.ps1') -BuildDir $buildDir
    $started=Get-Date
    if($Count -lt $Workers){$Workers=1}
    $jobs=@();$cursor=0
    for($worker=0;$worker -lt $Workers;$worker++){
        $chunk=[int][Math]::Floor($Count/$Workers)
        if($worker -eq $Workers-1){$chunk=$Count-$cursor}
        $jobs+=Start-Process -FilePath (Join-Path $buildDir 'udg_study.exe') -ArgumentList @('"'+$OutputDir+'"',$chunk,$cursor) -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $OutputDir "logs/worker_$worker.log") -RedirectStandardError (Join-Path $OutputDir "logs/worker_$worker.error.log")
        $cursor+=$chunk
    }
    foreach($job in $jobs){$job.WaitForExit()}
    $code=0;foreach($job in $jobs){if($job.ExitCode -ne 0){$code=1}}
    $finished=Get-Date
    & node (Join-Path $PSScriptRoot 'merge_study.mjs') $OutputDir $Count
    if($LASTEXITCODE -ne 0){throw 'Batch merge failed'}
    Add-Content -LiteralPath (Join-Path $OutputDir 'data/settings.csv') -Encoding utf8 -Value @("omp_threads,2","started,$($started.ToString('o'))","finished,$($finished.ToString('o'))","wall_seconds,$(($finished-$started).TotalSeconds)","exit_code,$code")
    & node (Join-Path $PSScriptRoot 'verify_study.mjs') $OutputDir
    if($LASTEXITCODE -ne 0){throw 'Saved CSV verification failed'}
    & node (Join-Path $PSScriptRoot 'build_study_report.mjs') $OutputDir
    if($LASTEXITCODE -ne 0){throw 'Report generation failed'}
    & node (Join-Path $PSScriptRoot 'validate_report.mjs') (Join-Path $OutputDir 'reports/index.html')
    if($LASTEXITCODE -ne 0){throw 'Report filter validation failed'}
    if($code -ne 0){throw 'Some reductions failed; inspect results.csv'}
    Write-Output "Study complete: $OutputDir/reports/index.html"
}finally{$env:PATH=$savedPath;$env:OMP_NUM_THREADS=$savedThreads}
