param(
    [string]$CompilerBin = 'E:\QT\Tools\mingw1310_64\bin',
    [ValidateSet('Debug','Release')][string]$BuildType = 'Debug'
)
$ErrorActionPreference = 'Stop'
$savedPath = $env:PATH
try {
    $env:PATH = "$CompilerBin;$env:PATH"
    $buildDir = Join-Path $PSScriptRoot 'build-udg'
    & cmake -S $PSScriptRoot -B $buildDir -G 'MinGW Makefiles' `
        "-DCMAKE_C_COMPILER=$CompilerBin/gcc.exe" "-DCMAKE_CXX_COMPILER=$CompilerBin/g++.exe" `
        '-DBUILD_CHILS=OFF' '-DUDG_BUILD_TESTS=ON' "-DCMAKE_BUILD_TYPE=$BuildType"
    if ($LASTEXITCODE -ne 0) { throw 'CMake configuration failed' }
    & cmake --build $buildDir --target reduce reduce_and_lift udg_mode_test -j 4
    if ($LASTEXITCODE -ne 0) { throw 'Compilation failed' }
    # Keep the executables runnable without changing the system PATH.
    foreach ($dllName in @('libgcc_s_seh-1.dll','libstdc++-6.dll','libwinpthread-1.dll','libgomp-1.dll')) {
        Copy-Item -LiteralPath (Join-Path $CompilerBin $dllName) -Destination $buildDir -Force
    }
    & ctest --test-dir $buildDir --output-on-failure
    if ($LASTEXITCODE -ne 0) { throw 'UDG regression tests failed' }
    & (Join-Path $PSScriptRoot 'tests/cli_smoke.ps1') -BuildDir $buildDir
} finally {
    $env:PATH = $savedPath
}
