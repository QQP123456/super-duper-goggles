param(
    [string]$RocmRoot = "C:\Program Files\AMD\ROCm\6.4",
    [string]$Arch = ""
)

$ErrorActionPreference = "Stop"
$HipBin = Join-Path $RocmRoot "bin"
$HipInc = Join-Path $RocmRoot "include"
$HipLib = Join-Path $RocmRoot "lib"
$env:PATH = "$HipBin;$env:PATH"

if ([string]::IsNullOrWhiteSpace($Arch)) {
    $Arch = (& (Join-Path $HipBin "amdgpu-arch.exe") | Select-Object -First 1).Trim()
    if ([string]::IsNullOrWhiteSpace($Arch)) {
        $Arch = "gfx1201"
    }
}

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$Src = Join-Path $ScriptDir "mps_hip_kernels.hip"
$OutDll = Join-Path $ScriptDir "libmps_hip.dll"

Write-Host "[build_mps_hip] Building $OutDll for --offload-arch=$Arch using $RocmRoot ..."
& (Join-Path $HipBin "hipcc.exe") -O3 -shared "--offload-arch=$Arch" `
    $Src -lrocblas -lrocsolver -o $OutDll
if ($LASTEXITCODE -ne 0) {
    throw "hipcc build failed with exit code $LASTEXITCODE"
}
Write-Host "[build_mps_hip] Built OK: $OutDll ($((Get-Item $OutDll).Length) bytes)"
