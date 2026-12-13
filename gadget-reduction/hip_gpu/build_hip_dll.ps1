param(
    [string]$RocmRoot = "C:\Program Files\AMD\ROCm\6.4",
    [string]$Arch = ""
)

$ErrorActionPreference = "Stop"
$HipBin = Join-Path $RocmRoot "bin"
$env:PATH = "$HipBin;$env:PATH"

if ([string]::IsNullOrWhiteSpace($Arch)) {
    $Arch = (& (Join-Path $HipBin "amdgpu-arch.exe") | Select-Object -First 1).Trim()
    if ([string]::IsNullOrWhiteSpace($Arch)) {
        $Arch = "gfx1201"
    }
}

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$Src = Join-Path $ScriptDir "rydberg_hip.hip"
$OutDll = Join-Path $ScriptDir "librydberg_hip.dll"

Write-Host "[build_hip_dll] Building $OutDll for --offload-arch=$Arch using $RocmRoot ..."
& (Join-Path $HipBin "hipcc.exe") -O3 -shared --offload-arch=$Arch $Src -o $OutDll
if ($LASTEXITCODE -ne 0) {
    throw "hipcc build failed with exit code $LASTEXITCODE"
}
Write-Host "[build_hip_dll] Built OK: $OutDll ($((Get-Item $OutDll).Length) bytes)"
