param([Parameter(Mandatory=$true)][string]$StudyRoot)
$ErrorActionPreference='Stop'
$source=Split-Path -Parent $PSScriptRoot
$StudyRoot=(Resolve-Path -LiteralPath $StudyRoot).Path
$handoff=Join-Path $StudyRoot 'handoff'
New-Item -ItemType Directory -Path $handoff -Force|Out-Null
$archive=Join-Path $handoff 'learnandreduce-udg-source.zip'
if(Test-Path -LiteralPath $archive){throw 'Source archive already exists; do not silently replace a handed-off snapshot.'}
$excluded=@('.git','.vscode','build','build-udg','build-udg-release','deploy','training_data','node_modules')
$files=@(Get-ChildItem -LiteralPath $source -Force|Where-Object Name -NotIn $excluded|ForEach-Object{if($_.PSIsContainer){Get-ChildItem -LiteralPath $_.FullName -Recurse -File -Force}else{$_}})
Add-Type -AssemblyName System.IO.Compression
$zip=[IO.Compression.ZipFile]::Open($archive,[IO.Compression.ZipArchiveMode]::Create)
$manifest=@()
try{
 foreach($file in $files){
  $relative=$file.FullName.Substring($source.Length+1).Replace('\','/')
  [IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip,$file.FullName,$relative,[IO.Compression.CompressionLevel]::Optimal)|Out-Null
  $manifest+=[pscustomobject]@{path=$relative;bytes=$file.Length;sha256=(Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash}
 }
}finally{$zip.Dispose()}
$manifest|Export-Csv -LiteralPath (Join-Path $handoff 'source_manifest.csv') -NoTypeInformation -Encoding utf8
$artifacts=@(Get-ChildItem -LiteralPath $StudyRoot -Recurse -File|Where-Object Name -ne 'artifact_manifest.csv'|ForEach-Object{[pscustomobject]@{path=$_.FullName.Substring($StudyRoot.Length+1).Replace('\','/');bytes=$_.Length;sha256=(Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash}})
$artifacts|Export-Csv -LiteralPath (Join-Path $StudyRoot 'data/artifact_manifest.csv') -NoTypeInformation -Encoding utf8
Write-Output "Packaged $($files.Count) source files and recorded $($artifacts.Count) artifact hashes."
