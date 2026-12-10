param(
    [string]$BundlePath = "D:\Desktop\code\super-duper-goggles\gadget-reduction\cuda_gpu\cuda_transfer_bundle.tar.gz",
    [string]$RunnerPy   = "D:\Desktop\code\super-duper-goggles\gadget-reduction\cuda_gpu\colab_transfer_shard.py",
    [string]$OutRoot    = "D:\Desktop\DATA\gadget-runs\open_system_mcwf"
)

function Invoke-WithTimeout {
    param([scriptblock]$Block, [int]$TimeoutSec = 60)
    $job = Start-Job -ScriptBlock $Block
    if (Wait-Job $job -Timeout $TimeoutSec) {
        $res = Receive-Job $job 2>&1 | Out-String
        $state = $job.State
        Remove-Job $job -Force
        return @{ ok = ($state -eq "Completed"); out = $res }
    } else {
        Stop-Job $job -ErrorAction SilentlyContinue
        Remove-Job $job -Force
        return @{ ok = $false; out = "[TIMEOUT after ${TimeoutSec}s]" }
    }
}

$shards = @(
    @{ s="xfer-2"; tag="shard2"; ids="same_5,same_6,same_7,same_8" },
    @{ s="xfer-3"; tag="shard3"; ids="flip_1,flip_2,flip_3,flip_4" },
    @{ s="xfer-4"; tag="shard4"; ids="flip_5,flip_6,flip_7,flip_8" }
)

foreach ($sh in $shards) {
    $s = $sh.s; $tag = $sh.tag; $ids = $sh.ids
    $outArchive = Join-Path $OutRoot "TRANSFER_$tag.tar.gz"
    if (Test-Path $outArchive) {
        Write-Output "[SKIP] $outArchive already exists."
        continue
    }
    $log = "$env:USERPROFILE\colab-runs\$s.log"
    if (-not (Test-Path $log)) { "" | Set-Content $log }
    $created = $false
    try {
        $sessText = (colab sessions 2>&1) | Out-String
        if ($sessText -match "\[$s\]") {
            Write-Output "=== Re-attaching to existing session $s ($tag : $ids) ===" | Tee-Object $log -Append
            $created = $true
        } else {
            Write-Output "=== Launching $s ($tag : $ids) ===" | Tee-Object $log -Append
            colab new --gpu T4 -s $s 2>&1 | Tee-Object $log -Append
            if ($LASTEXITCODE -ne 0) { throw "colab new failed for $s" }
            $created = $true

            colab upload -s $s $BundlePath "/content/cuda_transfer_bundle.tar.gz" 2>&1 | Tee-Object $log -Append
            if ($LASTEXITCODE -ne 0) { throw "upload bundle failed for $s" }

            colab upload -s $s $RunnerPy "/content/colab_transfer_shard.py" 2>&1 | Tee-Object $log -Append
            if ($LASTEXITCODE -ne 0) { throw "upload runner failed for $s" }

            $launchPy = @"
import os, subprocess
env = os.environ.copy()
env["SHARD_TAG"] = "$tag"
env["SHARD_IDS"] = "$ids"
lf = open("/content/shard.log", "w")
p = subprocess.Popen(["python3", "-u", "/content/colab_transfer_shard.py"], env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
print("DETACHED_PID:", p.pid)
"@
            $launchPy | colab exec --timeout 30 -s $s 2>&1 | Tee-Object $log -Append
            if ($LASTEXITCODE -ne 0) { throw "detach launch failed for $s" }
        }

        $done = $false
        while (-not $done) {
            Start-Sleep -Seconds 60
            $pyInline = @"
import os, subprocess
lines = open("/content/shard.log", "r", errors="replace").readlines() if os.path.exists("/content/shard.log") else []
print("NLINES:", len(lines))
for ln in lines[-4:]:
    print("TAIL:", ln.rstrip())
ps = subprocess.run(["pgrep", "-f", "colab_transfer_shard.py"], capture_output=True, text=True)
print("ALIVE:", ps.returncode == 0, "HAS_TAR:", os.path.exists("/content/TRANSFER_$tag.tar.gz"))
"@
            $job = Start-Job -ScriptBlock { param($code, $sess); $code | colab exec --timeout 20 -s $sess 2>&1 } -ArgumentList $pyInline, $s
            if (Wait-Job $job -Timeout 45) {
                $out = (Receive-Job $job 2>&1) | Out-String
                Remove-Job $job -Force
            } else {
                Stop-Job $job -ErrorAction SilentlyContinue
                Remove-Job $job -Force
                Write-Output "[WARN] poll timeout on $s, retrying..." | Tee-Object $log -Append
                continue
            }

            $out.Trim() | Tee-Object $log -Append
            if ($out -match "HAS_TAR:\s*True") {
                $done = $true
            } elseif ($out -match "ALIVE:\s*False" -and $out -notmatch "HAS_TAR:\s*True") {
                throw "Shard $s process exited without producing TRANSFER_$tag.tar.gz"
            }
        }

        Write-Output "[DOWNLOAD] Pulling TRANSFER_$tag.tar.gz..." | Tee-Object $log -Append
        colab download -s $s "/content/TRANSFER_$tag.tar.gz" $outArchive 2>&1 | Tee-Object $log -Append
        if ($LASTEXITCODE -ne 0) { throw "download failed for $s" }
        Write-Output "=== Finished $s ($tag) ===" | Tee-Object $log -Append
    } finally {
        if ($created) {
            colab stop -s $s 2>&1 | Tee-Object $log -Append
        }
    }
}
