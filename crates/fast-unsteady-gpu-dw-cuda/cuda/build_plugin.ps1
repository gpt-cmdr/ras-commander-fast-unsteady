#Requires -Version 5.1
<#
.SYNOPSIS
    Builds fast_unsteady_gpu_agmg.dll (the CUDA 12.x AGMG-FCG plugin) on Windows. The plugin's own code is MIT; the file
    also contains the NVIDIA CUDA runtime (cudart, linked statically), which is NVIDIA's and is not under the MIT licence.
    The C runtime is the DLL runtime (/MD), the same as fast-unsteady.exe: the file imports VCRUNTIME140.dll and
    api-ms-win-crt-*.dll, so the Visual C++ Redistributable must be installed on the machine. No Microsoft runtime DLL is
    shipped with the file.
.PARAMETER Arch
    Optional CUDA architecture (e.g. sm_75, sm_86, sm_89). Auto-detected via nvidia-smi if omitted.
    "release" builds the ready-built file: the card list in release_archs.txt (machine code per card, PTX for the newest).
#>
param(
    [string]$Arch = ""
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Push-Location $ScriptDir

try {
    # Locate nvcc
    $nvcc = Get-Command nvcc -ErrorAction SilentlyContinue
    if (-not $nvcc -and $env:CUDA_PATH) {
        $cand = Join-Path $env:CUDA_PATH "bin\nvcc.exe"
        if (Test-Path $cand) { $nvcc = Get-Command $cand }
    }
    if (-not $nvcc) {
        $found = Get-ChildItem "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*\bin\nvcc.exe" -ErrorAction SilentlyContinue |
            Sort-Object FullName -Descending | Select-Object -First 1
        if ($found) { $nvcc = Get-Command $found.FullName }
    }
    if (-not $nvcc) {
        throw "nvcc.exe not found. Install CUDA 12.x Toolkit and ensure nvcc is on PATH or CUDA_PATH is set."
    }

    if ([string]::IsNullOrWhiteSpace($Arch)) {
        $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
        if (-not $smi) {
            throw "nvidia-smi not found and -Arch was not specified (e.g. -Arch sm_75)."
        }
        $cap = (& $smi.Source --query-gpu=compute_cap --format=csv,noheader | Select-Object -First 1).Trim() -replace '\.', ''
        $Arch = "sm_$cap"
    }

    # "release" is the card list in release_archs.txt, the same file build_plugin.sh reads, so the Windows and
    # Linux files carry the same list. Any other value is one architecture: its machine code and PTX.
    $gencode = @()
    if ($Arch -eq "release") {
        $listFile = Join-Path $ScriptDir "release_archs.txt"
        foreach ($line in (Get-Content -LiteralPath $listFile)) {
            $text = $line.Trim()
            if ($text -eq "" -or $text.StartsWith("#")) { continue }
            foreach ($tok in ($text -split "\s+")) {
                if ($tok -match '^sm_(\d+)$') { $gencode += "-gencode=arch=compute_$($Matches[1]),code=$tok" }
                elseif ($tok -match '^compute_(\d+)$') { $gencode += "-gencode=arch=$tok,code=$tok" }
                else { throw "release_archs.txt: unknown entry '$tok'" }
            }
        }
        if ($gencode.Count -eq 0) { throw "release_archs.txt lists no architecture" }
    } else {
        $gencode = @("-arch=$Arch")
    }

    Write-Host "=== Building fast_unsteady_gpu_agmg.dll ==="
    Write-Host "nvcc: $($nvcc.Source)"
    Write-Host "arch: $Arch ($($gencode -join ' '))"

    # -Xcompiler /MD: link the DLL C runtime like the Rust CLI does (nvcc's own default on Windows is the static runtime).
    # NVIDIA's cudart_static.lib asks the linker for the static runtime (LIBCMT, LIBCPMT) as a default library; without the
    # two /NODEFAULTLIB options the link prints LNK4098 and mixes both runtimes in one DLL (two heaps). With them the CUDA
    # runtime resolves its C runtime calls against the DLL runtime, and an unresolved symbol would fail the link.
    # The SWE engine reproduces the CPU's binary64 arithmetic operation by operation, so its file is compiled on its own
    # without multiply-add contraction (-fmad=false, /fp:precise); the other files keep theirs.
    & $nvcc.Source -O3 -std=c++17 @gencode -DFU_GPU_AGMG_EXPORTS -fmad=false -Xcompiler /MD -Xcompiler /fp:precise `
        -c swe_vram_engine.cu -o swe_vram_engine.obj
    if ($LASTEXITCODE -ne 0) { throw "nvcc build of swe_vram_engine.cu failed with exit code $LASTEXITCODE" }
    & $nvcc.Source -O3 -std=c++17 @gencode -DFU_GPU_AGMG_EXPORTS -Xcompiler /MD `
        -Xlinker /NODEFAULTLIB:LIBCMT -Xlinker /NODEFAULTLIB:LIBCPMT --shared `
        agmg_plugin.cu dw_vram_engine.cu ensemble_agmg.cu swe_vram_engine.obj -o fast_unsteady_gpu_agmg.dll
    if ($LASTEXITCODE -ne 0) { throw "nvcc build failed with exit code $LASTEXITCODE" }
    Remove-Item -LiteralPath swe_vram_engine.obj -ErrorAction SilentlyContinue

    Write-Host "Built: $(Join-Path $ScriptDir 'fast_unsteady_gpu_agmg.dll')"

    $cl = Get-Command cl.exe -ErrorAction SilentlyContinue
    if ($cl -and (Test-Path "test_c_abi.cpp") -and (Test-Path "fast_unsteady_gpu_agmg.lib")) {
        & $cl.Source /O2 /EHsc /std:c++17 test_c_abi.cpp /link fast_unsteady_gpu_agmg.lib /OUT:test_c_abi.exe
        if ($LASTEXITCODE -eq 0) {
            Write-Host "Built: $(Join-Path $ScriptDir 'test_c_abi.exe')"
        }
    }
    if ($cl -and (Test-Path "test_dw_vram.cpp") -and (Test-Path "fast_unsteady_gpu_agmg.lib")) {
        & $cl.Source /O2 /EHsc /std:c++17 test_dw_vram.cpp /link fast_unsteady_gpu_agmg.lib /OUT:test_dw_vram.exe
        if ($LASTEXITCODE -eq 0) {
            Write-Host "Built: $(Join-Path $ScriptDir 'test_dw_vram.exe')"
        }
    }
    if ($cl -and (Test-Path "test_session_scheduler.cpp")) {
        & $cl.Source /O2 /EHsc /std:c++17 test_session_scheduler.cpp /link /OUT:test_session_scheduler.exe
        if ($LASTEXITCODE -eq 0) {
            Write-Host "Built: $(Join-Path $ScriptDir 'test_session_scheduler.exe')"
        }
    }
}
finally {
    Pop-Location
}
