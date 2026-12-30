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
    "dual" builds the two lab cards (sm_61, sm_75), "cloud" adds Ampere sm_80 and sm_86, Ada sm_89 and Hopper sm_90 with
    compute_89 PTX, and a list such as "sm_75,sm_86,compute_86" builds exactly those entries.
.PARAMETER Ras2025Only
    Build and check only the Mode 2b CUDA library.
#>
param(
    [string]$Arch = "",
    [switch]$Ras2025Only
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

    # The same values as build_plugin.sh: "release" is the card list in release_archs.txt, so the Windows and
    # Linux files carry the same list; "dual" the two lab cards (sm_61, sm_75, compute_75 PTX); "cloud" the lab
    # cards plus Ampere sm_80 (A100) and sm_86 (A10, RTX 30xx), Ada sm_89 (L4, L40S, RTX 40xx) and Hopper sm_90
    # (H100) with compute_89 PTX for newer cards; a list of entries in release_archs.txt syntax separated by
    # spaces or commas; any other value is one architecture, its machine code and PTX.
    $entries = @()
    if ($Arch -eq "release") {
        $listFile = Join-Path $ScriptDir "release_archs.txt"
        foreach ($line in (Get-Content -LiteralPath $listFile)) {
            $text = $line.Trim()
            if ($text -eq "" -or $text.StartsWith("#")) { continue }
            $entries += ($text -split "\s+")
        }
    } elseif ($Arch -eq "dual") {
        $entries = @("sm_61", "sm_75", "compute_75")
    } elseif ($Arch -eq "cloud") {
        $entries = @("sm_61", "sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "compute_89")
    } elseif ($Arch -match '[\s,]') {
        $entries = ($Arch -split '[\s,]+') | Where-Object { $_ -ne "" }
    }
    $gencode = @()
    if ($entries.Count -gt 0 -or $Arch -eq "release") {
        foreach ($tok in $entries) {
            if ($tok -match '^sm_(\d+)$') { $gencode += "-gencode=arch=compute_$($Matches[1]),code=$tok" }
            elseif ($tok -match '^compute_(\d+)$') { $gencode += "-gencode=arch=$tok,code=$tok" }
            else { throw "unknown architecture entry '$tok' (want sm_NN or compute_NN)" }
        }
        if ($gencode.Count -eq 0) { throw "-Arch $Arch names no architecture" }
        # Every entry must be one this nvcc builds, so an unsupported one stops here with its name.
        $knownCode = @(& $nvcc.Source --list-gpu-code 2>$null)
        $knownArch = @(& $nvcc.Source --list-gpu-arch 2>$null)
        if ($LASTEXITCODE -eq 0 -and $knownCode.Count -gt 0) {
            $known = @($knownCode + $knownArch | ForEach-Object { $_.Trim() })
            foreach ($tok in $entries) {
                $virt = $tok -replace '^sm_', 'compute_'
                foreach ($want in @($tok, $virt)) {
                    if ($known -notcontains $want) {
                        throw "this nvcc cannot build $want. It builds: $($knownCode -join ' ')"
                    }
                }
            }
        }
    } else {
        $gencode = @("-arch=$Arch")
    }

    # Mode 2b (`ras2025-explicit`), a translation unit and a library of its
    # own (fu_gpu_r25_*), compiled on its own without multiply-add contraction (-fmad=false,
    # /fp:precise): the strict 0-FMA rule of the CPU engine it must match bit for bit. It exports
    # exactly the functions ras2025_lts.h declares.
    if (Test-Path "ras2025_lts.cu") {
        & $nvcc.Source -O3 -std=c++17 @gencode -fmad=false -Xcompiler /MD -Xcompiler /fp:precise `
            -Xlinker /NODEFAULTLIB:LIBCMT -Xlinker /NODEFAULTLIB:LIBCPMT --shared `
            ras2025_lts.cu -o fast_unsteady_gpu_ras2025.dll
        if ($LASTEXITCODE -ne 0) { throw "nvcc build of ras2025_lts.cu failed with exit code $LASTEXITCODE" }
        Write-Host "Built: $(Join-Path $ScriptDir 'fast_unsteady_gpu_ras2025.dll')"
        $dumpbin = Get-Command dumpbin.exe -ErrorAction SilentlyContinue
        if ($dumpbin) {
            $declared = [regex]::Matches((Get-Content -Raw ras2025_lts.h), 'fu_gpu_r25_[a-z0-9_]+\s*\(') |
                ForEach-Object { $_.Value.TrimEnd(' ', '(') } | Sort-Object -Unique
            $exported = (& $dumpbin.Source /EXPORTS fast_unsteady_gpu_ras2025.dll) |
                ForEach-Object { [regex]::Matches($_, 'fu_gpu_r25_[a-z0-9_]+') } |
                ForEach-Object { $_.Value } | Sort-Object -Unique
            if (($declared -join ",") -ne ($exported -join ",")) {
                throw "the ras2025 exports differ from ras2025_lts.h: declared [$($declared -join ', ')] exported [$($exported -join ', ')]"
            }
            Write-Host "ras2025 exports: $($exported.Count) functions, as declared in ras2025_lts.h"
        }
        $cuobjdump = Get-Command cuobjdump.exe -ErrorAction SilentlyContinue
        if (-not $cuobjdump) {
            $cand = Join-Path (Split-Path $nvcc.Source) "cuobjdump.exe"
            if (Test-Path $cand) { $cuobjdump = Get-Command $cand }
        }
        if ($cuobjdump) {
            # Counted in the PTX, not the SASS: a double division lowers to a SASS sequence with
            # its own fused steps whether or not the source contracted anything.
            $fma = (& $cuobjdump.Source -ptx fast_unsteady_gpu_ras2025.dll | Select-String 'fma\.rn\.f64').Count
            if ($fma -ne 0) { throw "fast_unsteady_gpu_ras2025.dll holds $fma contracted fma.rn.f64; -fmad=false is required" }
            Write-Host "ras2025 PTX: 0 contracted fma.rn.f64"
        }
    }

    if ($Ras2025Only) {
        if (-not (Test-Path "ras2025_lts.cu")) { throw "Cannot find ras2025_lts.cu" }
        return
    }

    Write-Host "=== Building fast_unsteady_gpu_agmg.dll ==="
    Write-Host "nvcc: $($nvcc.Source)"
    Write-Host "arch: $Arch ($($gencode -join ' '))"

    # -Xcompiler /MD: link the DLL C runtime like the Rust CLI does (nvcc's own default on Windows is the static runtime).
    # NVIDIA's cudart_static.lib asks the linker for the static runtime (LIBCMT, LIBCPMT) as a default library; without the
    # two /NODEFAULTLIB options the link prints LNK4098 and mixes both runtimes in one DLL (two heaps). With them the CUDA
    # runtime resolves its C runtime calls against the DLL runtime, and an unresolved symbol would fail the link.
    # ALL CUDA kernels — DW (agmg_plugin, dw_vram_engine, ensemble_agmg), SWE (swe_vram_engine), I/O
    # (gpu_io_stream), and Mode 2 — enforce `-fmad=false` and host `/fp:precise` so every binary64/binary32
    # multiply-add stays an individually rounded multiply followed by an add (0 FMA).
    & $nvcc.Source -O3 -std=c++17 @gencode -DFU_GPU_AGMG_EXPORTS -fmad=false -Xcompiler /MD -Xcompiler /fp:precise `
        -c selective_refresh.cu -o selective_refresh.obj
    if ($LASTEXITCODE -ne 0) { throw "nvcc build of selective_refresh.cu failed with exit code $LASTEXITCODE" }
    & $nvcc.Source -O3 -std=c++17 @gencode -DFU_GPU_AGMG_EXPORTS -fmad=false -Xcompiler /MD -Xcompiler /fp:precise `
        -c swe_vram_engine.cu -o swe_vram_engine.obj
    if ($LASTEXITCODE -ne 0) { throw "nvcc build of swe_vram_engine.cu failed with exit code $LASTEXITCODE" }
    & $nvcc.Source -O3 -std=c++17 @gencode -DFU_GPU_AGMG_EXPORTS -fmad=false -Xcompiler /MD -Xcompiler /fp:precise `
        -c gpu_io_stream.cu -o gpu_io_stream.obj
    if ($LASTEXITCODE -ne 0) { throw "nvcc build of gpu_io_stream.cu failed with exit code $LASTEXITCODE" }
    & $nvcc.Source -O3 -std=c++17 @gencode -DFU_GPU_AGMG_EXPORTS -fmad=false -Xcompiler /MD -Xcompiler /fp:precise `
        -Xlinker /NODEFAULTLIB:LIBCMT -Xlinker /NODEFAULTLIB:LIBCPMT --shared `
        agmg_plugin.cu dw_vram_engine.cu ensemble_agmg.cu selective_refresh.obj swe_vram_engine.obj gpu_io_stream.obj -o fast_unsteady_gpu_agmg.dll
    if ($LASTEXITCODE -ne 0) { throw "nvcc build failed with exit code $LASTEXITCODE" }
    Remove-Item -LiteralPath selective_refresh.obj, swe_vram_engine.obj, gpu_io_stream.obj -ErrorAction SilentlyContinue

    Write-Host "Built: $(Join-Path $ScriptDir 'fast_unsteady_gpu_agmg.dll')"

    # Verify 0 user-kernel FMA instructions in the compiled DLL when cuobjdump is available.
    $cuobjdump = Get-Command cuobjdump -ErrorAction SilentlyContinue
    if (-not $cuobjdump) {
        $cand = Join-Path (Split-Path -Parent $nvcc.Source) "cuobjdump.exe"
        if (Test-Path -LiteralPath $cand) { $cuobjdump = Get-Command $cand }
    }
    $checkFma = Join-Path $ScriptDir "..\..\..\scripts\check-cuda-no-fma.py"
    $py = Get-Command python -ErrorAction SilentlyContinue
    if (-not $py) { $py = Get-Command python3 -ErrorAction SilentlyContinue }
    if ($cuobjdump -and $py -and (Test-Path -LiteralPath $checkFma)) {
        & $py.Source -I $checkFma --cuobjdump $cuobjdump.Source (Join-Path $ScriptDir 'fast_unsteady_gpu_agmg.dll')
        if ($LASTEXITCODE -ne 0) { throw "CUDA 0-FMA check failed on fast_unsteady_gpu_agmg.dll" }
    }

    # Share the DLL runtime so environment changes made by the tests reach the plugin.
    $cl = Get-Command cl.exe -ErrorAction SilentlyContinue
    if ($cl -and (Test-Path "test_c_abi.cpp") -and (Test-Path "fast_unsteady_gpu_agmg.lib")) {
        & $cl.Source /MD /O2 /fp:precise /EHsc /std:c++17 test_c_abi.cpp /link fast_unsteady_gpu_agmg.lib /OUT:test_c_abi.exe
        if ($LASTEXITCODE -eq 0) {
            Write-Host "Built: $(Join-Path $ScriptDir 'test_c_abi.exe')"
        }
    }
    if ($cl -and (Test-Path "test_dw_vram.cpp") -and (Test-Path "fast_unsteady_gpu_agmg.lib")) {
        & $cl.Source /MD /O2 /fp:precise /EHsc /std:c++17 test_dw_vram.cpp /link fast_unsteady_gpu_agmg.lib /OUT:test_dw_vram.exe
        if ($LASTEXITCODE -eq 0) {
            Write-Host "Built: $(Join-Path $ScriptDir 'test_dw_vram.exe')"
        }
    }
    if (Test-Path "test_gpu_io_stream.cu") {
        # Compiles gpu_io_stream.cu in, as an engine library of its own would.
        & $nvcc.Source -O3 -std=c++17 @gencode -DFU_GPU_IO_EXPORTS -fmad=false -Xcompiler /MD -Xcompiler /fp:precise `
            -Xlinker /NODEFAULTLIB:LIBCMT -Xlinker /NODEFAULTLIB:LIBCPMT test_gpu_io_stream.cu -o test_gpu_io_stream.exe
        if ($LASTEXITCODE -eq 0) {
            Write-Host "Built: $(Join-Path $ScriptDir 'test_gpu_io_stream.exe')"
        }
    }
    if ($cl -and (Test-Path "test_session_scheduler.cpp")) {
        & $cl.Source /MD /O2 /fp:precise /EHsc /std:c++17 test_session_scheduler.cpp /link /OUT:test_session_scheduler.exe
        if ($LASTEXITCODE -eq 0) {
            Write-Host "Built: $(Join-Path $ScriptDir 'test_session_scheduler.exe')"
        }
    }
    if ($cl -and (Test-Path "test_pg_host_cholesky.cpp")) {
        & $cl.Source /MD /O2 /fp:precise /EHsc /std:c++17 test_pg_host_cholesky.cpp /link /OUT:test_pg_host_cholesky.exe
        if ($LASTEXITCODE -eq 0) {
            Write-Host "Built: $(Join-Path $ScriptDir 'test_pg_host_cholesky.exe')"
        }
    }
    foreach ($t in 'test_rebuild_backoff', 'test_krylov_check', 'test_env_settings', 'test_device_scope', 'test_ir_host') {
        if (-not $cl) { break }
        & $cl.Source /MD /O2 /fp:precise /EHsc /std:c++17 "$t.cpp" /link "/OUT:$t.exe"
        if ($LASTEXITCODE -eq 0) {
            Write-Host "Built: $(Join-Path $ScriptDir "$t.exe")"
        }
    }

    # Mode 2 (opt-in, non-parity physics) is quarantined from the files above: its own translation unit, its own C ABI
    # prefix (fu_gpu_m2_*) and its own library. It shares no header with them, and it is compiled on its own without
    # multiply-add contraction (-fmad=false, /fp:precise).
    if (Test-Path "swe_mode2_engine.cu") {
        & $nvcc.Source -O3 -std=c++17 @gencode -fmad=false -Xcompiler /MD -Xcompiler /fp:precise `
            -Xlinker /NODEFAULTLIB:LIBCMT -Xlinker /NODEFAULTLIB:LIBCPMT --shared `
            swe_mode2_engine.cu -o fast_unsteady_gpu_mode2.dll
        if ($LASTEXITCODE -ne 0) { throw "nvcc build of swe_mode2_engine.cu failed with exit code $LASTEXITCODE" }
        Write-Host "Built: $(Join-Path $ScriptDir 'fast_unsteady_gpu_mode2.dll')"
        if ($cl -and (Test-Path "test_swe_mode2.cpp") -and (Test-Path "fast_unsteady_gpu_mode2.lib")) {
            & $cl.Source /MD /O2 /fp:precise /EHsc /std:c++17 /fp:precise test_swe_mode2.cpp /link fast_unsteady_gpu_mode2.lib /OUT:test_swe_mode2.exe
            if ($LASTEXITCODE -eq 0) {
                Write-Host "Built: $(Join-Path $ScriptDir 'test_swe_mode2.exe')"
            }
        }
    }

    # The local-time-stepping engine of Mode 2, on the same terms: a library of its own (fu_gpu_m2_lts_*).
    if (Test-Path "swe_mode2_lts.cu") {
        & $nvcc.Source -O3 -std=c++17 @gencode -fmad=false -Xcompiler /MD -Xcompiler /fp:precise -Xcompiler /Zc:preprocessor `
            -Xlinker /NODEFAULTLIB:LIBCMT -Xlinker /NODEFAULTLIB:LIBCPMT --shared `
            swe_mode2_lts.cu -o fast_unsteady_gpu_mode2_lts.dll
        if ($LASTEXITCODE -ne 0) { throw "nvcc build of swe_mode2_lts.cu failed with exit code $LASTEXITCODE" }
        Write-Host "Built: $(Join-Path $ScriptDir 'fast_unsteady_gpu_mode2_lts.dll')"
    }
}
finally {
    Pop-Location
}
