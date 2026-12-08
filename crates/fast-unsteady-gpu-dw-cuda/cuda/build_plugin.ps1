#Requires -Version 5.1
<#
.SYNOPSIS
    Builds fast_unsteady_gpu_agmg.dll (zero-dependency MIT CUDA 12.x AGMG-FCG plugin) on Windows.
.PARAMETER Arch
    Optional CUDA architecture (e.g. sm_75, sm_86, sm_89). Auto-detected via nvidia-smi if omitted.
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

    Write-Host "=== Building fast_unsteady_gpu_agmg.dll ==="
    Write-Host "nvcc: $($nvcc.Source)"
    Write-Host "arch: $Arch"

    & $nvcc.Source -O3 -std=c++17 "-arch=$Arch" -DFU_GPU_AGMG_EXPORTS --shared `
        agmg_plugin.cu dw_vram_engine.cu -o fast_unsteady_gpu_agmg.dll
    if ($LASTEXITCODE -ne 0) { throw "nvcc build failed with exit code $LASTEXITCODE" }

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
}
finally {
    Pop-Location
}
