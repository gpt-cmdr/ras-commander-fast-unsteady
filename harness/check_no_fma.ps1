param([string]$Exe = 'target\release\fast-unsteady.exe')
# Disassembles the release binary (including faer + MKL) and fails if any fused multiply-add (or
# other FMA-family) instruction is present. The parity contract (specs P1-03/P1-05: HEC code has
# no FMA) needs every a - b*c to be a rounded multiply then a rounded subtract. Rust/LLVM never
# contract a*b+c without fast-math flags, default x86-64 has no FMA, and our faer build disables
# faer/std, faer/rayon, and private-gemm-x86 in favor of pure-Rust 0-FMA kernels (`faer_0fma`).
$ErrorActionPreference = 'Stop'
# The toolchain rust-toolchain.toml selects (llvm-tools is one of its components).
$sysroot = (& rustc --print sysroot).Trim()
$objdump = Join-Path $sysroot 'lib\rustlib\x86_64-pc-windows-msvc\bin\llvm-objdump.exe'
if (-not (Test-Path $objdump)) { throw "llvm-objdump not found; rustup component add llvm-tools" }
if (-not (Test-Path -LiteralPath $Exe -PathType Leaf)) { throw "binary not found: $Exe" }
$asm = & $objdump -d --no-show-raw-insn $Exe
if ($LASTEXITCODE -ne 0 -or -not ($asm | Select-String -Quiet -Pattern '^\s*[0-9a-fA-F]+:\s+\S')) {
    throw "no valid disassembly for $Exe"
}
$fma = $asm | Select-String -Pattern '\bv?fn?m(add|sub)(132|213|231)?[ps][sd]\b|\bvfmaddsub|\bvfmsubadd'
$mul = ($asm | Select-String -Pattern '\bv?mulss\b').Count
"instructions scanned: $($asm.Count); mulss: $mul; FMA-family: $($fma.Count)"
if ($fma.Count -gt 0) { $fma | Select-Object -First 10 | ForEach-Object { $_.Line }; exit 1 }
"no FMA instructions in $Exe"
