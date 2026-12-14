param([string]$Exe = 'target\release\fast-unsteady.exe')
# Disassembles the release binary and fails if any fused multiply-add (or other FMA-family)
# instruction is present. The parity contract (specs P1-03/P1-05: HEC code has no FMA) needs
# every a - b*c to be a rounded multiply then a rounded subtract. Rust/LLVM never contract
# a*b+c without fast-math flags and the default x86-64 target has no FMA, so this guards against
# someone adding -C target-cpu=native / target-feature=+fma or a mul_add call.
$ErrorActionPreference = 'Stop'
# The toolchain rust-toolchain.toml selects (llvm-tools is one of its components).
$sysroot = (& rustc --print sysroot).Trim()
$objdump = Join-Path $sysroot 'lib\rustlib\x86_64-pc-windows-msvc\bin\llvm-objdump.exe'
if (-not (Test-Path $objdump)) { throw "llvm-objdump not found; rustup component add llvm-tools" }
$asm = & $objdump -d --no-show-raw-insn $Exe
$fma = $asm | Select-String -Pattern '\bv?fn?m(add|sub)(132|213|231)?[ps][sd]\b|\bvfmaddsub|\bvfmsubadd'
$mul = ($asm | Select-String -Pattern '\bv?mulss\b').Count
"instructions scanned: $($asm.Count); mulss: $mul; FMA-family: $($fma.Count)"
if ($fma.Count -gt 0) { $fma | Select-Object -First 10 | ForEach-Object { $_.Line }; exit 1 }
"no FMA instructions in $Exe"
