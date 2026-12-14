# Package the WL build artifact of one commit and print every SHA-256 to the job log.
#   pwsh harness/wl/package-binaries.ps1 -Src <commit checkout> -TestBuildJson <cargo --message-format=json>
#        -Lane <this workflow's checkout>
#        -Out <new folder> [-CacheHit <true|false|''>]
# Layout of -Out:
#   bin\fast-unsteady.exe                   release CLI (--features release)
#   bin\fast_unsteady_2d-lib-test.exe  the 2D crate's lib test binary (--features mkl-link), renamed
#   bin\tests\cli-<target>.exe          every CLI integration test executable (--features release), renamed;
#                                           BUILD-INFO says whether the commit honours FAST_UNSTEADY_BIN (#89)
#   bin\tests\2d-<target>.exe           the 2D crate's oracle integration tests named in harness/wl/oracle-tests.txt (--features mkl-link);
#   wl\run-tests.ps1                      the lane's test runner (WL-SKIP-CHECK: a skip is never a pass)
#   onemkl-runtime\                        mkl_*.dll, onemkl-manifest.json, LICENSE-oneMKL.txt: the oneMKL 2026.1.0 runtime set fetch-onemkl.py staged (SHA-256
#                                           checked from PyPI), the set release.yml ships beside the exe
#   harness\                                the commit's compare.py, q019-l1.ps1, check_intel_libm.ps1 and
#                                           requirements-ci.txt, when the commit has them
#   BUILD-INFO.json, SHA256SUMS
# Only our binaries, the pinned oneMKL runtime and text scripts: no HEC-RAS file, native, model data
# or libmmd.dll. Fails if any file outside that list would be packaged.
param(
    [Parameter(Mandatory)][string]$Src,
    [Parameter(Mandatory)][string]$TestBuildJson,
    [Parameter(Mandatory)][string]$Lane,
    [Parameter(Mandatory)][string]$Out,
    [string]$CacheHit = ''
)
$ErrorActionPreference = 'Stop'
function Sha([string]$p) { (Get-FileHash -Algorithm SHA256 -LiteralPath $p).Hash.ToLowerInvariant() }
if (Test-Path -LiteralPath $Out) { throw "Out exists: $Out" }
New-Item -ItemType Directory -Force "$Out\bin\tests", "$Out\onemkl-runtime", "$Out\harness", "$Out\wl" | Out-Null

$target = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { Join-Path $Src 'target' }
$cli = Join-Path $target 'release\fast-unsteady.exe'
if (!(Test-Path -LiteralPath $cli)) { throw "no CLI at $cli" }
Copy-Item -LiteralPath $cli -Destination "$Out\bin\fast-unsteady.exe"

# The test executable cargo reported for the 2D crate's lib target.
$testExe = $null
$cliTests = [ordered]@{}
$oracleTests = [ordered]@{}
$oracleWanted = @(Get-Content -LiteralPath (Join-Path $Lane 'harness\wl\oracle-tests.txt') | Where-Object { $_ -match '^\w+$' } |
    Where-Object { Test-Path -LiteralPath (Join-Path $Src "crates\fast-unsteady-2d\tests\$_.rs") })
foreach ($line in Get-Content -LiteralPath $TestBuildJson) {
    if ($line -notmatch '"reason":"compiler-artifact"') { continue }
    $m = $line | ConvertFrom-Json
    if ($m.target.name -eq 'fast_unsteady_2d' -and ('lib' -in $m.target.kind) -and $m.profile.test -and $m.executable) { $testExe = $m.executable }
    if ($m.manifest_path -match 'fast-unsteady-cli[\\/]Cargo\.toml$' -and ('test' -in $m.target.kind) -and $m.profile.test -and $m.executable) {
        $cliTests[$m.target.name] = $m.executable
    }
    if ($m.manifest_path -match 'fast-unsteady-2d[\\/]Cargo\.toml$' -and ('test' -in $m.target.kind) -and $m.profile.test -and $m.executable -and $m.target.name -in $oracleWanted) {
        $oracleTests[$m.target.name] = $m.executable
    }
}
if (!$testExe) { throw 'cargo did not report the 2D lib test executable' }
Copy-Item -LiteralPath $testExe -Destination "$Out\bin\fast_unsteady_2d-lib-test.exe"
if ($cliTests.Count -eq 0) { throw 'cargo did not report any CLI integration test executable' }
foreach ($k in $cliTests.Keys) { Copy-Item -LiteralPath $cliTests[$k] -Destination "$Out\bin\tests\cli-$k.exe" }
# Every listed oracle test the commit has must have been built; a missing one fails the packaging.
foreach ($k in $oracleWanted) { if (!$oracleTests.Contains($k)) { throw "cargo did not report the 2D oracle test executable $k" } }
foreach ($k in $oracleTests.Keys) { Copy-Item -LiteralPath $oracleTests[$k] -Destination "$Out\bin\tests\2d-$k.exe" }
Copy-Item -LiteralPath (Join-Path $Lane 'harness\wl\run-tests.ps1') -Destination "$Out\wl\run-tests.ps1"
# #89 adds FAST_UNSTEADY_BIN to the CLI tests' shared helper; without it the tests only find the CLI at this
# runner's build path.
$common = Join-Path $Src 'crates\fast-unsteady-cli\tests\common\mod.rs'
$binSupported = (Test-Path -LiteralPath $common) -and [bool](Select-String -LiteralPath $common -SimpleMatch 'FAST_UNSTEADY_BIN' -Quiet)

$runtime = Join-Path $Src 'build\onemkl\runtime'
Get-ChildItem -LiteralPath $runtime -File | ForEach-Object {
    if ($_.Name -notmatch '^mkl_.*\.dll$') { throw "unexpected file in the oneMKL runtime: $($_.Name)" }
    Copy-Item -LiteralPath $_.FullName -Destination "$Out\onemkl-runtime\"
}
foreach ($f in 'compare.py', 'q019-l1.ps1', 'check_intel_libm.ps1', 'requirements-ci.txt') {
    $p = Join-Path $Src "harness\$f"
    if (Test-Path -LiteralPath $p) { Copy-Item -LiteralPath $p -Destination "$Out\harness\$f" }
}
# fetch-onemkl.py's wheel and file SHA-256 record and the oneMKL licence travel with the runtime.
foreach ($f in 'onemkl-manifest.json', 'LICENSE-oneMKL.txt') {
    $p = Join-Path $Src "build\onemkl\$f"
    if (!(Test-Path -LiteralPath $p)) { throw "fetch-onemkl.py did not write $f" }
    Copy-Item -LiteralPath $p -Destination "$Out\onemkl-runtime\$f"
}

# Nothing but these kinds of file may leave the runner.
Get-ChildItem -LiteralPath $Out -Recurse -File | ForEach-Object {
    if ($_.Extension -notin '.exe', '.dll', '.py', '.ps1', '.txt', '.json' -or $_.Name -ieq 'libmmd.dll' -or ($_.Extension -eq '.dll' -and $_.Name -notmatch '^mkl_')) {
        throw "refusing to package $($_.FullName)"
    }
}
$lf = { param($p) $b = [IO.File]::ReadAllBytes($p); $t = [Text.Encoding]::UTF8.GetString($b) -replace "`r", ''
    $h = [Security.Cryptography.SHA256]::Create().ComputeHash([Text.Encoding]::UTF8.GetBytes($t)); -join ($h | ForEach-Object { $_.ToString('x2') }) }
$info = [ordered]@{
    schema = 'wl-binaries/v1'; commit = (git -C $Src rev-parse HEAD).Trim()
    run_id = $env:GITHUB_RUN_ID; run_attempt = $env:GITHUB_RUN_ATTEMPT; workflow_commit = $env:GITHUB_SHA
    runner = $env:RUNNER_NAME; rustc = ((rustc --version) -join ' '); build_seconds = $env:WL_BUILD_S; cache_hit = $CacheHit
    cli = [ordered]@{ path = 'bin/fast-unsteady.exe'; features = 'release'; sha256 = (Sha "$Out\bin\fast-unsteady.exe") }
    test_binary = [ordered]@{ path = 'bin/fast_unsteady_2d-lib-test.exe'; cargo_name = (Split-Path $testExe -Leaf)
        features = 'mkl-link (default features on)'; sha256 = (Sha "$Out\bin\fast_unsteady_2d-lib-test.exe") }
    fast_unsteady_bin_supported = $binSupported
    tests = @(@([ordered]@{ crate = 'fast-unsteady-2d'; target = 'fast_unsteady_2d (lib)'; path = 'bin/fast_unsteady_2d-lib-test.exe'
            sha256 = (Sha "$Out\bin\fast_unsteady_2d-lib-test.exe") }) + @($cliTests.Keys | ForEach-Object {
            [ordered]@{ crate = 'fast-unsteady-cli'; target = $_; path = "bin/tests/cli-$_.exe"; sha256 = (Sha "$Out\bin\tests\cli-$_.exe") } }) + @($oracleTests.Keys | ForEach-Object {
            [ordered]@{ crate = 'fast-unsteady-2d'; target = $_; path = "bin/tests/2d-$_.exe"; sha256 = (Sha "$Out\bin\tests\2d-$_.exe") } }))
    run_tests_ps1_sha256 = (Sha "$Out\wl\run-tests.ps1")
    compare_py_lf_sha256 = $(if (Test-Path "$Out\harness\compare.py") { & $lf "$Out\harness\compare.py" } else { $null })
}
$info | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath "$Out\BUILD-INFO.json" -Encoding utf8
$sums = Get-ChildItem -LiteralPath $Out -Recurse -File | Where-Object Name -ne 'SHA256SUMS' | Sort-Object FullName | ForEach-Object {
    "$(Sha $_.FullName)  $($_.FullName.Substring($Out.Length + 1).Replace('\', '/'))"
}
$sums | Set-Content -LiteralPath "$Out\SHA256SUMS" -Encoding ascii
Write-Host '--- SHA256SUMS'
$sums | ForEach-Object { Write-Host $_ }
Write-Host "SHA256SUMS sha256 $(Sha "$Out\SHA256SUMS")"
Get-Content -LiteralPath "$Out\BUILD-INFO.json" | Write-Host
