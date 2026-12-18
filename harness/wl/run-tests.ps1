# WL test runner: run each expected test ALONE and never count a skip as a pass.
# Implements receipts/fun-int/WL-SKIP-CHECK.md (S0, sha256 9e89b5a3...): `cargo test` counts a test
# that prints a skip line and returns as passed, so this runner reads the test's own output.
#
#   powershell -NoProfile -File run-tests.ps1 -BinDir <unpacked wl-binaries artifact> -Plan <plan.json> -Out <new folder>
#   powershell -NoProfile -File run-tests.ps1 -BinDir <artifact> -Out <new folder> -SelfTest
#
# Plan (JSON): { "tests": [ { "exe": "bin/tests/cli-intel_libm.exe", "name": "<full test path>",
#                             "ignored": false, "expect": "pass" | "may-skip",
#                             "needs_cli": true, "env": { "VAR": "value" } } ] }
#   expect pass     : the test must print `test <name> ... ok`, end `test result: ok. 1 passed`, exit 0,
#                     and print no line matching skipp(ing|ed) (any case). A skip line FAILS the lane.
#   expect may-skip : a data-bound test whose variable is deliberately not set. It is reported as
#                     skipped (with its skip line) or passed; a failure still fails the lane. A
#                     may-skip test must not set a variable in "env" (a set variable means it must run).
#   needs_cli       : the test drives the CLI binary. FAST_UNSTEADY_BIN is set to the artifact's
#                     bin/fast-unsteady.exe. A build without FAST_UNSTEADY_BIN support (before #89)
#                     is refused with a clear message, because its tests would look for the CLI at the
#                     build machine's path.
# Hermetic: every FAST_UNSTEADY_* variable the plan entry does not set is removed for that test (and
# restored after), so an inherited variable can never make a may-skip test run on data the plan did
# not name. The removed names are recorded in results.json.
# Each test runs as: <exe> --exact <name> --nocapture --test-threads=1 [--ignored], through
# Start-Process with raw stdout/stderr files. Output: results.json, results.md, per-test logs, and
# exit 0 only when every test met its expectation. Runs on Windows PowerShell 5.1 and pwsh 7.
param(
    [Parameter(Mandatory)][string]$BinDir,
    [string]$Plan = '',
    [Parameter(Mandatory)][string]$Out,
    [switch]$SelfTest
)
$ErrorActionPreference = 'Stop'
$SkipPattern = '(?i)skipp(ing|ed)'

function Sha([string]$p) { (Get-FileHash -Algorithm SHA256 -LiteralPath $p).Hash.ToLowerInvariant() }

function Get-BuildInfo([string]$bin) {
    $p = Join-Path $bin 'BUILD-INFO.json'
    if (!(Test-Path -LiteralPath $p)) { throw "no BUILD-INFO.json in $bin" }
    Get-Content -LiteralPath $p -Raw | ConvertFrom-Json
}

# A CLI integration test may run away from its build folder only if the build honours FAST_UNSTEADY_BIN.
function Assert-CliOverride($info) {
    if ($info.fast_unsteady_bin_supported -ne $true) {
        throw ("this build (commit $($info.commit)) does not support FAST_UNSTEADY_BIN: it predates #89 " +
            "(crates/fast-unsteady-cli/tests/common/mod.rs has no FAST_UNSTEADY_BIN), so its CLI integration " +
            "tests would run the fast-unsteady binary at the build machine's path. Refusing to run them; " +
            "build a commit that contains #89.")
    }
}

# The part of a line that is test output, not libtest's own structure; only this is searched for a
# skip word. With --nocapture a test's first println lands on libtest's `test <name> ... ` line, so that
# prefix (which holds the test's name) and a trailing ok/FAILED/ignored are cut off, not the whole line.
function Get-TestText([string]$l) {
    if ($l -match '^running \d+ tests?$' -or $l -match '^test result: ') { return '' }
    $l = $l -replace '^test \S+ \.\.\. ?', ''
    ($l -replace '\s*\b(ok|FAILED|ignored)\s*$', '')
}

# Pure classification of one test's captured output (unit-tested by -SelfTest).
function Get-Verdict([string]$name, [string]$expect, [int]$exit, [string]$stdout, [string]$stderr) {
    $lines = @(($stdout -split "`r?`n") + ($stderr -split "`r?`n"))
    $skips = @($lines | Where-Object { (Get-TestText $_) -match $SkipPattern })
    $okLine = [regex]::IsMatch($stdout, "(?ms)^test $([regex]::Escape($name)) \.\.\. .*?\bok\s*$")
    $oneOk = $stdout -match '(?m)^test result: ok\. 1 passed; 0 failed'
    $ran = ($exit -eq 0) -and $okLine -and $oneOk
    $status = if (-not $ran) { 'failed' } elseif ($skips.Count) { 'skipped' } else { 'passed' }
    $met = switch ($expect) {
        'pass' { $status -eq 'passed' }
        'may-skip' { $status -in 'passed', 'skipped' }
        default { throw "unknown expect '$expect' for $name" }
    }
    $why = if ($status -eq 'failed') {
        "exit $exit; ok line $okLine; 'test result: ok. 1 passed' $oneOk"
    } elseif ($status -eq 'skipped' -and $expect -eq 'pass') { "expected to run but printed a skip line" } else { '' }
    [pscustomobject]@{ status = $status; met = [bool]$met; skip_lines = $skips; reason = $why }
}

function Invoke-Test($t, [string]$bin, [string]$dir, [int]$i, $info) {
    $exe = Join-Path $bin ($t.exe -replace '/', '\')
    if (!(Test-Path -LiteralPath $exe)) { throw "test executable not in the artifact: $($t.exe)" }
    if ($t.expect -eq 'may-skip' -and $t.env -and @($t.env.PSObject.Properties).Count) {
        throw "plan error: $($t.name) is may-skip but sets $(@($t.env.PSObject.Properties.Name) -join ', '); a set variable means it must run (expect pass)"
    }
    $saved = @{}
    $vars = @{}
    if ($t.env) { foreach ($p in $t.env.PSObject.Properties) { $vars[$p.Name] = "$($p.Value)" } }
    if ($t.needs_cli) {
        Assert-CliOverride $info
        $vars['FAST_UNSTEADY_BIN'] = (Join-Path $bin 'bin\fast-unsteady.exe')
    }
    # The mkl-link builds load the oneMKL runtime the artifact carries (release.yml ships it beside the exe).
    $mkl = Join-Path $bin 'onemkl-runtime'
    if (Test-Path -LiteralPath $mkl) { $vars['PATH'] = "$mkl;$env:PATH" }
    $cleared = @([Environment]::GetEnvironmentVariables().Keys | Where-Object { $_ -like 'FAST_UNSTEADY_*' -and -not $vars.ContainsKey($_) } | Sort-Object)
    foreach ($k in $cleared) { $saved[$k] = [Environment]::GetEnvironmentVariable($k); [Environment]::SetEnvironmentVariable($k, $null) }
    foreach ($k in $vars.Keys) { $saved[$k] = [Environment]::GetEnvironmentVariable($k); [Environment]::SetEnvironmentVariable($k, $vars[$k]) }
    $argList = @('--exact', $t.name, '--nocapture', '--test-threads=1')
    if ($t.ignored) { $argList += '--ignored' }
    $base = Join-Path $dir ('{0:D3}' -f $i)
    $t0 = Get-Date
    try {
        $p = Start-Process -FilePath $exe -ArgumentList $argList -NoNewWindow -PassThru -WorkingDirectory $dir `
            -RedirectStandardOutput "$base.out" -RedirectStandardError "$base.err"
        $null = $p.Handle
        $p.WaitForExit()
        $exit = $p.ExitCode
    } finally {
        foreach ($k in $saved.Keys) { [Environment]::SetEnvironmentVariable($k, $saved[$k]) }
    }
    $so = [IO.File]::ReadAllText("$base.out"); $se = [IO.File]::ReadAllText("$base.err")
    $v = Get-Verdict $t.name $t.expect $exit $so $se
    [pscustomobject][ordered]@{
        n = $i; name = $t.name; exe = $t.exe; exe_sha256 = (Sha $exe); ignored = [bool]$t.ignored; expect = $t.expect
        env = $(($vars.Keys | Where-Object { $_ -ne 'PATH' } | ForEach-Object { @{ $_ = $vars[$_] } })); path_prepended = $(if ($vars.PATH) { 'onemkl-runtime' } else { $null }); cleared_env = $cleared; status = $v.status; met = $v.met; reason = $v.reason; skip_lines = @($v.skip_lines); exit = $exit
        seconds = [math]::Round(((Get-Date) - $t0).TotalSeconds, 2)
        stdout = "$('{0:D3}' -f $i).out"; stdout_sha256 = (Sha "$base.out"); stderr = "$('{0:D3}' -f $i).err"; stderr_sha256 = (Sha "$base.err")
    }
}

function Invoke-Plan($tests, [string]$bin, [string]$dir) {
    $info = Get-BuildInfo $bin
    New-Item -ItemType Directory -Force $dir | Out-Null
    $rows = @(); $i = 0
    foreach ($t in $tests) { $i++; $rows += Invoke-Test $t $bin $dir $i $info }
    $ok = @($rows | Where-Object { -not $_.met }).Count -eq 0
    $sum = [ordered]@{
        schema = 'wl-test-run/v1'; commit = $info.commit; ci_run_id = $info.run_id; verdict = $(if ($ok) { 'pass' } else { 'fail' })
        passed = @($rows | Where-Object status -eq 'passed').Count; skipped = @($rows | Where-Object status -eq 'skipped').Count
        failed = @($rows | Where-Object status -eq 'failed').Count
        skipped_tests = @($rows | Where-Object status -eq 'skipped' | ForEach-Object { $_.name })
        not_met = @($rows | Where-Object { -not $_.met } | ForEach-Object { "$($_.name): $($_.status) ($($_.reason))" })
        skip_pattern = $SkipPattern; runner_sha256 = (Sha $PSCommandPath); tests = $rows
    }
    $sum | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $dir 'results.json') -Encoding utf8
    $md = @("### WL tests: $($sum.verdict) ($($sum.passed) passed, $($sum.skipped) skipped, $($sum.failed) failed) on $($info.commit)", '',
        '| # | test | expect | status | met | skip line / reason |', '|---|---|---|---|---|---|')
    foreach ($r in $rows) { $md += "| $($r.n) | ``$($r.name)`` | $($r.expect) | **$($r.status)** | $($r.met) | $((@($r.skip_lines) + @($r.reason) | Where-Object { $_ }) -join '; ') |" }
    $md | Set-Content -LiteralPath (Join-Path $dir 'results.md') -Encoding utf8
    $md | ForEach-Object { Write-Host $_ }
    return $sum
}

if (Test-Path -LiteralPath $Out) { throw "Out exists: $Out" }
New-Item -ItemType Directory -Force $Out | Out-Null

if (-not $SelfTest) {
    if (!$Plan) { throw 'give -Plan or -SelfTest' }
    $p = Get-Content -LiteralPath $Plan -Raw | ConvertFrom-Json
    $s = Invoke-Plan @($p.tests) $BinDir $Out
    if ($s.verdict -ne 'pass') { Write-Host "LANE FAIL: $($s.not_met -join ' | ')"; exit 1 }
    exit 0
}

# ---------------- self-test: the runner must fail a known skip and pass a real pass ----------------
$checks = @()
function Check([string]$what, [bool]$good) { $script:checks += [pscustomobject]@{ check = $what; ok = $good }; Write-Host "SELFTEST $(if ($good) {'ok  '} else {'FAIL'}) $what" }

# 1. Classifier, on fixed text (no executable).
$okOut = "`nrunning 1 test`ntest a::b ... ok`n`ntest result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 9 filtered out; finished in 0.00s`n"
Check 'classifier: clean pass is passed' ((Get-Verdict 'a::b' 'pass' 0 $okOut '').status -eq 'passed')
Check 'classifier: "skipping x: set VAR" under expect pass fails' (-not (Get-Verdict 'a::b' 'pass' 0 $okOut "skipping the listed compiled bundles: set FAST_UNSTEADY_CAPS_SOLVE_BUNDLES`n").met)
Check 'classifier: "skipped: <dll> is not present" under expect pass fails' (-not (Get-Verdict 'a::b' 'pass' 0 $okOut "skipped: C:\x\libmmd.dll is not present`n").met)
Check 'classifier: "SKIPPED (...)" in any case fails' (-not (Get-Verdict 'a::b' 'pass' 0 $okOut "tag: SKIPPED (no data)`n").met)
Check 'classifier: a skip under may-skip is reported skipped and met' ((Get-Verdict 'a::b' 'may-skip' 0 $okOut "skipping y: set V`n") | ForEach-Object { $_.status -eq 'skipped' -and $_.met })
Check 'classifier: 0 tests matched fails' (-not (Get-Verdict 'a::b' 'pass' 0 "`nrunning 0 tests`n`ntest result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 9 filtered out`n" '').met)
Check 'classifier: non-zero exit fails' (-not (Get-Verdict 'a::b' 'may-skip' 101 $okOut '').met)
Check 'classifier: a test named *skipping* is not a skip by its name' ((Get-Verdict 'a::skipping_case' 'pass' 0 ($okOut -replace 'a::b', 'a::skipping_case') '').status -eq 'passed')
Check 'classifier: a skip line on libtest''s "test x ... " line (--nocapture) fails' (-not (Get-Verdict 'a::b' 'pass' 0 "`nrunning 1 test`ntest a::b ... skipping z: set V`nok`n`ntest result: ok. 1 passed; 0 failed;`n" '').met)
Check 'classifier: test output interleaved before "ok" still passes' ((Get-Verdict 'a::b' 'pass' 0 "`nrunning 1 test`ntest a::b ... loaded 3 rows`nok`n`ntest result: ok. 1 passed; 0 failed;`n" '').status -eq 'passed')
# 2. FAST_UNSTEADY_BIN guard, both ways.
$threw = $false; try { Assert-CliOverride ([pscustomobject]@{ commit = 'x'; fast_unsteady_bin_supported = $false }) } catch { $threw = $_.Exception.Message -match 'does not support FAST_UNSTEADY_BIN' }
Check 'guard: a build without FAST_UNSTEADY_BIN is refused with a clear message' $threw
$threw = $false; try { Assert-CliOverride ([pscustomobject]@{ commit = 'x'; fast_unsteady_bin_supported = $true }) } catch { $threw = $true }
Check 'guard: a build with FAST_UNSTEADY_BIN is accepted' (-not $threw)

# 3. Real executables from this artifact: the 2D lib test binary is in every WL build.
$lib = 'bin/fast_unsteady_2d-lib-test.exe'
$missingDll = Join-Path ([IO.Path]::GetTempPath()) "wl-selftest-no-such-libmmd-$PID.dll"
$skipCase = [pscustomobject]@{ exe = $lib; name = 'native_pow::tests::hec_ras_libmmd_exports_both_functions'; ignored = $false; expect = 'pass'; needs_cli = $false
    env = [pscustomobject]@{ FAST_UNSTEADY_INTEL_LIBM = $missingDll } }
$passCase = [pscustomobject]@{ exe = $lib; name = 'native_pow::tests::unset_or_missing_library_selects_rust'; ignored = $false; expect = 'pass'; needs_cli = $false; env = $null }
$noneCase = [pscustomobject]@{ exe = $lib; name = 'native_pow::tests::no_such_test_wl_selftest'; ignored = $false; expect = 'pass'; needs_cli = $false; env = $null }
$s1 = Invoke-Plan @($skipCase) $BinDir (Join-Path $Out 'known-skip')
Check 'real: known skip (libmmd absent) under expect pass FAILS the run' ($s1.verdict -eq 'fail' -and $s1.tests[0].status -eq 'skipped' -and $s1.skipped_tests -contains $skipCase.name)
$s2 = Invoke-Plan @($passCase) $BinDir (Join-Path $Out 'real-pass')
Check 'real: a real pass PASSES the run' ($s2.verdict -eq 'pass' -and $s2.tests[0].status -eq 'passed')
# An inherited FAST_UNSTEADY_INTEL_LIBM pointing at a missing DLL must be removed: the test then
# reads its default path. Absent on CI (skip), present on the Windows libm host (pass); either way the inherited
# value must not appear in its output and the variable must be listed as cleared.
[Environment]::SetEnvironmentVariable('FAST_UNSTEADY_INTEL_LIBM', $missingDll)
try { $s5 = Invoke-Plan @([pscustomobject]@{ exe = $lib; name = $skipCase.name; ignored = $false; expect = 'may-skip'; needs_cli = $false; env = $null }) $BinDir (Join-Path $Out 'hermetic') }
finally { [Environment]::SetEnvironmentVariable('FAST_UNSTEADY_INTEL_LIBM', $null) }
$h = $s5.tests[0]; $hOut = [IO.File]::ReadAllText((Join-Path $Out "hermetic\$($h.stdout)")) + [IO.File]::ReadAllText((Join-Path $Out "hermetic\$($h.stderr)"))
Check 'real: an inherited FAST_UNSTEADY_* variable is removed for a test that does not set it' ($h.met -and (@($h.cleared_env) -contains 'FAST_UNSTEADY_INTEL_LIBM') -and -not $hOut.Contains($missingDll))
$s3 = Invoke-Plan @($noneCase) $BinDir (Join-Path $Out 'no-match')
Check 'real: a name that matches no test FAILS the run' ($s3.verdict -eq 'fail' -and $s3.tests[0].status -eq 'failed')
# 4. The CLI integration tests, if this build has them, with FAST_UNSTEADY_BIN pointing at the artifact's CLI.
$info = Get-BuildInfo $BinDir
$cliBin = @($info.tests | Where-Object { $_.target -eq 'cli_binary_path' })
if ($info.fast_unsteady_bin_supported -eq $true) {
    Check 'real: a build with FAST_UNSTEADY_BIN ships the cli_binary_path tests' ($cliBin.Count -eq 1)
    if ($cliBin.Count) {
        $exists = [pscustomobject]@{ exe = $cliBin[0].path; name = 'the_cli_binary_exists'; ignored = $false; expect = 'pass'; needs_cli = $true; env = $null }
        $s4 = Invoke-Plan @($exists) $BinDir (Join-Path $Out 'cli-bin')
        Check 'real: the_cli_binary_exists passes with FAST_UNSTEADY_BIN = the artifact CLI' ($s4.verdict -eq 'pass')
    }
} else {
    $threw = $false
    try { Invoke-Plan @([pscustomobject]@{ exe = $lib; name = 'x'; ignored = $false; expect = 'pass'; needs_cli = $true; env = $null }) $BinDir (Join-Path $Out 'cli-guard') | Out-Null }
    catch { $threw = $_.Exception.Message -match 'does not support FAST_UNSTEADY_BIN' }
    Check "real: this build ($($info.commit.Substring(0,8))) has no FAST_UNSTEADY_BIN, and a needs_cli test is refused" $threw
}
$bad = @($checks | Where-Object { -not $_.ok })
$checks | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $Out 'selftest.json') -Encoding utf8
Write-Host "SELFTEST $(if ($bad.Count) { 'FAILED' } else { 'PASSED' }): $($checks.Count - $bad.Count)/$($checks.Count) checks"
if ($bad.Count) { exit 1 }
exit 0
