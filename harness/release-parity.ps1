# Release fixture gates and CLI parity matrix (Windows).
#   pwsh harness/release-parity.ps1 -OracleRoot <retained native references, read-only>
#        -WorkRoot <local scratch folder> [-OneMklRoot <local oneMKL folder>]
#        -OutRoot <output folder> [-IntelLibm <HEC-RAS 7.0.2 x64\libmmd.dll>] [-Only <regex>]
# Set CARGO_TARGET_DIR to the isolated target for this checkout. With no override,
# the launcher uses WorkRoot\target. OneMklRoot defaults to FU_ONEMKL or WorkRoot\onemkl.
# The oracle tree keeps the layout of the qualification work folders (baselines, p3, p4a\runs,
# p4b, corpus-sciencebase). Nothing is written under OracleRoot. One release binary (oneMKL
# sequential layer + faer); MKL rows use --solver mkl (the default), faer rows --solver faer.
# -Only takes a regex of group names (gates|dw|swe|fv|fd|sb|nothreads).
# Every CLI solve and 2D fixture oracle runs with FAST_UNSTEADY_REQUIRE_INTEL_LIBM=1, so a row
# whose Intel libm did not load is refused instead of silently using Rust math (docs/libm.md).
# Compare the result trees of two runs with harness/tree_compare.py <reference run> <candidate run>
# <report.json>: every HDF must be bytes-identical or bitwise apart from the volatile
# `Engine wall time (s):` line of the compute-message text.
param(
    [Parameter(Mandatory)][string]$OracleRoot,
    [Parameter(Mandatory)][string]$WorkRoot,
    [Parameter(Mandatory)][string]$OutRoot,
    [string]$IntelLibm = 'C:\Program Files (x86)\HEC\HEC-RAS\7.0.2\x64\libmmd.dll',
    [string]$Only = '',
    [string]$Run = (Get-Date -Format 'yyyyMMdd-HHmmss'),
    [string]$OneMklRoot = $env:FU_ONEMKL
)
$ErrorActionPreference = 'Continue'
$repoRoot = Split-Path $PSScriptRoot -Parent
$callerPath = $ExecutionContext.SessionState.Path
$R = $callerPath.GetUnresolvedProviderPathFromPSPath($OracleRoot)
$W = $callerPath.GetUnresolvedProviderPathFromPSPath($WorkRoot)
$RUN = $Run
$P = Join-Path ($callerPath.GetUnresolvedProviderPathFromPSPath($OutRoot)) $RUN
New-Item -ItemType Directory -Force $P, "$P\oracle", "$P\gates" | Out-Null
$status = "$P\status.txt"
if ($env:CARGO_TARGET_DIR) {
    $env:CARGO_TARGET_DIR = [IO.Path]::GetFullPath($env:CARGO_TARGET_DIR, $repoRoot)
} else {
    $env:CARGO_TARGET_DIR = Join-Path $W 'target'
}
if (!$OneMklRoot) { $OneMklRoot = Join-Path $W 'onemkl' }
$mklRoot = Get-Item -LiteralPath $OneMklRoot -ErrorAction Stop
if ($mklRoot.LinkTarget) {
    # Read the link metadata without traversing the mount point.
    $oneMklPath = [IO.Path]::GetFullPath($mklRoot.LinkTarget, $mklRoot.Parent.FullName)
    $mklRoot = Get-Item -LiteralPath $oneMklPath -ErrorAction Stop
}
if (!$mklRoot.PSIsContainer -or ($mklRoot.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
    throw 'Set OneMklRoot to the direct local oneMKL directory.'
}
$mklRuntime = Join-Path $mklRoot.FullName 'runtime'
$mklLib = Join-Path $mklRoot.FullName 'lib'
$env:CARGO_TERM_COLOR = 'never'
$env:RAYON_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PATH = "$mklRuntime;$env:PATH"
$env:LIB = "$mklLib;$env:LIB"
$env:MKL_NUM_THREADS = '1'; $env:OMP_NUM_THREADS = '1'; $env:MKL_DYNAMIC = 'FALSE'
$env:FAST_UNSTEADY_INTEL_LIBM = $IntelLibm
$env:FAST_UNSTEADY_REQUIRE_INTEL_LIBM = '1'
$channel = Select-String -LiteralPath (Join-Path $repoRoot 'rust-toolchain.toml') -Pattern '^\s*channel\s*=\s*"([^"]+)"'
if (!$channel) { throw 'No pinned channel in rust-toolchain.toml' }
$TC = $channel.Matches[0].Groups[1].Value
$PY = 'python'
$PK = 'ras-commander-fast-unsteady'
Set-Location -LiteralPath $repoRoot
"parity on $(git rev-parse HEAD) run $RUN start $(Get-Date -Format o) only=$Only" | Add-Content $status
function Note($m) { $m | Add-Content $status }
Note "BUILD CONFIG toolchain=$TC target=$env:CARGO_TARGET_DIR oneMKL=$($mklRoot.FullName)"
$only = $Only
function Want($g) { return (-not $only) -or ($g -match $only) }

# Fixture variables that the verified copy can serve (p3, p4a\runs, p4b, baselines).
$P3 = "$R\p3"; $A = "$R\p4a"; $B = "$R\p4b"; $D3 = "$R\p3\round3\derived"
$env:FAST_UNSTEADY_Q1D_FULL_CAPTURE = "$P3\round2\windows-capture\captures"
$env:FAST_UNSTEADY_Q1D_JH_HDF = "$P3\bundles\JH_p04_fv\win702\bundle\JunctionHydraulics.p04.tmp.hdf"
$env:FAST_UNSTEADY_Q1D_JH_ORACLE = "$R\baselines\JH_p04_fv\c1a\JunctionHydraulics.p04.hdf"
$env:FAST_UNSTEADY_Q1D_3R_HDF = "$P3\bundles\3R_p02_fv\win702\bundle\3ReachUnsteady.p02.tmp.hdf"
$env:FAST_UNSTEADY_Q1D_3R_ORACLE = "$R\baselines\3R_p02_fv\c1a\3ReachUnsteady.p02.hdf"
$env:FAST_UNSTEADY_Q1D_MIXED_BUNDLE = "$D3\Mixed_p02_fv\bundle\MixedFlow.p02.tmp.hdf"
$env:FAST_UNSTEADY_Q1D_MIXED_ORACLE = "$D3\Mixed_p02_fv\c1a\MixedFlow.p02.hdf"
$env:FAST_UNSTEADY_Q1D_MIXED_CAPTURES = "$P3\round4\mixed\captures"
$env:FAST_UNSTEADY_BE_MESH_LINK_CASES = "$A\runs\r6"
$env:FAST_UNSTEADY_BE19_HDF = "$A\runs\BE_p19_no_breach\native_c1\BaldEagleDamBrk.p19.hdf"
$env:FAST_UNSTEADY_CHIPPEWA_BUNDLE = "$A\runs\Chippewa_p02\preprocess\bundle\Chippewa_2D.p02.tmp.hdf"
$env:FAST_UNSTEADY_BE19_STORAGE_BUNDLE = "$A\runs\BE_p19_no_breach\presolve_r4\BaldEagleDamBrk.p19.tmp.hdf"
$env:FAST_UNSTEADY_BE19_STORAGE_NATIVE = "$A\runs\BE_p19_no_breach\native_c1\BaldEagleDamBrk.p19.hdf"
$env:FAST_UNSTEADY_2D_GEOMETRY = "$R\baselines\BE_p19\c1a\BaldEagleDamBrk.p19.hdf"
$env:FAST_UNSTEADY_2D_GEOM = $env:FAST_UNSTEADY_2D_GEOMETRY
# P1 and P2 fixtures, the FD PARDISO/LPI variants, FV and DW captures.
$I = "$R\icwork\runs"
$env:FAST_UNSTEADY_JH_BUNDLE = "$R\p1work\bundles\JH_p04\cap2\bundle\JunctionHydraulics.p04.tmp.hdf"
$env:FAST_UNSTEADY_JH_ORACLE = "$R\baselines\JH_p04\c1a\JunctionHydraulics.p04.hdf"
$env:FAST_UNSTEADY_3R_BUNDLE = "$R\p1work\bundles\3R_p02\cap2\bundle\3ReachUnsteady.p02.tmp.hdf"
$env:FAST_UNSTEADY_3R_ORACLE = "$R\baselines\3R_p02\c1a\3ReachUnsteady.p02.hdf"
$env:FAST_UNSTEADY_JH03_BUNDLE = "$I\JH_p03\n1\bundle\JunctionHydraulics.p03.tmp.hdf"
$env:FAST_UNSTEADY_JH03_ORACLE = "$I\JH_p03\n1\run_project\JunctionHydraulics.p03.hdf"
$env:FAST_UNSTEADY_J03L_BUNDLE = "$I\J03L_p03\n1\bundle\JunctionHydraulics.p03.tmp.hdf"
$env:FAST_UNSTEADY_J03L_ORACLE = "$I\J03L_p03\n1\run_project\JunctionHydraulics.p03.hdf"
$env:FAST_UNSTEADY_CAPTURES = "$R\p1work\fixtures"
$env:FAST_UNSTEADY_VARIANT_ROOT = "$R\p1bcperf\variants"
$env:FAST_UNSTEADY_CONTROL_FIXTURES = "$R\p2c"
$env:FAST_UNSTEADY_STRUCTURE_FIXTURES = "$R\p2b"
$env:FAST_UNSTEADY_MIXED_STORAGE_FIXTURES = "$R\p2net"
$env:FAST_UNSTEADY_NAV_FIXTURES = "$R\integration-3"
$env:FAST_UNSTEADY_RULE_FIXTURES = "$R\integration-3"
$env:FAST_UNSTEADY_Q1D_CAPTURES = "$R\pardiso\captures"
$env:FAST_UNSTEADY_DW_CAPTURE = "$R\p4a\captures\Chippewa_p02\r2-init"

function Cargo([string]$label, [string[]]$a, [string]$dir) {
    $log = "$dir\$label.log"
    $t0 = Get-Date
    & rustup run $TC cargo @a *> $log
    $rc = $LASTEXITCODE
    $res = (Get-Content $log | Select-String '^test result' | % { $_.Line -replace 'test result: ','' -replace '; finished in.*','' }) -join ' | '
    Note ("CARGO|{0}|rc={1}|{2}s|{3}" -f $label, $rc, [int]((Get-Date) - $t0).TotalSeconds, $res)
    if ($rc) { Get-Content $log | Select-String 'FAILED|panicked|^error' | Select -First 10 | % { Note "  $($_.Line)" } }
}

function Compare-Files([string]$label, [string]$baseline, [string]$candidate, [string]$dir) {
    & $PY harness/compare.py --baseline $baseline --candidate $candidate --out-dir $dir --label $label *> "$dir.compare.log"
    if (-not (Test-Path "$dir/report.json")) { Note "CMP|$label|compare failed|$dir"; return }
    $j = Get-Content "$dir/report.json" -Raw | ConvertFrom-Json
    $attrs = @($j.summary_attrs | ? { -not $_.volatile }); $ab = @($attrs | ? { $_.bitwise }).Count
    $diff = (@($j.datasets | ? { -not $_.bitwise } | % { $_.path -replace '.*Output Blocks/','' }) | Select -First 5) -join '; '
    Note ("CMP|{0}|{1}|{2}/{3}|attrs {4}/{5}|wse={6}|nonbitwise: {7}" -f $label, $j.verdict, $j.counts.bitwise, $j.counts.baseline_datasets, $ab, $attrs.Count, $j.l2.metrics.wse.max_abs, $diff)
}

# Executables are not run from network shares (Windows refuses them); keep the binary local.
$EXE = Join-Path $W "bin\fast-unsteady-$RUN.exe"
New-Item -ItemType Directory -Force (Split-Path $EXE) | Out-Null
function Solve([string]$id, [string]$bundle, [string[]]$more) {
    $o = "$P\$id"; New-Item -ItemType Directory -Force $o | Out-Null
    $cand = "$o\candidate.hdf"; Remove-Item $cand -ErrorAction SilentlyContinue
    $t0 = Get-Date
    & $EXE solve $bundle --out $cand --require-intel-libm @more *> "$o\solve.txt"
    $rc = $LASTEXITCODE
    $s = ((Get-Date) - $t0).TotalSeconds
    try { $j = Get-Content "$o\solve.txt" -Raw | ConvertFrom-Json; $run = "route=$($j.engine_report.route) solver=$($j.engine_report.solver) linear=$($j.engine_report.linear_solver) run_s=$([math]::Round([double]$j.engine_report.run_s,3)) verdict=$($j.verdict)" } catch { $run = 'unparsed' }
    # Exit 4 is "completed with omitted outputs" (docs/omitted-outputs.md): the results HDF is
    # written and compared exactly as for exit 0. Any other nonzero code is a failure. Every
    # record with an entry exits 4; the entries are listed whenever the receipt has any.
    $omitted = ''
    if (@(0, 4) -contains $rc -and $j -and @($j.omitted_outputs.entries).Count -gt 0) {
        try { $omitted = "|omitted=" + (@($j.omitted_outputs.entries | % { $_.output }) -join ',') } catch { $omitted = '|omitted=unparsed' }
    }
    $verdictRc = if (@(0, 4) -contains $rc) { 'accepted' } else { 'UNEXPECTED-EXIT' }
    Note ("SOLVE|{0}|rc={1}|{2}|wall_s={3}|{4}{5}" -f $id, $rc, $verdictRc, [math]::Round($s, 3), $run, $omitted)
    return $cand
}

# --- Build the release binary from HEAD.
& rustup run $TC cargo build --locked --release -j 2 -p "$PK-cli" --features release *> "$P\build.log"
Note "BUILD rc=$LASTEXITCODE"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$builtExe = Join-Path $env:CARGO_TARGET_DIR 'release\fast-unsteady.exe'
Copy-Item -LiteralPath $builtExe -Destination $EXE -Force -ErrorAction Stop
Note ("BIN sha256={0}" -f (Get-FileHash -LiteralPath $EXE -ErrorAction Stop).Hash)

# --- Fixture-dependent workspace gates (tests whose fixtures are not in the copy skip).
if (Want 'gates') {
    Cargo 'test-workspace' @('test','--locked','--release','-j','2','--workspace','--','--test-threads=1') "$P\gates"
    Cargo 'test-workspace-mkl-link' @('test','--locked','--release','-j','2','--workspace','--features','mkl-link','--','--test-threads=1') "$P\gates"
    Cargo 'test-workspace-faer' @('test','--locked','--release','-j','2','--workspace','--features','faer','--','--test-threads=1') "$P\gates"
    Cargo 'test-workspace-faer-mkl-link' @('test','--locked','--release','-j','2','--workspace','--features','faer,mkl-link','--','--test-threads=1') "$P\gates"
}

$mklTest = @('test','--locked','-j','2','--release','-p',"$PK-2d",'--features','mkl-link')

if (Want 'dw') {
    $cases = @(
        @('dw-chippewa', "$A\runs\Chippewa_p02\preprocess\bundle\Chippewa_2D.p02.tmp.hdf", "$A\runs\Chippewa_p02\c1\Chippewa_2D.p02.hdf", "$P\oracle\dw-chippewa.p02.hdf"),
        @('dw-be19', "$A\runs\BE_p19_no_breach\presolve_r4\BaldEagleDamBrk.p19.tmp.hdf", "$A\runs\BE_p19_no_breach\native_c1\BaldEagleDamBrk.p19.hdf", "$P\oracle\dw-be19.p19.hdf"),
        @('dw-mu03', "$A\runs\r6\MU03\pre\Muncie.p03.tmp.hdf", "$A\runs\r6\MU03\c1\Muncie.p03.hdf", "$P\oracle\muncie\Muncie.p03.hdf"),
        @('dw-mu04', "$A\runs\r6\MU04\pre\Muncie.p04.tmp.hdf", "$A\runs\r6\MU04\c1\Muncie.p04.hdf", "$P\oracle\muncie\Muncie.p04.hdf"),
        @('dw-mu03active', "$A\runs\r7\MU03active\pre\Muncie.p03.tmp.hdf", "$A\runs\r7\MU03active\c1\Muncie.p03.hdf", "$P\oracle\muncie\Muncie-active.p03.hdf"),
        @('dw-mu03i3', "$A\runs\r8\MU03i3\pre\Muncie.p03.tmp.hdf", "$A\runs\r8\MU03i3\c1\Muncie.p03.hdf", "$P\oracle\muncie\MU03i3.hdf"),
        @('dw-mu03i3tight', "$A\runs\r8\MU03i3Tight\source\Muncie.p03.tmp.hdf", "$A\runs\r14\MU03i3TightWin\c1\Muncie.p03.hdf", "$P\oracle\muncie\MU03i3Tight.hdf"),
        @('dw-be18', "$A\runs\r6\BE18\pre\BaldEagleDamBrk.p18.tmp.hdf", "$A\runs\r6\BE18\c1\BaldEagleDamBrk.p18.hdf", "$P\oracle\dw-be18.p18.hdf"))
    foreach ($c in $cases) {
        $id, $bundle, $native, $oracle = $c
        $cand = Solve $id $bundle @('--solver','mkl')
        Compare-Files "CLI $id vs native" $native $cand "$P\$id\cmp-native"
    }
    $env:FAST_UNSTEADY_DW_TRIAL_BACKEND = 'mkl'
    $env:FAST_UNSTEADY_DW_TRIAL_BUNDLE = $cases[0][1]; $env:FAST_UNSTEADY_DW_TRIAL_NATIVE = $cases[0][2]
    $env:FAST_UNSTEADY_DW_TRIAL_HOURS = '816'; $env:FAST_UNSTEADY_DW_TRIAL_WSE_TOL_FT = '0'
    $env:FAST_UNSTEADY_DW_TRIAL_VELOCITY_BITWISE = '1'; $env:FAST_UNSTEADY_DW_TRIAL_OUT = $cases[0][3]
    Cargo 'dw-chippewa' ($mklTest + @('--test','dw_trial','--','--nocapture','--test-threads=1')) "$P\oracle"
    Get-ChildItem Env:FAST_UNSTEADY_DW_TRIAL_* | % { Remove-Item "Env:$($_.Name)" }
    $env:FAST_UNSTEADY_BE19_STORAGE_REQUIRE_L2 = '1'; $env:FAST_UNSTEADY_BE19_STORAGE_REQUIRE_BITWISE_GATE = '1'
    $env:FAST_UNSTEADY_BE19_STORAGE_OUT = $cases[1][3]; $env:FAST_UNSTEADY_DW_TRIAL_BACKEND = 'mkl'
    Cargo 'dw-be19' ($mklTest + @('--test','pool_connection_oracle','--','--nocapture','--test-threads=1')) "$P\oracle"
    Remove-Item Env:FAST_UNSTEADY_BE19_STORAGE_REQUIRE_L2, Env:FAST_UNSTEADY_BE19_STORAGE_REQUIRE_BITWISE_GATE, Env:FAST_UNSTEADY_BE19_STORAGE_OUT, Env:FAST_UNSTEADY_DW_TRIAL_BACKEND
    New-Item -ItemType Directory -Force "$P\oracle\muncie" | Out-Null
    $env:FAST_UNSTEADY_MUNCIE_CASES = "$A\runs\r6"; $env:FAST_UNSTEADY_MUNCIE_ACTIVE = "$A\runs\r7\MU03active"
    $env:FAST_UNSTEADY_MUNCIE_ITERATIVE = "$A\runs\r8"; $env:FAST_UNSTEADY_MUNCIE_OUTPUT_DIR = "$P\oracle\muncie"
    Cargo 'dw-muncie' ($mklTest + @('--test','lateral_coupling_oracle','--','--nocapture','--test-threads=1')) "$P\oracle"
    Remove-Item Env:FAST_UNSTEADY_MUNCIE_CASES, Env:FAST_UNSTEADY_MUNCIE_ACTIVE, Env:FAST_UNSTEADY_MUNCIE_ITERATIVE, Env:FAST_UNSTEADY_MUNCIE_OUTPUT_DIR
    $env:FAST_UNSTEADY_DW_TRIAL_BACKEND = 'mkl'; $env:FAST_UNSTEADY_BE18_OUT = $cases[7][3]
    Cargo 'dw-be18' ($mklTest + @('--test','mesh_link_oracle','--','--nocapture','--test-threads=1')) "$P\oracle"
    Remove-Item Env:FAST_UNSTEADY_DW_TRIAL_BACKEND, Env:FAST_UNSTEADY_BE18_OUT
    foreach ($c in $cases) {
        $id, $bundle, $native, $oracle = $c
        if (Test-Path $oracle) {
            Compare-Files "ORACLE $id vs native" $native $oracle "$P\$id\oracle-native"
            Compare-Files "CLI $id vs oracle" $oracle "$P\$id\candidate.hdf" "$P\$id\cmp-oracle"
        } else { Note "CMP|ORACLE $id|no oracle output" }
    }
}

if (Want 'swe') {
    $cases = @(
        @('swe-chippewa', "$B\captures\Chippewa_p02_swe\full1\bundle\Chippewa_2D.p02.tmp.hdf", "$B\runs\Chippewa_p02_swe\native1\Chippewa_2D.p02.hdf", "$P\oracle\swe-chippewa.p02.hdf"),
        @('swe-be19', "$B\runs\BE19_swe\pre\BaldEagleDamBrk.p19.tmp.hdf", "$B\runs\BE19_swe\c1\BaldEagleDamBrk.p19.hdf", "$P\oracle\swe-be19.p19.hdf"))
    foreach ($c in $cases) {
        $id, $bundle, $native, $oracle = $c
        $cand = Solve $id $bundle @('--solver','mkl')
        Compare-Files "CLI $id vs native" $native $cand "$P\$id\cmp-native"
    }
    $env:FAST_UNSTEADY_SWE_TRIAL_BUNDLE = $cases[0][1]; $env:FAST_UNSTEADY_SWE_TRIAL_NATIVE = $cases[0][2]
    $env:FAST_UNSTEADY_SWE_TRIAL_OUT = $cases[0][3]; $env:FAST_UNSTEADY_SWE_TRIAL_BACKEND = 'mkl'
    Cargo 'swe-chippewa' ($mklTest + @('--test','swe_trial','--','--nocapture','--test-threads=1')) "$P\oracle"
    $env:FAST_UNSTEADY_BE19_SWE_BUNDLE = $cases[1][1]; $env:FAST_UNSTEADY_BE19_SWE_NATIVE = $cases[1][2]; $env:FAST_UNSTEADY_BE19_SWE_OUT = $cases[1][3]
    $saveB = $env:FAST_UNSTEADY_BE19_STORAGE_BUNDLE; $saveN = $env:FAST_UNSTEADY_BE19_STORAGE_NATIVE
    $env:FAST_UNSTEADY_BE19_STORAGE_BUNDLE = $cases[1][1]; $env:FAST_UNSTEADY_BE19_STORAGE_NATIVE = $cases[1][2]
    Cargo 'swe-be19' ($mklTest + @('--test','p19_swe_oracle','--','--nocapture','--test-threads=1')) "$P\oracle"
    $env:FAST_UNSTEADY_BE19_STORAGE_BUNDLE = $saveB; $env:FAST_UNSTEADY_BE19_STORAGE_NATIVE = $saveN
    Get-ChildItem Env:FAST_UNSTEADY_SWE_TRIAL_*, Env:FAST_UNSTEADY_BE19_SWE_* | % { Remove-Item "Env:$($_.Name)" }
    foreach ($c in $cases) {
        $id, $bundle, $native, $oracle = $c
        if (Test-Path $oracle) {
            Compare-Files "ORACLE $id vs native" $native $oracle "$P\$id\oracle-native"
            Compare-Files "CLI $id vs oracle" $oracle "$P\$id\candidate.hdf" "$P\$id\cmp-oracle"
        } else { Note "CMP|ORACLE $id|no oracle output" }
    }
}

if (Want 'fv') {
    $cases = @(
        @('fv-mixed-mkl', 'mkl', "$D3\Mixed_p02_fv\bundle\MixedFlow.p02.tmp.hdf", "$D3\Mixed_p02_fv\c1a\MixedFlow.p02.hdf", ''),
        @('fv-3r02-mkl', 'mkl', "$P3\bundles\3R_p02_fv\win702\bundle\3ReachUnsteady.p02.tmp.hdf", "$R\baselines\3R_p02_fv\c1a\3ReachUnsteady.p02.hdf", ''),
        @('fv-3r02-faer', 'faer', "$P3\bundles\3R_p02_fv\win702\bundle\3ReachUnsteady.p02.tmp.hdf", "$R\baselines\3R_p02_fv\c1a\3ReachUnsteady.p02.hdf", ''),
        @('fv-jh04-mkl', 'mkl', "$P3\bundles\JH_p04_fv\win702\bundle\JunctionHydraulics.p04.tmp.hdf", "$R\baselines\JH_p04_fv\c1a\JunctionHydraulics.p04.hdf", ''),
        @('fv-jh04-faer', 'faer', "$P3\bundles\JH_p04_fv\win702\bundle\JunctionHydraulics.p04.tmp.hdf", "$R\baselines\JH_p04_fv\c1a\JunctionHydraulics.p04.hdf", ''),
        @('fv-hager-mkl', 'mkl', "$D3\Hager_p06_fv\bundle\HagerLatWeir.p06.tmp.hdf", "$D3\Hager_p06_fv\c1a\HagerLatWeir.p06.hdf", ''),
        @('fv-hager-faer', 'faer', "$D3\Hager_p06_fv\bundle\HagerLatWeir.p06.tmp.hdf", "$D3\Hager_p06_fv\c1a\HagerLatWeir.p06.hdf", ''),
        @('fv-3r01-mkl', 'mkl', "$D3\3R_p01_fv\bundle\3ReachUnsteady.p01.tmp.hdf", "$D3\3R_p01_fv\c1a\3ReachUnsteady.p01.hdf", "$P\oracle\3R_p01_fv-mkl.hdf"),
        @('fv-jh01-mkl', 'mkl', "$D3\JH_p01_fv\bundle\JunctionHydraulics.p01.tmp.hdf", "$D3\JH_p01_fv\c1a\JunctionHydraulics.p01.hdf", "$P\oracle\JH_p01_fv-mkl.hdf"),
        @('fv-jh02-mkl', 'mkl', "$D3\JH_p02_fv\bundle\JunctionHydraulics.p02.tmp.hdf", "$D3\JH_p02_fv\c1a\JunctionHydraulics.p02.hdf", "$P\oracle\JH_p02_fv-mkl.hdf"))
    foreach ($c in $cases) {
        $id, $solver, $bundle, $native, $oracle = $c
        $cand = Solve $id $bundle @('--solver', $solver)
        Compare-Files "CLI $id vs native" $native $cand "$P\$id\cmp-native"
    }
    foreach ($c in $cases | ? { $_[4] }) {
        $id, $solver, $bundle, $native, $oracle = $c
        $env:FAST_UNSTEADY_Q1D_CROSSING_BUNDLE = $bundle; $env:FAST_UNSTEADY_Q1D_CROSSING_OUTPUT = $oracle
        Cargo $id @('test','--release','--locked','-j','2','-p',"$PK-fv1d",'--no-default-features','--features','mkl-link','--test','results_oracle','write_crossing_results','--','--ignored','--nocapture','--test-threads=1') "$P\oracle"
        if (Test-Path $oracle) {
            Compare-Files "ORACLE $id vs native" $native $oracle "$P\$id\oracle-native"
            Compare-Files "CLI $id vs oracle" $oracle "$P\$id\candidate.hdf" "$P\$id\cmp-oracle"
        }
    }
    Remove-Item Env:FAST_UNSTEADY_Q1D_CROSSING_BUNDLE, Env:FAST_UNSTEADY_Q1D_CROSSING_OUTPUT -ErrorAction SilentlyContinue
}

if (Want 'fd') {
    # FD 1D skyline on the retained baselines (a completed native run is accepted as input).
    foreach ($c in @(@('fd-jh04', "$R\baselines\JH_p04\c1a\JunctionHydraulics.p04.hdf"), @('fd-3r02', "$R\baselines\3R_p02\c1a\3ReachUnsteady.p02.hdf"))) {
        $id, $hdf = $c
        $cand = Solve $id $hdf @()
        Compare-Files "CLI $id vs native" $hdf $cand "$P\$id\cmp-native"
    }
}

if (Want 'sb') {
    & $PY harness/sciencebase_sweep.py $EXE $R "$P\sciencebase" *> "$P\sciencebase.log"
    Get-Content "$P\sciencebase.log" | % { try { $j = $_ | ConvertFrom-Json; Note ("SB|{0}|{1}|{2}/{3}|attrs {4}/{5}|wse={6}" -f $j.key, $j.status, $j.counts.bitwise, $j.counts.baseline_datasets, $j.attrs_matched, $j.attrs_total, $j.max_abs_wse) } catch { Note "SBRAW|$_" } }
}

# --- Dedicated fixture gates (integration gates.ps1 set).
if (Want 'oracles') {
    $D = "$P\gates"
    # The one deliberate Rust-math row: no Intel libm, so no requirement either.
    $libm = $env:FAST_UNSTEADY_INTEL_LIBM; Remove-Item Env:FAST_UNSTEADY_INTEL_LIBM, Env:FAST_UNSTEADY_REQUIRE_INTEL_LIBM
    Cargo 'p1-rustmath' @('test','--locked','--release','-j','2','-p',"$PK-fd1d",'--test','full_run_oracle','--test','capture_oracle','--','--test-threads=1') $D
    $env:FAST_UNSTEADY_INTEL_LIBM = $libm; $env:FAST_UNSTEADY_REQUIRE_INTEL_LIBM = '1'
    Cargo 'p1-structure-oracles' @('test','--locked','--release','-j','2','-p',"$PK-fd1d",'--test','full_run_oracle','--test','capture_oracle','--test','structure_oracle','--','--test-threads=1') $D
    Cargo 'p1-structure-oracles-mkl' @('test','--locked','--release','-j','2','-p',"$PK-fd1d",'--features','mkl-link','--test','full_run_oracle','--test','capture_oracle','--test','structure_oracle','--','--test-threads=1') $D
    Cargo 'fv1d-mkl-replay' @('test','--locked','--release','-j','2','-p',"$PK-fv1d",'--no-default-features','--features','mkl-link','--test','capture_oracle','mkl_replays_full_junction_hydraulics_capture_bitwise','--','--ignored','--nocapture','--test-threads=1') $D
    Cargo 'fv1d-mixed-components' @('test','--locked','--release','-j','2','-p',"$PK-fv1d",'--no-default-features','--features','mkl-link','--test','capture_oracle','mixed_flow_','--','--ignored','--nocapture','--test-threads=1') $D
    $saveB = $env:FAST_UNSTEADY_BE19_STORAGE_BUNDLE; $saveN = $env:FAST_UNSTEADY_BE19_STORAGE_NATIVE
    $env:FAST_UNSTEADY_BE19_STORAGE_BUNDLE = "$R\p4b\runs\BE19_swe\pre\BaldEagleDamBrk.p19.tmp.hdf"
    $env:FAST_UNSTEADY_BE19_STORAGE_NATIVE = "$R\p4b\runs\BE19_swe\c1\BaldEagleDamBrk.p19.hdf"
    Cargo 'placeholder-oracle-swe' @('test','--locked','--release','-j','2','-p',"$PK-fd1d",'--test','placeholder_oracle','--','--test-threads=1') $D
    $env:FAST_UNSTEADY_BE19_STORAGE_BUNDLE = $saveB; $env:FAST_UNSTEADY_BE19_STORAGE_NATIVE = $saveN
    $env:FAST_UNSTEADY_CHUNKED_FILES = @(
        "$R\integration-3\bundles\Canal\n1\Canal.p01.tmp.hdf", "$R\integration-3\runs\Canal\n1\Canal.p01.hdf",
        "$R\p4b\runs\BE19_swe\c1\BaldEagleDamBrk.p19.hdf", "$R\p4b\runs\BE19_swe\pre\BaldEagleDamBrk.p19.tmp.hdf",
        "$R\p4a\runs\Chippewa_p02\c1\Chippewa_2D.p02.hdf", "$R\baselines\JH_p04\c1a\JunctionHydraulics.p04.hdf") -join ';'
    Cargo 'test-h5-chunked-native' @('test','--locked','--release','-j','2','-p',"$PK-h5",'--test','chunked','--','--nocapture') $D
    Remove-Item Env:FAST_UNSTEADY_CHUNKED_FILES
}

# --- FD 1D through the CLI: the frozen 31-plan stock set, Canal and Diamond.
if (Want 'stock') {
    & $PY harness/stock_sweep.py $EXE $R "$P\stock" *> "$P\stock.log"
    Get-Content "$P\stock.log" | % { try { $j = $_ | ConvertFrom-Json; Note ("STOCK|{0}|{1}|{2}/{3}|attrs {4}/{5}|ic_mismatched={6}" -f $j.plan, $(if ($j.L1) {'L1'} else {'NOT L1'}), $j.bitwise_datasets, $j.datasets, $j.bitwise_summary, $j.summary, $j.ic_mismatched) } catch { Note "STOCKRAW|$_" } }
}
if (Want 'canal') {
    $cand = Solve 'fd-canal' "$R\integration-3\bundles\Canal\n1\Canal.p01.tmp.hdf" @()
    if (Test-Path $cand) { Compare-Files 'CLI FD Canal p01 vs native' "$R\integration-3\runs\Canal\n1\Canal.p01.hdf" $cand "$P\fd-canal\cmp-native" }
    $cand = Solve 'fd-diamond' "$R\p2c\bundles\Diamond\n1\Diamond.p01.tmp.hdf" @()
    if (Test-Path $cand) { Compare-Files 'CLI FD Diamond p01 vs native' "$R\p2c\runs\Diamond\n1\Diamond.p01.hdf" $cand "$P\fd-diamond\cmp-native" }
}
# --- FD 1D derived plans: the PARDISO variants (oneMKL is used here), LPI and a three-outlet network.
if (Want 'fdextra') {
    $C = "$R\p2c\runs"
    foreach ($c in @(
        @('fd-jh-pardiso-mkl', "$C\JH_pard\n1\JunctionHydraulics.p04.hdf", 'mkl'),
        @('fd-jh-pardiso-faer', "$C\JH_pard\n1\JunctionHydraulics.p04.hdf", 'faer'),
        @('fd-3r-pardiso-mkl', "$C\3R_pard\n1\3ReachUnsteady.p02.hdf", 'mkl'),
        @('fd-3r-pardiso-faer', "$C\3R_pard\n1\3ReachUnsteady.p02.hdf", 'faer'),
        @('fd-jh-lpi', "$C\JH_lpi\n1\JunctionHydraulics.p04.hdf", ''),
        @('fd-net3', "$C\Net3\n1\JunctionHydraulics.p04.hdf", ''),
        @('fd-rule-timeofday', "$R\integration-3\runs\RuleTimeofDay\n1\RuleTimeofDay.p01.hdf", ''),
        @('fd-rule-timeseries', "$R\integration-3\runs\RuleAndTimeSeries\n1\RuleAndTimeSeries.p01.hdf", ''),
        @('fd-rule-tsarea', "$R\integration-3\runs\RuleTSArea\n1\RuleAndTimeSeries.p01.hdf", ''),
        @('fd-rule-poolandlat', "$R\integration-3\runs\RulePoolAndLat\n1\RulePoolAndLat.p01.hdf", ''))) {
        $id, $hdf, $solver = $c
        $more = if ($solver) { @('--solver', $solver) } else { @() }
        $cand = Solve $id $hdf $more
        if (Test-Path $cand) { Compare-Files "CLI $id vs native" $hdf $cand "$P\$id\cmp-native" }
    }
}
if (Want 'nothreads') {
    $save = @{}; foreach ($v in 'MKL_NUM_THREADS','OMP_NUM_THREADS','MKL_DYNAMIC','RAYON_NUM_THREADS') { $save[$v] = [Environment]::GetEnvironmentVariable($v); Remove-Item "Env:$v" -ErrorAction SilentlyContinue }
    foreach ($c in @(
      @('nt-dw-chippewa', "$A\runs\Chippewa_p02\preprocess\bundle\Chippewa_2D.p02.tmp.hdf", "$A\runs\Chippewa_p02\c1\Chippewa_2D.p02.hdf"),
      @('nt-swe-chippewa', "$B\captures\Chippewa_p02_swe\full1\bundle\Chippewa_2D.p02.tmp.hdf", "$B\runs\Chippewa_p02_swe\native1\Chippewa_2D.p02.hdf"),
      @('nt-dw-mu03active', "$A\runs\r7\MU03active\pre\Muncie.p03.tmp.hdf", "$A\runs\r7\MU03active\c1\Muncie.p03.hdf"))) {
        $id, $bundle, $native = $c
        $cand = Solve $id $bundle @()
        Compare-Files "NOTHREADENV $id vs native" $native $cand "$P\$id\cmp-native"
    }
    foreach ($v in $save.Keys) { if ($save[$v]) { Set-Item "Env:$v" $save[$v] } }
}
"parity end $(Get-Date -Format o)" | Add-Content $status
