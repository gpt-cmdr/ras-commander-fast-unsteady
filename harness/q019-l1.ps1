# Windows L1 gate for the broad-crested sluice-gate route (Q-019): solve each case bundle with
# this checkout's release binary and grade the candidate against the retained Windows native.
#   pwsh harness/q019-l1.ps1 -DataRoot <read-only folder holding <label>\bundle and <label>\native>
#        -Manifest <q019-l1-manifest.json> -ManifestSha256 <sha256> -Exe <fast-unsteady.exe>
#        -OutRoot <output folder> -WorkRoot <new local scratch folder> [-IntelLibm <libmmd.dll>]
#        [-Tarball <pinned tarball of the case folders>]
#   pwsh harness/q019-l1.ps1 -SelfTest      (the pass/fail rule on fixed cases; no inputs, no engine run)
# This script runs the engine binary only. It never starts HEC-RAS or Ras.exe; the HEC-RAS
# libmmd.dll is read as the Intel libm the native runs used (FAST_UNSTEADY_INTEL_LIBM), as
# harness/release-parity.ps1 does. Its path and SHA-256 are checked first against the pin in the
# manifest (harness/check_intel_libm.ps1), the hash is printed, and a mismatch stops the run.
# Nothing is written under DataRoot.
#
# The manifest (names, sizes, SHA-256 only, no model data) pins every input and says what each
# case must show: expect = l1 (comparator verdict L1), l2 (manifest v3: comparator verdict L1 or
# L2, nothing worse, AND the engine's own reported accuracy_tier exactly L2), c1-only (written,
# graded for the record, never an L1 claim) or refuse (exit 3, refuse_key in the receipt, no result
# file). An l2 case is never an L1 claim, and an l1 case is unchanged by it. A refuse case
# carries its typed refuse_key (BaldEagle p01: structure.bridge_family_gap_state). The script
# stages every file into WorkRoot with a SHA-256 check before and after the copy and stops before
# any solve when one differs. Exit 0 only when every case meets its expectation; an l1 case
# passes only on the comparator verdict L1 (flow tolerance 0.001 relative). The rule is
# Test-CaseMet below; -SelfTest checks it on fixed cases.
# DataRoot is read in place (a network share holding the native corpus). It is probed first; when it is unreadable the script stops with a clear
# error, unless -Tarball is given: the tarball is then checked against the manifest's
# tarball.sha256, unpacked under WorkRoot, and every extracted file is re-checked against its
# manifest SHA-256 during staging. Inputs are never committed or uploaded.
# The L2 figures are logged for every written candidate and never gate: WSE max abs (ft), flow
# max relative over the flow datasets of the comparator and over the true flow datasets alone
# (cumulative-volume datasets excluded), and the volume-accounting gap as a percentage of the
# native's boundary inflow (the L2 bound is 0.1%).
[CmdletBinding(DefaultParameterSetName = 'Run')]
param(
    [Parameter(Mandatory, ParameterSetName = 'Run')][string]$DataRoot,
    [Parameter(Mandatory, ParameterSetName = 'Run')][string]$Manifest,
    [Parameter(Mandatory, ParameterSetName = 'Run')][string]$ManifestSha256,
    [Parameter(Mandatory, ParameterSetName = 'Run')][string]$Exe,
    [Parameter(Mandatory, ParameterSetName = 'Run')][string]$OutRoot,
    [Parameter(Mandatory, ParameterSetName = 'Run')][string]$WorkRoot,
    [Parameter(ParameterSetName = 'Run')][string]$IntelLibm = '',
    [Parameter(ParameterSetName = 'Run')][string]$Tarball = '',
    [Parameter(Mandatory, ParameterSetName = 'SelfTest')][switch]$SelfTest
)
$ErrorActionPreference = 'Stop'

# Whether one case met its expectation. Pure: exit code, comparator verdict (L1, L2, 'not at
# parity', or 'none' when nothing was graded), the engine's reported accuracy_tier, the solve
# output text, and whether a result file exists.
#   l1      : exit 0/4 and verdict L1 (unchanged).
#   l2      : exit 0/4, verdict L1 or L2 (anything worse fails), and the engine reports tier L2
#             exactly (a case the engine calls L1 is not an l2 case; neither is a missing tier).
#   c1-only : exit 0/4.
#   refuse  : exit 3, the refuse_key in the output, no result file.
function Test-CaseMet([string]$expect, $rc, [string]$verdict, [string]$tier, [string]$raw,
    [string]$refuseKey, [bool]$candExists) {
    $written = ($null -ne $rc) -and (@(0, 4) -contains $rc)
    switch ($expect) {
        'l1' { return ($written -and $verdict -ceq 'L1') }
        'l2' { return ($written -and (@('L1', 'L2') -ccontains $verdict) -and $tier -ceq 'L2') }
        'c1-only' { return $written }
        'refuse' { return ($rc -eq 3 -and -not [string]::IsNullOrEmpty($refuseKey) -and $raw.Contains($refuseKey) -and -not $candExists) }
        default { return $false }
    }
}

if ($SelfTest) {
    $cases = @(
        # expect, rc, verdict, tier, want, what
        @('l2', 4, 'L2', 'L2', $true, 'l2: verdict L2, engine tier L2 passes'),
        @('l2', 0, 'L2', 'L2', $true, 'l2: exit 0 with verdict L2, tier L2 passes'),
        @('l2', 4, 'L1', 'L2', $true, 'l2: a better verdict (L1) with engine tier L2 passes'),
        @('l2', 4, 'not at parity', 'L2', $false, 'l2: verdict worse than L2 fails'),
        @('l2', 4, 'none', 'L2', $false, 'l2: no graded verdict fails'),
        @('l2', 1, 'L2', 'L2', $false, 'l2: a failed solve (exit 1) fails'),
        @('l2', 3, 'none', 'L2', $false, 'l2: a refusal (exit 3) fails'),
        @('l2', $null, 'L2', 'L2', $false, 'l2: no exit code fails'),
        @('l2', 4, 'L2', 'L1', $false, 'l2: engine reports tier L1 with an l2 expectation fails'),
        @('l2', 4, 'L1', 'L1', $false, 'l2: engine tier L1 fails even on verdict L1'),
        @('l2', 4, 'L2', '', $false, 'l2: no reported engine tier fails'),
        @('l2', 4, 'L2', 'L3', $false, 'l2: engine tier L3 fails'),
        @('l2', 4, 'l2', 'l2', $false, 'l2: tier and verdict compare case-sensitively'),
        @('l1', 4, 'L2', 'L2', $false, 'l1: a row that is only L2 still fails'),
        @('l1', 4, 'L1', 'L2', $true, 'l1: verdict L1 passes (unchanged)'),
        @('l1', 4, 'not at parity', 'L1', $false, 'l1: not at parity fails (unchanged)'),
        @('c1-only', 4, 'not at parity', '', $true, 'c1-only: written passes (unchanged)')
    )
    $bad = 0
    foreach ($c in $cases) {
        $got = Test-CaseMet $c[0] $c[1] $c[2] $c[3] '' '' $true
        $ok = ($got -eq $c[4]); if (-not $ok) { $bad++ }
        Write-Host ("SELFTEST {0} {1} (met={2})" -f $(if ($ok) { 'ok  ' } else { 'FAIL' }), $c[5], $got)
    }
    $refuse = @(
        @(3, 'refused: structure.bridge_family_gap_state', $false, $true, 'refuse: exit 3 + key + no file passes'),
        @(3, 'refused: other.key', $false, $false, 'refuse: wrong key fails'),
        @(3, 'refused: structure.bridge_family_gap_state', $true, $false, 'refuse: a result file fails'),
        @(4, 'structure.bridge_family_gap_state', $false, $false, 'refuse: exit 4 fails')
    )
    foreach ($c in $refuse) {
        $got = Test-CaseMet 'refuse' $c[0] 'none' '' $c[1] 'structure.bridge_family_gap_state' $c[2]
        $ok = ($got -eq $c[3]); if (-not $ok) { $bad++ }
        Write-Host ("SELFTEST {0} {1} (met={2})" -f $(if ($ok) { 'ok  ' } else { 'FAIL' }), $c[4], $got)
    }
    $n = $cases.Count + $refuse.Count
    Write-Host "SELFTEST $(if ($bad) { 'FAILED' } else { 'PASSED' }): $($n - $bad)/$n"
    if ($bad) { exit 1 }
    exit 0
}
$repoRoot = Split-Path $PSScriptRoot -Parent
$caller = $ExecutionContext.SessionState.Path
if ($Tarball) { $Tarball = $caller.GetUnresolvedProviderPathFromPSPath($Tarball) }
$DataRoot = $caller.GetUnresolvedProviderPathFromPSPath($DataRoot)
$Manifest = $caller.GetUnresolvedProviderPathFromPSPath($Manifest)
$Exe = $caller.GetUnresolvedProviderPathFromPSPath($Exe)
$OutRoot = $caller.GetUnresolvedProviderPathFromPSPath($OutRoot)
$WorkRoot = $caller.GetUnresolvedProviderPathFromPSPath($WorkRoot)

function Get-Sha([string]$path) {
    return (Get-FileHash -Algorithm SHA256 -LiteralPath $path).Hash.ToLowerInvariant()
}
function Assert-Sha([string]$path, [string]$expected, [string]$what) {
    $got = Get-Sha $path
    if ($got -ne $expected.ToLowerInvariant()) {
        throw "SHA-256 MISMATCH $what $path expected $expected got $got"
    }
}
function Copy-Pinned([string]$src, [string]$dst, [string]$sha) {
    Assert-Sha $src $sha 'source'
    Copy-Item -LiteralPath $src -Destination $dst
    Assert-Sha $dst $sha 'copy'
}

if (Test-Path -LiteralPath $WorkRoot) { throw "WorkRoot exists; use a new folder: $WorkRoot" }
New-Item -ItemType Directory -Force $OutRoot, $WorkRoot | Out-Null
Assert-Sha $Manifest $ManifestSha256 'manifest'
$m = Get-Content -LiteralPath $Manifest -Raw | ConvertFrom-Json
# v3 adds expect l2; v2 manifests are read as before and may not use it.
if (@('q019-l1-manifest/v2', 'q019-l1-manifest/v3') -notcontains $m.schema) {
    throw "Unexpected manifest schema $($m.schema); this gate reads q019-l1-manifest/v2 or /v3 (intel_libm pin, optional tarball pin; v3 adds expect l2)"
}
$expects = if ($m.schema -eq 'q019-l1-manifest/v3') { @('l1', 'l2', 'c1-only', 'refuse') } else { @('l1', 'c1-only', 'refuse') }
foreach ($c in $m.cases) {
    if ($expects -cnotcontains $c.expect) {
        throw "Case $($c.label): expect '$($c.expect)' is not one of $($expects -join ', ') in $($m.schema)"
    }
    if ($c.expect -eq 'refuse' -and [string]::IsNullOrWhiteSpace($c.refuse_key)) {
        throw "Case $($c.label): expect refuse needs a refuse_key"
    }
}
if (!(Test-Path -LiteralPath $Exe)) { throw "No engine binary at $Exe" }
# The Intel libm: its path and SHA-256 against the manifest pin before anything is staged or run.
# The script throws on a missing pin, a missing DLL or a different build, which stops this run.
& (Join-Path $PSScriptRoot 'check_intel_libm.ps1') -Manifest $Manifest -ManifestSha256 $ManifestSha256 `
    -IntelLibm $IntelLibm
$libm = if ($IntelLibm) { $IntelLibm } elseif ($m.intel_libm.path) { "$($m.intel_libm.path)" } else {
    'C:\Program Files (x86)\HEC\HEC-RAS\7.0.2\x64\libmmd.dll'
}
$status = Join-Path $OutRoot 'status.txt'
function Note([string]$line) { Write-Host $line; $line | Add-Content -LiteralPath $status }

# Single core, as for the natives; Intel libm required so a row without it is refused.
$env:RAYON_NUM_THREADS = '1'; $env:MKL_NUM_THREADS = '1'; $env:OMP_NUM_THREADS = '1'
$env:MKL_DYNAMIC = 'FALSE'; $env:PYTHONDONTWRITEBYTECODE = '1'
$env:FAST_UNSTEADY_INTEL_LIBM = $libm; $env:FAST_UNSTEADY_REQUIRE_INTEL_LIBM = '1'

Push-Location -LiteralPath $repoRoot
$head = (git rev-parse HEAD).Trim()
Pop-Location
Note "q019-l1 head=$head start=$(Get-Date -Format o) host=$env:COMPUTERNAME"
Note "manifest sha256=$ManifestSha256 cases=$(@($m.cases).Count)"
Note "exe sha256=$(Get-Sha $Exe) bytes=$((Get-Item -LiteralPath $Exe).Length)"
Note "libm path=$libm sha256=$(Get-Sha $libm) (matches the manifest pin)"
Note "compare.py sha256=$(Get-Sha (Join-Path $repoRoot 'harness\compare.py'))"
Note "python $(& python --version 2>&1)"

# Inputs: probe the data root (the NAS share) first. It is read in place when readable. When it is
# not, the pinned tarball is used if one was given; otherwise the run stops here with a clear error.
$readable = $false
try {
    $readable = (Test-Path -LiteralPath $DataRoot -PathType Container) -and
        ($null -ne (Get-ChildItem -LiteralPath $DataRoot -ErrorAction Stop | Select-Object -First 1))
} catch { $readable = $false }
if ($readable) {
    Note "inputs: reading $DataRoot in place"
} elseif ($Tarball) {
    $pin = $m.tarball
    if ($null -eq $pin -or "$($pin.sha256)" -notmatch '^[0-9a-fA-F]{64}$') {
        throw "DataRoot $DataRoot is not readable and the manifest has no tarball.sha256 pin"
    }
    if (!(Test-Path -LiteralPath $Tarball)) { throw "Tarball is not readable on this runner: $Tarball" }
    Assert-Sha $Tarball "$($pin.sha256)" 'tarball'
    $unpack = Join-Path $WorkRoot '_tarball'
    New-Item -ItemType Directory -Force $unpack | Out-Null
    $ErrorActionPreference = 'Continue'
    & tar.exe -xf $Tarball -C $unpack
    $trc = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    if ($trc -ne 0) { throw "tar.exe could not unpack $Tarball (exit $trc)" }
    $DataRoot = $unpack
    Note "inputs: DataRoot unreadable; unpacked the pinned tarball sha256=$($pin.sha256) into $unpack"
} else {
    throw "DataRoot $DataRoot is not readable from this runner (the probe failed) and no -Tarball was given"
}

# Stage: every input is hashed at the source, copied, and hashed again before any solve.
foreach ($c in $m.cases) {
    $src = Join-Path $DataRoot $c.source_dir
    $dst = Join-Path $WorkRoot $c.label
    New-Item -ItemType Directory -Force "$dst\bundle", "$dst\native" | Out-Null
    foreach ($f in $c.bundle_files) {
        Copy-Pinned (Join-Path "$src\bundle" $f.name) (Join-Path "$dst\bundle" $f.name) $f.sha256
    }
    Copy-Pinned (Join-Path "$src\native" $c.native_hdf) (Join-Path "$dst\native" $c.native_hdf) $c.native_sha256
    Note "staged $($c.label) bundle_files=$(@($c.bundle_files).Count) native=$($c.native_sha256)"
}

$rows = @(); $failed = 0
foreach ($c in $m.cases) {
    $dst = Join-Path $WorkRoot $c.label
    $o = Join-Path $OutRoot $c.label
    New-Item -ItemType Directory -Force $o | Out-Null
    $cand = Join-Path $o 'candidate.hdf'
    $t0 = Get-Date
    $ErrorActionPreference = 'Continue'
    & $Exe solve (Join-Path "$dst\bundle" $c.bundle_hdf) --out $cand --solver mkl --require-intel-libm `
        1> "$o\solve.json" 2> "$o\solve.err"
    $rc = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    $wall = [math]::Round(((Get-Date) - $t0).TotalSeconds, 3)
    $out1 = Get-Content -LiteralPath "$o\solve.json" -Raw -ErrorAction SilentlyContinue
    $out2 = Get-Content -LiteralPath "$o\solve.err" -Raw -ErrorAction SilentlyContinue
    $raw = "$out1$out2"
    $route = 'unparsed'; $tier = ''
    try {
        $j = Get-Content -LiteralPath "$o\solve.json" -Raw | ConvertFrom-Json
        $e = $j.engine_report
        $tier = "$($e.accuracy_tier)"
        $route = "route=$($e.route) solver=$($e.solver) ic=$($e.ic_source) tier=$($e.accuracy_tier)"
    } catch { }
    $verdict = 'none'; $bitwise = ''; $attrs = ''; $wse = ''
    $flowRel = ''; $flowRelTrue = ''; $volGap = ''; $volPct = ''; $volBasis = ''
    if ((@(0, 4) -contains $rc) -and (Test-Path -LiteralPath $cand)) {
        & python (Join-Path $repoRoot 'harness\compare.py') --baseline (Join-Path "$dst\native" $c.native_hdf) `
            --candidate $cand --out-dir "$o\cmp" --label $c.label --wse-tol 0.01 --flow-rel-tol 0.001 `
            *> "$o\compare.log"
        $r = Get-Content -LiteralPath "$o\cmp\report.json" -Raw | ConvertFrom-Json
        $verdict = $r.verdict
        $bitwise = "$($r.counts.bitwise)/$($r.counts.baseline_datasets)"
        $sa = @($r.summary_attrs | Where-Object { -not $_.volatile })
        $attrs = "$(@($sa | Where-Object { $_.bitwise }).Count)/$($sa.Count)"
        $mt = $r.l2.metrics
        $wse = $mt.wse.max_abs
        $flowRel = $mt.flow.max_rel
        # True flow datasets only: a cumulative-volume dataset does not stand in for a flow figure.
        # The flow columns of the boundary-line tables are listed apart from the datasets.
        $trueRel = @(@($r.datasets) + @($r.boundary_columns) | Where-Object {
                $_.cat -eq 'flow' -and $_.status -eq 'numeric' -and $_.path -notmatch 'Cumulative' } |
            ForEach-Object { if ($_.max_abs_baseline) { $_.max_abs / $_.max_abs_baseline } else { $_.max_abs } })
        if ($trueRel.Count) { $flowRelTrue = ($trueRel | Measure-Object -Maximum).Maximum }
        $volGap = $mt.volume.gap_acre_ft
        $volPct = $mt.volume.gap_pct_of_basis
        $volBasis = "$($mt.volume.basis) $($mt.volume.basis_volume_acre_ft)"
    }
    $candSha = if (Test-Path -LiteralPath $cand) { Get-Sha $cand } else { 'none' }
    $ok = Test-CaseMet $c.expect $rc $verdict $tier "$raw" "$($c.refuse_key)" (Test-Path -LiteralPath $cand)
    if (-not $ok) { $failed++ }
    $row = [ordered]@{
        label = $c.label; expect = $c.expect; met = [bool]$ok; exit = $rc; wall_s = $wall
        verdict = $verdict; engine_tier = $tier; datasets_bitwise = $bitwise; attrs_bitwise = $attrs
        wse_max_abs_ft = $wse; flow_max_rel = $flowRel; flow_max_rel_true_flow = $flowRelTrue
        volume_gap_acre_ft = $volGap; volume_gap_pct_of_basis = $volPct; volume_basis = $volBasis
        engine = $route; candidate_sha256 = $candSha
    }
    $rows += [pscustomobject]$row
    Note ("CASE|{0}|expect={1}|met={2}|exit={3}|verdict={4}|datasets={5}|attrs={6}|{7}|cand={8}" -f `
        $c.label, $c.expect, [bool]$ok, $rc, $verdict, $bitwise, $attrs, $route, $candSha)
    Note ("L2|{0}|wse_max_abs_ft={1}|flow_max_rel={2}|flow_max_rel_true_flow={3}|volume_gap_acre_ft={4}|volume_gap_pct_of_basis={5}|basis={6}" -f `
        $c.label, $wse, $flowRel, $flowRelTrue, $volGap, $volPct, $volBasis)
}
$summary = [ordered]@{
    schema = 'q019-l1-run/v1'; head = $head; manifest_sha256 = $ManifestSha256
    exe_sha256 = (Get-Sha $Exe); all_met = ($failed -eq 0); cases = $rows
}
$summary | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $OutRoot 'summary.json') -Encoding utf8
if ($env:GITHUB_STEP_SUMMARY) {
    $lines = @('### Q-019 Windows L1 gate', '', "head $head", '',
        '| case | expect | met | exit | verdict | datasets bitwise | attrs bitwise |',
        '|---|---|---|---|---|---|---|')
    foreach ($r in $rows) {
        $lines += "| $($r.label) | $($r.expect) | $($r.met) | $($r.exit) | $($r.verdict) | $($r.datasets_bitwise) | $($r.attrs_bitwise) |"
    }
    $lines += @('', 'L2 figures (logged, not gating; bounds: WSE 0.01 ft, flow 1e-3 relative, volume 0.1% of inflow)', '',
        '| case | WSE max abs (ft) | flow max rel (comparator) | flow max rel (true flow only) | volume gap (% of basis) |',
        '|---|---|---|---|---|')
    foreach ($r in $rows) {
        $lines += "| $($r.label) | $($r.wse_max_abs_ft) | $($r.flow_max_rel) | $($r.flow_max_rel_true_flow) | $($r.volume_gap_pct_of_basis) |"
    }
    $lines | Add-Content -LiteralPath $env:GITHUB_STEP_SUMMARY
}
Note "q019-l1 end=$(Get-Date -Format o) all_met=$($failed -eq 0)"
if ($failed) { exit 1 }
