<#
.SYNOPSIS
  Reproduces the P0 exit-gate evidence on worker04.

.DESCRIPTION
  Copies (never modifies) the native JunctionHydraulics p04 baseline. It derives a pre-solve HDF
  by stripping Results and writes a placeholder result with the Rust solver. It then opens both
  files with RAS Commander's readers and scores the candidate with the parity harness, which must
  report "not at parity". Finally it checks that a 1D finite-volume plan and a 2D plan are
  refused before any output is written. Every artefact goes to -Work.

  Preconditions: a release build (cargo build --release) and a Python with h5py, numpy, xarray
  and ras-commander.
#>
param(
  [string]$Baselines = 'C:\RAS_Agent_Scratch\fast-unsteady\baselines',
  [string]$Work = 'C:\RAS_Agent_Scratch\fast-unsteady\p0work\exit-gate',
  [string]$Python = 'C:\RAS_Agent_Scratch\fast-unsteady\.venv\Scripts\python.exe'
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$exe = Join-Path $repo 'target\release\fast-unsteady.exe'
if (Test-Path $Work) { throw "work directory exists: $Work (choose a new one)" }
New-Item -ItemType Directory $Work, "$Work\native", "$Work\presolve", "$Work\candidate", "$Work\fv", "$Work\be" | Out-Null
$jh = Join-Path $Baselines 'JH_p04\c1a'
Copy-Item "$jh\JunctionHydraulics.p04.hdf", "$jh\JunctionHydraulics.b04", "$jh\JunctionHydraulics.x03" "$Work\native\"
Copy-Item "$jh\JunctionHydraulics.b04", "$jh\JunctionHydraulics.x03" "$Work\presolve\"

function Invoke-FastUnsteady([string]$name, [string[]]$fuArgs, [int[]]$expect) {
  & $exe @fuArgs > "$Work\$name.json"
  $code = $LASTEXITCODE
  "{0,-28} exit {1}" -f $name, $code
  if ($expect -notcontains $code) { throw "$name exited $code; expected $($expect -join ',')" }
}

Invoke-FastUnsteady 'inspect-native' @('inspect', "$Work\native\JunctionHydraulics.p04.hdf") @(0)
Invoke-FastUnsteady 'strip-results' @('strip-results', "$Work\native\JunctionHydraulics.p04.hdf", "$Work\presolve\JunctionHydraulics.p04.tmp.hdf") @(0)
Invoke-FastUnsteady 'capabilities' @('capabilities', "$Work\presolve\JunctionHydraulics.p04.tmp.hdf", '--x', 'x03') @(0, 4)
Invoke-FastUnsteady 'solve' @('solve', "$Work\presolve\JunctionHydraulics.p04.tmp.hdf", '--x', 'x03', '--out', "$Work\candidate\JunctionHydraulics.p04.hdf", '--placeholder') @(0, 4)

foreach ($case in @(@{ dir = 'JH_p04_fv'; stem = 'JunctionHydraulics'; plan = '04'; out = 'fv' }, @{ dir = 'BE_p19'; stem = 'BaldEagleDamBrk'; plan = '19'; out = 'be' })) {
  $src = Join-Path $Baselines "$($case.dir)\c1a"
  Get-ChildItem $src -File | Where-Object { $_.Name -match "^$($case.stem)\.(p$($case.plan)\.hdf|b$($case.plan)|x\d\d)$" } | Copy-Item -Destination "$Work\$($case.out)\"
  $out = "$Work\$($case.out)\out.p$($case.plan).hdf"
  Invoke-FastUnsteady "refuse-$($case.dir)" @('solve', "$Work\$($case.out)\$($case.stem).p$($case.plan).hdf", '--out', $out, '--placeholder') @(3)
  if (Test-Path $out) { throw "refused plan wrote output: $out" }
}

& $Python -I "$repo\harness\check_ras_commander_open.py" "$Work\native\JunctionHydraulics.p04.hdf" "$Work\candidate\JunctionHydraulics.p04.hdf" --json "$Work\ras_commander_open.json"
if ($LASTEXITCODE -ne 0) { throw 'a ras-commander reader failed' }
& $Python -I "$repo\harness\compare.py" --baseline "$jh\JunctionHydraulics.p04.hdf" --candidate "$Work\candidate\JunctionHydraulics.p04.hdf" --out-dir "$Work\parity" --label 'JH_p04 c1a (native 7.0.2, 1 core) vs fast-unsteady P0 placeholder' --noise-floor 'zero: bitwise on repeat and at 8 vs 1 cores'
& $Python -I "$repo\harness\compare.py" --baseline "$jh\JunctionHydraulics.p04.hdf" --candidate (Join-Path $Baselines 'JH_p04\c1b\JunctionHydraulics.p04.hdf') --out-dir "$Work\parity-native-control" --label 'JH_p04 c1a vs c1b (native control)'
$rep = Get-Content "$Work\parity\report.json" -Raw | ConvertFrom-Json
$ctl = Get-Content "$Work\parity-native-control\report.json" -Raw | ConvertFrom-Json
if ($rep.at_parity) { throw 'placeholder was scored at parity; the harness is broken' }
if ($ctl.verdict -ne 'L1') { throw "native control scored $($ctl.verdict), expected L1" }
"EXIT GATE OK: candidate '$($rep.verdict)', native control '$($ctl.verdict)'"
