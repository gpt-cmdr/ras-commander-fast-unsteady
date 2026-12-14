# Run the 12 retained Chippewa rain/Courant comparisons using two qualified CLI builds.
# WorkRoot holds the fixture archive, bin\iso binaries, and logs\build-iso-<sha>.log receipts.
param(
    [Parameter(Mandatory)][ValidatePattern('^[a-f0-9]{10}$')][string]$CandidateSha,
    [Parameter(Mandatory)][ValidatePattern('^[a-f0-9]{10}$')][string]$BaselineSha,
    [string]$WorkRoot = 'X:\CLB-Work\g5',
    [string]$Python = 'X:\CLB-Work\venv-ras\Scripts\python.exe',
    [string]$OneMklRuntime = 'X:\CLB-Work\onemkl\runtime',
    [string]$IntelLibm = 'C:\Program Files (x86)\HEC\HEC-RAS\7.0.2\x64\libmmd.dll'
)
$ProgressPreference = 'SilentlyContinue'
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath $WorkRoot).ProviderPath
$zip = "$root\rain12-bundles.zip"
$cases = "$root\rain12-$CandidateSha"
$out = "$root\regress\rain12-$CandidateSha"
$archiveHash = 'E90B109348E6E50E0A811F5BA2823B3AF3DA5F80E3C57B7308FCCB088CE42C91'
if ((Get-FileHash -LiteralPath $zip).Hash -ne $archiveHash) { throw 'Rain fixture archive hash mismatch' }
if ((Test-Path -LiteralPath $out) -or (Test-Path -LiteralPath $cases)) { throw 'Rain regression working folders already exist' }
Expand-Archive -LiteralPath $zip -DestinationPath $cases
foreach ($row in (Get-Content -LiteralPath "$cases\MANIFEST.json" -Raw | ConvertFrom-Json)) {
    $path = Join-Path $cases $row.file
    if ((Get-Item -LiteralPath $path).Length -ne $row.size -or (Get-FileHash -LiteralPath $path).Hash -ne $row.sha256) {
        throw "Fixture member mismatch: $path"
    }
}

function Read-ExeHash([string]$sha) {
    $line = Select-String -LiteralPath "$root\logs\build-iso-$sha.log" -Pattern ' EXE ([0-9A-F]{64}) ' | Select-Object -Last 1
    if (-not $line) { throw "Missing build receipt for $sha" }
    return $line.Matches[0].Groups[1].Value
}

$candidate = "$root\bin\iso\fu-$CandidateSha.exe"
$baseline = "$root\bin\iso\fu-$BaselineSha.exe"
$candidateHash = Read-ExeHash $CandidateSha
$baselineHash = Read-ExeHash $BaselineSha
if ((Get-FileHash -LiteralPath $candidate).Hash -ne $candidateHash -or (Get-FileHash -LiteralPath $baseline).Hash -ne $baselineHash) {
    throw 'Executable hash mismatch'
}

$env:PATH = "$OneMklRuntime;$env:PATH"
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_DYNAMIC = 'FALSE'
$env:RAYON_NUM_THREADS = '1'
$env:FAST_UNSTEADY_INTEL_LIBM = $IntelLibm
$env:FAST_UNSTEADY_REQUIRE_INTEL_LIBM = '1'
New-Item -ItemType Directory -Path $out | Out-Null
$summary = "$out\summary.txt"
"candidate=$candidateHash baseline=$baselineHash fixture-archive=$archiveHash" | Set-Content -LiteralPath $summary -Encoding UTF8

function Write-Summary([string]$line) {
    Add-Content -LiteralPath $summary -Value $line -Encoding UTF8
    Write-Output $line
}

$compareFailed = $false
foreach ($case in (Get-ChildItem -LiteralPath $cases -Directory | Sort-Object Name)) {
    $name = $case.Name
    $flags = @()
    if ($name -notmatch 'norain$') { $flags += @('--allow-unqualified-feature', 'event.2d_rainfall') }
    if ($name -match 'adapt|b2m|b1m|b20s') { $flags += @('--allow-unqualified-feature', 'plan.2d_adaptive_time_step') }
    if ($name -match '^66_') { $flags += '--allow-unqualified-ruleset' }
    $b = "$out\$name.base.hdf"
    $c = "$out\$name.cand.hdf"
    Push-Location -LiteralPath $case.FullName
    try {
        $ErrorActionPreference = 'Continue'
        & $baseline solve 'Chippewa_2D.p02.tmp.hdf' --out $b --solver mkl --threads 1 --require-intel-libm @flags > "$b.json" 2> "$b.err"
        $baselineExit = $LASTEXITCODE
        & $candidate solve 'Chippewa_2D.p02.tmp.hdf' --out $c --solver mkl --threads 1 --require-intel-libm @flags > "$c.json" 2> "$c.err"
        $candidateExit = $LASTEXITCODE
    } finally {
        Pop-Location
        $ErrorActionPreference = 'Stop'
    }
    # Exit 4 is "completed with omitted outputs" (docs/omitted-outputs.md): results exist.
    if (@(0, 4) -notcontains $baselineExit -or @(0, 4) -notcontains $candidateExit) {
        Write-Summary "$name solve failed baseline=$baselineExit candidate=$candidateExit"
        continue
    }

    # A successful comparison can produce an L2 or failed parity report. The footer scores it.
    $ErrorActionPreference = 'Continue'
    & $Python -I "$PSScriptRoot\compare.py" --baseline $b --candidate $c --out-dir "$out\$name" --label $name *> "$out\$name.compare.log"
    $compareExit = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    if ($compareExit -ne 0) {
        Write-Summary "$name comparison process failed exit=$compareExit"
        $compareFailed = $true
    }
}

$footer = & $Python -I "$PSScriptRoot\rain_courant_summary.py" $out
$footerExit = $LASTEXITCODE
foreach ($line in $footer) { Write-Summary $line }
if ($compareFailed -or $footerExit -ne 0) { exit 1 }
exit 0
