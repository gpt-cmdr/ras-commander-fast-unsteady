# Fails closed unless the Intel libm that the retained Windows natives used is present at the
# expected path and is the pinned build. The first check of the Q-019 L1 gate, before any build.
#   pwsh harness/check_intel_libm.ps1 -Manifest <q019-l1-manifest.json> -ManifestSha256 <sha256>
#        [-IntelLibm <libmmd.dll>]
# The path defaults to the one harness/release-parity.ps1 uses (HEC-RAS 7.0.2 x64\libmmd.dll). That
# script pins a path, not a hash, so the hash is pinned in the manifest (`intel_libm.sha256`), and
# the manifest's own SHA-256 is a dispatch input. The DLL is only read: this script never starts
# HEC-RAS or Ras.exe. A missing pin, a missing DLL or a different build stops the run with an error
# that names the path and both hashes; the hash that was read is printed first.
param(
    [Parameter(Mandatory)][string]$Manifest,
    [Parameter(Mandatory)][string]$ManifestSha256,
    [string]$IntelLibm = ''
)
$ErrorActionPreference = 'Stop'
$caller = $ExecutionContext.SessionState.Path
$Manifest = $caller.GetUnresolvedProviderPathFromPSPath($Manifest)
$default = 'C:\Program Files (x86)\HEC\HEC-RAS\7.0.2\x64\libmmd.dll'

function Get-Sha([string]$path) {
    return (Get-FileHash -Algorithm SHA256 -LiteralPath $path).Hash.ToLowerInvariant()
}

if (!(Test-Path -LiteralPath $Manifest)) { throw "Manifest is not readable on this runner: $Manifest" }
$gotManifest = Get-Sha $Manifest
if ($gotManifest -ne $ManifestSha256.ToLowerInvariant()) {
    throw "SHA-256 MISMATCH manifest $Manifest expected $ManifestSha256 got $gotManifest"
}
$m = Get-Content -LiteralPath $Manifest -Raw | ConvertFrom-Json
$pin = $m.intel_libm
if ($null -eq $pin -or "$($pin.sha256)" -notmatch '^[0-9a-fA-F]{64}$') {
    throw 'The manifest has no intel_libm.sha256 pin (64 hex digits); the gate does not solve without one.'
}
$path = if ($IntelLibm) { $IntelLibm } elseif ($pin.path) { "$($pin.path)" } else { $default }
if (!(Test-Path -LiteralPath $path)) { throw "No Intel libm at $path (fail closed)" }
$got = Get-Sha $path
$want = "$($pin.sha256)".ToLowerInvariant()
Write-Host "libmmd.dll path=$path sha256=$got pinned=$want"
if ($got -ne $want) {
    throw "LIBM SHA-256 MISMATCH at ${path}: expected $want got $got; a different build of the Intel libm would not reproduce the natives"
}
Write-Host 'libmmd.dll matches the pin'
