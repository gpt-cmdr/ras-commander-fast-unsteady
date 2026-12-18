# Security policy

## Supported versions

Only the latest `0.x` experimental release receives fixes.

## Reporting a vulnerability

Please report security issues privately, not in a public issue. Use GitHub's
"Report a vulnerability" button on this repository's Security tab, or email
info@clbengineering.com with "fast-unsteady security" in the subject.

Include the version, platform, and the smallest input that shows the problem. Do not attach
confidential model data; describe it instead, and we will arrange a private transfer if needed.

We aim to acknowledge reports within five business days.

## Scope

The engine reads HEC-RAS plan HDF files and sidecars and writes a new HDF file. Reports about
malformed inputs that cause crashes, unbounded memory use, or writes outside the requested output
path are in scope. Numerical differences from HEC-RAS are not security issues; please open a normal
issue for those.
