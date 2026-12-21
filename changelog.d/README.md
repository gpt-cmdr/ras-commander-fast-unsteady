# Unreleased changelog entries

One file per pull request: `changelog.d/<pr number>.md`, holding one or more `### Title` sections
written as they would read in `CHANGELOG.md`. A pull request adds or edits only its own file, not
`CHANGELOG.md`.

At release, move the entries under the new version heading in `CHANGELOG.md`, highest pull request
number first, and delete the files, then tag. The release notes are the tag's own `## <version>`
section of `CHANGELOG.md`: `scripts/github_release.py create` refuses to create the release while
this folder holds any file other than this one, or when that section is missing.
