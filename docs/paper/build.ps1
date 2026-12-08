$ErrorActionPreference = 'Stop'

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Push-Location $ScriptDir
try {
    $Tex  = 'fast_unsteady_gpu_semi_implicit.tex'
    $Stem = 'fast_unsteady_gpu_semi_implicit'

    if (Get-Command latexmk -ErrorAction SilentlyContinue) {
        Write-Host "[build.ps1] Building $Stem.pdf with latexmk..."
        & latexmk -pdf -bibtex -interaction=nonstopmode -halt-on-error $Tex
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    elseif ((Get-Command pdflatex -ErrorAction SilentlyContinue) -and (Get-Command bibtex -ErrorAction SilentlyContinue)) {
        Write-Host "[build.ps1] Building $Stem.pdf with pdflatex + bibtex..."
        & pdflatex -interaction=nonstopmode -halt-on-error $Tex
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        & bibtex $Stem
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        & pdflatex -interaction=nonstopmode -halt-on-error $Tex
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        & pdflatex -interaction=nonstopmode -halt-on-error $Tex
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    elseif (Get-Command tectonic -ErrorAction SilentlyContinue) {
        Write-Host "[build.ps1] Building $Stem.pdf with tectonic..."
        & tectonic -X compile $Tex
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    else {
        Write-Error "No LaTeX compiler found (checked: latexmk, pdflatex+bibtex, tectonic). Install TeX Live, MiKTeX, or Tectonic, or upload docs/paper/ to Overleaf."
        exit 1
    }

    Write-Host "[build.ps1] Built $ScriptDir\$Stem.pdf"
}
finally {
    Pop-Location
}
