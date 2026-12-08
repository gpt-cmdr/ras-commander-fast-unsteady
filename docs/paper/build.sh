#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

TEX="fast_unsteady_gpu_semi_implicit.tex"
STEM="fast_unsteady_gpu_semi_implicit"

if command -v latexmk >/dev/null 2>&1; then
    echo "[build.sh] Building ${STEM}.pdf with latexmk..."
    latexmk -pdf -bibtex -interaction=nonstopmode -halt-on-error "$TEX"
elif command -v pdflatex >/dev/null 2>&1 && command -v bibtex >/dev/null 2>&1; then
    echo "[build.sh] Building ${STEM}.pdf with pdflatex + bibtex..."
    pdflatex -interaction=nonstopmode -halt-on-error "$TEX"
    bibtex "$STEM"
    pdflatex -interaction=nonstopmode -halt-on-error "$TEX"
    pdflatex -interaction=nonstopmode -halt-on-error "$TEX"
elif command -v tectonic >/dev/null 2>&1; then
    echo "[build.sh] Building ${STEM}.pdf with tectonic..."
    tectonic -X compile "$TEX"
else
    echo "ERROR: No LaTeX compiler found (checked: latexmk, pdflatex+bibtex, tectonic)." >&2
    echo "Install TeX Live, MiKTeX, or Tectonic, or upload docs/paper/ to Overleaf." >&2
    exit 1
fi

echo "[build.sh] Built ${SCRIPT_DIR}/${STEM}.pdf"
