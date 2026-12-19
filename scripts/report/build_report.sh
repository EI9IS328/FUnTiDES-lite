#!/usr/bin/env bash
# Builds the LaTeX report from the repository root: the figures are read from
# benchmarks/figure/, so the command must run from the root. Output: report/main.pdf.
set -euo pipefail
cd "$(dirname "$0")/../.."
latexmk -pdf -interaction=nonstopmode -output-directory=report report/main.tex
