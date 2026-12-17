$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
Write-Host 'IEEE report compiled. Check main.pdf and confirm the page count is <= 12.'
