# Needs a TeX distribution (pdflatex + bibtex). Or build on Colab / Overleaf:
# upload this folder and compile report.tex.
report.pdf: report.tex numbers.tex challenges.tex evaluation.tex conclusion.tex references.bib
	latexmk -pdf -interaction=nonstopmode report.tex

clean:
	latexmk -C

.PHONY: clean
