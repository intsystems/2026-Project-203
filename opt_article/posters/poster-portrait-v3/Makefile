LATEXMK ?= latexmk

.PHONY: all preview figures
all: poster-portrait-v3.pdf

poster-portrait-v3.pdf: poster-portrait-v3.tex poster-style-v3.tex poster-content-v3.tex $(wildcard assets/*.pdf assets/v3/*.pdf)
	$(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error -outdir=build $<
	cp build/$@ $@

preview: all
	mkdir -p previews
	pdftoppm -scale-to 2400 -singlefile -png poster-portrait-v3.pdf previews/poster-portrait-v3

figures:
	python3 generate_assets_v3.py
	python3 generate_counterexamples_v3.py
