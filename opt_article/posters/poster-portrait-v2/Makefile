LATEXMK ?= latexmk

.PHONY: all preview figures
all: poster-portrait-v2.pdf

poster-portrait-v2.pdf: poster-portrait-v2.tex poster-style-v2.tex poster-content-v2.tex $(wildcard assets/*.pdf assets/v2/*.pdf)
	$(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error -outdir=build $<
	cp build/$@ $@

preview: all
	mkdir -p previews
	pdftoppm -scale-to 2400 -singlefile -png poster-portrait-v2.pdf previews/poster-portrait-v2

figures:
	python3 generate_assets_v2.py
