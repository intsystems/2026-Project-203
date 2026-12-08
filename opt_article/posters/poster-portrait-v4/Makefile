LATEXMK ?= latexmk
PREVIEW_DIR ?= ../previews

.PHONY: all preview figures
all: poster-portrait-v4.pdf

poster-portrait-v4.pdf: poster-portrait-v4.tex poster-style-v4.tex poster-content-v4.tex $(wildcard assets/*.pdf assets/v4/*.pdf)
	$(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error -outdir=build $<
	cp build/$@ $@

preview: all
	mkdir -p "$(PREVIEW_DIR)"
	pdftoppm -scale-to 2400 -singlefile -png poster-portrait-v4.pdf "$(PREVIEW_DIR)/poster-portrait-v4"

figures:
	python3 generate_assets_v4.py
	python3 generate_counterexamples_v4.py
