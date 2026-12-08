LATEXMK ?= latexmk
PREVIEW_DIR ?= ../previews

.PHONY: all preview figures
all: poster-portrait-v5.pdf

poster-portrait-v5.pdf: poster-portrait-v5.tex poster-style-v5.tex poster-content-v5.tex $(wildcard assets/*.pdf assets/v5/*.pdf)
	$(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error -outdir=build $<
	cp build/$@ $@

preview: all
	mkdir -p "$(PREVIEW_DIR)"
	pdftoppm -scale-to 2400 -singlefile -png poster-portrait-v5.pdf "$(PREVIEW_DIR)/poster-portrait-v5"

figures:
	python3 generate_assets_v5.py
	python3 generate_counterexamples_v5.py
