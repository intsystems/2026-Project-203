LATEXMK ?= latexmk
PREVIEW_DIR ?= ../previews

.PHONY: all preview figures
all: poster-portrait-v7-pb_masha.pdf

poster-portrait-v7-pb_masha.pdf: poster-portrait-v7-pb_masha.tex poster-style-v7-pb_masha.tex poster-content-v7-pb_masha.tex $(wildcard assets/*.pdf assets/figures/*.pdf)
	$(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error -outdir=build $<
	cp build/$@ $@

preview: all
	mkdir -p "$(PREVIEW_DIR)"
	pdftoppm -scale-to 2400 -singlefile -png poster-portrait-v7-pb_masha.pdf "$(PREVIEW_DIR)/poster-portrait-v7-pb_masha"

figures:
	python3 generate_figures.py
