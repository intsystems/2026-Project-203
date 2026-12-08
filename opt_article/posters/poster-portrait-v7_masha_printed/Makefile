LATEXMK ?= latexmk
PREVIEW_DIR ?= ../previews

.PHONY: all preview figures
all: poster-portrait-v7_masha_printed.pdf

poster-portrait-v7_masha_printed.pdf: poster-portrait-v7_masha_printed.tex poster-style-v7_masha_printed.tex poster-content-v7_masha_printed.tex $(wildcard assets/*.pdf assets/figures/*.pdf)
	$(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error -outdir=build $<
	cp build/$@ $@

preview: all
	mkdir -p "$(PREVIEW_DIR)"
	pdftoppm -scale-to 2400 -singlefile -png poster-portrait-v7_masha_printed.pdf "$(PREVIEW_DIR)/poster-portrait-v7_masha_printed"

figures:
	python3 generate_figures.py
