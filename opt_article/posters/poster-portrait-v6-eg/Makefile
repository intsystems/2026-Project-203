LATEXMK ?= latexmk
PREVIEW_DIR ?= ../previews

.PHONY: all preview figures
all: poster-portrait-v6-eg.pdf

poster-portrait-v6-eg.pdf: poster-portrait-v6-eg.tex poster-style-v6-eg.tex poster-content-v6-eg.tex $(wildcard assets/*.pdf assets/v6-eg/*.pdf)
	$(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error -outdir=build $<
	cp build/$@ $@

preview: all
	mkdir -p "$(PREVIEW_DIR)"
	pdftoppm -scale-to 2400 -singlefile -png poster-portrait-v6-eg.pdf "$(PREVIEW_DIR)/poster-portrait-v6-eg"

figures:
	python3 generate_assets_v6-eg.py
	python3 generate_counterexamples_v6-eg.py
