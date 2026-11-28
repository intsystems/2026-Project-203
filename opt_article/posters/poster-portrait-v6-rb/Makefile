LATEXMK ?= latexmk
PREVIEW_DIR ?= ../previews

.PHONY: all preview figures
all: poster-portrait-v6-rb.pdf

poster-portrait-v6-rb.pdf: poster-portrait-v6-rb.tex poster-style-v6-rb.tex poster-content-v6-rb.tex $(wildcard assets/*.pdf assets/v6-rb/*.pdf)
	$(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error -outdir=build $<
	cp build/$@ $@

preview: all
	mkdir -p "$(PREVIEW_DIR)"
	pdftoppm -scale-to 2400 -singlefile -png poster-portrait-v6-rb.pdf "$(PREVIEW_DIR)/poster-portrait-v6-rb"

figures:
	python3 generate_assets_v6-rb.py
	python3 generate_counterexamples_v6-rb.py
