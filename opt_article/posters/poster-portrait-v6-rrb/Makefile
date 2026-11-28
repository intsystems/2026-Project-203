LATEXMK ?= latexmk
PREVIEW_DIR ?= ../previews

.PHONY: all preview figures
all: poster-portrait-v6-rrb.pdf

poster-portrait-v6-rrb.pdf: poster-portrait-v6-rrb.tex poster-style-v6-rrb.tex poster-content-v6-rrb.tex $(wildcard assets/*.pdf assets/v6-rrb/*.pdf)
	$(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error -outdir=build $<
	cp build/$@ $@

preview: all
	mkdir -p "$(PREVIEW_DIR)"
	pdftoppm -scale-to 2400 -singlefile -png poster-portrait-v6-rrb.pdf "$(PREVIEW_DIR)/poster-portrait-v6-rrb"

figures:
	python3 generate_assets_v6-rrb.py
	python3 generate_counterexamples_v6-rrb.py
