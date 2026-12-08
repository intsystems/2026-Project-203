LATEXMK ?= latexmk
PREVIEW_DIR ?= ../previews

.PHONY: all preview figures
all: poster-portrait-v6-pb.pdf

poster-portrait-v6-pb.pdf: poster-portrait-v6-pb.tex poster-style-v6-pb.tex poster-content-v6-pb.tex $(wildcard assets/*.pdf assets/v6-pb/*.pdf)
	$(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error -outdir=build $<
	cp build/$@ $@

preview: all
	mkdir -p "$(PREVIEW_DIR)"
	pdftoppm -scale-to 2400 -singlefile -png poster-portrait-v6-pb.pdf "$(PREVIEW_DIR)/poster-portrait-v6-pb"

figures:
	python3 generate_assets_v6-pb.py
	python3 generate_counterexamples_v6-pb.py
