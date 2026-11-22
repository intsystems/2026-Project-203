# NewInML at NeurIPS 2026

The eight-page SignMuon edition uses the AAAI main text and appendix.
The local edits shorten the opening and step-size discussion and place the
schedule table with the reproducibility details. [Workshop instructions](https://newinml.github.io/NewInML2026NeurIPS/)

## Modes

Build the camera-ready edition from the repository root with Python 3 and `latexmk`.

```sh
python newinml_article/make_newinml.py --mode final
```

The build reads the [author block](newinml_authors_signmuon.tex) and writes the
[camera-ready PDF](aaai_newinml_final.pdf) and `aaai_newinml_final.zip`.

```sh
python newinml_article/make_newinml.py --mode final --codex teal -o newinml_article/build/aaai_final_codex --no-zip
```

The [Codex PDF](aaai_newinml_final_codex.pdf) shows the edits in teal.
Use `--mode anon` to reproduce the double-blind edition.

## Other sources

`--source opt` builds the shorter SignMuon edition from OPT.
`--source icomp` builds the active-dimension paper from `EDMGrokking/icomp_v2/report.tex`.
Use `--source-main PATH` to select a different checkout of the active-dimension source.

## Checks

The converter validates references and reports compilation warnings and main-text length.
Use `--no-compile` to assemble the sources, or `--keep-work` to retain the LaTeX log.
