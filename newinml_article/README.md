# NewInML at NeurIPS 2026

The SignMuon camera-ready edition uses the final OPT text and the shared
appendix, converted to the official NeurIPS 2026 workshop style. The workshop
allows 2–8 pages of main text, including figures and tables, excluding
references and the technical appendix. [Workshop instructions](https://newinml.github.io/NewInML2026NeurIPS/)

## Modes

Build the camera-ready edition from the repository root with Python 3 and `latexmk`.

```sh
python newinml_article/make_newinml.py --source opt --mode final
```

The build reads the [author block](newinml_authors_signmuon.tex) and writes the
[camera-ready PDF](opt_newinml_final.pdf) and `opt_newinml_final.zip`.

```sh
python newinml_article/make_newinml.py --source opt --mode final --codex teal -o newinml_article/build/opt_final_codex --no-zip
```

The [review PDF](opt_newinml_final_codex.pdf) shows the edits in teal.
Use `--mode anon` to reproduce the double-blind edition.

## Other sources

`--source aaai` builds the longer SignMuon edition from AAAI. This remains the
default when `--source` is omitted. Its local edits shorten the opening and
step-size discussion and move the schedule table to the reproducibility details.
`--source icomp` builds the active-dimension paper from `EDMGrokking/icomp_v2/report.tex`.
Use `--source-main PATH` to select a different checkout of the active-dimension source.

## Checks

The converter validates references and reports compilation warnings and main-text length.
Use `--no-compile` to assemble the sources, or `--keep-work` to retain the LaTeX log.
