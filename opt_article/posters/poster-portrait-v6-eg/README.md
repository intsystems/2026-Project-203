# Постер OPT 2026, v6-eg

[PDF](poster-portrait-v6-eg.pdf) · [PNG-превью](../previews/poster-portrait-v6-eg.png)

Изумрудный вариант в формате A1 (594 × 841 мм). Данные графиков находятся в `assets/`.

| Цвет | Использование |
| --- | --- |
| `#173B30` | Название, плашки, подзаголовки и полосы |
| `#A62944` | Акценты и линии SignMuon и EF21-SignMuon |
| `#C9924C` | Линия EF21-MuonUSign и оттенок линии над библиографией |
| `#FFEFD5` | Фоны шапки, Research question, выделенных строк таблицы и формулы гарантии |

```sh
make          # PDF
make preview  # PNG в ../previews/
make figures  # перерисовка графиков из локальных CSV
```

Основной файл LaTeX — `poster-portrait-v6-eg.tex`, компилятор — pdfLaTeX.
